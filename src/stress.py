import numpy as np
import pandas as pd
from scipy import stats

from src.data import FX_TICKER, GBP_COLS
from src.returns import to_simple

HISTORICAL_SCENARIOS = {
    "GFC (Sep–Nov 2008)": ("2008-09-01", "2008-11-20"),
    "Covid crash (Feb–Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 rate shock (Jan–Oct 2022)": ("2022-01-03", "2022-10-12"),
}

# Moves in LOCAL currency (USD assets in $, BP.L in £) and the GBPUSD move.
HYPOTHETICAL_SCENARIOS = {
    "US-led crash, dollar weakens": {
        "moves": {"SPY": -0.25, "NVDA": -0.40, "IBM": -0.25, "EWU": -0.15, "BP.L": -0.15,
                  "IEF": 0.05, "TLT": 0.08, "GLD": 0.10},
        "fx": 0.10},
    "Inflation shock, no pound cushion": {
        "moves": {"SPY": -0.15, "NVDA": -0.35, "IBM": -0.10, "EWU": -0.10, "BP.L": 0.10,
                  "IEF": -0.08, "TLT": -0.20, "GLD": 0.05},
        "fx": 0.0},
    "Tech crash": {
        "moves": {"SPY": -0.15, "NVDA": -0.50, "IBM": -0.30, "EWU": -0.05, "BP.L": 0.0,
                  "IEF": 0.04, "TLT": 0.06, "GLD": 0.03},
        "fx": 0.0},
    "Equities −20%, bonds −10%, gold +5%": {
        "moves": {"SPY": -0.20, "NVDA": -0.20, "IBM": -0.20, "EWU": -0.20, "BP.L": -0.20,
                  "IEF": -0.10, "TLT": -0.10, "GLD": 0.05},
        "fx": 0.0},
}


# ---------------------------------------------------------------------------
# Historical stress tests
# ---------------------------------------------------------------------------

def local_currency_prices(gbp_prices, assets, fx_col=FX_TICKER, gbp_assets=GBP_COLS):
    """Undo the GBP conversion: USD assets back to dollars (multiply by GBPUSD)."""
    local = gbp_prices[list(assets)].copy()
    usd = [a for a in assets if a not in gbp_assets]
    local[usd] = local[usd].mul(gbp_prices[fx_col], axis=0)
    return local


def historical_stress(gbp_prices, weights, value=1_000_000,
                      scenarios=HISTORICAL_SCENARIOS, fx_col=FX_TICKER,
                      gbp_assets=GBP_COLS):
    """
    Replay each crisis window on today's weights (buy and hold through it).

    Returns (summary, asset_moves, pnl_by_asset):
      summary      - P&L in GBP, P&L ignoring FX, and the FX effect, per scenario
      asset_moves  - each asset's cumulative GBP return per scenario
      pnl_by_asset - GBP P&L per asset per scenario
    """
    w = pd.Series(weights, dtype=float)
    assets = list(w.index)
    local = local_currency_prices(gbp_prices, assets, fx_col, gbp_assets)

    rows, moves, pnls = [], {}, {}
    for name, (start, end) in scenarios.items():
        p = gbp_prices.loc[start:end, assets]
        lp = local.loc[start:end, assets]
        move_gbp = p.iloc[-1] / p.iloc[0] - 1
        move_local = lp.iloc[-1] / lp.iloc[0] - 1
        pnl = w * move_gbp * value
        pnl_local = (w * move_local).sum() * value

        moves[name], pnls[name] = move_gbp, pnl
        rows.append({"scenario": name, "start": p.index[0].date(), "end": p.index[-1].date(),
                     "trading_days": len(p) - 1,
                     "pnl_gbp": pnl.sum(), "pnl_ignoring_fx": pnl_local,
                     "fx_effect": pnl.sum() - pnl_local})

    return (pd.DataFrame(rows).set_index("scenario"),
            pd.DataFrame(moves), pd.DataFrame(pnls))


# ---------------------------------------------------------------------------
# Hypothetical stress tests
# ---------------------------------------------------------------------------

def scenario_pnl(moves, fx, weights, value=1_000_000, gbp_assets=GBP_COLS):
    """
    GBP P&L per asset for one scenario.
    USD assets: GBP return = (1 + local return) / (1 + GBPUSD move) - 1.
    """
    w = pd.Series(weights, dtype=float)
    local = pd.Series(moves, dtype=float).reindex(w.index).fillna(0.0)
    gbp_move = local.copy()
    usd = [a for a in w.index if a not in gbp_assets]
    gbp_move[usd] = (1 + local[usd]) / (1 + fx) - 1
    return w * gbp_move * value


def hypothetical_stress(weights, value=1_000_000, scenarios=HYPOTHETICAL_SCENARIOS,
                        gbp_assets=GBP_COLS):
    """
    Returns (summary, pnl_by_asset). The summary also shows the same scenario
    with no currency move, so the FX contribution is visible.
    """
    pnls, rows = {}, []
    for name, s in scenarios.items():
        pnl = scenario_pnl(s["moves"], s["fx"], weights, value, gbp_assets)
        pnl_no_fx = scenario_pnl(s["moves"], 0.0, weights, value, gbp_assets).sum()
        pnls[name] = pnl
        rows.append({"scenario": name, "fx_move": s["fx"], "pnl_gbp": pnl.sum(),
                     "pnl_without_fx_move": pnl_no_fx, "fx_effect": pnl.sum() - pnl_no_fx})
    return pd.DataFrame(rows).set_index("scenario"), pd.DataFrame(pnls)


def compare_to_var(stress_pnl, var_10d):
    """How many times bigger each stress loss is than a given 10-day VaR."""
    return (-pd.Series(stress_pnl) / var_10d).rename("loss_x_var")


# ---------------------------------------------------------------------------
# Risk attribution
# ---------------------------------------------------------------------------

def risk_attribution(asset_log_rets, weights, conf=0.99, value=1_000_000):
    """
    Parametric VaR decomposition on the window supplied (cut it beforehand).

      marginal VaR_i  = z * (Σw)_i / sigma_p      (VaR change per £1 more of asset i)
      component VaR_i = w_i * marginal_i * value  (sums exactly to total VaR)
      standalone VaR_i = z * sigma_i * w_i * value

    Returns (table, totals). A negative component means the asset is
    reducing portfolio risk (acting as a hedge).
    """
    w = pd.Series(weights, dtype=float)
    simple = to_simple(asset_log_rets[w.index])
    cov = simple.cov()
    z = -stats.norm.ppf(1 - conf)

    sigma_p = float(np.sqrt(w @ cov @ w))
    total_var = z * sigma_p * value
    marginal = z * (cov @ w) / sigma_p
    component = w * marginal * value
    standalone = z * np.sqrt(np.diag(cov)) * w * value

    table = pd.DataFrame({
        "weight": w,
        "standalone_var": standalone,
        "component_var": component,
        "share_of_risk": component / total_var,
        "marginal_var_per_1": marginal,
    })
    table["risk_to_weight"] = table["share_of_risk"] / table["weight"]
    table = table.sort_values("share_of_risk", ascending=False)

    totals = {
        "portfolio_var": total_var,
        "sum_of_components": component.sum(),
        "sum_of_standalone": standalone.sum(),
        "diversification_benefit": standalone.sum() - total_var,
    }
    return table, totals