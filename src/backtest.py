import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from src.returns import portfolio_returns, to_simple
from src.var import (historical_var_es, parametric_var_es,
                     monte_carlo_var_es, fit_t_dof)

CRISES = {
    "GFC 2008": ("2008-09-01", "2009-03-31"),
    "Covid 2020": ("2020-02-19", "2020-04-30"),
    "Rates 2022": ("2022-01-01", "2022-10-31"),
}


# ---------------------------------------------------------------------------
# 1. Rolling forecasts
# ---------------------------------------------------------------------------

def rolling_var_forecasts(asset_log_rets, weights, window=250, conf=0.99,
                          value=1_000_000, methods=("Historical", "Normal", "MC Student-t"),
                          n_sims=10_000, nu_refit_every=21, verbose=True):
    """
    For each day t from `window` onwards, forecast VaR for day t using only
    days t-window ... t-1, then record the actual loss on day t.

    Returns a DataFrame indexed by date with 'actual_loss' plus one VaR
    column per method.

    Supported methods: "Historical", "Normal", "MC normal", "MC Student-t".
    The Student-t degrees of freedom are refitted every `nu_refit_every`
    days (fitting is slow and tail shape changes slowly).
    """
    port = portfolio_returns(asset_log_rets, weights)
    records = []
    nu = None

    for i in range(window, len(asset_log_rets)):
        train_assets = asset_log_rets.iloc[i - window:i]   # excludes day i
        train_port = port.iloc[i - window:i]
        row = {"date": asset_log_rets.index[i],
               "actual_loss": -float(to_simple(port.iloc[i])) * value}

        if "Historical" in methods:
            row["Historical"] = historical_var_es(train_port, conf, value)[0]
        if "Normal" in methods:
            row["Normal"] = parametric_var_es(train_assets, weights, conf, value)[0]
        if "MC normal" in methods:
            row["MC normal"] = monte_carlo_var_es(train_assets, weights, conf, value,
                                                  n_sims, "normal", None, seed=i)[0]
        if "MC Student-t" in methods:
            if nu is None or (i - window) % nu_refit_every == 0:
                nu = max(fit_t_dof(train_port), 2.5)
            row["MC Student-t"] = monte_carlo_var_es(train_assets, weights, conf, value,
                                                     n_sims, "t", nu, seed=i)[0]
        records.append(row)

        if verbose and i % 500 == 0:
            print(f"{row['date'].date()} done")

    return pd.DataFrame(records).set_index("date")


# ---------------------------------------------------------------------------
# 2. Breaches
# ---------------------------------------------------------------------------

def breach_hits(forecasts, methods=None):
    """1/0 breach series for each method column (actual_loss > VaR)."""
    methods = methods or [c for c in forecasts.columns if c != "actual_loss"]
    return pd.DataFrame({m: (forecasts["actual_loss"] > forecasts[m]).astype(int)
                         for m in methods})


# ---------------------------------------------------------------------------
# 3. Statistical tests
# ---------------------------------------------------------------------------

def kupiec_test(hits, conf=0.99):
    """
    Unconditional coverage (Kupiec, 1995): is the breach RATE right?
    LR ~ chi-squared(1); reject at 5% if LR > 3.84.
    """
    T = len(hits)
    x = int(hits.sum())
    p = 1 - conf
    phat = x / T
    ll_null = xlogy(T - x, 1 - p) + xlogy(x, p)
    ll_alt = xlogy(T - x, 1 - phat) + xlogy(x, phat)
    lr = -2 * (ll_null - ll_alt)
    return {"breaches": x, "expected": T * p, "breach_rate": phat,
            "LR_uc": lr, "p_uc": stats.chi2.sf(lr, 1), "reject_uc": lr > 3.84}


def christoffersen_test(hits, conf=0.99):
    """
    Independence (Christoffersen, 1998): do breaches CLUSTER?
    Plus conditional coverage = Kupiec + independence, ~ chi-squared(2),
    reject at 5% if LR_cc > 5.99.
    """
    h = np.asarray(hits)
    prev, curr = h[:-1], h[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum())
    n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum())
    n11 = int(((prev == 1) & (curr == 1)).sum())

    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0.0   # P(breach | calm yesterday)
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0.0   # P(breach | breach yesterday)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    ll_indep = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_markov = (xlogy(n00, 1 - pi0) + xlogy(n01, pi0)
                 + xlogy(n10, 1 - pi1) + xlogy(n11, pi1))
    lr_ind = -2 * (ll_indep - ll_markov)
    lr_cc = kupiec_test(hits, conf)["LR_uc"] + lr_ind

    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11,
            "p_breach_after_calm": pi0, "p_breach_after_breach": pi1,
            "LR_ind": lr_ind, "p_ind": stats.chi2.sf(lr_ind, 1), "reject_ind": lr_ind > 3.84,
            "LR_cc": lr_cc, "p_cc": stats.chi2.sf(lr_cc, 2), "reject_cc": lr_cc > 5.99}


def backtest_summary(hits, conf=0.99):
    """One row per method with Kupiec and Christoffersen results."""
    rows = {}
    for m in hits.columns:
        rows[m] = {**kupiec_test(hits[m], conf), **christoffersen_test(hits[m], conf)}
    return pd.DataFrame(rows).T.infer_objects()


# ---------------------------------------------------------------------------
# 4. Basel traffic light
# ---------------------------------------------------------------------------

def traffic_light(n_breaches):
    """Basel zones for 250 days at 99%: 0-4 green, 5-9 amber, 10+ red."""
    if n_breaches <= 4:
        return "Green"
    return "Amber" if n_breaches <= 9 else "Red"


def yearly_traffic_lights(hits):
    """
    Breach counts and zones per calendar year (approximates 250-day years;
    first and last years may be partial).
    Returns (counts, zones).
    """
    counts = hits.groupby(hits.index.year).sum()
    zones = counts.apply(lambda col: col.map(traffic_light))
    return counts, zones


def style_traffic_lights(counts):
    """Coloured table for notebooks."""
    colours = {"Green": "background-color: #b6e3b6",
               "Amber": "background-color: #ffd98a",
               "Red": "background-color: #f4a6a6"}
    return counts.style.apply(lambda col: [colours[traffic_light(v)] for v in col])


# ---------------------------------------------------------------------------
# 5. Crisis analysis
# ---------------------------------------------------------------------------

def crisis_analysis(forecasts, hits, crises=CRISES, conf=0.99, reaction=1.5):
    """
    Per crisis and method: breaches vs expected, VaR at start and peak,
    trading days until VaR reached `reaction` x its starting level,
    first breach date and average loss beyond VaR on breach days.
    """
    rows = []
    for crisis, (start, end) in crises.items():
        w = forecasts.loc[start:end]
        h = hits.loc[start:end]
        if w.empty:
            continue
        for m in hits.columns:
            var_start = w[m].iloc[0]
            reacted = w[m][w[m] >= reaction * var_start]
            breach_days = h[m][h[m] == 1].index
            excess = w.loc[breach_days, "actual_loss"] - w.loc[breach_days, m]
            rows.append({
                "crisis": crisis, "method": m, "days": len(w),
                "breaches": int(h[m].sum()), "expected": len(w) * (1 - conf),
                "var_at_start": var_start, "peak_var": w[m].max(),
                f"days_to_{int((reaction - 1) * 100)}pct_rise":
                    w.index.get_loc(reacted.index[0]) if len(reacted) else None,
                "first_breach": breach_days[0] if len(breach_days) else None,
                "avg_excess_over_var": excess.mean() if len(excess) else 0.0,
            })
    return pd.DataFrame(rows).set_index(["crisis", "method"])


# ---------------------------------------------------------------------------
# One call to run everything
# ---------------------------------------------------------------------------

def run_backtest(asset_log_rets, weights, window=250, conf=0.99, value=1_000_000,
                 methods=("Historical", "Normal", "MC Student-t"), **kwargs):
    """
    Forecast, then evaluate. Returns a dict with keys:
    forecasts, hits, summary, yearly_counts, yearly_zones, crises.
    """
    forecasts = rolling_var_forecasts(asset_log_rets, weights, window, conf,
                                      value, methods, **kwargs)
    hits = breach_hits(forecasts, list(methods))
    counts, zones = yearly_traffic_lights(hits)
    return {
        "forecasts": forecasts,
        "hits": hits,
        "summary": backtest_summary(hits, conf),
        "yearly_counts": counts,
        "yearly_zones": zones,
        "crises": crisis_analysis(forecasts, hits, conf=conf),
    }