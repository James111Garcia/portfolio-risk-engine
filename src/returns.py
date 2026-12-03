import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def log_returns(prices, cols=None):
    """Daily log returns for the given columns (default: all). First row dropped."""
    px = prices if cols is None else prices[list(cols)]
    return np.log(px / px.shift(1)).dropna()


def to_simple(log_rets):
    """Convert log returns to simple returns."""
    return np.exp(log_rets) - 1


def to_log(simple_rets):
    """Convert simple returns to log returns."""
    return np.log1p(simple_rets)


def portfolio_returns(asset_log_rets, weights):
    """
    Exact daily portfolio LOG returns for constant weights.

    `weights` is a dict or Series keyed by ticker; it is matched to columns
    by name, so column order does not matter.
    """
    w = pd.Series(weights, dtype=float)
    missing = set(w.index) - set(asset_log_rets.columns)
    if missing:
        raise KeyError(f"No returns for: {sorted(missing)}")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights sum to {w.sum():.4f}, not 1.")

    simple = to_simple(asset_log_rets[w.index])
    port_simple = (simple * w).sum(axis=1)
    return to_log(port_simple).rename("portfolio")


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def annualised_stats(log_rets, days=TRADING_DAYS):
    """
    Annualised mean (log and simple) and volatility for each column.
    Mean scales with time (x days), volatility with sqrt(time) (x sqrt(days)).
    """
    if isinstance(log_rets, pd.Series):
        log_rets = log_rets.to_frame()
    ann_log = log_rets.mean() * days
    out = pd.DataFrame({
        "ann_log_return": ann_log,
        "ann_return": np.exp(ann_log) - 1,
        "ann_volatility": log_rets.std() * np.sqrt(days),
    })
    out["return_per_risk"] = out["ann_return"] / out["ann_volatility"]
    return out


def rolling_volatility(log_rets, window=60, days=TRADING_DAYS):
    """Rolling annualised volatility (first window-1 rows are NaN)."""
    return log_rets.rolling(window).std() * np.sqrt(days)


def rolling_correlation(log_rets, a, b, window=250):
    """Rolling correlation between two columns."""
    return log_rets[a].rolling(window).corr(log_rets[b])


# ---------------------------------------------------------------------------
# Drawdowns
# ---------------------------------------------------------------------------

def drawdown_series(log_rets):
    """
    For a Series of log returns, return a DataFrame with:
      wealth    - growth of 1 unit invested
      peak      - running maximum of wealth
      drawdown  - wealth / peak - 1 (0 = at a new high)
    """
    wealth = np.exp(log_rets.cumsum())
    peak = wealth.cummax()
    return pd.DataFrame({"wealth": wealth, "peak": peak, "drawdown": wealth / peak - 1})


def max_drawdown(log_rets):
    """
    Worst drawdown with its peak, trough and recovery dates.
    recovery is None if the series never regained the old peak.
    """
    dd = drawdown_series(log_rets)
    trough = dd["drawdown"].idxmin()
    peak = dd["wealth"].loc[:trough].idxmax()
    after = dd["wealth"].loc[trough:]
    recovered = after[after >= dd["wealth"].loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    return {
        "max_drawdown": dd["drawdown"].min(),
        "peak": peak,
        "trough": trough,
        "recovery": recovery,
        "days_peak_to_trough": dd.loc[peak:trough].shape[0] - 1,
        "days_underwater": (dd.loc[peak:recovery].shape[0] - 1) if recovery is not None else None,
    }


def max_drawdowns(log_rets):
    """Max drawdown for every column of a DataFrame."""
    wealth = np.exp(log_rets.cumsum())
    return (wealth / wealth.cummax() - 1).min().sort_values().rename("max_drawdown")


# ---------------------------------------------------------------------------
# Tails / distribution shape
# ---------------------------------------------------------------------------

def tail_stats(log_rets, sigmas=(2, 3, 4, 5)):
    """
    Shape of the return distribution for one Series.

    Returns (summary dict, exceedance table). The table compares the number
    of days beyond k standard deviations with what a normal distribution
    predicts.
    """
    r = log_rets.dropna()
    mu, sigma = r.mean(), r.std()
    z = (r - mu) / sigma
    n = len(r)

    rows = []
    for k in sigmas:
        actual = int((z.abs() > k).sum())
        expected = n * 2 * stats.norm.sf(k)
        rows.append({"beyond": f"{k}σ", "actual_days": actual,
                     "normal_predicts": expected,
                     "ratio": actual / expected if expected > 0 else np.nan})

    jb_stat, jb_p = stats.jarque_bera(r)
    summary = {
        "skewness": r.skew(),
        "excess_kurtosis": r.kurt(),   # normal = 0
        "jarque_bera_stat": jb_stat,
        "jarque_bera_p": jb_p,
        "n_days": n,
    }
    return summary, pd.DataFrame(rows)