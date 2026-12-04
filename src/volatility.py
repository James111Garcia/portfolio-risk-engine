import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# EWMA
# ---------------------------------------------------------------------------

def ewma_volatility(returns, lam=0.94):
    """
    RiskMetrics EWMA volatility forecast (daily, decimal).
    A day's weight halves roughly every ln(0.5)/ln(lam) days (~11 at 0.94).
    The starting value's influence after 250 days is lam**250 ~ 0, so the
    initialisation does not matter once the backtest starts.
    """
    variance = returns.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(variance.shift(1)).rename(f"ewma_vol_{lam}")


# ---------------------------------------------------------------------------
# GARCH(1,1)
# ---------------------------------------------------------------------------

def _fit_garch(returns_pct, dist="t"):
    """Fit a zero-mean GARCH(1,1) to returns in PERCENT."""
    from arch import arch_model   # imported here so the rest works without arch
    return arch_model(returns_pct, mean="Zero", vol="GARCH",
                      p=1, q=1, dist=dist).fit(disp="off")


def garch_summary(returns, dist="t"):
    """
    Fit GARCH(1,1) once to the full history and return the parameters plus
    the quantities worth interpreting:
      persistence = alpha + beta (close to 1 = shocks last a long time)
      half_life   = days for a volatility shock to halve
      long_run_annual_vol = sqrt(omega / (1 - alpha - beta)) annualised
    """
    res = _fit_garch(returns * 100, dist)
    p = res.params
    omega, alpha, beta = p["omega"], p["alpha[1]"], p["beta[1]"]
    persistence = alpha + beta
    out = {
        "omega": omega, "alpha": alpha, "beta": beta,
        "persistence": persistence,
        "half_life_days": np.log(0.5) / np.log(persistence) if persistence < 1 else np.inf,
        "long_run_annual_vol": (np.sqrt(omega / (1 - persistence)) * np.sqrt(252) / 100
                                if persistence < 1 else np.nan),
    }
    if "nu" in p:
        out["nu"] = p["nu"]
    return out, res


def rolling_garch_volatility(returns, start, window=1000, refit_every=21, dist="t",
                             verbose=True):
    """
    Out-of-sample GARCH(1,1) volatility forecasts from position `start` on.

    Every `refit_every` days the parameters are re-estimated on the previous
    `window` days (fewer at the very start). Between refits the variance is
    updated daily with the fixed parameters as each new return arrives.

    Returns (sigma, nu): two Series aligned to `returns.index`, NaN before
    `start`. nu is NaN if dist="normal".
    """
    r100 = returns * 100
    sigma = pd.Series(np.nan, index=returns.index, name="garch_vol")
    nu = pd.Series(np.nan, index=returns.index, name="garch_nu")

    for n_fit, block_start in enumerate(range(start, len(returns), refit_every)):
        train = r100.iloc[max(0, block_start - window):block_start]   # up to yesterday
        res = _fit_garch(train, dist)
        p = res.params
        om, a, b = p["omega"], p["alpha[1]"], p["beta[1]"]
        nu_b = p["nu"] if "nu" in p else np.nan

        s2 = res.conditional_volatility.iloc[-1] ** 2   # variance on last training day
        r_prev = train.iloc[-1]
        for j in range(block_start, min(block_start + refit_every, len(returns))):
            s2 = om + a * r_prev ** 2 + b * s2          # forecast for day j
            sigma.iloc[j] = np.sqrt(s2) / 100
            nu.iloc[j] = nu_b
            r_prev = r100.iloc[j]                        # known only after day j

        if verbose and n_fit % 50 == 0:
            print(f"GARCH refit {n_fit} at {returns.index[block_start].date()}")

    return sigma, nu


# ---------------------------------------------------------------------------
# VaR from a volatility forecast
# ---------------------------------------------------------------------------

def var_normal(sigma, conf=0.99, value=1_000_000):
    """VaR = -z * sigma * value, z the normal quantile (mean assumed 0)."""
    return (-stats.norm.ppf(1 - conf) * sigma * value).rename("var_normal")


def var_student_t(sigma, nu, conf=0.99, value=1_000_000):
    """
    VaR with a Student-t quantile, rescaled to unit variance so `sigma`
    keeps its meaning. `nu` can be a number or a Series (e.g. from GARCH).
    """
    q = stats.t.ppf(1 - conf, nu) * np.sqrt((nu - 2) / nu)
    return pd.Series(-q * sigma * value, index=sigma.index, name="var_t")


def var_fhs(returns, sigma, conf=0.99, value=1_000_000, window=500, min_periods=250):
    """
    Filtered historical simulation: VaR = -q_t * sigma_t * value, where q_t is
    the empirical (1-conf) quantile of past standardised returns r / sigma
    over the last `window` days, using data up to yesterday only.

    Also returns the multiplier series q so it can be compared with the
    normal value (-2.326 at 99%).
    """
    std_resid = returns / sigma
    q = std_resid.rolling(window, min_periods=min_periods).quantile(1 - conf).shift(1)
    return (-q * sigma * value).rename("var_fhs"), q.rename("fhs_multiplier")


# ---------------------------------------------------------------------------
# Convenience: add every Part 6 model to a Part 5 forecast table
# ---------------------------------------------------------------------------

def add_volatility_models(forecasts, port_simple, conf=0.99, value=1_000_000,
                          lam=0.94, garch_window=1000, garch_refit=21,
                          include_garch=True, verbose=True):
    """
    Add EWMA, EWMA FHS and GARCH-t VaR columns to a forecast table from
    src.backtest.rolling_var_forecasts (index = forecast dates).
    Returns a new DataFrame; the input is not modified.
    """
    fc = forecasts.copy()
    idx = fc.index

    ewma_vol = ewma_volatility(port_simple, lam)
    fc["EWMA"] = var_normal(ewma_vol, conf, value).reindex(idx)
    fc["EWMA FHS"] = var_fhs(port_simple, ewma_vol, conf, value)[0].reindex(idx)

    if include_garch:
        start = port_simple.index.get_loc(idx[0])
        g_sigma, g_nu = rolling_garch_volatility(port_simple, start, garch_window,
                                                 garch_refit, "t", verbose)
        fc["GARCH-t"] = var_student_t(g_sigma, g_nu, conf, value).reindex(idx)

    return fc