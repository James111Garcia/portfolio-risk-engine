import numpy as np
import pandas as pd
from scipy import stats

from src.returns import portfolio_returns, to_simple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _var_es_from_sample(simple_rets, conf, value):
    """VaR and ES from a sample of simple returns (historical or simulated)."""
    simple_rets = np.asarray(simple_rets)
    cutoff = np.percentile(simple_rets, (1 - conf) * 100)
    var = -cutoff * value
    es = -simple_rets[simple_rets <= cutoff].mean() * value
    return float(var), float(es)


def _moments(asset_log_rets, weights):
    """Mean vector, covariance matrix (of simple returns) and aligned weight array."""
    w = pd.Series(weights, dtype=float)
    simple = to_simple(asset_log_rets[w.index])
    return simple.mean().values, simple.cov().values, w.values


# ---------------------------------------------------------------------------
# 1. Historical
# ---------------------------------------------------------------------------

def historical_var_es(port_log_rets, conf=0.99, value=1_000_000):
    """
    Historical VaR/ES: the empirical percentile of past portfolio returns.
    No distributional assumption; at 99% with 500 days it rests on ~5 days.
    """
    return _var_es_from_sample(to_simple(port_log_rets.dropna()), conf, value)


# ---------------------------------------------------------------------------
# 2. Parametric (normal)
# ---------------------------------------------------------------------------

def portfolio_vol(asset_log_rets, weights):
    """Daily portfolio volatility sqrt(w' Σ w)."""
    _, cov, w = _moments(asset_log_rets, weights)
    return float(np.sqrt(w @ cov @ w))


def parametric_var_es(asset_log_rets, weights, conf=0.99, value=1_000_000):
    """
    Normal (variance-covariance) VaR/ES.
      VaR = -(mu_p + z * sigma_p) * value
      ES  = (sigma_p * phi(z) / (1 - conf) - mu_p) * value
    """
    mu, cov, w = _moments(asset_log_rets, weights)
    mu_p = w @ mu
    sigma_p = np.sqrt(w @ cov @ w)
    z = stats.norm.ppf(1 - conf)
    var = -(mu_p + z * sigma_p) * value
    es = (sigma_p * stats.norm.pdf(z) / (1 - conf) - mu_p) * value
    return float(var), float(es)


def parametric_var_es_from_vol(sigma_p, conf=0.99, value=1_000_000, mu_p=0.0):
    """
    Normal VaR/ES from a volatility you supply (e.g. EWMA or GARCH in Part 6).
    """
    z = stats.norm.ppf(1 - conf)
    var = -(mu_p + z * sigma_p) * value
    es = (sigma_p * stats.norm.pdf(z) / (1 - conf) - mu_p) * value
    return float(var), float(es)


# ---------------------------------------------------------------------------
# 3. Monte Carlo
# ---------------------------------------------------------------------------

def fit_t_dof(port_log_rets):
    """Degrees of freedom of a Student-t fitted to portfolio simple returns."""
    nu, _, _ = stats.t.fit(to_simple(port_log_rets.dropna()))
    return float(nu)


def simulate_portfolio_returns(asset_log_rets, weights, n_sims=100_000,
                               dist="normal", nu=None, seed=42):
    """
    Simulate one-day portfolio simple returns.

    dist="normal": multivariate normal with the sample mean and covariance.
    dist="t":      multivariate Student-t with the same covariance but fat
                   tails. All assets share one random 'shock size' per day,
                   so extreme days hit everything together. `nu` must be > 2;
                   if None it is fitted to the portfolio's history.
    """
    mu, cov, w = _moments(asset_log_rets, weights)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov)                    # cov = L L'
    shocks = rng.standard_normal((n_sims, len(w))) @ L.T

    if dist == "t":
        if nu is None:
            nu = fit_t_dof(portfolio_returns(asset_log_rets, weights))
        if nu <= 2:
            raise ValueError("nu must be > 2 for the variance to exist.")
        chi = rng.chisquare(nu, size=n_sims)
        shocks = shocks * np.sqrt((nu - 2) / chi)[:, None]   # same variance, fatter tails
    elif dist != "normal":
        raise ValueError("dist must be 'normal' or 't'.")

    return (mu + shocks) @ w


def monte_carlo_var_es(asset_log_rets, weights, conf=0.99, value=1_000_000,
                       n_sims=100_000, dist="normal", nu=None, seed=42):
    """
    Monte Carlo VaR/ES. In a rolling backtest, use fewer simulations
    (e.g. 10,000) to keep run time reasonable.
    """
    sims = simulate_portfolio_returns(asset_log_rets, weights, n_sims, dist, nu, seed)
    return _var_es_from_sample(sims, conf, value)


# ---------------------------------------------------------------------------
# Scaling and comparison
# ---------------------------------------------------------------------------

def scale_sqrt_time(one_day, days=10):
    """
    Square-root-of-time rule. Assumes independent days, constant volatility,
    no trading during the horizon, and roughly normal returns.
    """
    return one_day * np.sqrt(days)


def direct_historical_multiday_var(port_log_rets, days=10, conf=0.99,
                                   value=1_000_000, window=500):
    """
    Multi-day historical VaR from overlapping n-day returns (rough check on
    the sqrt-time rule; overlapping windows are not independent).
    """
    n_day = port_log_rets.rolling(days).sum().dropna().iloc[-window:]
    var, _ = _var_es_from_sample(to_simple(n_day), conf, value)
    return var


def var_comparison(asset_log_rets, weights, confs=(0.95, 0.99), value=1_000_000,
                   window=500, n_sims=100_000, seed=42, horizon_days=10):
    """
    Run every method on the last `window` days and return one comparison table
    (rows = method/measure, columns = confidence levels).
    """
    window_rets = asset_log_rets.iloc[-window:]
    port = portfolio_returns(window_rets, weights)
    nu = fit_t_dof(port)

    methods = {
        "Historical": lambda c: historical_var_es(port, c, value),
        "Normal": lambda c: parametric_var_es(window_rets, weights, c, value),
        "MC normal": lambda c: monte_carlo_var_es(window_rets, weights, c, value,
                                                  n_sims, "normal", None, seed),
        "MC Student-t": lambda c: monte_carlo_var_es(window_rets, weights, c, value,
                                                     n_sims, "t", nu, seed),
    }

    table = {}
    for name, fn in methods.items():
        for c in confs:
            var, es = fn(c)
            label = f"{c:.0%}"
            table.setdefault(f"VaR {name}", {})[label] = var
            table.setdefault(f"ES {name}", {})[label] = es
            table.setdefault(f"{horizon_days}-day VaR {name}", {})[label] = scale_sqrt_time(var, horizon_days)

    out = pd.DataFrame(table).T
    out.attrs["t_dof"] = nu
    out.attrs["window"] = (window_rets.index[0], window_rets.index[-1])
    return out
