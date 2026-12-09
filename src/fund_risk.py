"""
Fund risk against a benchmark (Phase 2, Part 2).

Treats the portfolio as an investment fund and measures it the way an
asset manager's investment risk team would:

  1. Builds a benchmark (60% global equities, 40% bonds) in GBP.
  2. Performance vs benchmark: active return, beta, information ratio.
  3. Tracking error: ex-post (what happened) and ex-ante (what the model expects).
  4. Which active bets drive the tracking error, and which added or lost return.
  5. UCITS-style VaR limits: absolute VaR (max 20% of NAV) and relative VaR
     (max 2x the benchmark's VaR), monitored every day, with a breach log.

Run from the project root:
    python -m src.fund_risk
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLEAN_PATH, FX_TICKER, PORTFOLIO, START, END, load_prices
from src.returns import log_returns, portfolio_returns, to_simple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
BENCH_RAW_PATH = ROOT / "data" / "raw" / "benchmark_raw.csv"
BENCH_PATH = ROOT / "data" / "clean" / "benchmark_prices_gbp.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TRADING_DAYS = 252

# Benchmark: a simple 60/40 "policy" benchmark, all USD-listed ETFs.
BENCHMARK = {
    "SPY": 0.40,   # US equities
    "EFA": 0.20,   # Developed markets outside the US (Europe, Japan, ...)
    "AGG": 0.40,   # US investment-grade bonds (government + corporate)
}
NEW_TICKERS = ["EFA", "AGG"]   # not already in the clean price file

# UCITS-style VaR limits
CONF = 0.99
HORIZON = 20              # days
WINDOW = 250              # one year of history
ABS_LIMIT = 0.20          # absolute VaR: max 20% of NAV
REL_LIMIT = 2.0           # relative VaR: max 2x the benchmark's VaR
WARNING = 0.80            # warn when 80% of a limit is used


# ---------------------------------------------------------------------------
# 1. Benchmark data
# ---------------------------------------------------------------------------

def load_benchmark_prices(prices, path=BENCH_PATH):
    """
    Prices for the benchmark ETFs not already in the clean file, converted to
    GBP and aligned to the portfolio's dates. Downloaded once, then loaded.
    """
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    from src.data import download_prices  # needs internet
    raw = download_prices(NEW_TICKERS, start=START, end=END, path=BENCH_RAW_PATH)
    usd = raw[NEW_TICKERS].reindex(prices.index).ffill(limit=3)
    gbp = usd.div(prices[FX_TICKER], axis=0).dropna()
    path.parent.mkdir(parents=True, exist_ok=True)
    gbp.to_csv(path)
    return gbp


def all_returns(prices, bench_prices):
    """Daily log returns for every portfolio and benchmark asset (GBP)."""
    px = prices.drop(columns=[FX_TICKER]).join(bench_prices, how="inner")
    return log_returns(px)


def active_weights(portfolio=PORTFOLIO, benchmark=BENCHMARK):
    """Portfolio weight minus benchmark weight, for every asset in either."""
    p = pd.Series(portfolio, dtype=float)
    b = pd.Series(benchmark, dtype=float)
    return p.sub(b, fill_value=0.0).rename("active_weight")


def active_share(portfolio=PORTFOLIO, benchmark=BENCHMARK):
    """Half the sum of absolute weight differences: 0% = index fund, 100% = no overlap."""
    return 0.5 * active_weights(portfolio, benchmark).abs().sum()


# ---------------------------------------------------------------------------
# 2. Performance vs benchmark
# ---------------------------------------------------------------------------

def port_and_bench(rets, portfolio=PORTFOLIO, benchmark=BENCHMARK):
    """Daily SIMPLE returns of the portfolio, the benchmark and the difference."""
    p = to_simple(portfolio_returns(rets, portfolio))
    b = to_simple(portfolio_returns(rets, benchmark))
    df = pd.DataFrame({"portfolio": p, "benchmark": b})
    df["active"] = df["portfolio"] - df["benchmark"]
    return df


def performance_summary(pb, portfolio=PORTFOLIO, benchmark=BENCHMARK):
    """Headline numbers an investment risk report would show."""
    def stats(d):
        years = len(d) / TRADING_DAYS
        ann = lambda s: (1 + s).prod() ** (1 / years) - 1
        te = d["active"].std() * np.sqrt(TRADING_DAYS)
        active_ret = ann(d["portfolio"]) - ann(d["benchmark"])
        beta = d["portfolio"].cov(d["benchmark"]) / d["benchmark"].var()
        return {
            "portfolio_return": ann(d["portfolio"]),
            "benchmark_return": ann(d["benchmark"]),
            "active_return": active_ret,
            "portfolio_vol": d["portfolio"].std() * np.sqrt(TRADING_DAYS),
            "benchmark_vol": d["benchmark"].std() * np.sqrt(TRADING_DAYS),
            "tracking_error": te,
            "information_ratio": active_ret / te,
            "beta": beta,
            "correlation": d["portfolio"].corr(d["benchmark"]),
        }
    out = pd.DataFrame({
        "Full history": stats(pb),
        "Last 1 year": stats(pb.iloc[-TRADING_DAYS:]),
    })
    out.loc["active_share"] = active_share(portfolio, benchmark)
    return out


# ---------------------------------------------------------------------------
# 3 + 4. Tracking error and what drives it
# ---------------------------------------------------------------------------

def rolling_tracking_error(pb, window=WINDOW):
    return (pb["active"].rolling(window).std() * np.sqrt(TRADING_DAYS)).dropna()


def ex_ante_tracking_error(rets, window=WINDOW, portfolio=PORTFOLIO, benchmark=BENCHMARK):
    """
    Forward-looking tracking error from the last year's covariance matrix:
        TE = sqrt(a' Σ a), a = active weights.
    Each asset's contribution = a_i (Σ a)_i / TE (they add up to TE).
    Also shows each bet's contribution to active return over the full history.
    """
    a = active_weights(portfolio, benchmark)
    simple = to_simple(rets[a.index])
    cov = simple.iloc[-window:].cov() * TRADING_DAYS
    te = float(np.sqrt(a @ cov @ a))
    contrib = a * (cov @ a) / te

    ann_ret = simple.mean() * TRADING_DAYS
    table = pd.DataFrame({
        "active_weight": a,
        "te_contribution": contrib,
        "te_share": contrib / te,
        "asset_return_ann": ann_ret,
        "active_return_contribution": a * ann_ret,
    }).sort_values("te_contribution", ascending=False)
    return te, table


# ---------------------------------------------------------------------------
# 5. UCITS-style VaR limit monitoring
# ---------------------------------------------------------------------------

def rolling_var(simple_rets, window=WINDOW, conf=CONF, horizon=HORIZON):
    """
    Daily historical VaR (as % of NAV) from the last `window` days,
    scaled from 1 day to `horizon` days with the square root of time.
    """
    q = simple_rets.rolling(window).quantile(1 - conf)
    return (-q * np.sqrt(horizon)).dropna()


def var_limit_monitor(pb):
    """Daily absolute and relative VaR, limit usage and status."""
    abs_var = rolling_var(pb["portfolio"])
    bench_var = rolling_var(pb["benchmark"])
    df = pd.DataFrame({"abs_var": abs_var, "bench_var": bench_var})
    df["rel_var"] = df["abs_var"] / df["bench_var"]
    df["abs_usage"] = df["abs_var"] / ABS_LIMIT
    df["rel_usage"] = df["rel_var"] / REL_LIMIT

    def status(u):
        return np.where(u >= 1, "Breach", np.where(u >= WARNING, "Warning", "OK"))
    df["abs_status"] = status(df["abs_usage"])
    df["rel_status"] = status(df["rel_usage"])
    return df


def breach_log(monitor):
    """
    Group consecutive Warning/Breach days into episodes, like a limit breach
    register: which limit, start, end, length and peak usage.
    """
    rows = []
    for limit, col in [("Absolute VaR", "abs"), ("Relative VaR", "rel")]:
        flag = monitor[f"{col}_status"] != "OK"
        episode = (flag != flag.shift()).cumsum()[flag]
        for _, days in monitor[flag].groupby(episode):
            rows.append({
                "limit": limit,
                "start": days.index[0].date(),
                "end": days.index[-1].date(),
                "days": len(days),
                "worst_status": "Breach" if (days[f"{col}_status"] == "Breach").any() else "Warning",
                "peak_usage": days[f"{col}_usage"].max(),
            })
    cols = ["limit", "start", "end", "days", "worst_status", "peak_usage"]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_performance(pb, path):
    growth = (1 + pb[["portfolio", "benchmark"]]).cumprod()
    active = growth["portfolio"] / growth["benchmark"] - 1
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(growth.index, growth["portfolio"], label="Portfolio", lw=1.3)
    ax1.plot(growth.index, growth["benchmark"], label="Benchmark (60/40)", lw=1.3)
    ax1.set_title("Growth of £1: portfolio vs benchmark")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)
    ax2.fill_between(active.index, active * 100, 0, where=active >= 0, color="#27ae60", alpha=0.6)
    ax2.fill_between(active.index, active * 100, 0, where=active < 0, color="#c0392b", alpha=0.6)
    ax2.set_title("Cumulative outperformance (%)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rolling_te(te, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(te.index, te * 100, lw=1.3)
    ax.set_title("Tracking error (rolling one year, annualised)")
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_te_contributions(table, path):
    t = table.sort_values("te_contribution")
    colors = ["#2c7fb8" if w > 0 else "#e6550d" for w in t["active_weight"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(t.index, t["te_share"] * 100, color=colors)
    for i, (share, w) in enumerate(zip(t["te_share"], t["active_weight"])):
        ax.text(max(share, 0) * 100, i, f"  {share*100:.0f}%  (active {w*100:+.1f}%)",
                va="center", ha="left", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Share of tracking error by active bet\n(blue = overweight, orange = underweight)")
    ax.set_xlabel("% of ex-ante tracking error")
    lo, hi = t["te_share"].min() * 100, t["te_share"].max() * 100
    ax.set_xlim(min(lo * 1.3, -2), hi * 1.6)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_var_limits(monitor, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.plot(monitor.index, monitor["abs_var"] * 100, lw=1.2, label="Portfolio VaR")
    ax1.axhline(ABS_LIMIT * 100, color="#c0392b", ls="--", label="Limit (20%)")
    ax1.axhline(ABS_LIMIT * WARNING * 100, color="#e67e22", ls=":", label="Warning (80% of limit)")
    ax1.set_title("Absolute VaR (99%, 20-day, % of NAV)")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(alpha=0.3)
    ax2.plot(monitor.index, monitor["rel_var"], lw=1.2, label="Portfolio VaR / benchmark VaR")
    ax2.axhline(REL_LIMIT, color="#c0392b", ls="--", label="Limit (2.0x)")
    ax2.axhline(REL_LIMIT * WARNING, color="#e67e22", ls=":", label="Warning (1.6x)")
    ax2.set_title("Relative VaR")
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def main():
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    prices = load_prices(CLEAN_PATH)
    bench = load_benchmark_prices(prices)
    rets = all_returns(prices, bench)
    pb = port_and_bench(rets)

    print("Active weights (portfolio - benchmark)")
    print((active_weights() * 100).round(1).to_string(), "\n")

    summary = performance_summary(pb)
    summary.to_csv(REPORTS / "fr_summary.csv")
    print("Performance vs benchmark")
    print(summary.round(3), "\n")

    te, table = ex_ante_tracking_error(rets)
    table.to_csv(REPORTS / "fr_te_contributions.csv")
    print(f"Ex-ante tracking error: {te:.2%}")
    print(table.round(4), "\n")

    monitor = var_limit_monitor(pb)
    monitor.to_csv(REPORTS / "fr_var_limits.csv")
    latest = monitor.iloc[-1]
    print(f"Latest ({monitor.index[-1].date()}): absolute VaR {latest['abs_var']:.1%} "
          f"({latest['abs_usage']:.0%} of limit, {latest['abs_status']}); "
          f"relative VaR {latest['rel_var']:.2f}x ({latest['rel_usage']:.0%} of limit, {latest['rel_status']})\n")

    log = breach_log(monitor)
    log.to_csv(REPORTS / "fr_breach_log.csv", index=False)
    print("Limit warnings and breaches (episodes)")
    print(log.round(2).to_string(index=False) if len(log) else "None")

    plot_performance(pb, FIGURES / "fr_performance.png")
    plot_rolling_te(rolling_tracking_error(pb), FIGURES / "fr_rolling_te.png")
    plot_te_contributions(table, FIGURES / "fr_te_contributions.png")
    plot_var_limits(monitor, FIGURES / "fr_var_limits.png")
    print("\nSaved CSVs to reports/ and charts to reports/figures/")


if __name__ == "__main__":
    main()
