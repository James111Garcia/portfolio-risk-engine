"""
Liquidity stress testing (Phase 2, Part 3).

Asks: if investors want their money back, can the fund sell enough assets,
fast enough, at a fair price?

  1. Trading volumes -> average daily volume (ADV) in GBP for each holding.
  2. Liquidity profile: how much of the fund can be sold in 1 day, 1 week,
     1 month, 3 months (normal and stressed markets).
  3. Redemption scenarios: redemption coverage ratio (RCR) = liquid assets
     within the horizon / money investors want back.
  4. How to meet a big redemption: vertical slice vs waterfall, the cost of
     selling, and what is left for the investors who stay.
  5. Fund size: the same portfolio gets less liquid as the fund grows.
  6. LDI 2022: how leverage turned a gilt yield shock into collateral calls.

Run from the project root:
    python -m src.liquidity
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLEAN_PATH, FX_TICKER, PORTFOLIO, START, END, load_prices
from src.returns import log_returns, to_simple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
VOLUME_PATH = ROOT / "data" / "clean" / "volumes.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# A £1m fund can sell anything in seconds, so liquidity risk only shows up
# at a realistic fund size. We assume the same portfolio run as a £1bn fund.
FUND_SIZE = 1_000_000_000

ADV_WINDOW = 60          # days used for average daily volume (median)
PARTICIPATION = 0.20     # sell at most 20% of a day's volume, to limit price impact

# Stressed market: volume you can trade halves, spreads widen 4x
STRESS_ADV_FACTOR = 0.5
STRESS_SPREAD_MULT = 4.0

# Typical bid-ask spreads in basis points (assumptions: daily data has no spreads).
SPREAD_BP = {"EWU": 5, "SPY": 1, "IEF": 1, "TLT": 1, "GLD": 1,
             "BP.L": 5, "NVDA": 2, "IBM": 3}
IMPACT_K = 1.0           # square-root market impact coefficient (common rule of thumb)

# Liquidity buckets (trading days)
BUCKETS = {"1 day": 1, "1 week": 5, "1 month": 21, "3 months": 63}

# Redemption scenarios: (share of the fund redeemed, trading days to pay)
REDEMPTIONS = {
    "Normal: 2% in 1 day": (0.02, 1),
    "Heavy: 10% in 1 week": (0.10, 5),
    "Severe: 25% in 1 week": (0.25, 5),
    "Extreme: 40% in 1 month": (0.40, 21),
}
SLICE_SCENARIO = "Severe: 25% in 1 week"

FUND_SIZES = [1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 1e10]

# LDI case study (stylised; see the notes for sources)
LDI_DURATION = 18                        # modified duration of a long-dated gilt
LDI_LEVERAGE = [2, 3, 4, 5, 6]           # gilt exposure / collateral
LDI_SHOCKS_BP = [50, 100, 130, 200, 250, 300]
SEPT_2022_BP = 130                        # 30Y gilt rise over a few days (BoE)
FPC_MIN_BP = 250                          # minimum buffer set after the crisis


# ---------------------------------------------------------------------------
# 1. Volumes and ADV
# ---------------------------------------------------------------------------

def download_volumes(tickers, start=START, end=END, path=VOLUME_PATH):
    """Daily traded volume (number of shares) from Yahoo."""
    import yfinance as yf
    raw = yf.download(list(tickers), start=start, end=end,
                      auto_adjust=True, progress=False)["Volume"]
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path)
    return raw


def load_volumes(tickers, path=VOLUME_PATH):
    if not path.exists():
        return download_volumes(tickers, path=path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def adv_gbp(prices, volumes, window=ADV_WINDOW):
    """
    Average daily traded value in GBP = shares traded x GBP price.
    Median of the last `window` days, so one unusual day doesn't distort it.
    """
    assets = list(PORTFOLIO)
    vol = volumes[assets].reindex(prices.index)
    traded = (vol * prices[assets]).iloc[-window:]
    return traded.median().rename("adv_gbp")


def daily_vol(prices, window=250):
    rets = to_simple(log_returns(prices, PORTFOLIO))
    return rets.iloc[-window:].std().rename("daily_vol")


# ---------------------------------------------------------------------------
# 2. Liquidity profile
# ---------------------------------------------------------------------------

def liquidity_profile(adv, fund_size=FUND_SIZE, weights=PORTFOLIO,
                      participation=PARTICIPATION, stressed=False):
    """
    For each holding: position, how much can be sold per day, days to sell it
    all, and the share of the position sellable within each bucket.
    """
    w = pd.Series(weights, dtype=float)
    factor = STRESS_ADV_FACTOR if stressed else 1.0
    df = pd.DataFrame({"weight": w, "position_gbp": w * fund_size,
                       "adv_gbp": adv[w.index]})
    df["daily_capacity_gbp"] = participation * df["adv_gbp"] * factor
    df["days_to_liquidate"] = df["position_gbp"] / df["daily_capacity_gbp"]
    for name, days in BUCKETS.items():
        df[f"sellable_{name}"] = np.minimum(1.0, days / df["days_to_liquidate"])
    return df.sort_values("days_to_liquidate")


def fund_buckets(profile):
    """% of the whole fund that can be sold within each bucket."""
    return pd.Series({name: (profile["weight"] * profile[f"sellable_{name}"]).sum()
                      for name in BUCKETS})


# ---------------------------------------------------------------------------
# 3. Redemption coverage
# ---------------------------------------------------------------------------

def liquid_within(profile, days):
    """GBP that can be sold within `days` trading days."""
    return float(np.minimum(profile["position_gbp"],
                            profile["daily_capacity_gbp"] * days).sum())


def redemption_coverage(adv, fund_size=FUND_SIZE, scenarios=REDEMPTIONS):
    """RCR = liquid assets within the horizon / redemption. Below 1 = can't pay in time."""
    rows = []
    for name, (share, days) in scenarios.items():
        need = share * fund_size
        row = {"scenario": name, "redemption_gbp": need, "days": days}
        for label, stressed in [("normal", False), ("stressed", True)]:
            prof = liquidity_profile(adv, fund_size, stressed=stressed)
            rcr = liquid_within(prof, days) / need
            row[f"rcr_{label}"] = rcr
            row[f"result_{label}"] = "Pass" if rcr >= 1 else "FAIL"
        rows.append(row)
    return pd.DataFrame(rows).set_index("scenario")


# ---------------------------------------------------------------------------
# 4. Meeting a redemption: vertical slice vs waterfall
# ---------------------------------------------------------------------------

def selling_cost(amount, adv, vol, spread_bp, days, stressed):
    """
    Cost of selling `amount` GBP over `days` days:
      half the bid-ask spread + square-root market impact
      impact = k x daily volatility x sqrt(daily participation)
    """
    if amount <= 0:
        return 0.0
    factor = STRESS_ADV_FACTOR if stressed else 1.0
    spread = spread_bp / 10_000 * (STRESS_SPREAD_MULT if stressed else 1.0)
    participation = amount / (days * adv * factor)
    impact = IMPACT_K * vol * np.sqrt(participation)
    return amount * (spread / 2 + impact)


def meet_redemption(adv, vol, method, scenario=SLICE_SCENARIO,
                    fund_size=FUND_SIZE, stressed=True):
    """
    vertical  = sell the same % of every holding (fair: the fund's mix is unchanged)
    waterfall = sell the most liquid holdings first (cheap now, but the investors
                who stay are left with a less liquid fund)
    Each holding can only sell up to its capacity within the horizon.
    """
    share, days = REDEMPTIONS[scenario]
    need = share * fund_size
    prof = liquidity_profile(adv, fund_size, stressed=stressed)
    capacity = np.minimum(prof["position_gbp"], prof["daily_capacity_gbp"] * days)

    if method == "vertical":
        sell = np.minimum(prof["position_gbp"] * share, capacity)
    else:  # waterfall, most liquid first (profile is already sorted that way)
        sell, left = pd.Series(0.0, index=prof.index), need
        for asset in prof.index:
            sell[asset] = min(capacity[asset], left)
            left -= sell[asset]

    cost = sum(selling_cost(sell[a], adv[a], vol[a], SPREAD_BP[a], days, stressed)
               for a in prof.index)
    remaining = prof["position_gbp"] - sell
    rem_w = remaining / remaining.sum()
    rem_prof = liquidity_profile(adv, remaining.sum(), rem_w.to_dict(), stressed=stressed)
    return {
        "method": method,
        "raised_gbp": sell.sum(),
        "shortfall_gbp": max(0.0, need - sell.sum()),
        "cost_gbp": cost,
        "cost_bp_of_redemption": cost / max(sell.sum(), 1) * 10_000,
        "remaining_liquid_1_week": fund_buckets(rem_prof)["1 week"],
        "remaining_largest_holding": f"{rem_w.idxmax()} {rem_w.max():.0%}",
    }, sell


# ---------------------------------------------------------------------------
# 5. Fund size
# ---------------------------------------------------------------------------

def size_sensitivity(adv, sizes=FUND_SIZES):
    rows = []
    for size in sizes:
        normal = fund_buckets(liquidity_profile(adv, size))
        stress = fund_buckets(liquidity_profile(adv, size, stressed=True))
        rows.append({"fund_size_gbp": size,
                     "liquid_1_day": normal["1 day"], "liquid_1_week": normal["1 week"],
                     "liquid_1_day_stressed": stress["1 day"],
                     "liquid_1_week_stressed": stress["1 week"]})
    return pd.DataFrame(rows).set_index("fund_size_gbp")


# ---------------------------------------------------------------------------
# 6. LDI 2022 case study
# ---------------------------------------------------------------------------

def ldi_stress(leverages=LDI_LEVERAGE, shocks_bp=LDI_SHOCKS_BP, duration=LDI_DURATION,
               collateral=100.0):
    """
    A pension scheme puts £100 of collateral into a leveraged LDI fund that holds
    £100 x leverage of long gilts. If yields rise, the loss is
        exposure x duration x yield change
    and comes straight out of the collateral. Buffer = yield rise that wipes it out.
    """
    rows = []
    for lev in leverages:
        exposure = collateral * lev
        row = {"leverage": f"{lev}x", "buffer_bp": collateral / (exposure * duration) / 1e-4}
        for s in shocks_bp:
            loss = exposure * duration * s * 1e-4
            row[f"collateral_left_{s}bp"] = max(0.0, collateral - loss) / collateral
        rows.append(row)
    return pd.DataFrame(rows).set_index("leverage")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_profile(normal, stressed, path):
    x = np.arange(len(BUCKETS))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, normal.values * 100, 0.4, label="Normal market", color="#2c7fb8")
    ax.bar(x + 0.2, stressed.values * 100, 0.4, label="Stressed market", color="#e6550d")
    for i, (n, s) in enumerate(zip(normal.values, stressed.values)):
        ax.text(i - 0.2, n * 100 + 1, f"{n:.0%}", ha="center", fontsize=8)
        ax.text(i + 0.2, s * 100 + 1, f"{s:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, list(BUCKETS))
    ax.set_ylim(0, 125)
    ax.set_ylabel("% of fund that can be sold")
    ax.set_title(f"Liquidity profile (£{FUND_SIZE/1e9:.0f}bn fund, {PARTICIPATION:.0%} of daily volume)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(cov, path):
    x = np.arange(len(cov))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, cov["rcr_normal"], 0.4, label="Normal market", color="#2c7fb8")
    ax.bar(x + 0.2, cov["rcr_stressed"], 0.4, label="Stressed market", color="#e6550d")
    ax.axhline(1, color="#c0392b", ls="--", label="RCR = 1 (just enough)")
    ax.set_yscale("log")
    ax.set_xticks(x, [s.replace(": ", ":\n") for s in cov.index], fontsize=8)
    ax.set_ylabel("Redemption coverage ratio (log scale)")
    ax.set_title("Can the fund pay redeeming investors in time?")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_size(size, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(size.index, size["liquid_1_day"] * 100, "o-", label="1 day, normal", color="#2c7fb8")
    ax.plot(size.index, size["liquid_1_day_stressed"] * 100, "o--", label="1 day, stressed", color="#e6550d")
    ax.plot(size.index, size["liquid_1_week_stressed"] * 100, "s:", label="1 week, stressed", color="#756bb1")
    ax.set_xscale("log")
    ax.set_xticks(size.index, [f"£{v/1e9:g}bn" if v >= 1e9 else f"£{v/1e6:g}m" for v in size.index])
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of fund that can be sold")
    ax.set_xlabel("Fund size")
    ax.set_title("Same portfolio, bigger fund = less liquid")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ldi(path, duration=LDI_DURATION):
    shocks = np.linspace(0, 300, 301)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lev in LDI_LEVERAGE:
        left = np.maximum(0, 1 - lev * duration * shocks * 1e-4)
        ax.plot(shocks, left * 100, label=f"{lev}x leverage")
    ax.axvline(SEPT_2022_BP, color="black", ls="--")
    ax.text(SEPT_2022_BP + 3, 92, "Sept 2022\n~130bp", fontsize=8)
    ax.axvline(FPC_MIN_BP, color="#c0392b", ls=":")
    ax.text(FPC_MIN_BP + 3, 92, "Post-crisis\nminimum\n250bp", fontsize=8, color="#c0392b")
    ax.set_xlabel("Rise in long gilt yields (bp)")
    ax.set_ylabel("Collateral left (%)")
    ax.set_title("LDI fund: collateral left after a gilt yield shock")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def main():
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    gbp = lambda v: f"£{v/1e6:,.1f}m"

    prices = load_prices(CLEAN_PATH)
    volumes = load_volumes(list(PORTFOLIO))
    adv = adv_gbp(prices, volumes)
    vol = daily_vol(prices)

    prof = liquidity_profile(adv)
    prof_s = liquidity_profile(adv, stressed=True)
    prof.to_csv(REPORTS / "lq_profile.csv")
    prof_s.to_csv(REPORTS / "lq_profile_stressed.csv")
    show = prof[["position_gbp", "adv_gbp", "daily_capacity_gbp", "days_to_liquidate"]].copy()
    show["days_stressed"] = prof_s["days_to_liquidate"]
    for c in ["position_gbp", "adv_gbp", "daily_capacity_gbp"]:
        show[c] = show[c].map(gbp)
    print(f"Holdings: how long to sell (fund size £{FUND_SIZE/1e9:.0f}bn)")
    print(show.round(2), "\n")

    buckets = pd.DataFrame({"normal": fund_buckets(prof), "stressed": fund_buckets(prof_s)})
    buckets.to_csv(REPORTS / "lq_buckets.csv")
    print("% of fund that can be sold within:")
    print((buckets * 100).round(1), "\n")

    cov = redemption_coverage(adv)
    cov.to_csv(REPORTS / "lq_redemption_coverage.csv")
    print("Redemption coverage ratio (liquid assets in time / redemption)")
    print(cov.drop(columns="redemption_gbp").round(2), "\n")

    results, sells = [], {}
    for method in ["vertical", "waterfall"]:
        res, sell = meet_redemption(adv, vol, method)
        results.append(res)
        sells[method] = sell
    slice_df = pd.DataFrame(results).set_index("method")
    slice_df.to_csv(REPORTS / "lq_vertical_vs_waterfall.csv")
    pd.DataFrame(sells).to_csv(REPORTS / "lq_sales_by_asset.csv")
    print(f"Meeting '{SLICE_SCENARIO}' in a stressed market")
    out = slice_df.copy()
    for c in ["raised_gbp", "shortfall_gbp", "cost_gbp"]:
        out[c] = out[c].map(gbp)
    print(out.round(2).to_string(), "\n")
    print("Sold by asset (£m):")
    print((pd.DataFrame(sells) / 1e6).round(1), "\n")

    size = size_sensitivity(adv)
    size.to_csv(REPORTS / "lq_fund_size.csv")
    print("Fund size vs % liquid")
    print((size * 100).round(1).rename(index=gbp), "\n")

    ldi = ldi_stress()
    ldi.to_csv(REPORTS / "lq_ldi.csv")
    print(f"LDI: collateral left after a yield rise (duration {LDI_DURATION})")
    print(ldi.round(2))

    plot_profile(buckets["normal"], buckets["stressed"], FIGURES / "lq_profile.png")
    plot_coverage(cov, FIGURES / "lq_redemption_coverage.png")
    plot_size(size, FIGURES / "lq_fund_size.png")
    plot_ldi(FIGURES / "lq_ldi.png")
    print("\nSaved CSVs to reports/ and charts to reports/figures/")


if __name__ == "__main__":
    main()
