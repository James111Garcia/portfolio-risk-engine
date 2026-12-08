"""
Fixed income risk for the portfolio risk engine (Phase 2, Part 1).

What this module does:
  1. Bond maths: price, duration, convexity and DV01 for a simple bond.
  2. Shows why convexity matters: full repricing vs duration-only estimates.
  3. Downloads the US Treasury yield curve (3M, 5Y, 10Y, 30Y) from Yahoo.
  4. Validates the bond ETFs' published durations against the data
     (regression of daily ETF returns on daily yield changes).
  5. Measures the portfolio's interest rate risk in pounds:
     DV01, key rate DV01s and yield curve scenarios.
  6. Back-tests the scenario model against what actually happened in 2022.

Run from the project root:
    python -m src.fixed_income
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLEAN_PATH, FX_TICKER, PORTFOLIO, START, END, load_prices

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
YIELD_PATH = ROOT / "data" / "clean" / "us_yields.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

VALUE = 1_000_000  # portfolio value in GBP

# Yahoo tickers for US Treasury yields (quoted in percent, e.g. 4.25 = 4.25%)
YIELD_TICKERS = {"^IRX": "3M", "^FVX": "5Y", "^TNX": "10Y", "^TYX": "30Y"}
CURVE_YEARS = {"3M": 0.25, "5Y": 5.0, "10Y": 10.0, "30Y": 30.0}

BOND_ETFS = ["IEF", "TLT"]

# Effective durations from the iShares fact sheets.
# CHECK THESE on ishares.com before you run (Fund characteristics, "Effective Duration")
# and note the date you looked them up.
ETF_DURATION = {"IEF": 7.0, "TLT": 16.0}

# Average maturity of the bonds each ETF holds (also on the fact sheet).
# Used to map each ETF onto the yield curve.
ETF_MATURITY = {"IEF": 8.5, "TLT": 25.0}

# Yield curve scenarios: change in basis points at each curve point
SCENARIOS = {
    "Parallel +100bp":   {"3M": 100, "5Y": 100, "10Y": 100, "30Y": 100},
    "Parallel -100bp":   {"3M": -100, "5Y": -100, "10Y": -100, "30Y": -100},
    "Parallel +200bp":   {"3M": 200, "5Y": 200, "10Y": 200, "30Y": 200},
    "Bear steepener":    {"3M": 0, "5Y": 25, "10Y": 75, "30Y": 125},
    "Bear flattener":    {"3M": 200, "5Y": 150, "10Y": 75, "30Y": 25},
    "Bull steepener":    {"3M": -200, "5Y": -150, "10Y": -75, "30Y": -25},
    "Bull flattener":    {"3M": 0, "5Y": -25, "10Y": -75, "30Y": -125},
}

BP = 0.0001  # one basis point


# ---------------------------------------------------------------------------
# 1. Bond maths
# ---------------------------------------------------------------------------

def bond_cashflows(face, coupon_rate, years, freq=2):
    """Times (in years) and amounts of each payment of a fixed-coupon bond."""
    n = int(round(years * freq))
    times = np.arange(1, n + 1) / freq
    cfs = np.full(n, face * coupon_rate / freq)
    cfs[-1] += face
    return times, cfs


def bond_price(face, coupon_rate, years, ytm, freq=2):
    """Price = sum of each cash flow discounted at the yield to maturity."""
    times, cfs = bond_cashflows(face, coupon_rate, years, freq)
    return float(np.sum(cfs / (1 + ytm / freq) ** (times * freq)))


def macaulay_duration(face, coupon_rate, years, ytm, freq=2):
    """Weighted-average time to receive the cash flows (weights = PV share)."""
    times, cfs = bond_cashflows(face, coupon_rate, years, freq)
    pv = cfs / (1 + ytm / freq) ** (times * freq)
    return float(np.sum(times * pv) / np.sum(pv))


def modified_duration(face, coupon_rate, years, ytm, freq=2):
    """% price change for a 1.00 (100%) change in yield. Sign: price falls."""
    return macaulay_duration(face, coupon_rate, years, ytm, freq) / (1 + ytm / freq)


def effective_duration_convexity(face, coupon_rate, years, ytm, freq=2, dy=BP):
    """Duration and convexity by 'bumping' the yield up and down and repricing."""
    p0 = bond_price(face, coupon_rate, years, ytm, freq)
    p_up = bond_price(face, coupon_rate, years, ytm + dy, freq)
    p_dn = bond_price(face, coupon_rate, years, ytm - dy, freq)
    duration = (p_dn - p_up) / (2 * p0 * dy)
    convexity = (p_dn + p_up - 2 * p0) / (p0 * dy ** 2)
    return duration, convexity


def dv01(face, coupon_rate, years, ytm, freq=2):
    """Money lost if the yield rises by one basis point."""
    p_up = bond_price(face, coupon_rate, years, ytm + BP, freq)
    p_dn = bond_price(face, coupon_rate, years, ytm - BP, freq)
    return (p_dn - p_up) / 2


def approx_return(duration, convexity, dy):
    """Taylor approximation: -D*dy (+ 1/2*C*dy^2 if convexity given)."""
    return -duration * dy + 0.5 * convexity * dy ** 2


def shock_table(face=100, coupon_rate=0.045, years=20, ytm=0.045,
                shocks_bp=(-300, -200, -100, -25, 25, 100, 200, 300)):
    """
    Compare three ways of estimating a bond's price change after a yield shock:
    full repricing (the truth), duration only, and duration + convexity.
    """
    p0 = bond_price(face, coupon_rate, years, ytm)
    d, c = effective_duration_convexity(face, coupon_rate, years, ytm)
    rows = []
    for s in shocks_bp:
        dy = s * BP
        full = bond_price(face, coupon_rate, years, ytm + dy) / p0 - 1
        rows.append({
            "shock_bp": s,
            "full_reprice": full,
            "duration_only": approx_return(d, 0.0, dy),
            "duration_convexity": approx_return(d, c, dy),
        })
    out = pd.DataFrame(rows).set_index("shock_bp")
    out["error_duration_only"] = out["duration_only"] - out["full_reprice"]
    out["error_with_convexity"] = out["duration_convexity"] - out["full_reprice"]
    return out


def maturity_for_duration(target_duration, ytm, freq=2):
    """
    Find the maturity of a par bond (coupon = yield) whose modified duration
    equals the target. Used to build a 'proxy bond' for each ETF.
    """
    lo, hi = 0.5, 60.0
    for _ in range(60):  # bisection
        mid = (lo + hi) / 2
        d = modified_duration(100, ytm, mid, ytm, freq)
        lo, hi = (mid, hi) if d < target_duration else (lo, mid)
    return round((lo + hi) / 2 * freq) / freq


# ---------------------------------------------------------------------------
# 2. Yield curve data
# ---------------------------------------------------------------------------

def download_yields(start=START, end=END, path=YIELD_PATH):
    """Download US Treasury yields from Yahoo, convert percent -> decimal, save."""
    import yfinance as yf  # imported here so the rest works without internet

    raw = yf.download(list(YIELD_TICKERS), start=start, end=end,
                      auto_adjust=False, progress=False)["Close"]
    yields = raw.rename(columns=YIELD_TICKERS)[list(CURVE_YEARS)] / 100
    yields = yields.ffill(limit=3).dropna()
    path.parent.mkdir(parents=True, exist_ok=True)
    yields.to_csv(path)
    return yields


def load_yields(path=YIELD_PATH):
    if not path.exists():
        return download_yields(path=path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def yield_at(curve_row, years):
    """Linearly interpolate the curve at any maturity."""
    xs = [CURVE_YEARS[k] for k in CURVE_YEARS]
    return float(np.interp(years, xs, curve_row[list(CURVE_YEARS)].values))


def key_rate_weights(maturity):
    """
    Split an ETF across the two curve points either side of its average maturity
    (linear interpolation). E.g. 8.5 years -> 30% on 5Y, 70% on 10Y.
    """
    pts = sorted(CURVE_YEARS.items(), key=lambda kv: kv[1])
    w = {k: 0.0 for k in CURVE_YEARS}
    for (k1, t1), (k2, t2) in zip(pts[:-1], pts[1:]):
        if t1 <= maturity <= t2:
            w[k2] = (maturity - t1) / (t2 - t1)
            w[k1] = 1 - w[k2]
            return w
    w[pts[-1][0]] = 1.0  # beyond 30Y: all on the longest point
    return w


# ---------------------------------------------------------------------------
# 3. Validate ETF durations against the data
# ---------------------------------------------------------------------------

def usd_prices(gbp_prices, assets, fx_col=FX_TICKER):
    """Convert GBP prices back to USD (FX column = dollars per pound)."""
    return gbp_prices[assets].mul(gbp_prices[fx_col], axis=0)


def empirical_duration(gbp_prices, yields, etfs=BOND_ETFS, maturities=ETF_MATURITY):
    """
    Regress each ETF's daily USD return on the daily change in the yield at its
    average maturity. Slope = -duration. R^2 = how much of the ETF's moves
    interest rates explain.
    """
    px = usd_prices(gbp_prices, etfs)
    data = px.pct_change().join(yields.diff(), how="inner").dropna()
    rows = []
    for etf in etfs:
        w = key_rate_weights(maturities[etf])
        dy = sum(data[k] * wk for k, wk in w.items() if wk > 0)
        r = data[etf]
        slope, intercept = np.polyfit(dy, r, 1)
        r2 = np.corrcoef(dy, r)[0, 1] ** 2
        rows.append({"etf": etf, "published_duration": ETF_DURATION[etf],
                     "empirical_duration": -slope, "r_squared": r2,
                     "days": len(r)})
    return pd.DataFrame(rows).set_index("etf")


def rolling_empirical_duration(gbp_prices, yields, window=250,
                               etfs=BOND_ETFS, maturities=ETF_MATURITY):
    """One-year rolling estimate of each ETF's duration."""
    px = usd_prices(gbp_prices, etfs)
    data = px.pct_change().join(yields.diff(), how="inner").dropna()
    out = {}
    for etf in etfs:
        w = key_rate_weights(maturities[etf])
        dy = sum(data[k] * wk for k, wk in w.items() if wk > 0)
        cov = data[etf].rolling(window).cov(dy)
        out[etf] = -cov / dy.rolling(window).var()
    return pd.DataFrame(out).dropna()


# ---------------------------------------------------------------------------
# 4. Portfolio interest rate risk
# ---------------------------------------------------------------------------

def proxy_bonds(curve_row, etfs=BOND_ETFS):
    """
    Model each ETF as one par bond with the same duration, priced off today's curve.
    This lets us fully reprice (so convexity is included) under any scenario.
    """
    rows = []
    for etf in etfs:
        y = yield_at(curve_row, ETF_MATURITY[etf])
        mat = maturity_for_duration(ETF_DURATION[etf], y)
        d, c = effective_duration_convexity(100, y, mat, y)
        rows.append({"etf": etf, "yield": y, "proxy_maturity": mat,
                     "duration": d, "convexity": c})
    return pd.DataFrame(rows).set_index("etf")


def rate_risk_summary(curve_row, weights=PORTFOLIO, value=VALUE):
    """Position, DV01 and key rate DV01 (GBP per 1bp) for each bond ETF."""
    proxies = proxy_bonds(curve_row)
    rows = []
    for etf, p in proxies.iterrows():
        pos = weights[etf] * value
        dv = pos * p["duration"] * BP
        row = {"etf": etf, "position_gbp": pos, "duration": p["duration"],
               "convexity": p["convexity"], "dv01_gbp": dv}
        for k, wk in key_rate_weights(ETF_MATURITY[etf]).items():
            row[f"krd01_{k}"] = dv * wk
        rows.append(row)
    out = pd.DataFrame(rows).set_index("etf")
    out.loc["Total"] = out.sum(numeric_only=True)
    out.loc["Total", ["duration", "convexity"]] = np.nan
    return out


def scenario_pnl(curve_row, scenarios=SCENARIOS, weights=PORTFOLIO, value=VALUE):
    """
    P&L in GBP for each yield curve scenario. Each ETF's yield change is the
    key-rate-weighted change at its curve points; the proxy bond is then repriced.
    FX is held constant here (currency risk is covered by the stress module).
    """
    proxies = proxy_bonds(curve_row)
    rows = []
    for name, shocks in scenarios.items():
        row = {"scenario": name}
        total = 0.0
        for etf, p in proxies.iterrows():
            w = key_rate_weights(ETF_MATURITY[etf])
            dy = sum(shocks[k] * BP * wk for k, wk in w.items())
            p0 = bond_price(100, p["yield"], p["proxy_maturity"], p["yield"])
            p1 = bond_price(100, p["yield"], p["proxy_maturity"], p["yield"] + dy)
            pnl = weights[etf] * value * (p1 / p0 - 1)
            row[f"{etf}_dy_bp"] = dy / BP
            row[f"{etf}_pnl"] = pnl
            total += pnl
        row["total_pnl"] = total
        rows.append(row)
    return pd.DataFrame(rows).set_index("scenario")


# ---------------------------------------------------------------------------
# 5. Back-test: would the model have predicted 2022?
# ---------------------------------------------------------------------------

def backtest_period(gbp_prices, yields, start="2022-01-03", end="2022-12-30"):
    """
    Feed the actual yield changes over a period into the scenario model and
    compare the predicted ETF return with what the ETF actually did (in USD).
    The gap is mostly coupon income and changes in the ETF's duration.
    """
    y = yields.loc[start:end]
    shocks = ((y.iloc[-1] - y.iloc[0]) / BP).round(1).to_dict()
    predicted = scenario_pnl(y.iloc[0], {"Actual": shocks}).loc["Actual"]
    px = usd_prices(gbp_prices, BOND_ETFS).loc[start:end]
    rows = []
    for etf in BOND_ETFS:
        pos = PORTFOLIO[etf] * VALUE
        rows.append({"etf": etf, "yield_change_bp": predicted[f"{etf}_dy_bp"],
                     "predicted_return": predicted[f"{etf}_pnl"] / pos,
                     "actual_return": px[etf].iloc[-1] / px[etf].iloc[0] - 1})
    out = pd.DataFrame(rows).set_index("etf")
    out["gap"] = out["actual_return"] - out["predicted_return"]
    return out, shocks


# ---------------------------------------------------------------------------
# 6. Charts
# ---------------------------------------------------------------------------

def plot_yields(yields, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col in yields.columns:
        ax.plot(yields.index, yields[col] * 100, label=col, lw=1.2)
    ax.set_title("US Treasury yields")
    ax.set_ylabel("Yield (%)")
    ax.legend(loc="upper left", ncol=4, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convexity(path, coupon=0.045, years=20):
    ytms = np.linspace(0.01, 0.09, 200)
    prices = [bond_price(100, coupon, years, y) for y in ytms]
    p0 = bond_price(100, coupon, years, coupon)
    d, _ = effective_duration_convexity(100, coupon, years, coupon)
    tangent = p0 * (1 - d * (ytms - coupon))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ytms * 100, prices, label="Actual price", lw=2)
    ax.plot(ytms * 100, tangent, "--", label="Duration estimate (straight line)")
    ax.scatter([coupon * 100], [p0], zorder=3, color="black")
    ax.set_title(f"{years}-year bond: price vs yield")
    ax.set_xlabel("Yield (%)")
    ax.set_ylabel("Price")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rolling_duration(rolling, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for etf in rolling.columns:
        line, = ax.plot(rolling.index, rolling[etf], label=f"{etf} (estimated)", lw=1.2)
        ax.axhline(ETF_DURATION[etf], ls="--", color=line.get_color(),
                   label=f"{etf} (published)")
    ax.set_title("Bond ETF duration: one-year rolling estimate vs published")
    ax.set_ylabel("Duration (years)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scenarios(scen, path):
    s = scen["total_pnl"].sort_values()
    colors = ["#c0392b" if v < 0 else "#27ae60" for v in s]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(s.index, s.values / 1000, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    for i, v in enumerate(s.values):
        label = f"£{v/1000:,.0f}k" if v >= 0 else f"-£{abs(v)/1000:,.0f}k"
        ax.text(v / 1000, i, f" {label} ", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_title("Bond P&L by yield curve scenario (£300k in IEF + TLT)")
    ax.set_xlabel("P&L (£ thousands)")
    ax.grid(axis="x", alpha=0.3)
    lim = max(abs(s.values)) / 1000 * 1.35
    ax.set_xlim(-lim, lim)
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
    yields = load_yields()
    today = yields.iloc[-1]
    print(f"Yield curve on {yields.index[-1].date()}:")
    print((today * 100).round(2).to_string(), "\n")

    shocks = shock_table()
    shocks.to_csv(REPORTS / "fi_bond_shocks.csv")
    print("20-year bond: full repricing vs duration estimates")
    print(shocks.round(4), "\n")

    emp = empirical_duration(prices, yields)
    emp.to_csv(REPORTS / "fi_empirical_duration.csv")
    print("Published vs empirical duration")
    print(emp.round(2), "\n")

    risk = rate_risk_summary(today)
    risk.to_csv(REPORTS / "fi_rate_risk.csv")
    print("Interest rate risk (GBP)")
    print(risk.round(1), "\n")

    scen = scenario_pnl(today)
    scen.to_csv(REPORTS / "fi_scenarios.csv")
    print("Scenario P&L (GBP)")
    print(scen.round(0), "\n")

    bt, actual_shocks = backtest_period(prices, yields)
    bt.to_csv(REPORTS / "fi_backtest_2022.csv")
    print("2022 yield changes (bp):", actual_shocks)
    print("2022 back-test: predicted vs actual return")
    print(bt.round(4))

    plot_yields(yields, FIGURES / "fi_yields.png")
    plot_convexity(FIGURES / "fi_convexity.png")
    plot_rolling_duration(rolling_empirical_duration(prices, yields),
                          FIGURES / "fi_rolling_duration.png")
    plot_scenarios(scen, FIGURES / "fi_scenarios.png")
    print("\nSaved CSVs to reports/ and charts to reports/figures/")


if __name__ == "__main__":
    main()
