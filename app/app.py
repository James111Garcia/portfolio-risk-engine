"""
Portfolio Risk Engine - Streamlit dashboard.

Run locally from the project root:
    streamlit run app/app.py

Reads the cleaned price file in data/clean (no downloads at runtime) and
saved results in reports/ (model comparison, quantum VaR). Fast models are
recomputed live for whatever portfolio the user sets in the sidebar.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLEAN_PATH, PORTFOLIO, FX_TICKER, load_prices          # noqa: E402
from src.returns import (log_returns, portfolio_returns, to_simple,         # noqa: E402
                         annualised_stats, max_drawdown, drawdown_series)
from src.var import (historical_var_es, parametric_var_es,                  # noqa: E402
                     monte_carlo_var_es, fit_t_dof)
from src.volatility import ewma_volatility, var_normal, var_fhs             # noqa: E402
from src.backtest import (breach_hits, backtest_summary,                    # noqa: E402
                          yearly_traffic_lights, crisis_analysis, CRISES)
from src.stress import historical_stress, hypothetical_stress, risk_attribution  # noqa: E402

REPORTS = ROOT / "reports"

# Paste the link to your risk report PDF (e.g. on GitHub) here once it's ready
REPORT_URL = ""
FAST_METHODS = ["Historical", "Normal", "EWMA", "EWMA FHS"]
ZONE_COLOURS = {"Green": "#b6e3b6", "Amber": "#ffd98a", "Red": "#f4a6a6"}

st.set_page_config(page_title="Portfolio Risk Engine", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gbp(x):
    """Format a number as pounds, e.g. £12,345 or -£12,345."""
    return f"-£{abs(x):,.0f}" if x < 0 else f"£{x:,.0f}"


def gbp_axis(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: gbp(v))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


@st.cache_data
def load_data():
    return load_prices(CLEAN_PATH)


@st.cache_data
def compute_returns(prices, weights_items, start, end):
    """Asset log returns and portfolio simple returns for the chosen setup."""
    weights = dict(weights_items)
    px = prices.loc[start:end]
    asset_rets = log_returns(px, weights.keys())
    port = to_simple(portfolio_returns(asset_rets, weights))
    return asset_rets, port


@st.cache_data
def fast_backtest(port, conf, value, window):
    """
    Rolling 1-day VaR forecasts using only past data (shift(1) = no look-ahead).
    Historical and Normal use the last `window` days; EWMA uses lambda = 0.94;
    EWMA FHS scales EWMA vol by the empirical quantile of standardised returns.
    """
    z = stats.norm.ppf(1 - conf)
    fc = pd.DataFrame({"actual_loss": -port * value})
    fc["Historical"] = -port.rolling(window).quantile(1 - conf).shift(1) * value
    mu = port.rolling(window).mean().shift(1)
    sd = port.rolling(window).std().shift(1)
    fc["Normal"] = -(mu + z * sd) * value
    ewma_vol = ewma_volatility(port)
    fc["EWMA"] = var_normal(ewma_vol, conf, value)
    fc["EWMA FHS"] = var_fhs(port, ewma_vol, conf, value)[0]
    return fc.dropna()


@st.cache_data
def current_var_table(asset_rets, weights_items, conf, value, window):
    """Today's 1-day VaR and ES from every method, on the last `window` days."""
    weights = dict(weights_items)
    win = asset_rets.iloc[-window:]
    port_win = portfolio_returns(win, weights)
    nu = fit_t_dof(port_win)
    rows = {
        "Historical": historical_var_es(port_win, conf, value),
        "Normal": parametric_var_es(win, weights, conf, value),
        "MC Student-t": monte_carlo_var_es(win, weights, conf, value,
                                           n_sims=50_000, dist="t", nu=max(nu, 2.5)),
    }
    table = pd.DataFrame(rows, index=["VaR", "ES"]).T
    return table, nu


def load_csv(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------------------
# Sidebar: portfolio and settings
# ---------------------------------------------------------------------------

prices = load_data()
all_assets = list(PORTFOLIO.keys())

def original_weight(a):
    return float(PORTFOLIO[a] * 100)


# Initialise widget values once, so the reset button can overwrite them
st.session_state.setdefault("assets", all_assets)
for a in all_assets:
    st.session_state.setdefault(f"w_{a}", original_weight(a))


def reset_portfolio():
    """Restore the original 8 assets and weights."""
    st.session_state["assets"] = all_assets
    for a in all_assets:
        st.session_state[f"w_{a}"] = original_weight(a)


st.sidebar.title("Portfolio settings")
st.sidebar.button("↺ Reset to original portfolio", on_click=reset_portfolio,
                  use_container_width=True)

assets = st.sidebar.multiselect("Assets", all_assets, key="assets")
if len(assets) < 2:
    st.sidebar.error("Pick at least two assets.")
    st.stop()

st.sidebar.markdown("**Weights (%)** – rescaled to sum to 100%")
raw = {a: st.sidebar.number_input(a, min_value=0.0, max_value=100.0, step=2.5, key=f"w_{a}")
       for a in assets}
total = sum(raw.values())
if total == 0:
    st.sidebar.error("Weights can't all be zero.")
    st.stop()
weights = {a: w / total for a, w in raw.items() if w > 0}
if len(weights) < 2:
    st.sidebar.error("At least two assets need a positive weight.")
    st.stop()
st.sidebar.caption(f"Entered total: {total:.1f}% → rescaled to 100%")

min_d, max_d = prices.index.min().date(), prices.index.max().date()
start, end = st.sidebar.slider("Date range", min_value=min_d, max_value=max_d,
                               value=(min_d, max_d), format="YYYY-MM")
conf = st.sidebar.select_slider("Confidence level", options=[0.95, 0.975, 0.99], value=0.99,
                                format_func=lambda c: f"{c:.1%}")
window = st.sidebar.select_slider("Look-back window (days)", options=[250, 500], value=250)
value = st.sidebar.number_input("Portfolio value (£)", min_value=10_000, value=1_000_000,
                                step=100_000)

weights_items = tuple(sorted(weights.items()))
asset_rets, port = compute_returns(prices, weights_items, str(start), str(end))
if len(port) < window + 250:
    st.error(f"Date range too short: need at least {window + 250} trading days "
             f"for a backtest with a {window}-day window.")
    st.stop()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Portfolio Risk Engine")
st.caption(f"{len(weights)}-asset portfolio in GBP · {port.index[0].date()} to "
           f"{port.index[-1].date()} · {conf:.1%} one-day VaR · data: Yahoo Finance")

(tab_findings, tab_overview, tab_var, tab_backtest, tab_stress,
 tab_attrib, tab_quantum, tab_about) = st.tabs(
    ["Key findings", "Overview", "VaR & ES", "Backtest", "Stress tests",
     "Risk attribution", "Quantum VaR", "About"])

# ---------------------------------------------------------------------------
# Key findings (static: original portfolio)
# ---------------------------------------------------------------------------

with tab_findings:
    st.subheader("Key findings")
    st.info(
        "These findings are for the **original 8-asset portfolio** at **99% confidence**, "
        "backtested over 2008–2026. They summarise the full analysis and **don't change with "
        "the sidebar**. The other tabs recalculate for whatever portfolio you set."
    )

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, note in [
        (c1, "Best VaR model", "EWMA FHS", "50 breaches vs 49 expected"),
        (c2, "NVDA share of risk", "20%", "from 7.5% of capital"),
        (c3, "Worst stress scenario", "−£180k", "US-led crash, weaker dollar"),
        (c4, "Risk removed by diversification", "39%", "vs sum of standalone VaRs"),
    ]:
        col.metric(label, val)
        col.caption(note)

    st.markdown("""
**1. Only one model passed every backtest.**
Models using an equally weighted 250-day window were breached 71–94 times against 49
expected, with breaches bunched together in crises. EWMA with filtered historical simulation
(EWMA FHS) passed the Kupiec and Christoffersen tests with 50 breaches and was never red
under the Basel traffic light. Both features were needed: time-varying volatility stopped the
clustering, and an empirical fat-tailed multiplier fixed the breach count.

**2. Sudden shocks still beat every model.**
During the Covid crash, window-based models were breached 7–10 times in 51 days against
0.5 expected. Even the best model was caught by the first days, because VaR built on past
data can't anticipate a shock. Stress testing is needed alongside VaR.

**3. Risk is concentrated in equities, especially NVDA.**
Equities are 60% of capital but 77% of VaR. NVDA alone is 7.5% of capital and 20% of risk.
BP is the most effective diversifier: risky on its own, but only 3% of portfolio VaR.

**4. Currency is the biggest hidden exposure.**
About 90% of the portfolio is in dollar assets. The pound's falls cushioned every historical
crisis by £90k–£165k, but a US-led crash with a weaker dollar reverses that, and is the worst
scenario tested (−£180k, of which about £76k comes from the currency).

**5. Diversification depends on the market regime.**
The stock–bond correlation flipped from about −0.5 (2012) to about +0.5 (recent years).
Bonds hedged equities in 2008 and 2020 but fell with them in 2022.
""")

    st.markdown("### Recommendation")
    st.success(
        "Use **EWMA FHS as the primary VaR model** and **GARCH-t as a challenger**. Both pass "
        "the backtests with similar average VaR to the failing models, so their accuracy comes "
        "from putting caution in the right place, not from being more conservative. Because "
        "their VaR is procyclical (EWMA FHS rose about six-fold during Covid), supplement them "
        "with regular stress tests, and consider hedging part of the dollar exposure and "
        "reviewing the NVDA weight."
    )

    if REPORT_URL:
        st.markdown(f"**Full analysis:** [Read the risk report]({REPORT_URL})")
    else:
        st.caption("Full risk report: coming soon.")

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

with tab_overview:
    log_port = np.log1p(port)
    stats_p = annualised_stats(log_port.rename("Portfolio")).iloc[0]
    mdd = max_drawdown(log_port)
    fc = fast_backtest(port, conf, value, window)
    today_var = fc["EWMA FHS"].iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annual return", f"{stats_p['ann_return']:.1%}")
    c2.metric("Annual volatility", f"{stats_p['ann_volatility']:.1%}")
    c3.metric("Max drawdown", f"{mdd['max_drawdown']:.1%}")
    c4.metric(f"1-day {conf:.1%} VaR (EWMA FHS)", gbp(today_var))

    dd = drawdown_series(log_port)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(dd.index, dd["wealth"] * value, linewidth=1.2)
    ax1.set_title("Portfolio value")
    gbp_axis(ax1)
    ax2.fill_between(dd.index, dd["drawdown"], 0, color="red", alpha=0.4)
    ax2.set_title("Drawdown from previous peak")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown(
        f"Worst drawdown: **{mdd['max_drawdown']:.1%}**, from {mdd['peak'].date()} to "
        f"{mdd['trough'].date()}"
        + (f", recovered {mdd['recovery'].date()}." if mdd["recovery"] is not None
           else ", not yet recovered.")
    )

# ---------------------------------------------------------------------------
# VaR & ES
# ---------------------------------------------------------------------------

with tab_var:
    st.subheader(f"Today's 1-day {conf:.1%} VaR and Expected Shortfall")
    table, nu = current_var_table(asset_rets, weights_items, conf, value, window)
    table.loc["EWMA FHS"] = [today_var, np.nan]
    table["VaR / ES ratio"] = table["ES"] / table["VaR"]
    table["10-day VaR (√10)"] = table["VaR"] * np.sqrt(10)

    st.dataframe(table.style.format({"VaR": "£{:,.0f}", "ES": "£{:,.0f}",
                                     "VaR / ES ratio": "{:.2f}",
                                     "10-day VaR (√10)": "£{:,.0f}"}, na_rep="–"),
                 use_container_width=True)
    st.caption(f"Historical, Normal and MC use the last {window} days. "
               f"Fitted Student-t degrees of freedom: {nu:.1f} (lower = fatter tails).")

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_t = table.drop(index="EWMA FHS")
    x = np.arange(len(plot_t))
    ax.bar(x - 0.2, plot_t["VaR"], width=0.4, label="VaR")
    ax.bar(x + 0.2, plot_t["ES"], width=0.4, label="ES")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_t.index)
    gbp_axis(ax)
    ax.legend(frameon=False)
    ax.set_title("VaR vs ES: a large gap means fat tails")
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

with tab_backtest:
    st.subheader(f"Rolling backtest of {conf:.1%} VaR")
    hits = breach_hits(fc, FAST_METHODS)
    summary = backtest_summary(hits, conf)
    tick = lambda r: "✗" if r else "✓"
    view = pd.DataFrame({
        "Breaches": summary["breaches"],
        "Expected": summary["expected"].round(1),
        "Kupiec": summary["reject_uc"].map(tick),
        "Independence": summary["reject_ind"].map(tick),
        "Cond. coverage": summary["reject_cc"].map(tick),
        "Avg VaR": fc[FAST_METHODS].mean(),
        "Peak VaR": fc[FAST_METHODS].max(),
    })
    st.dataframe(view.style.format({"Avg VaR": "£{:,.0f}", "Peak VaR": "£{:,.0f}"}),
                 use_container_width=True)
    st.caption("✓ = passes at the 5% level. Kupiec: right number of breaches. "
               "Independence (Christoffersen): breaches don't cluster.")

    method = st.selectbox("Show breaches for", FAST_METHODS, index=3)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(fc.index, -fc["actual_loss"], color="grey", linewidth=0.5, label="Daily P&L")
    ax.plot(fc.index, -fc[method], color="black", linewidth=1, label=f"−VaR ({method})")
    b = hits[method] == 1
    ax.scatter(fc.index[b], -fc["actual_loss"][b], color="red", s=12, zorder=3,
               label=f"Breaches: {int(b.sum())}")
    gbp_axis(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    st.pyplot(fig)

    if conf == 0.99:
        st.markdown("**Basel traffic light by year** (0–4 green, 5–9 amber, 10+ red)")
        counts, _ = yearly_traffic_lights(hits)

        def colour(v):
            zone = "Green" if v <= 4 else ("Amber" if v <= 9 else "Red")
            return f"background-color: {ZONE_COLOURS[zone]}; color: black"

        styled = counts.style.map(colour) if hasattr(counts.style, "map") \
            else counts.style.applymap(colour)
        st.dataframe(styled, use_container_width=True)
    else:
        st.info("The Basel traffic light is defined for 99% VaR. Switch to 99% to see it.")

    st.markdown("**Crises**")
    crises = crisis_analysis(fc, hits, conf=conf).reset_index()
    st.dataframe(crises[["crisis", "method", "breaches", "expected", "peak_var",
                         "avg_excess_over_var"]]
                 .style.format({"expected": "{:.1f}", "peak_var": "£{:,.0f}",
                                "avg_excess_over_var": "£{:,.0f}"}),
                 use_container_width=True)

    saved = load_csv("model_comparison.csv")
    if saved is not None:
        with st.expander("Full six-model comparison (default portfolio, 99%, incl. MC Student-t and GARCH-t)"):
            st.dataframe(saved, use_container_width=True)

# ---------------------------------------------------------------------------
# Stress tests
# ---------------------------------------------------------------------------

with tab_stress:
    st.subheader("Stress tests on today's weights")
    hist, moves, _ = historical_stress(prices, weights, value)
    hypo, hypo_pnl = hypothetical_stress(weights, value)
    var_10d = today_var * np.sqrt(10)

    st.markdown("**Historical scenarios** – each asset's actual move during the crisis")
    st.dataframe(hist[["start", "end", "pnl_gbp", "pnl_ignoring_fx", "fx_effect"]]
                 .style.format({"pnl_gbp": "£{:,.0f}", "pnl_ignoring_fx": "£{:,.0f}",
                                "fx_effect": "£{:,.0f}"}),
                 use_container_width=True)
    st.caption("FX effect: how much the pound/dollar move helped (+) or hurt (−) a UK investor.")

    st.markdown("**Hypothetical scenarios**")
    st.dataframe(hypo.style.format({"fx_move": "{:+.0%}", "pnl_gbp": "£{:,.0f}",
                                    "pnl_without_fx_move": "£{:,.0f}", "fx_effect": "£{:,.0f}"}),
                 use_container_width=True)

    all_stress = pd.concat([hist["pnl_gbp"], hypo["pnl_gbp"]]).sort_values()
    fig, ax = plt.subplots(figsize=(11, 5))
    colours = ["#c0392b" if n in hypo.index else "#7f8c8d" for n in all_stress.index]
    ax.barh(all_stress.index, all_stress.values, color=colours)
    ax.axvline(-var_10d, color="black", linestyle="--", label=f"Today's 10-day VaR ({gbp(var_10d)})")
    gbp_axis(ax, "x")
    ax.set_title("Stress losses vs VaR (grey = historical, red = hypothetical)")
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("Loss by asset in each scenario"):
        st.dataframe(hypo_pnl.style.format("£{:,.0f}"), use_container_width=True)
        st.dataframe(moves.style.format("{:.1%}"), use_container_width=True)

# ---------------------------------------------------------------------------
# Risk attribution
# ---------------------------------------------------------------------------

with tab_attrib:
    st.subheader("Where the risk comes from")
    attrib, totals = risk_attribution(asset_rets.iloc[-window:], weights, conf, value)

    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio VaR (parametric)", gbp(totals["portfolio_var"]))
    c2.metric("Sum of standalone VaRs", gbp(totals["sum_of_standalone"]))
    c3.metric("Diversification benefit", gbp(totals["diversification_benefit"]))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(attrib))
    ax.bar(x - 0.2, attrib["weight"], width=0.4, label="Share of money")
    ax.bar(x + 0.2, attrib["share_of_risk"], width=0.4, label="Share of risk (VaR)")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(attrib.index)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False)
    st.pyplot(fig)

    st.dataframe(attrib.style.format({"weight": "{:.1%}", "standalone_var": "£{:,.0f}",
                                      "component_var": "£{:,.0f}", "share_of_risk": "{:.1%}",
                                      "marginal_var_per_1": "{:.4f}", "risk_to_weight": "{:.2f}"}),
                 use_container_width=True)
    st.caption("Component VaRs add up to total VaR. Risk ÷ weight above 1 = more risk than money; "
               "negative = the asset reduces risk. Marginal VaR = VaR change per £1 added.")

# ---------------------------------------------------------------------------
# Quantum VaR
# ---------------------------------------------------------------------------

with tab_quantum:
    st.subheader("Quantum amplitude estimation for VaR")
    original = ", ".join(f"{a} {w:.1%}" for a, w in PORTFOLIO.items())
    st.warning(
        "**This section does not update with the sidebar.** Quantum simulations are too slow "
        "to rerun live, so these results were precomputed once for the **original 8-asset "
        f"portfolio and weights** ({original}), at **99% confidence**, using the **last 500 "
        "days** of data. Changing assets, weights, dates or confidence in the sidebar has no "
        "effect here."
    )
    st.markdown(
        "The portfolio's loss distribution was discretised into 32 bins and loaded into "
        "5 qubits. A comparator flags losses above a threshold, so the flag's probability "
        "equals the tail probability. Iterative amplitude estimation measures it, and "
        "bisection finds the threshold where it equals 1%. Run on a noiseless simulator."
    )
    bisection = load_csv("quantum_bisection.csv")
    q_conv = load_csv("quantum_convergence.csv")
    mc_conv = load_csv("mc_convergence.csv")

    if bisection is not None:
        st.markdown("**Bisection search for the 99% VaR**")
        st.dataframe(bisection, use_container_width=True)

    if q_conv is not None and mc_conv is not None and "ci_half_width" in q_conv:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.loglog(mc_conv["samples"], mc_conv["ci_half_width"], "o-",
                  label="Classical Monte Carlo (∝ 1/√N)")
        for eps, marker in [(0.01, "s"), (0.001, "D")]:
            sub = q_conv[np.isclose(q_conv["eps"], eps)]
            if len(sub):
                ax.loglog(sub["queries"], sub["ci_half_width"], marker, markersize=8,
                          label=f"Quantum AE (target ε = {eps})")
        anchor = q_conv.sort_values("queries").iloc[0]
        xs = np.logspace(2, 7, 50)
        ax.loglog(xs, anchor["ci_half_width"] * anchor["queries"] / xs, "--", color="#d62728",
                  label="Ideal quantum scaling (∝ 1/N)")
        ax.set_xlabel("Cost (MC samples or QAE oracle queries)")
        ax.set_ylabel("95% confidence half-width")
        ax.legend(frameon=False, fontsize=9)
        st.pyplot(fig)
    elif bisection is None:
        st.info("No saved quantum results found in reports/. Run notebooks/07_quantum_var.ipynb.")

    st.markdown(
        "**Limitations.** Noiseless simulator; 32 bins limit VaR precision to about one bin "
        "width; the circuit sees total portfolio loss, not individual assets; and for 32 bins "
        "the exact answer is trivial to compute classically. This demonstrates the quadratic "
        "speed-up in scaling, not a practical advantage on today's hardware."
    )

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------

with tab_about:
    st.subheader("About this project")
    st.markdown("""
A Python risk engine for a multi-asset portfolio held by a UK investor (all values in GBP).

**Data.** Daily adjusted prices from Yahoo Finance, Jan 2007 – Nov 2026. US-listed assets
converted to GBP with GBPUSD; BP converted from pence. One-market holidays forward-filled
(max 3 days).

**Methods.** Historical, parametric (normal) and Monte Carlo (normal and Student-t) VaR and
Expected Shortfall; EWMA (λ = 0.94) and GARCH(1,1) volatility; filtered historical
simulation; rolling backtests with Kupiec, Christoffersen and the Basel traffic light;
historical and hypothetical stress tests; parametric risk attribution; quantum amplitude
estimation (simulator).

See the **Key findings** tab for results and recommendations.

**Limitations.** Daily rebalancing to fixed weights; Yahoo Finance data; GBP returns mix
asset and currency moves; London and New York close at different times; stress scenarios
are judgments, not forecasts. Live backtests here use the fast models only; MC Student-t
and GARCH-t results are precomputed for the default portfolio.
""")