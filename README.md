# Portfolio Risk Engine

A Python risk engine for a £1m multi-asset portfolio held by a UK investor. It measures market risk with five Value at Risk models, validates them with regulatory-style backtests over 2008–2026, stress-tests the portfolio against historical and hypothetical crises, breaks risk down by asset, and includes an experimental quantum VaR estimate. Results are presented in an interactive Streamlit dashboard.

**Live dashboard:** https://james-risk-engine.streamlit.app/

---

## Headline findings

- **Only one model passed every backtest.** Over about 4,850 days, VaR models based on a 250-day window were breached up to 94 times against 49 expected, and their breaches clustered in crises. EWMA with filtered historical simulation (EWMA FHS) recorded **50 breaches**, passed the Kupiec and Christoffersen tests, and was **never red** under the Basel traffic light.
- **Both time-varying volatility and fat tails are needed.** EWMA alone fixed breach clustering but still had too many breaches. Adding an empirical fat-tailed multiplier (about 2.57 instead of the normal 2.33) fixed the breach count.
- **Covid broke every window-based model:** 7–10 breaches in 51 days against 0.5 expected, with losses around £20k beyond VaR.
- **The pound was a hidden hedge.** For a UK investor, the pound's fall cushioned every historical crisis by £90k–£165k. A hypothetical **US-led crash with a weaker dollar** reverses this and is the worst scenario tested (**−£180k**, with about £76k of that from currency).
- **Risk is concentrated.** Equities are 60% of capital but **77% of VaR**. NVDA is **7.5% of capital but 20% of risk**, while BP contributes just 3% despite high standalone volatility.
- **Diversification is unstable.** The stock–bond correlation flipped from about −0.5 (2012) to about +0.5 (recent years), so the bond hedge that worked in 2008 and 2020 failed in 2022.
- **Returns are strongly fat-tailed:** excess kurtosis of 6.2, and 16 days beyond 5σ, where a normal distribution predicts roughly one every 7,000 years.

---

## Key charts

**VaR backtest: breaches cluster in crises**
![Backtest breaches](reports/figures/backtest_breaches.png)

**Crises: models react after the damage**
![Crisis backtests](reports/figures/backtest_crises.png)

**Stress tests vs VaR**
![Stress tests](reports/figures/stress_tests.png)

**Share of capital vs share of risk**
![Risk attribution](reports/figures/risk_attribution.png)

---

## Model comparison (99% one-day VaR, 2008–2026)

| Model | Breaches (exp. 49) | Kupiec | Independence | Cond. coverage | Green / Amber / Red years | Avg VaR | Peak VaR |
|---|---|---|---|---|---|---|---|
| Historical (250d) | 88 | ✗ | ✗ | ✗ | 11 / 7 / 2 | £20,281 | £44,759 |
| Normal (250d) | 94 | ✗ | ✗ | ✗ | 12 / 5 / 3 | £18,894 | £34,216 |
| MC Student-t | 71 | ✗ | ✗ | ✗ | 15 / 4 / 1 | £20,300 | £38,647 |
| EWMA (λ = 0.94) | 77 | ✗ | ✓ | ✗ | 14 / 5 / 1 | £18,580 | £79,247 |
| **EWMA FHS** | **50** | **✓** | **✓** | **✓** | **17 / 3 / 0** | **£20,690** | **£99,675** |
| GARCH(1,1)-t | 54 | ✓ | ✗ | ✓ | 16 / 4 / 0 | £20,200 | £86,016 |

**Recommendation:** EWMA FHS as the primary model, with GARCH-t as a challenger. Both put their caution in the right place rather than being more conservative on average (all models average about £19–21k). The cost is procyclicality: EWMA FHS VaR rose about six-fold during Covid.

---

## Methods

| Area | What's included |
|---|---|
| Data | Daily adjusted prices (Yahoo Finance), Jan 2007 – Nov 2026. US assets converted to GBP, BP converted from pence, one-market holidays forward-filled (max 3 days) |
| Returns & statistics | Log returns, exact portfolio returns via simple returns, annualised return and volatility, rolling volatility and correlations, drawdowns, skewness, kurtosis, Jarque–Bera |
| VaR & ES | Historical, parametric (normal), Monte Carlo (multivariate normal via Cholesky, and Student-t), square-root-of-time scaling |
| Backtesting | Rolling out-of-sample forecasts (no look-ahead), Kupiec unconditional coverage, Christoffersen independence and conditional coverage, Basel traffic light, crisis analysis |
| Volatility models | EWMA (RiskMetrics), GARCH(1,1) with Student-t errors (α = 0.072, β = 0.905, half-life 29 days), filtered historical simulation |
| Stress testing | GFC 2008, Covid 2020 and 2022 replayed on today's weights with the FX effect separated; four hypothetical scenarios including currency shocks |
| Risk attribution | Marginal, component and standalone VaR (Euler allocation), diversification benefit |
| Quantum (experimental) | 5-qubit discretised loss distribution, comparator oracle, Iterative Amplitude Estimation (Qiskit), VaR by bisection, cost vs precision against Monte Carlo |

---

## Quantum VaR extension

The portfolio's loss distribution was discretised into 32 bins and loaded into 5 qubits. Iterative amplitude estimation with bisection found a 99% VaR of **£20,232**, matching the classical result on the same grid. On a noiseless simulator, amplitude estimation reached a given precision far more cheaply than Monte Carlo: at about 10,000 oracle queries its confidence interval was about 18× narrower, and matching it would take roughly 3 million Monte Carlo samples.

![Quantum vs Monte Carlo](reports/figures/quantum_vs_mc.png)

**This demonstrates the theoretical quadratic speed-up, not a practical advantage.** The circuit sees only total portfolio loss, 32 bins limit precision to about £2,600, the exact answer for 32 bins is trivial to compute classically, and real hardware noise is not modelled.

---

## Project structure

```
portfolio-risk-engine/
├── app/app.py          Streamlit dashboard
├── src/
│   ├── data.py         download, cleaning, GBP conversion
│   ├── returns.py      returns, statistics, drawdowns, tail analysis
│   ├── var.py          historical, parametric and Monte Carlo VaR/ES
│   ├── backtest.py     rolling forecasts, Kupiec, Christoffersen, traffic light
│   ├── volatility.py   EWMA, GARCH, filtered historical simulation
│   ├── stress.py       stress tests and risk attribution
│   └── quantum.py      quantum amplitude estimation VaR
├── notebooks/          analysis notebooks, one per stage
├── data/clean/         cleaned prices and saved results
└── reports/            figures, result tables and the risk report
```

---

## How to run

```bash
git clone https://github.com/James111Garcia/portfolio-risk-engine.git
cd portfolio-risk-engine
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py
```

For the notebooks, install the full set with `pip install -r requirements-dev.txt`. The quantum notebook also needs `pip install qiskit qiskit-algorithms`.

---

## Limitations

- Fixed weights with daily rebalancing; no transaction costs.
- Free Yahoo Finance data. Some UK ETFs lacked pre-2009 history, so US-listed proxies were used (EWU for UK equities, US Treasuries in place of gilts).
- Returns are in GBP, so asset and currency moves are combined, which raises correlations between US assets. London and New York close at different times.
- The square-root-of-time rule assumes independent days with constant volatility.
- Stress scenarios are judgments, not forecasts.
- The dashboard recomputes the fast models live. MC Student-t and GARCH-t results are precomputed for the default portfolio.

---

*Built as a personal project to learn market risk measurement and model validation.*