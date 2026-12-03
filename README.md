# Portfolio Risk Engine

A Python risk engine for a multi-asset portfolio (equities, bonds, gold), built to
measure, validate and stress-test market risk.

## Planned scope
- Historical, parametric and Monte Carlo Value at Risk and Expected Shortfall
- EWMA and GARCH(1,1) volatility models
- Backtesting with Kupiec, Christoffersen and Basel traffic-light tests
- Historical and hypothetical stress tests, plus risk attribution
- Interactive Streamlit dashboard
- (Optional) Quantum amplitude estimation for VaR

## Status
In progress: setup complete.

## Project structure
    data/        raw and cleaned price data
    src/         reusable Python modules
    notebooks/   exploration and charts
    reports/     figures and final write-up
    app/         Streamlit dashboard