from pathlib import Path

import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Project root = the folder above src/, so paths work from notebooks,
# scripts and the Streamlit app alike.
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "prices_raw.csv"
CLEAN_PATH = ROOT / "data" / "clean" / "prices_clean_gbp.csv"

# Portfolio: ticker -> weight (must sum to 1.0)
PORTFOLIO = {
    "EWU":  0.20,   # UK equities (US-listed, USD)
    "SPY":  0.20,   # US equities
    "IEF":  0.15,   # US 7-10y Treasuries
    "TLT":  0.15,   # US 20y+ Treasuries
    "GLD":  0.10,   # Gold
    "BP.L": 0.075,  # BP (London, quoted in pence)
    "NVDA": 0.075,  # Nvidia
    "IBM":  0.05,   # IBM (quantum proxy)
}

FX_TICKER = "GBPUSD=X"   # dollars per pound
PENCE_COLS = ["BP.L"]    # quoted in pence on Yahoo
GBP_COLS = ["BP.L"]      # already in pounds once pence are fixed

START = "2007-01-01"
END = "2026-12-01"       # exclusive: data runs to the last trading day of Nov 2026
FFILL_LIMIT = 3          # max consecutive days to forward-fill (covers normal holidays)


# ---------------------------------------------------------------------------
# Download and load
# ---------------------------------------------------------------------------

def download_prices(tickers, start=START, end=END, path=RAW_PATH):
    """
    Download daily adjusted close prices for a list of tickers.

    Saves the untouched result to `path` (if given) and returns it.
    `end` is exclusive, as in yfinance.
    """
    raw = yf.download(list(tickers), start=start, end=end,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("yfinance returned no data - check tickers or try again.")

    prices = raw["Close"]

    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"No data downloaded for: {missing}")

    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path)

    return prices


def load_prices(path):
    """Load a saved price CSV with dates parsed as the index."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_prices(raw, fx_col=FX_TICKER, pence_cols=PENCE_COLS,
                 gbp_cols=GBP_COLS, ffill_limit=FFILL_LIMIT):
    """
    Turn raw Yahoo prices into a clean, aligned, GBP-denominated table.

    Steps:
      1. Convert pence-quoted columns to pounds.
      2. Drop days when no asset traded (e.g. 1 Jan, where only FX has a value).
      3. Forward-fill one-market holidays, up to `ffill_limit` days in a row.
      4. Trim the start so every series has begun.
      5. Fail loudly if gaps remain (they suggest a data problem, not a holiday).
      6. Convert USD prices to GBP by dividing by GBPUSD on the same day.

    The FX column is kept so currency effects can be analysed later.
    It is NOT a holding - exclude it when computing portfolio returns.
    """
    df = raw.copy()  # never modify the caller's data

    # 1. Pence -> pounds
    for col in pence_cols:
        df[col] = df[col] / 100

    asset_cols = [c for c in df.columns if c != fx_col]

    # 2. Drop days when no asset traded
    df = df.dropna(how="all", subset=asset_cols)

    # 3. Forward-fill short gaps (one market shut, the other open)
    df = df.ffill(limit=ffill_limit)

    # 4. Start once every series has data
    start = df.apply(lambda col: col.first_valid_index()).max()
    df = df.loc[start:]

    # 5. Any remaining gap is longer than a normal holiday - investigate it
    if df.isna().any().any():
        bad = df[df.isna().any(axis=1)]
        raise ValueError(
            f"{len(bad)} rows still have gaps longer than {ffill_limit} days. "
            f"First few dates: {list(bad.index[:5].date)}"
        )

    # 6. USD -> GBP (GBPUSD = dollars per pound, so divide)
    usd_cols = [c for c in asset_cols if c not in gbp_cols]
    df[usd_cols] = df[usd_cols].div(df[fx_col], axis=0)

    return df


# ---------------------------------------------------------------------------
# Data quality checks
# ---------------------------------------------------------------------------

def check_prices(prices, fx_col=FX_TICKER, jump_threshold=0.25):
    """
    Basic sanity checks on a clean price table.

    Raises if any price is zero or negative.
    Returns a table of one-day moves larger than `jump_threshold`
    (e.g. 0.25 = 25%) so they can be checked by hand - big moves are
    often real (crashes, earnings), but should be confirmed, not assumed.
    """
    asset_cols = [c for c in prices.columns if c != fx_col]

    if (prices[asset_cols] <= 0).any().any():
        bad_cols = prices[asset_cols].columns[(prices[asset_cols] <= 0).any()].tolist()
        raise ValueError(f"Zero or negative prices found in: {bad_cols}")

    moves = prices[asset_cols].pct_change()
    big = moves.where(moves.abs() > jump_threshold).stack().dropna()
    big = big.rename("one_day_move").reset_index()
    big.columns = ["date", "ticker", "one_day_move"]
    return big.sort_values("one_day_move", key=abs, ascending=False)


# ---------------------------------------------------------------------------
# One-call pipeline
# ---------------------------------------------------------------------------

def build_clean_dataset(portfolio=PORTFOLIO, start=START, end=END,
                        raw_path=RAW_PATH, clean_path=CLEAN_PATH):
    """
    Download, clean, check and save the full dataset in one call.
    Returns the clean GBP price table.
    """
    tickers = list(portfolio.keys()) + [FX_TICKER]

    raw = download_prices(tickers, start=start, end=end, path=raw_path)
    clean = clean_prices(raw)

    big_moves = check_prices(clean)
    if not big_moves.empty:
        print(f"{len(big_moves)} one-day moves above 25% - review with check_prices():")
        print(big_moves.head(10).to_string(index=False))

    Path(clean_path).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(clean_path)

    print(f"Saved {len(clean)} rows, {clean.index.min().date()} to "
          f"{clean.index.max().date()}, to {clean_path}")
    return clean


if __name__ == "__main__":
    # Lets you rebuild the data from the command line:
    #   python -m src.data
    build_clean_dataset()