"""
Phase B: Local Data Lake & Missing Data Handling

Downloads Adj Close history for all tickers via yfinance, caches to parquet,
and implements strict NaN discard logic for cross-sectional slices.
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

PRICING_PATH = Path("data/sp500_pricing.parquet")
CHUNK_SIZE = 50
MAX_RETRIES = 3


def _download_batch(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted close prices for a batch of tickers via yf.download().
    Returns DataFrame with index=dates, columns=tickers.
    """
    for attempt in range(MAX_RETRIES):
        try:
            data = yf.download(
                tickers,
                start=start,
                end=end,
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if data.empty:
                logger.warning("Empty data returned for batch: %s", tickers[:5])
                return pd.DataFrame()

            # yfinance 1.2+ always returns MultiIndex columns (Price, Ticker)
            if isinstance(data.columns, pd.MultiIndex):
                level_vals = data.columns.get_level_values(0).unique().tolist()
                if "Close" in level_vals:
                    prices = data["Close"].copy()
                else:
                    # Fallback: take first price level
                    prices = data.iloc[:, :len(tickers)].copy()

                # Flatten any remaining MultiIndex
                if isinstance(prices.columns, pd.MultiIndex):
                    prices.columns = prices.columns.get_level_values(-1)
            else:
                # Shouldn't happen in yfinance 1.2+ but handle gracefully
                if "Close" in data.columns:
                    prices = data[["Close"]]
                    prices.columns = tickers[:1]
                else:
                    prices = data

            return prices

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** (attempt + 1)
                logger.warning("Download attempt %d failed: %s. Retrying in %ds.", attempt + 1, e, wait)
                time.sleep(wait)
            else:
                logger.error("Download failed after %d attempts for batch: %s", MAX_RETRIES, tickers[:5])
                return pd.DataFrame()


def _download_all(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download prices for all tickers in batches, with rate limiting.
    Returns combined DataFrame with index=dates, columns=tickers.
    """
    all_frames = []
    total_batches = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for i in range(0, len(tickers), CHUNK_SIZE):
        batch = tickers[i : i + CHUNK_SIZE]
        batch_num = i // CHUNK_SIZE + 1
        logger.info("Downloading batch %d/%d (%d tickers)...", batch_num, total_batches, len(batch))

        df = _download_batch(batch, start, end)
        if not df.empty:
            all_frames.append(df)

        # Rate limit between batches
        if batch_num < total_batches:
            time.sleep(1)

    if not all_frames:
        raise RuntimeError("No price data downloaded for any ticker.")

    combined = pd.concat(all_frames, axis=1)

    # Remove duplicate columns (same ticker in multiple batches)
    combined = combined.loc[:, ~combined.columns.duplicated()]

    logger.info("Downloaded prices for %d tickers, %d trading days.", combined.shape[1], combined.shape[0])
    return combined


def refresh_prices(universe: pd.DataFrame) -> pd.DataFrame:
    """
    Master function: load cached prices, download delta, merge, clean, and save.

    Parameters:
        universe: boolean DataFrame (index=dates, columns=tickers) from universe.py

    Returns:
        DataFrame of adjusted close prices (index=dates, columns=tickers).
    """
    all_tickers = universe.columns.tolist()
    start_date = universe.index.min().strftime("%Y-%m-%d")
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

    if PRICING_PATH.exists():
        logger.info("Loading cached prices from %s.", PRICING_PATH)
        cached = pd.read_parquet(PRICING_PATH, engine="pyarrow")
        cached.index = pd.to_datetime(cached.index)

        last_cached = cached.index.max()
        delta_start = (last_cached + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")

        # Check if we need new tickers not in cache
        missing_tickers = [t for t in all_tickers if t not in cached.columns]
        need_delta = pd.Timestamp(delta_start) < pd.Timestamp(end_date)

        if not need_delta and not missing_tickers:
            logger.info("Cache is up to date. No download needed.")
            return cached

        if need_delta:
            logger.info("Fetching delta prices from %s to %s.", delta_start, end_date)
            delta = _download_all(all_tickers, delta_start, end_date)
            # Merge: concat and drop duplicates
            prices = pd.concat([cached, delta]).sort_index()
            prices = prices[~prices.index.duplicated(keep="last")]
        else:
            prices = cached

        if missing_tickers:
            logger.info("Fetching full history for %d new tickers.", len(missing_tickers))
            new_data = _download_all(missing_tickers, start_date, end_date)
            prices = pd.concat([prices, new_data], axis=1)
            prices = prices.loc[:, ~prices.columns.duplicated()]
    else:
        logger.info("No cache found. Downloading full price history for %d tickers.", len(all_tickers))
        prices = _download_all(all_tickers, start_date, end_date)

    # Forward-fill with limit of 3 (patch minor holidays/glitches)
    prices = prices.ffill(limit=3)

    # Save to parquet
    PRICING_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICING_PATH, engine="pyarrow")
    logger.info("Prices saved to %s. Shape: %s.", PRICING_PATH, prices.shape)

    return prices


def filter_eligible_tickers(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    date: pd.Timestamp,
    lookback: int = 252,
) -> list[str]:
    """
    Strict discard rule: return tickers that are (a) active in the universe
    on this date and (b) have no NaN in the trailing lookback window.

    Parameters:
        prices: full price DataFrame
        universe: boolean membership DataFrame
        date: the evaluation date
        lookback: number of trailing trading days to check

    Returns:
        Sorted list of eligible ticker symbols.
    """
    # Get tickers active in universe on this date
    if date not in universe.index:
        # Find nearest prior date
        valid_dates = universe.index[universe.index <= date]
        if valid_dates.empty:
            return []
        date_lookup = valid_dates[-1]
    else:
        date_lookup = date

    active_tickers = universe.columns[universe.loc[date_lookup]].tolist()

    # Filter to tickers present in price data
    available = [t for t in active_tickers if t in prices.columns]

    # Check lookback window for NaN
    date_loc = prices.index.get_indexer([date], method="ffill")[0]
    start_loc = max(0, date_loc - lookback)
    window = prices.iloc[start_loc : date_loc + 1][available]

    # Tickers with any NaN in the window are disqualified
    has_nan = window.isna().any()
    eligible = [t for t in available if not has_nan.get(t, True)]

    logger.debug(
        "Date %s: %d active, %d available in prices, %d eligible after NaN filter.",
        date.strftime("%Y-%m-%d"),
        len(active_tickers),
        len(available),
        len(eligible),
    )
    return sorted(eligible)


def load_prices() -> pd.DataFrame:
    """Load cached prices from parquet."""
    if not PRICING_PATH.exists():
        raise FileNotFoundError(f"No cached prices at {PRICING_PATH}. Run refresh_prices() first.")
    prices = pd.read_parquet(PRICING_PATH, engine="pyarrow")
    prices.index = pd.to_datetime(prices.index)
    return prices
