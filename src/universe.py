"""
Phase A: "Poor Man's Point-in-Time" Universe Matrix

Builds a boolean DataFrame of S&P 500 membership over time by scraping
Wikipedia for the current constituent list and historical changes, then
reverse-engineering the timeline via a backward walk from today.
"""

import logging
import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
UNIVERSE_PATH = Path("data/sp500_universe_matrix.parquet")
MAX_RETRIES = 3


def _clean_ticker(raw: str) -> str:
    """Normalize ticker symbol: BRK.B -> BRK-B, strip whitespace, uppercase."""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip().upper()
    cleaned = cleaned.replace(".", "-")
    return cleaned


def _fetch_wiki_html() -> str:
    """Fetch Wikipedia page HTML with retry logic."""
    session = requests.Session()
    session.headers.update({"User-Agent": "SP500QuantEngine/1.0"})

    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(WIKI_URL, timeout=30)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** (attempt + 1)
                logger.warning("Wiki fetch attempt %d failed: %s. Retrying in %ds.", attempt + 1, e, wait)
                time.sleep(wait)
            else:
                raise RuntimeError(f"Failed to fetch Wikipedia page after {MAX_RETRIES} attempts: {e}") from e


def scrape_current_constituents(html: str | None = None) -> list[str]:
    """
    Scrape the current S&P 500 constituents table from Wikipedia.
    Returns a sorted list of cleaned ticker symbols.
    """
    if html is None:
        html = _fetch_wiki_html()

    tables = pd.read_html(StringIO(html), header=0)

    # The first table with a 'Symbol' column is the current constituents
    current_df = None
    for tbl in tables:
        if "Symbol" in tbl.columns:
            current_df = tbl
            break

    if current_df is None:
        raise RuntimeError("Could not find current constituents table (no 'Symbol' column found)")

    tickers = [_clean_ticker(s) for s in current_df["Symbol"].dropna().tolist()]
    tickers = [t for t in tickers if t and re.match(r"^[A-Z]{1,5}(-[A-Z])?$", t)]

    logger.info("Scraped %d current S&P 500 constituents.", len(tickers))
    return sorted(set(tickers))


def scrape_historical_changes(html: str | None = None) -> pd.DataFrame:
    """
    Scrape the historical changes table from Wikipedia.
    Returns DataFrame with columns: ['date', 'added', 'removed'].
    Each row is one change event with cleaned ticker symbols.
    """
    if html is None:
        html = _fetch_wiki_html()

    tables = pd.read_html(StringIO(html), header=0)

    # The changes table typically has a 'Date' column and 'Added' / 'Removed' references
    changes_df = None
    for tbl in tables:
        cols_lower = [str(c).lower() for c in tbl.columns]
        if "date" in cols_lower and any("added" in c or "ticker" in c for c in cols_lower):
            # Skip the first table (current constituents) if it also matches
            if "symbol" in cols_lower and "security" in cols_lower:
                continue
            changes_df = tbl
            break

    if changes_df is None:
        # Fallback: try the second table on the page
        if len(tables) >= 2:
            changes_df = tables[1]
            logger.warning("Using fallback: second table on Wikipedia page as changes table.")
        else:
            raise RuntimeError("Could not find historical changes table on Wikipedia page")

    # Flatten multi-level column headers if present
    if isinstance(changes_df.columns, pd.MultiIndex):
        changes_df.columns = ["_".join(str(c) for c in col).strip("_") for col in changes_df.columns]

    # Identify the date, added, and removed columns
    col_map = {}
    for col in changes_df.columns:
        col_l = str(col).lower()
        if "date" in col_l and "date" not in col_map:
            col_map["date"] = col
        elif ("added" in col_l and "ticker" in col_l) or ("added" in col_l and "symbol" in col_l):
            col_map["added"] = col
        elif ("removed" in col_l and "ticker" in col_l) or ("removed" in col_l and "symbol" in col_l):
            col_map["removed"] = col

    # If we couldn't find ticker-specific columns, try broader matching
    if "added" not in col_map or "removed" not in col_map:
        for col in changes_df.columns:
            col_l = str(col).lower()
            if "added" in col_l and "added" not in col_map:
                col_map["added"] = col
            elif "removed" in col_l and "removed" not in col_map:
                col_map["removed"] = col

    if "date" not in col_map:
        raise RuntimeError(f"Could not identify 'Date' column. Available columns: {list(changes_df.columns)}")

    # Extract and clean
    records = []
    for _, row in changes_df.iterrows():
        date_raw = str(row.get(col_map["date"], ""))
        date_parsed = pd.to_datetime(date_raw, errors="coerce")
        if pd.isna(date_parsed):
            continue

        added_raw = str(row.get(col_map.get("added", ""), "")) if "added" in col_map else ""
        removed_raw = str(row.get(col_map.get("removed", ""), "")) if "removed" in col_map else ""

        # Handle multiple tickers in one cell (separated by 'and', ',', or newlines)
        added_tickers = _parse_ticker_cell(added_raw)
        removed_tickers = _parse_ticker_cell(removed_raw)

        # Create one record per added/removed pair, or individual records
        max_len = max(len(added_tickers), len(removed_tickers), 1)
        for i in range(max_len):
            added = added_tickers[i] if i < len(added_tickers) else ""
            removed = removed_tickers[i] if i < len(removed_tickers) else ""
            if added or removed:
                records.append({"date": date_parsed, "added": added, "removed": removed})

    result = pd.DataFrame(records)
    logger.info("Parsed %d historical change events.", len(result))
    return result


def _parse_ticker_cell(cell: str) -> list[str]:
    """Parse a cell that may contain multiple tickers separated by various delimiters."""
    if not cell or cell.lower() in ("nan", "none", ""):
        return []

    # Split on common delimiters
    parts = re.split(r"[,;&\n]+|\band\b", cell)
    tickers = []
    for part in parts:
        cleaned = _clean_ticker(part)
        if cleaned and re.match(r"^[A-Z]{1,5}(-[A-Z])?$", cleaned):
            tickers.append(cleaned)
    return tickers


def _build_membership_matrix(
    current_tickers: list[str],
    changes: pd.DataFrame,
    start_date: str,
) -> pd.DataFrame:
    """
    Build the point-in-time membership boolean matrix via backward walk.

    Algorithm:
    1. Generate business day index from start_date to today.
    2. Collect all tickers ever mentioned (current + added + removed).
    3. Initialize: current members = True everywhere, others = False.
    4. Walk through change events (sorted by date descending):
       - 'added' ticker: set False for all dates BEFORE the add date
       - 'removed' ticker: set True for all dates BEFORE the remove date
    """
    today = pd.Timestamp.today().normalize()
    start = pd.Timestamp(start_date)
    trading_days = pd.bdate_range(start, today)

    # Collect all unique tickers
    all_added = set(changes["added"].dropna().unique()) - {""}
    all_removed = set(changes["removed"].dropna().unique()) - {""}
    all_tickers = sorted(set(current_tickers) | all_added | all_removed)

    logger.info("Building universe matrix: %d trading days, %d unique tickers.", len(trading_days), len(all_tickers))

    # Initialize matrix: current members True, everything else False
    current_set = set(current_tickers)
    matrix = pd.DataFrame(False, index=trading_days, columns=all_tickers)
    for ticker in current_tickers:
        matrix[ticker] = True

    # Sort changes by date descending for backward walk
    changes_sorted = changes.sort_values("date", ascending=False).reset_index(drop=True)

    for _, event in changes_sorted.iterrows():
        event_date = pd.Timestamp(event["date"]).normalize()
        added = event.get("added", "")
        removed = event.get("removed", "")

        if event_date < start:
            continue

        # If a ticker was ADDED on this date, it was NOT in the index before
        if added and added in matrix.columns:
            mask = matrix.index < event_date
            matrix.loc[mask, added] = False

        # If a ticker was REMOVED on this date, it WAS in the index before
        if removed and removed in matrix.columns:
            mask_before = matrix.index < event_date
            matrix.loc[mask_before, removed] = True
            # Also ensure it's False from removal date onward (unless re-added later)
            # Only set False if not a current member
            if removed not in current_set:
                mask_after = matrix.index >= event_date
                matrix.loc[mask_after, removed] = False

    # Drop tickers that are never True in any row (dead columns)
    active_ever = matrix.any(axis=0)
    matrix = matrix.loc[:, active_ever]

    logger.info(
        "Universe matrix built. Shape: %s. Active tickers on last day: %d.",
        matrix.shape,
        matrix.iloc[-1].sum(),
    )
    return matrix


def build_universe(start_date: str = "2018-01-01") -> pd.DataFrame:
    """
    Full pipeline: scrape Wikipedia, build membership matrix, save to parquet.
    Returns the boolean membership DataFrame.
    """
    html = _fetch_wiki_html()
    current_tickers = scrape_current_constituents(html)
    changes = scrape_historical_changes(html)
    matrix = _build_membership_matrix(current_tickers, changes, start_date)

    UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(UNIVERSE_PATH, engine="pyarrow")
    logger.info("Universe matrix saved to %s.", UNIVERSE_PATH)
    return matrix


def load_universe() -> pd.DataFrame:
    """Load cached universe matrix from parquet, or build from scratch if missing."""
    if UNIVERSE_PATH.exists():
        logger.info("Loading cached universe matrix from %s.", UNIVERSE_PATH)
        matrix = pd.read_parquet(UNIVERSE_PATH, engine="pyarrow")
        matrix.index = pd.to_datetime(matrix.index)
        return matrix
    else:
        logger.info("No cached universe found. Building from scratch.")
        return build_universe()
