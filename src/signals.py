"""
Phase C: Signal Construction (Quality-Momentum)

Computes cross-sectional Quality-Momentum composite scores and selects
the top 50 tickers at each rebalance date.
"""

import logging

import numpy as np
import pandas as pd

from src.data_lake import filter_eligible_tickers

logger = logging.getLogger(__name__)

MOM_LOOKBACK = 126    # ~6 months of trading days
MOM_SKIP = 21         # ~1 month skip (avoid short-term mean reversion)
QUALITY_LOOKBACK = 252  # 12 months
TOP_N = 50
MOM_WEIGHT = 0.6
DEF_WEIGHT = 0.4


def compute_rebalance_calendar(
    start_date: str,
    end_date: str,
) -> list[pd.Timestamp]:
    """
    Generate rebalance dates: the 7th valid trading day of each month.

    Parameters:
        start_date: calendar start (inclusive)
        end_date: calendar end (inclusive)

    Returns:
        Sorted list of rebalance Timestamps.
    """
    trading_days = pd.bdate_range(start_date, end_date)
    grouped = trading_days.to_series().groupby([trading_days.year, trading_days.month])

    rebalance_dates = []
    for (year, month), group in grouped:
        if len(group) >= 7:
            rebalance_dates.append(group.iloc[6])  # 0-indexed: 7th day = index 6

    logger.info("Generated %d rebalance dates from %s to %s.", len(rebalance_dates), start_date, end_date)
    return rebalance_dates


def _momentum_return(
    prices: pd.DataFrame,
    date: pd.Timestamp,
    tickers: list[str],
) -> pd.Series:
    """
    6-month cumulative return, skipping the most recent 1 month.

    The skip avoids short-term mean reversion effects.
    """
    date_idx = prices.index.get_indexer([date], method="ffill")[0]

    # End of momentum window: skip most recent MOM_SKIP days
    end_idx = date_idx - MOM_SKIP
    # Start of momentum window: MOM_LOOKBACK days before end
    start_idx = end_idx - MOM_LOOKBACK

    if start_idx < 0 or end_idx < 0:
        return pd.Series(dtype=float)

    end_prices = prices.iloc[end_idx][tickers]
    start_prices = prices.iloc[start_idx][tickers]

    # Cumulative return
    mom = (end_prices / start_prices) - 1.0

    # Drop any inf or NaN
    mom = mom.replace([np.inf, -np.inf], np.nan).dropna()
    return mom


def _downside_capture_ratio(
    prices: pd.DataFrame,
    spy_prices: pd.Series,
    date: pd.Timestamp,
    tickers: list[str],
) -> pd.Series:
    """
    12-month Downside Capture Ratio against SPY.

    DCR = mean(stock_return on SPY down days) / mean(SPY_return on SPY down days)
    A ratio < 1 means the stock is defensive (falls less than SPY on down days).
    """
    date_idx = prices.index.get_indexer([date], method="ffill")[0]
    start_idx = date_idx - QUALITY_LOOKBACK

    if start_idx < 0:
        return pd.Series(dtype=float)

    # Daily returns for the trailing window
    window_prices = prices.iloc[start_idx : date_idx + 1][tickers]
    stock_returns = window_prices.pct_change().iloc[1:]  # drop first NaN row

    # SPY returns for same window
    spy_window = spy_prices.iloc[start_idx : date_idx + 1]
    spy_returns = spy_window.pct_change().iloc[1:]

    # Align indices
    common_idx = stock_returns.index.intersection(spy_returns.index)
    stock_returns = stock_returns.loc[common_idx]
    spy_returns = spy_returns.loc[common_idx]

    # Identify SPY down days
    down_mask = spy_returns < 0

    if down_mask.sum() == 0:
        # No down days (extremely unlikely) — return neutral ratio
        return pd.Series(1.0, index=tickers)

    spy_down_mean = spy_returns[down_mask].mean()
    if spy_down_mean == 0:
        return pd.Series(1.0, index=tickers)

    # Stock returns on SPY down days
    stock_down_returns = stock_returns.loc[down_mask]
    stock_down_mean = stock_down_returns.mean()

    dcr = stock_down_mean / spy_down_mean

    # Drop any inf or NaN
    dcr = dcr.replace([np.inf, -np.inf], np.nan).dropna()
    return dcr


def _cross_sectional_zscore(series: pd.Series) -> pd.Series:
    """Standardize a Series to zero mean, unit variance."""
    mu = series.mean()
    sigma = series.std()
    if sigma < 1e-8:
        return pd.Series(0.0, index=series.index)
    return (series - mu) / sigma


def _composite_score(z_mom: pd.Series, z_def: pd.Series) -> pd.Series:
    """
    Blend momentum and defense z-scores.
    Subtract defense because lower downside capture is better.
    """
    return MOM_WEIGHT * z_mom - DEF_WEIGHT * z_def


def generate_signals(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    spy_prices: pd.Series,
) -> pd.DataFrame:
    """
    Compute composite Quality-Momentum scores for a single rebalance date.

    Returns DataFrame with columns:
    ['ticker', 'mom_return', 'z_mom', 'downside_capture', 'z_def', 'composite']
    Sorted by composite descending, limited to top TOP_N rows.
    """
    # Filter eligible tickers (active in universe + no NaN in lookback)
    eligible = filter_eligible_tickers(prices, universe, rebalance_date)

    if len(eligible) < TOP_N:
        logger.warning(
            "Only %d eligible tickers on %s (need %d). Using all available.",
            len(eligible),
            rebalance_date.strftime("%Y-%m-%d"),
            TOP_N,
        )

    if len(eligible) == 0:
        logger.error("No eligible tickers on %s. Returning empty signals.", rebalance_date.strftime("%Y-%m-%d"))
        return pd.DataFrame(columns=["ticker", "mom_return", "z_mom", "downside_capture", "z_def", "composite"])

    # Compute momentum
    mom = _momentum_return(prices, rebalance_date, eligible)

    # Compute downside capture ratio
    dcr = _downside_capture_ratio(prices, spy_prices, rebalance_date, eligible)

    # Intersect: only tickers with both signals
    common = mom.index.intersection(dcr.index)
    if len(common) == 0:
        logger.error("No tickers with both momentum and DCR on %s.", rebalance_date.strftime("%Y-%m-%d"))
        return pd.DataFrame(columns=["ticker", "mom_return", "z_mom", "downside_capture", "z_def", "composite"])

    mom = mom.loc[common]
    dcr = dcr.loc[common]

    # Z-scores
    z_mom = _cross_sectional_zscore(mom)
    z_def = _cross_sectional_zscore(dcr)

    # Composite
    composite = _composite_score(z_mom, z_def)

    # Build results DataFrame
    result = pd.DataFrame({
        "ticker": common,
        "mom_return": mom.values,
        "z_mom": z_mom.values,
        "downside_capture": dcr.values,
        "z_def": z_def.values,
        "composite": composite.values,
    })

    # Select top N
    result = result.sort_values("composite", ascending=False).head(TOP_N).reset_index(drop=True)

    logger.info(
        "Signals for %s: %d eligible, %d scored, top %d selected. Best: %s (%.3f), Worst: %s (%.3f).",
        rebalance_date.strftime("%Y-%m-%d"),
        len(eligible),
        len(common),
        len(result),
        result.iloc[0]["ticker"],
        result.iloc[0]["composite"],
        result.iloc[-1]["ticker"],
        result.iloc[-1]["composite"],
    )

    return result
