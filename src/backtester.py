"""
Phase E & G: Vectorized Simulator and Analytics

Steps through the rebalance calendar, applies signal generation and
optimization at each date, builds a daily weights matrix, computes
portfolio returns with slippage, and generates a QuantStats HTML report.
"""

import logging

import numpy as np
import pandas as pd
import quantstats as qs

from src.config import get_active_config
from src.signals import compute_rebalance_calendar, generate_signals
from src.optimizer import optimize_weights

logger = logging.getLogger(__name__)


def _compute_turnover(
    new_weights: pd.Series,
    old_weights: pd.Series,
) -> float:
    """
    Compute portfolio turnover between two weight vectors.
    Turnover = sum(|w_new - w_old|) — full round-trip measure.
    Aligns indices (missing tickers treated as 0 weight).
    """
    all_tickers = new_weights.index.union(old_weights.index)
    nw = new_weights.reindex(all_tickers, fill_value=0.0)
    ow = old_weights.reindex(all_tickers, fill_value=0.0)
    return float(np.abs(nw - ow).sum())


def _build_weights_matrix(
    weights_history: dict[pd.Timestamp, pd.Series],
    all_dates: pd.DatetimeIndex,
    all_tickers: list[str],
) -> pd.DataFrame:
    """
    Convert sparse rebalance-date weights into a daily forward-filled matrix.

    Between rebalances, weights are held constant (drift approximation for
    monthly rebalancing).
    """
    matrix = pd.DataFrame(0.0, index=all_dates, columns=all_tickers)

    for date, weights in sorted(weights_history.items()):
        if date in matrix.index:
            for ticker, w in weights.items():
                if ticker in matrix.columns:
                    matrix.loc[date, ticker] = w

    # Forward-fill from each rebalance date
    matrix = matrix.replace(0.0, np.nan)

    # Set first rebalance row explicitly, then ffill
    first_rebal = min(weights_history.keys())
    first_weights = weights_history[first_rebal]
    for ticker, w in first_weights.items():
        if ticker in matrix.columns:
            matrix.loc[first_rebal, ticker] = w

    # For dates before first rebalance, keep as 0 (no position)
    matrix.loc[:first_rebal] = matrix.loc[:first_rebal].fillna(0.0)

    # Forward fill rebalance weights through to next rebalance
    rebal_dates = sorted(weights_history.keys())
    for i, rdate in enumerate(rebal_dates):
        weights = weights_history[rdate]
        # Set all tickers to 0 on this date first (handles exits)
        matrix.loc[rdate] = 0.0
        for ticker, w in weights.items():
            if ticker in matrix.columns:
                matrix.loc[rdate, ticker] = w

    # Now forward-fill from rebalance dates
    matrix = matrix.ffill()
    matrix = matrix.fillna(0.0)

    return matrix


def _apply_stop_loss(
    weights_matrix: pd.DataFrame,
    prices: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
    threshold_pct: float,
) -> tuple[pd.DataFrame, dict[pd.Timestamp, float]]:
    """
    Enforce a per-stock stop loss on a daily weights matrix.

    For each rebalance segment, each held ticker's entry price is the close
    on the rebalance date. If on any subsequent day within that segment the
    close drops to <= entry * (1 - threshold_pct), the ticker's weight is
    zeroed from that day forward until the next rebalance. The vacated
    weight rolls to cash (0% return) for the remainder of the segment.

    Returns (adjusted_matrix, stop_cost_by_date) where stop_cost_by_date maps
    the trigger date to the total weight exited on that day (used to apply
    one-way slippage).
    """
    if threshold_pct <= 0 or weights_matrix.empty:
        return weights_matrix, {}

    adjusted = weights_matrix.copy()
    stop_costs: dict[pd.Timestamp, float] = {}
    seg_bounds = list(rebalance_dates) + [adjusted.index[-1] + pd.Timedelta(days=1)]

    triggers = 0
    for i in range(len(rebalance_dates)):
        rdate = seg_bounds[i]
        next_rdate = seg_bounds[i + 1]
        if rdate not in adjusted.index:
            continue

        # Segment = strictly after rebalance, strictly before next rebalance.
        seg_index = adjusted.index[(adjusted.index > rdate) & (adjusted.index < next_rdate)]
        if len(seg_index) == 0:
            continue

        held = adjusted.loc[rdate]
        held = held[held > 0]
        if held.empty:
            continue

        tickers = [t for t in held.index if t in prices.columns]
        if not tickers:
            continue

        entry_prices = prices.loc[rdate, tickers]
        seg_prices = prices.loc[seg_index, tickers]
        drop_ratio = seg_prices.divide(entry_prices, axis=1)
        breach = drop_ratio <= (1.0 - threshold_pct)

        for ticker in tickers:
            breach_col = breach[ticker]
            if not breach_col.any():
                continue
            trigger_date = breach_col.idxmax()  # first True
            exited_weight = float(adjusted.loc[trigger_date, ticker])
            if exited_weight <= 0:
                continue
            # Zero the weight from the trigger day through the end of the segment.
            trigger_slice = adjusted.index[
                (adjusted.index >= trigger_date) & (adjusted.index < next_rdate)
            ]
            adjusted.loc[trigger_slice, ticker] = 0.0
            stop_costs[trigger_date] = stop_costs.get(trigger_date, 0.0) + exited_weight
            triggers += 1

    if triggers:
        logger.info("Stop loss triggered %d times (threshold=%.1f%%).", triggers, threshold_pct * 100)

    return adjusted, stop_costs


def run_backtest(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    spy_prices: pd.Series,
    start_date: str = "2019-01-01",
    end_date: str | None = None,
) -> dict:
    """
    Full backtest orchestrator.

    Returns dict with:
        - 'daily_returns': pd.Series of portfolio daily returns
        - 'equity_curve': pd.Series of cumulative portfolio value
        - 'spy_returns': pd.Series of SPY daily returns (benchmark)
        - 'weights_history': dict mapping rebalance dates to weight Series
        - 'turnover_history': dict mapping rebalance dates to turnover float
        - 'metadata': summary statistics dict
    """
    if end_date is None:
        end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

    cfg = get_active_config()
    slippage_bps = cfg.execution.slippage_bps
    initial_capital = cfg.execution.initial_capital
    stop_enabled = cfg.stop_loss.enabled
    stop_threshold = cfg.stop_loss.threshold_pct

    # Generate rebalance calendar
    rebalance_dates = compute_rebalance_calendar(start_date, end_date)

    if not rebalance_dates:
        raise ValueError(f"No rebalance dates generated between {start_date} and {end_date}.")

    # Trim prices and spy to our date range
    mask = (prices.index >= pd.Timestamp(start_date)) & (prices.index <= pd.Timestamp(end_date))
    bt_prices = prices.loc[mask]
    spy_mask = (spy_prices.index >= pd.Timestamp(start_date)) & (spy_prices.index <= pd.Timestamp(end_date))
    bt_spy = spy_prices.loc[spy_mask]

    weights_history = {}
    turnover_history = {}
    current_weights = None

    logger.info("Starting backtest: %s to %s, %d rebalance dates.", start_date, end_date, len(rebalance_dates))

    for i, rebal_date in enumerate(rebalance_dates):
        try:
            # Phase C: generate signals
            signals = generate_signals(prices, universe, rebal_date, spy_prices)

            if signals.empty:
                logger.warning("No signals on %s. Carrying forward previous weights.", rebal_date.strftime("%Y-%m-%d"))
                if current_weights is not None:
                    weights_history[rebal_date] = current_weights
                continue

            selected_tickers = signals["ticker"].tolist()

            # Phase D: optimize weights
            new_weights = optimize_weights(
                selected_tickers, prices, spy_prices, rebal_date, current_weights
            )

            if new_weights.empty:
                logger.warning("Empty weights on %s. Carrying forward.", rebal_date.strftime("%Y-%m-%d"))
                if current_weights is not None:
                    weights_history[rebal_date] = current_weights
                continue

            # Compute turnover
            if current_weights is not None:
                to = _compute_turnover(new_weights, current_weights)
            else:
                to = new_weights.sum()  # First rebalance: fully investing

            weights_history[rebal_date] = new_weights
            turnover_history[rebal_date] = to
            current_weights = new_weights

            logger.info(
                "Rebalance %d/%d on %s: %d positions, turnover=%.2f%%.",
                i + 1,
                len(rebalance_dates),
                rebal_date.strftime("%Y-%m-%d"),
                len(new_weights),
                to * 100,
            )

        except Exception as e:
            logger.error("Rebalance on %s failed: %s. Carrying forward.", rebal_date.strftime("%Y-%m-%d"), e)
            if current_weights is not None:
                weights_history[rebal_date] = current_weights

    if not weights_history:
        raise RuntimeError("No successful rebalances. Cannot produce backtest results.")

    # Build daily weights matrix
    all_tickers = sorted(set(t for w in weights_history.values() for t in w.index))
    wm = _build_weights_matrix(weights_history, bt_prices.index, all_tickers)

    # Apply per-stock stop loss (no-op if disabled)
    stop_costs: dict[pd.Timestamp, float] = {}
    if stop_enabled:
        active_rebals = [d for d in rebalance_dates if d in wm.index]
        wm, stop_costs = _apply_stop_loss(wm, bt_prices, active_rebals, stop_threshold)

    # Compute daily returns: shifted weights (trade at close, applied next day) * daily returns
    daily_asset_returns = bt_prices[all_tickers].pct_change().fillna(0.0)
    shifted_weights = wm.shift(1).fillna(0.0)

    portfolio_returns = (shifted_weights * daily_asset_returns).sum(axis=1)

    # Apply slippage on rebalance dates
    for rdate, to in turnover_history.items():
        if rdate in portfolio_returns.index:
            cost = to * slippage_bps / 10_000
            portfolio_returns.loc[rdate] -= cost

    # Apply one-way slippage on stop-loss forced exits
    for tdate, exited_weight in stop_costs.items():
        if tdate in portfolio_returns.index:
            portfolio_returns.loc[tdate] -= exited_weight * slippage_bps / 10_000

    # Equity curve
    equity_curve = initial_capital * (1 + portfolio_returns).cumprod()

    # SPY benchmark returns
    spy_daily_returns = bt_spy.pct_change().fillna(0.0)
    # Align to portfolio dates
    spy_daily_returns = spy_daily_returns.reindex(portfolio_returns.index, fill_value=0.0)

    metadata = {
        "start_date": start_date,
        "end_date": end_date,
        "num_rebalances": len(weights_history),
        "avg_turnover": np.mean(list(turnover_history.values())) if turnover_history else 0,
        "final_equity": equity_curve.iloc[-1] if len(equity_curve) > 0 else initial_capital,
        "total_return": (equity_curve.iloc[-1] / initial_capital - 1) * 100 if len(equity_curve) > 0 else 0,
        "stop_loss_triggers": len(stop_costs),
    }

    logger.info(
        "Backtest complete. %d rebalances, final equity=$%.2f, total return=%.2f%%.",
        metadata["num_rebalances"],
        metadata["final_equity"],
        metadata["total_return"],
    )

    return {
        "daily_returns": portfolio_returns,
        "equity_curve": equity_curve,
        "spy_returns": spy_daily_returns,
        "weights_history": weights_history,
        "turnover_history": turnover_history,
        "metadata": metadata,
    }


def generate_report(
    daily_returns: pd.Series,
    spy_returns: pd.Series,
    output_path: str = "backtest_report.html",
) -> None:
    """
    Generate a comprehensive QuantStats HTML tear sheet.

    Includes: Sharpe, Sortino, max drawdown, rolling volatility, and more.
    """
    # Ensure tz-naive DatetimeIndex (quantstats can choke on tz-aware)
    daily_returns.index = pd.to_datetime(daily_returns.index).tz_localize(None)
    spy_returns.index = pd.to_datetime(spy_returns.index).tz_localize(None)

    # Align indices
    common_idx = daily_returns.index.intersection(spy_returns.index)
    daily_returns = daily_returns.loc[common_idx]
    spy_returns = spy_returns.loc[common_idx]

    qs.reports.html(
        daily_returns,
        benchmark=spy_returns,
        title="S&P 500 Quality-Momentum MinVol Strategy",
        output=output_path,
        download_filename="backtest_report.html",
    )

    logger.info("Backtest report saved to %s.", output_path)
