"""
Phase F: Portfolio Mapping & Routing (Live Mode)

Maps target portfolio weights to integer share orders, performs pre-trade
risk checks against average daily volume, and generates execution CSVs.
"""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from src.data_lake import filter_eligible_tickers
from src.signals import compute_rebalance_calendar, generate_signals
from src.optimizer import optimize_weights

logger = logging.getLogger(__name__)

ORDERS_DIR = Path("data")
ADV_LOOKBACK = 20
MAX_TRADE_ADV_PCT = 0.05


def _load_env_config() -> dict:
    """Load AUM and broker constraints from .env file."""
    config = dotenv_values(".env")
    aum = float(config.get("AUM", 1_000_000))
    max_adv = float(config.get("MAX_SINGLE_TRADE_ADV_PCT", 0.05))
    broker = config.get("BROKER", "paper")

    logger.info("Live config: AUM=$%.2f, MAX_ADV_PCT=%.2f%%, BROKER=%s.", aum, max_adv * 100, broker)
    return {"aum": aum, "max_adv_pct": max_adv, "broker": broker}


def _greedy_share_allocation(
    target_weights: pd.Series,
    latest_prices: pd.Series,
    aum: float,
) -> pd.Series:
    """
    Convert dollar weights to integer shares using greedy rounding.
    Minimizes cash drag by allocating fractional residuals greedily.

    Algorithm:
    1. Compute fractional shares = (weight * AUM) / price
    2. Floor to integer shares
    3. Sort residuals descending
    4. Greedily add 1 share to highest-residual tickers while cash remains
    """
    target_notional = target_weights * aum
    fractional_shares = target_notional / latest_prices

    # Floor to integers
    floor_shares = np.floor(fractional_shares).astype(int)

    # Residuals (fractional parts, weighted by price for cash impact)
    residuals = fractional_shares - floor_shares

    # Remaining cash after floor allocation
    remaining_cash = aum - (floor_shares * latest_prices).sum()

    # Sort by residual descending — allocate extra shares to highest residual first
    sorted_residuals = residuals.sort_values(ascending=False)

    for ticker in sorted_residuals.index:
        price = latest_prices[ticker]
        if remaining_cash >= price:
            floor_shares[ticker] += 1
            remaining_cash -= price

    logger.info(
        "Share allocation: %d positions, $%.2f invested, $%.2f cash remaining (%.2f%% drag).",
        (floor_shares > 0).sum(),
        aum - remaining_cash,
        remaining_cash,
        remaining_cash / aum * 100,
    )

    return floor_shares


def _pretrade_risk_check(
    trade_deltas: pd.Series,
    latest_prices: pd.Series,
    volumes: pd.DataFrame,
    max_adv_pct: float,
) -> pd.DataFrame:
    """
    Flag trades where notional value exceeds max_adv_pct of 20-day ADV.

    Returns DataFrame with risk flags and suggested execution splits.
    """
    # Compute 20-day average daily volume (in shares)
    adv_20d = volumes.tail(ADV_LOOKBACK).mean()

    results = []
    for ticker in trade_deltas.index:
        delta = trade_deltas[ticker]
        if delta == 0:
            continue

        price = latest_prices.get(ticker, 0)
        adv = adv_20d.get(ticker, 0)
        trade_notional = abs(delta) * price
        adv_notional = adv * price

        if adv_notional > 0:
            trade_pct_adv = abs(delta) / adv
        else:
            trade_pct_adv = float("inf")

        flagged = trade_pct_adv > max_adv_pct
        execution_days = max(1, int(np.ceil(trade_pct_adv / max_adv_pct))) if flagged else 1

        results.append({
            "Ticker": ticker,
            "Trade_Delta": delta,
            "Trade_Notional": trade_notional,
            "ADV_20d": adv,
            "Trade_Pct_ADV": trade_pct_adv,
            "Risk_Flag": flagged,
            "Suggested_Days": execution_days,
        })

    df = pd.DataFrame(results)
    flagged_count = df["Risk_Flag"].sum() if not df.empty else 0
    if flagged_count > 0:
        logger.warning("%d trades flagged for exceeding %.1f%% of 20-day ADV.", flagged_count, max_adv_pct * 100)

    return df


def generate_orders(
    target_weights: pd.Series,
    latest_prices: pd.Series,
    volumes: pd.DataFrame,
    aum: float,
    current_positions: pd.DataFrame | None = None,
    max_adv_pct: float = MAX_TRADE_ADV_PCT,
) -> pd.DataFrame:
    """
    Generate execution orders from target weights.

    Parameters:
        target_weights: ticker -> weight (from optimizer)
        latest_prices: ticker -> latest price
        volumes: DataFrame of daily volume (index=dates, columns=tickers)
        aum: total account value
        current_positions: DataFrame with columns ['Ticker', 'Shares'] or None
        max_adv_pct: max trade as fraction of 20-day ADV

    Returns:
        DataFrame with columns: Ticker, Action, Current_Shares, Target_Shares,
        Trade_Delta, Latest_Price, Target_Notional, ADV_20d, Trade_Pct_ADV
    """
    # Align prices to target tickers
    tickers = target_weights.index.tolist()
    prices_aligned = latest_prices.reindex(tickers)

    # Drop tickers with missing prices
    valid = prices_aligned.dropna().index
    target_weights = target_weights.loc[valid]
    prices_aligned = prices_aligned.loc[valid]

    # Compute target integer shares
    target_shares = _greedy_share_allocation(target_weights, prices_aligned, aum)

    # Current positions
    if current_positions is not None and not current_positions.empty:
        current_map = current_positions.set_index("Ticker")["Shares"].to_dict()
    else:
        current_map = {}

    # Build order table
    all_tickers = sorted(set(target_shares.index) | set(current_map.keys()))
    adv_20d = volumes[volumes.columns.intersection(all_tickers)].tail(ADV_LOOKBACK).mean()

    orders = []
    for ticker in all_tickers:
        current = current_map.get(ticker, 0)
        target = target_shares.get(ticker, 0)
        delta = target - current
        price = prices_aligned.get(ticker, latest_prices.get(ticker, 0))
        adv = adv_20d.get(ticker, 0)

        if delta == 0:
            continue

        action = "BUY" if delta > 0 else "SELL"
        trade_pct_adv = abs(delta) / adv if adv > 0 else float("inf")

        orders.append({
            "Ticker": ticker,
            "Action": action,
            "Current_Shares": current,
            "Target_Shares": target,
            "Trade_Delta": delta,
            "Latest_Price": round(price, 2),
            "Target_Notional": round(target * price, 2),
            "ADV_20d": round(adv, 0),
            "Trade_Pct_ADV": round(trade_pct_adv, 4),
        })

    orders_df = pd.DataFrame(orders)

    if not orders_df.empty:
        # Risk check
        risk_df = _pretrade_risk_check(
            pd.Series({r["Ticker"]: r["Trade_Delta"] for r in orders}, dtype=float),
            prices_aligned.reindex([r["Ticker"] for r in orders]).fillna(0),
            volumes,
            max_adv_pct,
        )

        # Merge risk flags
        if not risk_df.empty:
            risk_flags = risk_df.set_index("Ticker")[["Risk_Flag", "Suggested_Days"]]
            orders_df = orders_df.set_index("Ticker").join(risk_flags).reset_index()

    # Save to CSV
    ORDERS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"execution_orders_{datetime.now().strftime('%Y_%m')}.csv"
    filepath = ORDERS_DIR / filename
    orders_df.to_csv(filepath, index=False)
    logger.info("Execution orders saved to %s (%d trades).", filepath, len(orders_df))

    return orders_df


def run_live_mode(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    spy_prices: pd.Series,
    volumes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    End-to-end live mode execution.

    1. Load .env config
    2. Find most recent rebalance date
    3. Generate signals and optimize weights
    4. Generate integer share orders
    5. Output CSV and print summary
    """
    config = _load_env_config()
    aum = config["aum"]
    max_adv_pct = config["max_adv_pct"]

    # Find most recent valid rebalance date
    today = pd.Timestamp.today().normalize()
    calendar = compute_rebalance_calendar(
        (today - pd.DateOffset(months=2)).strftime("%Y-%m-%d"),
        today.strftime("%Y-%m-%d"),
    )

    if not calendar:
        raise RuntimeError("No valid rebalance date found near today.")

    rebalance_date = calendar[-1]  # Most recent
    logger.info("Using rebalance date: %s.", rebalance_date.strftime("%Y-%m-%d"))

    # Generate signals
    signals = generate_signals(prices, universe, rebalance_date, spy_prices)
    if signals.empty:
        raise RuntimeError("No signals generated. Cannot produce orders.")

    # Optimize weights
    selected_tickers = signals["ticker"].tolist()
    weights = optimize_weights(selected_tickers, prices, spy_prices, rebalance_date)

    if weights.empty:
        raise RuntimeError("Optimizer returned empty weights.")

    # Latest prices
    latest_prices = prices.iloc[-1]

    # Volumes (download if not provided)
    if volumes is None:
        import yfinance as yf
        vol_data = yf.download(
            selected_tickers,
            start=(today - pd.DateOffset(months=1)).strftime("%Y-%m-%d"),
            end=today.strftime("%Y-%m-%d"),
            progress=False,
        )
        if isinstance(vol_data.columns, pd.MultiIndex):
            volumes = vol_data["Volume"] if "Volume" in vol_data.columns.get_level_values(0) else pd.DataFrame()
        else:
            volumes = vol_data[["Volume"]] if "Volume" in vol_data.columns else pd.DataFrame()

    # Generate orders (no current positions — fresh start)
    orders = generate_orders(
        target_weights=weights,
        latest_prices=latest_prices,
        volumes=volumes,
        aum=aum,
        current_positions=None,
        max_adv_pct=max_adv_pct,
    )

    # Print summary
    print("\n" + "=" * 70)
    print(f"  LIVE MODE — Rebalance Date: {rebalance_date.strftime('%Y-%m-%d')}")
    print(f"  AUM: ${aum:,.2f}")
    print(f"  Positions: {len(weights)}")
    print("=" * 70)
    if not orders.empty:
        print(orders.to_string(index=False))
    else:
        print("  No trades required.")
    print("=" * 70 + "\n")

    return orders
