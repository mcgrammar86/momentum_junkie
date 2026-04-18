"""
S&P 500 Quality-Momentum MinVol Engine

Usage:
    python main.py backtest [--start 2019-01-01] [--end 2025-12-31]
    python main.py live
    python main.py refresh  [--start 2018-01-01]
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import load_config, set_active_config
from src.universe import build_universe, load_universe
from src.data_lake import refresh_prices, load_prices
from src.backtester import run_backtest, generate_report
from src.execute import run_live_mode

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure root logger: INFO to stdout."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
    # Quiet noisy libraries
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("peewee").setLevel(logging.WARNING)


def ensure_data_dir() -> None:
    """Create data/ directory if it doesn't exist."""
    Path("data").mkdir(parents=True, exist_ok=True)


def _download_spy(start_date: str, end_date: str) -> pd.Series:
    """Download SPY adjusted close prices for the benchmark."""
    logger.info("Downloading SPY benchmark data...")
    spy_data = yf.download(
        "SPY",
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )
    if spy_data.empty:
        raise RuntimeError("Failed to download SPY data.")

    # Handle potential MultiIndex columns
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_close = spy_data["Close"]["SPY"]
    elif "Close" in spy_data.columns:
        spy_close = spy_data["Close"]
    else:
        spy_close = spy_data.iloc[:, 0]

    spy_close = spy_close.squeeze()
    spy_close.name = "SPY"
    logger.info("SPY data: %d trading days.", len(spy_close))
    return spy_close


def cmd_backtest(args: argparse.Namespace) -> None:
    """
    Full backtest pipeline:
    1. Build/load universe
    2. Refresh prices
    3. Download SPY benchmark
    4. Run backtest simulation
    5. Generate QuantStats report
    """
    start = args.start
    end = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")

    print(f"\n{'=' * 60}")
    print(f"  BACKTEST MODE: {start} to {end}")
    print(f"{'=' * 60}\n")

    # Phase A: Universe
    logger.info("Phase A: Building/loading universe matrix...")
    universe = load_universe()
    logger.info("Universe shape: %s. Active on last day: %d.", universe.shape, universe.iloc[-1].sum())

    # Phase B: Prices
    logger.info("Phase B: Refreshing price data...")
    prices = refresh_prices(universe)
    logger.info("Prices shape: %s.", prices.shape)

    # SPY benchmark
    spy_start = (pd.Timestamp(start) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
    spy = _download_spy(spy_start, end)

    # Align SPY to price index
    spy = spy.reindex(prices.index, method="ffill")

    # Phases C-E: Backtest
    logger.info("Phases C-E: Running backtest simulation...")
    results = run_backtest(prices, universe, spy, start, end)

    # Print summary
    meta = results["metadata"]
    print(f"\n{'=' * 60}")
    print(f"  BACKTEST RESULTS")
    print(f"{'=' * 60}")
    print(f"  Period:           {meta['start_date']} to {meta['end_date']}")
    print(f"  Rebalances:       {meta['num_rebalances']}")
    print(f"  Avg Turnover:     {meta['avg_turnover'] * 100:.1f}%")
    print(f"  Final Equity:     ${meta['final_equity']:,.2f}")
    print(f"  Total Return:     {meta['total_return']:.2f}%")
    print(f"{'=' * 60}\n")

    # Phase G: Report
    logger.info("Phase G: Generating QuantStats report...")
    generate_report(results["daily_returns"], results["spy_returns"])
    print("  Report saved to: backtest_report.html\n")


def cmd_live(args: argparse.Namespace) -> None:
    """
    Live mode pipeline:
    1. Load universe + prices (refresh if stale)
    2. Run live execution mode
    """
    print(f"\n{'=' * 60}")
    print(f"  LIVE MODE")
    print(f"{'=' * 60}\n")

    universe = load_universe()
    prices = refresh_prices(universe)

    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    spy_start = (pd.Timestamp.today() - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
    spy = _download_spy(spy_start, today)
    spy = spy.reindex(prices.index, method="ffill")

    run_live_mode(prices, universe, spy)


def cmd_refresh(args: argparse.Namespace) -> None:
    """Refresh universe and price data without running analysis."""
    start = args.start

    print(f"\n{'=' * 60}")
    print(f"  DATA REFRESH MODE")
    print(f"{'=' * 60}\n")

    logger.info("Building universe from %s...", start)
    universe = build_universe(start_date=start)
    logger.info("Universe shape: %s.", universe.shape)

    logger.info("Refreshing prices...")
    prices = refresh_prices(universe)
    logger.info("Prices shape: %s.", prices.shape)

    print(f"\n  Universe: {universe.shape[1]} tickers, {universe.shape[0]} trading days")
    print(f"  Prices:   {prices.shape[1]} tickers, {prices.shape[0]} trading days")
    print(f"  Data saved to data/\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S&P 500 Quality-Momentum MinVol Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML config file (default: ./config.yaml if present).",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Backtest command
    bt = subparsers.add_parser("backtest", help="Run historical backtest simulation")
    bt.add_argument("--start", default="2019-01-01", help="Backtest start date (default: 2019-01-01)")
    bt.add_argument("--end", default=None, help="Backtest end date (default: today)")

    # Live command
    subparsers.add_parser("live", help="Generate live execution orders")

    # Refresh command
    rf = subparsers.add_parser("refresh", help="Refresh universe and price data only")
    rf.add_argument("--start", default="2018-01-01", help="Universe start date (default: 2018-01-01)")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging()
    ensure_data_dir()
    set_active_config(load_config(args.config))

    dispatch = {
        "backtest": cmd_backtest,
        "live": cmd_live,
        "refresh": cmd_refresh,
    }

    try:
        dispatch[args.command](args)
    except KeyboardInterrupt:
        print("\n  Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
