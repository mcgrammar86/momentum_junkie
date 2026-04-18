"""
Phase D: Risk-Constrained Convex Optimization (cvxpy)

Computes minimum-variance portfolio weights with a turnover penalty,
regime-dependent position limits, and a multi-stage solver fallback.
"""

import logging

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.config import get_active_config

logger = logging.getLogger(__name__)


def _regime_filter(spy_prices: pd.Series, date: pd.Timestamp) -> str:
    """
    Determine market regime based on SPY vs its 200-day moving average.

    Returns 'high_vol' if SPY is below the 200-day MA, else 'normal'.
    """
    window = get_active_config().optimizer.spy_ma_window
    date_idx = spy_prices.index.get_indexer([date], method="ffill")[0]

    if date_idx < window:
        logger.debug("Not enough SPY history for regime filter. Defaulting to 'normal'.")
        return "normal"

    spy_ma = spy_prices.iloc[date_idx - window : date_idx].mean()
    spy_current = spy_prices.iloc[date_idx]

    regime = "high_vol" if spy_current < spy_ma else "normal"
    logger.debug(
        "Regime on %s: %s (SPY=%.2f, 200d MA=%.2f).",
        date.strftime("%Y-%m-%d"),
        regime,
        spy_current,
        spy_ma,
    )
    return regime


def _shrinkage_covariance(
    prices: pd.DataFrame,
    tickers: list[str],
    date: pd.Timestamp,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute Ledoit-Wolf shrinkage covariance matrix for the given tickers.

    Returns (cov_matrix, surviving_tickers) — some tickers may be dropped
    if they have NaN in the lookback window.
    """
    lookback = get_active_config().optimizer.cov_lookback
    date_idx = prices.index.get_indexer([date], method="ffill")[0]
    start_idx = max(0, date_idx - lookback)

    window = prices.iloc[start_idx : date_idx + 1][tickers]

    # Compute daily log returns
    log_returns = np.log(window / window.shift(1)).iloc[1:]

    # Drop tickers with any NaN in returns
    valid_mask = ~log_returns.isna().any()
    surviving = [t for t in tickers if valid_mask.get(t, False)]

    if len(surviving) < 2:
        logger.warning("Fewer than 2 valid tickers for covariance estimation.")
        return np.eye(len(tickers)), tickers

    returns_clean = log_returns[surviving].values

    # Fit Ledoit-Wolf
    lw = LedoitWolf()
    lw.fit(returns_clean)

    # Annualize (multiply by 252 trading days)
    cov_matrix = lw.covariance_ * 252

    # Ridge regularization for numerical stability
    cov_matrix += 1e-8 * np.eye(len(surviving))

    logger.debug("Covariance matrix computed: %d tickers, shrinkage=%.4f.", len(surviving), lw.shrinkage_)
    return cov_matrix, surviving


def _solve_minvol(
    cov_matrix: np.ndarray,
    n: int,
    min_weight: float,
    max_weight: float,
    current_weights: np.ndarray | None,
    turnover_lambda: float,
) -> np.ndarray | None:
    """
    Solve the minimum-variance optimization problem using cvxpy.

    Minimize: w^T Sigma w + lambda * ||w - w_current||_1
    Subject to: sum(w) = 1, min_weight <= w <= max_weight
    """
    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(cov_matrix))

    if current_weights is not None:
        turnover_penalty = turnover_lambda * cp.norm(w - current_weights, 1)
    else:
        turnover_penalty = 0

    objective = cp.Minimize(risk + turnover_penalty)

    constraints = [
        cp.sum(w) == 1.0,
        w >= min_weight,
        w <= max_weight,
    ]

    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.CLARABEL, max_iter=5000)
    except cp.SolverError:
        logger.warning("CLARABEL solver error. Attempting SCS.")
        try:
            prob.solve(solver=cp.SCS, max_iters=10000)
        except cp.SolverError:
            logger.error("SCS solver also failed.")
            return None

    if prob.status in ("optimal", "optimal_inaccurate"):
        weights = w.value
        # Clip to bounds (solver may slightly violate due to tolerance)
        weights = np.clip(weights, min_weight, max_weight)
        # Re-normalize to sum to 1
        weights /= weights.sum()
        return weights
    else:
        logger.warning("Solver returned status: %s.", prob.status)
        return None


def _fallback_solve(
    cov_matrix: np.ndarray,
    n: int,
    current_weights: np.ndarray | None,
    base_lambda: float,
    base_min_weight: float,
    base_max_weight: float,
) -> np.ndarray | None:
    """
    Relaxed fallback: halve the turnover penalty and widen the weight band
    around the configured bounds, then try SCS.
    """
    relaxed_lambda = base_lambda * 0.5
    relaxed_min = max(1e-4, base_min_weight * 0.5)
    relaxed_max = min(1.0, base_max_weight * 1.25)

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(cov_matrix))

    if current_weights is not None:
        turnover_penalty = relaxed_lambda * cp.norm(w - current_weights, 1)
    else:
        turnover_penalty = 0

    objective = cp.Minimize(risk + turnover_penalty)

    constraints = [
        cp.sum(w) == 1.0,
        w >= relaxed_min,
        w <= relaxed_max,
    ]

    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.SCS, max_iters=20000)
    except cp.SolverError:
        logger.error("Fallback SCS solver also failed.")
        return None

    if prob.status in ("optimal", "optimal_inaccurate"):
        weights = w.value
        weights = np.clip(weights, relaxed_min, relaxed_max)
        weights /= weights.sum()
        return weights

    logger.error("Fallback solver returned status: %s.", prob.status)
    return None


def _equal_weight(tickers: list[str]) -> pd.Series:
    """Ultimate fallback: 1/N equal weighting."""
    n = len(tickers)
    return pd.Series(1.0 / n, index=tickers)


def optimize_weights(
    tickers: list[str],
    prices: pd.DataFrame,
    spy_prices: pd.Series,
    date: pd.Timestamp,
    current_weights: pd.Series | None = None,
) -> pd.Series:
    """
    Master function: compute minimum-variance weights with regime awareness.

    Parameters:
        tickers: list of selected tickers (from signals phase)
        prices: full price DataFrame
        spy_prices: SPY price Series
        date: rebalance date
        current_weights: previous portfolio weights (None for first rebalance)

    Returns:
        pd.Series of optimal weights indexed by ticker, summing to 1.0.
    """
    if len(tickers) == 0:
        return pd.Series(dtype=float)

    opt_cfg = get_active_config().optimizer

    # Determine regime and max position size
    regime = _regime_filter(spy_prices, date)
    max_weight = opt_cfg.max_weight_highvol if regime == "high_vol" else opt_cfg.max_weight_normal
    min_weight = opt_cfg.min_weight

    # Check feasibility: n * min_weight <= 1 and n * max_weight >= 1
    n = len(tickers)
    if n * min_weight > 1.0:
        logger.warning("Too many tickers (%d) for min_weight=%.2f. Using equal weight.", n, min_weight)
        return _equal_weight(tickers)

    if n * max_weight < 1.0:
        logger.warning("Too few tickers (%d) for max_weight=%.2f. Relaxing max_weight.", n, max_weight)
        max_weight = 1.0 / n + 0.01

    # Compute covariance matrix
    cov_matrix, surviving = _shrinkage_covariance(prices, tickers, date)

    if len(surviving) < n:
        logger.warning(
            "Dropped %d tickers during covariance estimation. %d remain.",
            n - len(surviving),
            len(surviving),
        )
        tickers = surviving
        n = len(tickers)

    if n == 0:
        return pd.Series(dtype=float)

    # Prepare current_weights aligned to surviving tickers
    cw = None
    if current_weights is not None:
        cw = np.array([current_weights.get(t, 0.0) for t in tickers])
        # Re-normalize if needed
        cw_sum = cw.sum()
        if cw_sum > 0:
            cw = cw / cw_sum

    # Primary solve
    weights = _solve_minvol(
        cov_matrix, n, min_weight, max_weight, cw, opt_cfg.lambda_turnover
    )

    if weights is None:
        logger.warning("Primary solver failed on %s. Trying fallback.", date.strftime("%Y-%m-%d"))
        weights = _fallback_solve(
            cov_matrix, n, cw, opt_cfg.lambda_turnover, min_weight, max_weight
        )

    if weights is None:
        logger.error("All solvers failed on %s. Using equal weight.", date.strftime("%Y-%m-%d"))
        return _equal_weight(tickers)

    result = pd.Series(weights, index=tickers)

    logger.info(
        "Optimized weights for %s (%s regime): %d positions, max=%.3f, min=%.3f.",
        date.strftime("%Y-%m-%d"),
        regime,
        n,
        result.max(),
        result.min(),
    )

    return result
