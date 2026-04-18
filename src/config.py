"""
Runtime configuration loaded from a YAML file.

Exposes every tunable parameter across signals, optimization, and execution
so the engine can be retuned without touching source code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")


@dataclass
class SignalConfig:
    mom_lookback: int = 126
    mom_skip: int = 21
    quality_lookback: int = 252
    top_n: int = 50
    mom_weight: float = 0.6
    def_weight: float = 0.4


@dataclass
class OptimizerConfig:
    min_weight: float = 0.01
    max_weight_normal: float = 0.08
    max_weight_highvol: float = 0.04
    spy_ma_window: int = 200
    cov_lookback: int = 252
    lambda_turnover: float = 0.005


@dataclass
class ExecutionConfig:
    slippage_bps: float = 10.0
    initial_capital: float = 1_000_000.0
    rebalance_day: int = 7


@dataclass
class StopLossConfig:
    """
    Per-stock stop loss. If enabled, a position that falls more than
    `threshold_pct` (as a fraction, e.g. 0.15 = 15%) from its entry price
    is forced to zero weight until the next rebalance. Entry price is
    recorded at each rebalance.
    """

    enabled: bool = False
    threshold_pct: float = 0.15
    blocklist: list[str] = field(default_factory=list)


@dataclass
class Config:
    signals: SignalConfig = field(default_factory=SignalConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    stop_loss: StopLossConfig = field(default_factory=StopLossConfig)


def _build_section(cls, payload: dict | None):
    if payload is None:
        return cls()
    known = {f.name for f in fields(cls)}
    unknown = set(payload) - known
    if unknown:
        logger.warning("Ignoring unknown keys in %s: %s", cls.__name__, sorted(unknown))
    kwargs = {k: v for k, v in payload.items() if k in known}
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """
    Load configuration from a YAML file.

    If `path` is None, looks for ./config.yaml. If the file is missing,
    returns defaults with a warning. Unknown keys are logged and dropped.
    """
    target = Path(path) if path else DEFAULT_CONFIG_PATH

    if not target.exists():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {target}")
        logger.warning("No config.yaml found; using built-in defaults.")
        return Config()

    with open(target, "r") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}.")

    cfg = Config(
        signals=_build_section(SignalConfig, raw.get("signals")),
        optimizer=_build_section(OptimizerConfig, raw.get("optimizer")),
        execution=_build_section(ExecutionConfig, raw.get("execution")),
        stop_loss=_build_section(StopLossConfig, raw.get("stop_loss")),
    )

    _validate(cfg)
    logger.info("Loaded config from %s.", target)
    return cfg


def _validate(cfg: Config) -> None:
    s, o, e, sl = cfg.signals, cfg.optimizer, cfg.execution, cfg.stop_loss

    if s.mom_lookback <= 0 or s.mom_skip < 0 or s.quality_lookback <= 0:
        raise ValueError("Signal lookbacks must be positive (skip may be 0).")
    if s.top_n <= 0:
        raise ValueError("top_n must be > 0.")
    if not (0 <= s.mom_weight and 0 <= s.def_weight):
        raise ValueError("Signal weights must be non-negative.")

    if not (0 < o.min_weight < o.max_weight_highvol <= o.max_weight_normal <= 1.0):
        raise ValueError(
            "Require 0 < min_weight < max_weight_highvol <= max_weight_normal <= 1."
        )
    if o.spy_ma_window <= 0 or o.cov_lookback <= 0:
        raise ValueError("Optimizer windows must be positive.")
    if o.lambda_turnover < 0:
        raise ValueError("lambda_turnover must be non-negative.")

    if e.slippage_bps < 0:
        raise ValueError("slippage_bps must be non-negative.")
    if e.initial_capital <= 0:
        raise ValueError("initial_capital must be positive.")
    if not (1 <= e.rebalance_day <= 23):
        raise ValueError("rebalance_day must be a trading-day index in [1, 23].")

    if sl.enabled and not (0 < sl.threshold_pct < 1):
        raise ValueError("stop_loss.threshold_pct must be in (0, 1) when enabled.")


# Module-level singleton set via set_active_config. Callers that don't want to
# plumb a Config object through every function can read the active instance.
_ACTIVE: Config = Config()


def set_active_config(cfg: Config) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active_config() -> Config:
    return _ACTIVE


assert is_dataclass(Config)
