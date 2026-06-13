"""trade_bot — a PAPER-ONLY algorithmic stock trading bot.

This package simulates trading with **fake money**. It has no live-order code path
and no broker credentials. See ``SAFETY.md`` and ``trade_bot.config`` for the
paper-only guarantees.

The core engine (types, portfolio, broker, strategies, risk, engine, metrics,
reporting) depends only on the Python standard library so it is hermetic and
deterministic. Optional adapters (``data.yfinance_source``, plotting) lazily
import third-party packages.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .types import (
    Bar,
    Fill,
    Order,
    OrderType,
    Position,
    Side,
    Signal,
    Trade,
)
from .config import Config
from .portfolio import Portfolio
from .broker import PaperBroker
from .risk import PositionSizer, RiskManager
from .engine import Engine, RunResult
from .metrics import Metrics, compute_metrics

__all__ = [
    "__version__",
    "Bar",
    "Fill",
    "Order",
    "OrderType",
    "Position",
    "Side",
    "Signal",
    "Trade",
    "Config",
    "Portfolio",
    "PaperBroker",
    "PositionSizer",
    "RiskManager",
    "Engine",
    "RunResult",
    "Metrics",
    "compute_metrics",
]
