"""Market data sources.

A :class:`DataSource` yields time-ordered :data:`~trade_bot.types.MarketSlice`
snapshots (``{symbol: Bar}`` at one timestamp). The same engine consumes any
source, so swapping synthetic data for cached CSV or live(ish) data changes
nothing about the strategy/risk/accounting code path.
"""

from __future__ import annotations

from .base import DataSource, slices_from_bars
from .synthetic import SyntheticDataSource
from .csv_source import CsvDataSource

__all__ = [
    "DataSource",
    "slices_from_bars",
    "SyntheticDataSource",
    "CsvDataSource",
]
