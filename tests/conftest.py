"""Shared test fixtures and builders.

Everything here is deterministic and stdlib-only so the suite is hermetic.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from trade_bot.config import Config
from trade_bot.strategies.base import StrategyContext
from trade_bot.types import Bar


def make_bar(ts, symbol="TEST", o=100.0, h=None, l=None, c=None, v=1000.0) -> Bar:
    """Construct a valid OHLC bar, auto-filling high/low if omitted."""
    c = o if c is None else c
    h = max(o, c) if h is None else h
    l = min(o, c) if l is None else l
    return Bar(timestamp=ts, symbol=symbol, open=o, high=h, low=l, close=c, volume=v)


def bars_from_closes(closes, symbol="TEST", start=None) -> list[Bar]:
    """Build a bar series from a list of closes (open = previous close)."""
    start = start or datetime(2020, 1, 1)
    bars: list[Bar] = []
    prev = closes[0]
    for i, close in enumerate(closes):
        ts = start + timedelta(days=i)
        o = prev
        h = max(o, close) * 1.001
        l = min(o, close) * 0.999
        bars.append(Bar(ts, symbol, o, h, l, close, 1000.0))
        prev = close
    return bars


def context_at(bars_by_symbol: dict[str, list[Bar]], i: int) -> StrategyContext:
    """A StrategyContext as it would appear at index ``i`` (history up to incl i)."""
    history = {sym: bars[: i + 1] for sym, bars in bars_by_symbol.items()}
    market_slice = {sym: bars[i] for sym, bars in bars_by_symbol.items() if i < len(bars)}
    ts = next(iter(market_slice.values())).timestamp
    return StrategyContext(ts, market_slice, history)


@pytest.fixture
def config() -> Config:
    return Config(starting_cash=100_000.0, slippage_bps=0.0, commission_per_share=0.0)


@pytest.fixture
def config_with_costs() -> Config:
    return Config(starting_cash=100_000.0, slippage_bps=5.0, commission_per_share=0.005)


@pytest.fixture
def rising_closes() -> list[float]:
    # a clean uptrend, useful for trend-following assertions
    return [100.0 * (1.01 ** i) for i in range(120)]
