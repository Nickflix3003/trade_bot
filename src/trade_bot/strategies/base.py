"""Strategy base class and the read-only context handed to it each bar."""

from __future__ import annotations

import statistics
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

from ..types import Bar, MarketSlice, Signal


class StrategyContext:
    """A read-only window onto the market *up to and including the current bar*.

    The engine only ever populates history with bars at or before
    :attr:`timestamp`, and orders derived from this context execute on the *next*
    bar — so a strategy structurally cannot peek at the future.
    """

    __slots__ = ("timestamp", "slice", "_history")

    def __init__(
        self,
        timestamp: datetime,
        market_slice: MarketSlice,
        history: dict[str, list[Bar]],
    ) -> None:
        self.timestamp = timestamp
        self.slice = market_slice
        self._history = history

    @property
    def symbols(self) -> list[str]:
        return list(self.slice.keys())

    def bar(self, symbol: str) -> Bar | None:
        return self.slice.get(symbol)

    def price(self, symbol: str) -> float | None:
        bar = self.slice.get(symbol)
        return bar.close if bar is not None else None

    def history(self, symbol: str) -> Sequence[Bar]:
        return self._history.get(symbol, ())

    def closes(self, symbol: str, n: int | None = None) -> list[float]:
        # Slice the bar sequence BEFORE the comprehension so we never materialise the
        # whole O(t) history just to keep the last n (a ~20x speedup on the hot path).
        seq = self._history.get(symbol, ())
        if n is not None:
            seq = seq[-n:]
        return [b.close for b in seq]

    def has_history(self, symbol: str, n: int) -> bool:
        return len(self._history.get(symbol, ())) >= n

    # --- small indicator helpers (None when insufficient history) --------
    def sma(self, symbol: str, n: int) -> float | None:
        cs = self.closes(symbol, n)
        return statistics.fmean(cs) if len(cs) == n else None

    def stdev(self, symbol: str, n: int) -> float | None:
        cs = self.closes(symbol, n)
        return statistics.pstdev(cs) if len(cs) == n and n > 1 else None

    def trailing_return(self, symbol: str, n: int) -> float | None:
        """Simple return over the last ``n`` bars (close_now / close_n_ago - 1)."""
        cs = self.closes(symbol, n + 1)
        if len(cs) < n + 1 or cs[0] == 0:
            return None
        return cs[-1] / cs[0] - 1.0


class Strategy(ABC):
    """Base class for all strategies."""

    name: str = "strategy"

    @abstractmethod
    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        """Return the complete desired target-weight portfolio for this bar."""

    def reset(self) -> None:
        """Clear any per-run internal state (called before each run)."""

    # convenience for subclasses
    @staticmethod
    def _equal_weight(symbols: Sequence[str], gross: float = 1.0) -> dict[str, float]:
        if not symbols:
            return {}
        w = gross / len(symbols)
        return {s: w for s in symbols}
