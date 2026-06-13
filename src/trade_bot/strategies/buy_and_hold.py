"""Buy-and-hold: the benchmark every active strategy must beat to justify itself."""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class BuyAndHold(Strategy):
    """Equal-weight all symbols on the first bar and never trade again.

    This is the honest baseline: most active strategies fail to beat it after
    costs, so it is always reported alongside them.
    """

    name = "buy_and_hold"

    def __init__(self, symbols: Sequence[str] | None = None, gross: float = 1.0) -> None:
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self._allocated = False

    def reset(self) -> None:
        self._allocated = False

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        if self._allocated:
            # Already invested: hold everything, never rebalance (a true baseline).
            return [Signal(sym, None, reason="hold") for sym in symbols]
        weight = self.gross / len(symbols)
        self._allocated = True
        return [Signal(sym, weight, reason="buy_and_hold") for sym in symbols]
