"""SMA crossover — a classic long-only trend follower.

For each symbol, hold a slice of the book when the fast simple moving average is
above the slow one, and step aside (to cash) otherwise. The trend filter is what
keeps it out of the worst of bear markets, which is the whole point.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class SmaCrossover(Strategy):
    name = "sma"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 50,
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
    ) -> None:
        if fast >= slow:
            raise ValueError(f"fast ({fast}) must be < slow ({slow})")
        self.fast = fast
        self.slow = slow
        self.symbols = list(symbols) if symbols else None
        self.gross = gross

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        # Per-symbol target: 1/N when in an uptrend, else flat (hold cash).
        per_symbol = self.gross / len(symbols)
        signals: list[Signal] = []
        for sym in symbols:
            fast_ma = ctx.sma(sym, self.fast)
            slow_ma = ctx.sma(sym, self.slow)
            if fast_ma is None or slow_ma is None:
                signals.append(Signal(sym, 0.0, reason="warmup"))
            elif fast_ma > slow_ma:
                signals.append(Signal(sym, per_symbol, reason=f"fast>{slow_ma:.2f}"))
            else:
                signals.append(Signal(sym, 0.0, reason="downtrend"))
        return signals
