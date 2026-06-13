"""Bollinger Band mean-reversion — buy the lower band, exit at the middle.

A close below the lower band (``mid - num_std·σ``) is treated as oversold; the
position is held until price reverts to the moving-average middle band. Distinct
from :class:`MeanReversion` (which trades a z-score with symmetric thresholds):
Bollinger uses an explicit band touch for entry and the band centre for exit, the
classic discretionary setup. Long-only by default.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class BollingerBands(Strategy):
    name = "bollinger"

    def __init__(
        self,
        lookback: int = 20,
        num_std: float = 2.0,
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
    ) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2")
        if num_std <= 0:
            raise ValueError("num_std must be > 0")
        self.lookback = lookback
        self.num_std = num_std
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self._in_position: dict[str, bool] = {}

    def reset(self) -> None:
        self._in_position.clear()

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        per_symbol = self.gross / len(symbols)
        signals: list[Signal] = []
        for sym in symbols:
            mid = ctx.sma(sym, self.lookback)
            sd = ctx.stdev(sym, self.lookback)
            price = ctx.price(sym)
            holding = self._in_position.get(sym, False)
            if mid is None or sd is None or sd == 0 or price is None:
                self._in_position[sym] = False
                signals.append(Signal(sym, 0.0, reason="warmup"))
                continue
            lower = mid - self.num_std * sd
            if not holding and price <= lower:
                holding = True  # touched the lower band -> oversold
            elif holding and price >= mid:
                holding = False  # reverted to the middle band -> exit
            self._in_position[sym] = holding
            weight = per_symbol if holding else 0.0
            signals.append(Signal(sym, weight, reason=f"bb mid={mid:.2f}"))
        return signals
