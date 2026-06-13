"""Z-score mean reversion — buy oversold dips, exit as price returns to the mean.

Long-only by default: enter when the close is ``entry_z`` standard deviations
*below* its rolling mean and exit once it recovers to within ``exit_z``. The
hysteresis (separate entry/exit thresholds) avoids whipsawing in and out on a
single noisy bar. Mean reversion works in range-bound regimes and bleeds during
strong trends, which is exactly why it is reported against the trend strategies.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(
        self,
        lookback: int = 20,
        entry_z: float = 1.0,
        exit_z: float = 0.25,
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
    ) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2")
        if entry_z <= exit_z:
            raise ValueError("entry_z must be > exit_z for hysteresis")
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self._in_position: dict[str, bool] = {}

    def reset(self) -> None:
        self._in_position.clear()

    def _zscore(self, ctx: StrategyContext, sym: str) -> float | None:
        mean = ctx.sma(sym, self.lookback)
        sd = ctx.stdev(sym, self.lookback)
        price = ctx.price(sym)
        if mean is None or sd is None or sd == 0 or price is None:
            return None
        return (price - mean) / sd

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        per_symbol = self.gross / len(symbols)
        signals: list[Signal] = []
        for sym in symbols:
            z = self._zscore(ctx, sym)
            holding = self._in_position.get(sym, False)
            if z is None:
                self._in_position[sym] = False
                signals.append(Signal(sym, 0.0, reason="warmup"))
                continue
            if not holding and z <= -self.entry_z:
                holding = True  # enter on oversold
            elif holding and z >= -self.exit_z:
                holding = False  # exit as it reverts toward the mean
            self._in_position[sym] = holding
            weight = per_symbol if holding else 0.0
            signals.append(Signal(sym, weight, reason=f"z={z:.2f}"))
        return signals
