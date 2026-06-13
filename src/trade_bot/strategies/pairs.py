"""Statistical pairs / spread trading — market-neutral, long one short the other.

Trades the z-score of the log-price spread between two symbols: when the spread is
unusually low, go long the cheap leg and short the rich one (and vice-versa),
betting the spread reverts to its mean. This is **market-neutral** and so requires
``Config(allow_short=True)`` — under the default long-only config the short leg is
zeroed and the strategy degenerates to a one-sided bet (so it is not part of the
long-only bake-off; evaluate it explicitly on a two-symbol market with shorting on).

A fixed 1:1 hedge ratio on log prices is used (a rolling-beta hedge is a documented
extension). With one symbol it returns flat.
"""

from __future__ import annotations

import math
import statistics

from ..types import Signal
from .base import Strategy, StrategyContext


class PairsTrading(Strategy):
    name = "pairs"

    def __init__(
        self,
        symbol_a: str | None = None,
        symbol_b: str | None = None,
        lookback: int = 20,
        entry_z: float = 1.0,
        exit_z: float = 0.25,
        gross: float = 1.0,
    ) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2")
        if entry_z <= exit_z:
            raise ValueError("entry_z must be > exit_z")
        self.symbol_a = symbol_a
        self.symbol_b = symbol_b
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.gross = gross
        self._side = 0  # +1 long-A/short-B, -1 short-A/long-B, 0 flat

    def reset(self) -> None:
        self._side = 0

    def _pair(self, ctx: StrategyContext) -> tuple[str, str] | None:
        a = self.symbol_a
        b = self.symbol_b
        if a is None or b is None:
            syms = ctx.symbols
            if len(syms) < 2:
                return None
            a, b = syms[0], syms[1]
        return a, b

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        pair = self._pair(ctx)
        if pair is None:
            return [Signal(s, 0.0, reason="needs 2 symbols") for s in ctx.symbols]
        a, b = pair
        ca = ctx.closes(a, self.lookback)
        cb = ctx.closes(b, self.lookback)
        if len(ca) < self.lookback or len(cb) < self.lookback or ca[-1] <= 0 or cb[-1] <= 0:
            self._side = 0
            return [Signal(a, 0.0, reason="warmup"), Signal(b, 0.0, reason="warmup")]

        spreads = [math.log(x) - math.log(y) for x, y in zip(ca, cb) if x > 0 and y > 0]
        mean = statistics.fmean(spreads)
        sd = statistics.pstdev(spreads)
        if sd == 0:
            return [Signal(a, 0.0), Signal(b, 0.0)]
        z = (spreads[-1] - mean) / sd

        if self._side == 0:
            if z <= -self.entry_z:
                self._side = 1   # spread low -> A cheap vs B -> long A, short B
            elif z >= self.entry_z:
                self._side = -1  # spread high -> short A, long B
        elif abs(z) <= self.exit_z:
            self._side = 0       # reverted -> close both legs

        leg = self.gross / 2.0
        wa = self._side * leg
        wb = -self._side * leg
        return [Signal(a, wa, reason=f"pairs z={z:.2f}"), Signal(b, wb, reason="pairs")]
