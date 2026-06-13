"""Cross-sectional / time-series momentum.

Rank symbols by trailing return over a lookback and hold the strongest. With one
symbol this degenerates to classic time-series momentum (long while the trailing
return is positive). Momentum is one of the most robust documented anomalies, but
it suffers sharp crashes at reversals — hence the optional ``top_k`` and the
shared risk caps.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class Momentum(Strategy):
    name = "momentum"

    def __init__(
        self,
        lookback: int = 90,
        top_k: int | None = None,
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
        min_momentum: float = 0.0,
    ) -> None:
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        self.lookback = lookback
        self.top_k = top_k
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self.min_momentum = min_momentum

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []

        scored: list[tuple[str, float]] = []
        for sym in symbols:
            mom = ctx.trailing_return(sym, self.lookback)
            if mom is not None and mom > self.min_momentum:
                scored.append((sym, mom))

        if not scored:
            # nothing qualifies -> all flat
            return [Signal(sym, 0.0, reason="no-momentum") for sym in symbols]

        scored.sort(key=lambda t: t[1], reverse=True)
        if self.top_k is not None:
            scored = scored[: self.top_k]
        selected = {s for s, _ in scored}
        weight = self.gross / len(selected)

        signals: list[Signal] = []
        for sym in symbols:
            if sym in selected:
                signals.append(Signal(sym, weight, reason="momentum"))
            else:
                signals.append(Signal(sym, 0.0, reason="not-selected"))
        return signals
