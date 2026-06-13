"""Regime-switching meta-strategy — the seed of a "team of bots".

The lab's central finding is that *different strategies win different market
regimes* (trend-following in falling markets, mean-reversion in chop, holding in
strong bull runs). This strategy makes that switch explicit: it detects the current
regime per symbol and routes to the behaviour that suits it —

* **bull** (price above the long trend, positive trailing return) → ride it (long),
* **bear** (price below the trend, negative trailing return)        → step aside (cash),
* **chop** (neither)                                                 → mean-revert.

``detect_regime`` is exposed so any strategy can read the regime label.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


def detect_regime(ctx: StrategyContext, symbol: str, trend_window: int) -> str | None:
    """Classify a symbol's regime as 'bull' | 'bear' | 'chop', or None if warming up."""
    sma_long = ctx.sma(symbol, trend_window)
    price = ctx.price(symbol)
    trailing = ctx.trailing_return(symbol, trend_window)
    if sma_long is None or price is None or trailing is None:
        return None
    if price > sma_long and trailing > 0:
        return "bull"
    if price < sma_long and trailing < 0:
        return "bear"
    return "chop"


class RegimeSwitch(Strategy):
    name = "regime_switch"

    def __init__(
        self,
        trend_window: int = 100,
        revert_lookback: int = 20,
        entry_z: float = 1.0,
        exit_z: float = 0.25,
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
    ) -> None:
        if entry_z <= exit_z:
            raise ValueError("entry_z must be > exit_z")
        self.trend_window = trend_window
        self.revert_lookback = revert_lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self._reverting: dict[str, bool] = {}

    def reset(self) -> None:
        self._reverting.clear()

    def _revert_weight(self, ctx: StrategyContext, sym: str, full: float) -> float:
        """Mean-reversion sub-logic used in the chop regime (z-score + hysteresis)."""
        mean = ctx.sma(sym, self.revert_lookback)
        sd = ctx.stdev(sym, self.revert_lookback)
        price = ctx.price(sym)
        holding = self._reverting.get(sym, False)
        if mean is None or sd is None or sd == 0 or price is None:
            self._reverting[sym] = False
            return 0.0
        z = (price - mean) / sd
        if not holding and z <= -self.entry_z:
            holding = True
        elif holding and z >= -self.exit_z:
            holding = False
        self._reverting[sym] = holding
        return full if holding else 0.0

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        full = self.gross / len(symbols)
        signals: list[Signal] = []
        for sym in symbols:
            regime = detect_regime(ctx, sym, self.trend_window)
            if regime is None:
                self._reverting[sym] = False
                signals.append(Signal(sym, 0.0, reason="warmup"))
            elif regime == "bull":
                self._reverting[sym] = False
                signals.append(Signal(sym, full, reason="regime:bull→ride"))
            elif regime == "bear":
                self._reverting[sym] = False
                signals.append(Signal(sym, 0.0, reason="regime:bear→cash"))
            else:  # chop -> mean-revert
                signals.append(Signal(sym, self._revert_weight(ctx, sym, full), reason="regime:chop→revert"))
        return signals
