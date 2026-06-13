"""Team of bots — an adaptive ensemble that backs whoever's been winning lately.

Instead of betting on one strategy, the team runs several (trend, momentum,
mean-reversion, Bollinger) every bar, keeps a decaying score of how each *would*
have done recently, and blends their target weights — leaning toward the members
on a hot streak. It's the classic "follow-the-recently-best-expert" (Hedge-style)
idea applied to strategies, and the natural rival to a single RL agent: both try to
be adaptive, one by hand-built experts + a manager, one by learning from scratch.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from ..types import Signal
from .base import Strategy, StrategyContext


class TeamOfBots(Strategy):
    name = "team"

    def __init__(
        self,
        members: Sequence[Strategy] | None = None,
        decay: float = 0.94,        # EWMA memory of recent member performance
        sharpness: float = 1.5,     # how hard to lean toward recent winners
        symbols: Sequence[str] | None = None,
        gross: float = 1.0,
    ) -> None:
        if members is None:
            from . import build_strategy
            members = [build_strategy(n) for n in ("sma", "momentum", "mean_reversion", "bollinger")]
        self.members = list(members)
        self.decay = decay
        self.sharpness = sharpness
        self.symbols = list(symbols) if symbols else None
        self.gross = gross
        self._scores = {m.name: 0.0 for m in self.members}
        self._prev_targets: dict[str, dict[str, float]] = {m.name: {} for m in self.members}
        self._prev_price: dict[str, float] = {}

    def reset(self) -> None:
        for m in self.members:
            m.reset()
        self._scores = {m.name: 0.0 for m in self.members}
        self._prev_targets = {m.name: {} for m in self.members}
        self._prev_price = {}

    def _alloc(self) -> dict[str, float]:
        """Softmax over z-scored member scores -> how much of the book each member drives."""
        names = [m.name for m in self.members]
        vals = [self._scores[n] for n in names]
        mean = statistics.fmean(vals)
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        if sd == 0:
            return {n: 1.0 / len(names) for n in names}
        zs = [(v - mean) / sd * self.sharpness for v in vals]
        exps = [math.exp(z) for z in zs]
        total = sum(exps)
        return {n: e / total for n, e in zip(names, exps)}

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        symbols = self.symbols or ctx.symbols
        if not symbols:
            return []
        prices = {s: ctx.price(s) for s in symbols if ctx.price(s) is not None}

        # 1. score each member by how its *previous* target did over this bar's move
        for m in self.members:
            prev = self._prev_targets[m.name]
            hypo = 0.0
            for s, p in prices.items():
                p0 = self._prev_price.get(s)
                if p0 and p0 > 0 and s in prev:
                    hypo += prev[s] * (p / p0 - 1.0)
            self._scores[m.name] = self.decay * self._scores[m.name] + (1 - self.decay) * hypo

        # 2. collect each member's fresh target weights
        member_targets: dict[str, dict[str, float]] = {}
        for m in self.members:
            sigs = m.on_bar(ctx)
            member_targets[m.name] = {sig.symbol: (sig.target_weight or 0.0) for sig in sigs}
        self._prev_targets = member_targets
        self._prev_price = dict(prices)

        # 3. blend: final weight = sum over members of (member's share x its target)
        alloc = self._alloc()
        blended: dict[str, float] = {s: 0.0 for s in symbols}
        for name, tgt in member_targets.items():
            share = alloc[name]
            for s in symbols:
                blended[s] += share * tgt.get(s, 0.0)

        # 4. cap gross exposure to the team's budget
        gross = sum(abs(w) for w in blended.values())
        scale = self.gross / gross if gross > self.gross else 1.0
        return [Signal(s, blended[s] * scale, reason="team") for s in symbols]
