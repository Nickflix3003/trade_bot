"""Wrap a trained RL policy as a normal Strategy, and a train→Strategy convenience.

The whole point: once trained, an RL agent is *just another strategy*. ``RLStrategy``
turns a ``policy(obs) -> action`` callable into a :class:`Strategy` that the real
engine runs exactly like SMA or buy-and-hold — same next-bar-open fills, same costs,
same no-look-ahead — so RL competes on a perfectly level field.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..strategies.base import Strategy, StrategyContext
from ..types import Signal
from .env import TradingEnv, envs_from_markets
from .features import FeatureExtractor

Policy = Callable[[np.ndarray], int]


class RLStrategy(Strategy):
    """Drives a trained policy inside the engine (single asset)."""

    def __init__(
        self,
        policy: Policy,
        features: FeatureExtractor,
        action_weights: Sequence[float] = (0.0, 0.5, 1.0),
        symbol: str | None = None,
        name: str = "rl",
        continuous: bool = False,
    ) -> None:
        self.policy = policy
        self.features = features
        self.action_weights = tuple(action_weights)
        self.symbol = symbol
        self.name = name
        self.continuous = continuous
        self._last_weight = 0.0

    def _weight_for(self, action) -> float:
        if self.continuous:  # action is a float in [-1,1] mapped onto the weight range
            lo, hi = min(self.action_weights), max(self.action_weights)
            a = max(-1.0, min(1.0, float(action)))
            return lo + (a + 1.0) / 2.0 * (hi - lo)
        return self.action_weights[int(action)]

    def reset(self) -> None:
        self._last_weight = 0.0

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        sym = self.symbol or (ctx.symbols[0] if ctx.symbols else None)
        if sym is None:
            return []
        if not ctx.has_history(sym, self.features.warmup + 1):
            return [Signal(sym, 0.0, reason="warmup")]
        # bounded window (identical features to the env's bounded window in training)
        closes = ctx.closes(sym, self.features.warmup + 2)
        obs = np.asarray(self.features.extract(closes, self._last_weight), dtype=np.float32)
        action = self.policy(obs)
        weight = self._weight_for(action)
        self._last_weight = weight
        return [Signal(sym, weight, reason="rl")]


def train_rl_strategy(
    method: str,
    train_markets,
    *,
    features: FeatureExtractor | None = None,
    action_weights: Sequence[float] = (0.0, 0.5, 1.0),
    cost_bps: float = 5.0,
    reward: str = "dsr",
    symbol: str | None = None,
    seed: int = 0,
    log=None,
    **train_kwargs,
) -> tuple[RLStrategy, dict]:
    """Build envs from ``train_markets``, train (``method`` = 'dqn' | 'ppo'), wrap.

    The returned RLStrategy is symbol-agnostic by default (it acts on whatever
    single symbol the evaluation market provides), so the same trained brain can be
    evaluated on held-out markets and on real data.
    """
    features = features or FeatureExtractor()
    continuous = method == "ppo_continuous"
    envs = envs_from_markets(train_markets, features, action_weights=tuple(action_weights),
                             cost_bps=cost_bps, reward=reward, continuous=continuous)
    if not envs:
        raise ValueError("no single-symbol training markets available for RL")

    if method == "dqn":
        from .agents.dqn import train_dqn
        policy, info = train_dqn(envs, seed=seed, log=log, **train_kwargs)
    elif method == "ppo":
        from .agents.ppo import train_ppo
        policy, info = train_ppo(envs, seed=seed, log=log, **train_kwargs)
    elif method == "ppo_continuous":
        from .agents.ppo import train_ppo_continuous
        policy, info = train_ppo_continuous(envs, seed=seed, log=log, **train_kwargs)
    else:
        raise ValueError(f"unknown RL method {method!r} (use 'dqn', 'ppo', or 'ppo_continuous')")

    strat = RLStrategy(policy, features, action_weights, symbol=symbol, name=f"rl_{method}",
                       continuous=continuous)
    return strat, info
