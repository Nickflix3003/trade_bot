"""A minimal gym-style single-asset trading environment for training RL agents.

No external gym dependency — just the classic ``reset()`` / ``step(action)`` loop.
The action picks a *target weight* from a small discrete set; the reward is the
net position return minus turnover cost, optionally shaped as the **differential
Sharpe ratio** (Moody & Saffell), which rewards risk-adjusted gains incrementally
and is the standard choice for trading RL.

Crucially, the observation is built by the same :class:`FeatureExtractor` used live,
and the "position" feature is the agent's own last target weight — identical to how
:class:`~trade_bot.lab.rl_strategy.RLStrategy` feeds the trained policy inside the
real engine. So what the agent learns on matches what it acts on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.base import DataSource
from .features import FeatureExtractor


# Action-set presets (any tuple works; these are the common ones).
LONG_ONLY = (0.0, 0.5, 1.0)
LONG_FINE = (0.0, 0.25, 0.5, 0.75, 1.0)
LONG_SHORT = (-1.0, -0.5, 0.0, 0.5, 1.0)  # needs Config(allow_short=True) at eval


def closes_from_source(source: DataSource) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for slc in source.stream():
        for sym, bar in slc.items():
            out.setdefault(sym, []).append(bar.close)
    return out


@dataclass
class TradingEnv:
    closes: list[float]
    features: FeatureExtractor = field(default_factory=FeatureExtractor)
    action_weights: tuple[float, ...] = (0.0, 0.5, 1.0)
    cost_bps: float = 5.0
    reward: str = "dsr"  # 'dsr' | 'pnl' | 'pnl_dd'
    dsr_eta: float = 0.01
    continuous: bool = False  # if True, step() takes a float in [-1,1] (a target weight)

    def __post_init__(self):
        if len(self.closes) <= self.features.warmup + 2:
            raise ValueError("price series too short for this feature warmup")
        self._t = self.features.warmup
        self._pos = 0.0
        self._A = 0.0
        self._B = 0.0
        self._equity = 1.0
        self._peak = 1.0

    # -- gym-ish API ----------------------------------------------------- #
    @property
    def num_actions(self) -> int:
        return len(self.action_weights)

    @property
    def obs_dim(self) -> int:
        return self.features.dim

    def reset(self) -> np.ndarray:
        self._t = self.features.warmup
        self._pos = 0.0
        self._A = 0.0
        self._B = 0.0
        self._equity = 1.0
        self._peak = 1.0
        return self._obs()

    def _obs(self) -> np.ndarray:
        # Only the last `warmup` bars affect any feature, so pass a bounded window
        # instead of an ever-growing prefix (avoids O(t) allocation every step). The
        # output is identical to passing the full prefix — feature parity with
        # RLStrategy is preserved.
        lo = max(0, self._t + 1 - (self.features.warmup + 2))
        feats = self.features.extract(self.closes[lo: self._t + 1], self._pos)
        return np.asarray(feats, dtype=np.float32)

    def target_weight(self, action) -> float:
        """Map an action to a target weight: index for discrete, or a float in [-1,1]
        mapped onto the action-weight range for continuous."""
        if self.continuous:
            lo, hi = min(self.action_weights), max(self.action_weights)
            a = max(-1.0, min(1.0, float(action)))
            return lo + (a + 1.0) / 2.0 * (hi - lo)
        return self.action_weights[int(action)]

    def step(self, action):
        target_w = self.target_weight(action)
        c_t = self.closes[self._t]
        c_next = self.closes[self._t + 1]
        ret = c_next / c_t - 1.0 if c_t > 0 else 0.0
        turnover = abs(target_w - self._pos)
        pnl = target_w * ret - (self.cost_bps / 10_000.0) * turnover

        self._pos = target_w
        self._equity *= (1.0 + pnl)
        self._peak = max(self._peak, self._equity)
        self._t += 1
        done = self._t >= len(self.closes) - 1

        reward = self._shape_reward(pnl)
        info = {"equity": self._equity, "pnl": pnl, "position": self._pos,
                "drawdown": 1.0 - self._equity / self._peak}
        return self._obs(), float(reward), done, info

    def _shape_reward(self, pnl: float) -> float:
        if self.reward == "pnl":
            return pnl
        if self.reward == "pnl_dd":
            dd = 1.0 - self._equity / self._peak
            return pnl - 0.1 * dd
        # differential Sharpe ratio (incremental risk-adjusted reward)
        dA = pnl - self._A
        dB = pnl * pnl - self._B
        denom = self._B - self._A * self._A
        if denom > 1e-8:
            d = (self._B * dA - 0.5 * self._A * dB) / (denom ** 1.5)
        else:
            d = 0.0
        self._A += self.dsr_eta * dA
        self._B += self.dsr_eta * dB
        # Clip: the DSR can spike enormously while its variance estimate is still
        # tiny (early in an episode), which destabilises the policy gradient.
        return max(-5.0, min(5.0, d))


def envs_from_markets(markets, features: FeatureExtractor, **kwargs) -> list[TradingEnv]:
    """One env per single-symbol market (multi-symbol markets are skipped for RL)."""
    envs: list[TradingEnv] = []
    for m in markets:
        by_sym = closes_from_source(m.source)
        if len(by_sym) != 1:
            continue
        closes = next(iter(by_sym.values()))
        try:
            envs.append(TradingEnv(closes, features, **kwargs))
        except ValueError:
            continue
    return envs
