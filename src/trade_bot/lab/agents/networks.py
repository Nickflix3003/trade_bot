"""Small MLPs shared by the RL agents (CPU-friendly)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(64, 64)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCritic(nn.Module):
    """Separate policy and value heads over a shared torso."""

    def __init__(self, in_dim: int, n_actions: int, hidden=(64, 64)) -> None:
        super().__init__()
        if not hidden:
            raise ValueError("ActorCritic needs at least one hidden layer")
        # Build a torso for ANY non-empty hidden spec; MLP(in, hidden[-1], hidden[:-1])
        # collapses to a single Linear+Tanh when hidden==(h,), so a 1-layer spec is no
        # longer silently turned into a linear policy.
        self.torso = MLP(in_dim, hidden[-1], hidden[:-1])
        self.actor = nn.Linear(hidden[-1], n_actions)
        self.critic = nn.Linear(hidden[-1], 1)
        self._act = nn.Tanh()

    def forward(self, x: torch.Tensor):
        h = self._act(self.torso(x))
        return self.actor(h), self.critic(h).squeeze(-1)


class GaussianActorCritic(nn.Module):
    """Continuous-action actor-critic: a Gaussian policy (state-dependent mean +
    a learned log-std) over a single action, plus a value head. The action is
    tanh-squashed to [-1,1] by the env/policy."""

    def __init__(self, in_dim: int, hidden=(64, 64)) -> None:
        super().__init__()
        if not hidden:
            raise ValueError("GaussianActorCritic needs at least one hidden layer")
        self.torso = MLP(in_dim, hidden[-1], hidden[:-1])
        self.mean = nn.Linear(hidden[-1], 1)
        self.log_std = nn.Parameter(torch.zeros(1))
        self.critic = nn.Linear(hidden[-1], 1)
        self._act = nn.Tanh()

    def forward(self, x: torch.Tensor):
        h = self._act(self.torso(x))
        return self.mean(h).squeeze(-1), self.log_std, self.critic(h).squeeze(-1)
