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
        self.torso = MLP(in_dim, hidden[-1], hidden[:-1]) if len(hidden) > 1 else None
        torso_out = hidden[-1] if self.torso is not None else in_dim
        self.actor = nn.Linear(torso_out, n_actions)
        self.critic = nn.Linear(torso_out, 1)
        self._act = nn.Tanh()

    def forward(self, x: torch.Tensor):
        h = self._act(self.torso(x)) if self.torso is not None else x
        return self.actor(h), self.critic(h).squeeze(-1)
