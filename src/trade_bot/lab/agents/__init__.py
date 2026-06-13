"""Deep-RL agents (PyTorch). Imported lazily so the rest of the lab stays torch-free.

* ``dqn`` — Deep Q-Network with experience replay + target net (discrete actions).
* ``ppo`` — Proximal Policy Optimization actor-critic (discrete actions).
* ``random_agent`` — a uniform-random policy, the RL sanity baseline.

Each trainer returns a ``policy`` callable ``obs -> action_index`` that
:class:`~trade_bot.lab.rl_strategy.RLStrategy` wraps for evaluation in the engine.
"""

from __future__ import annotations

__all__ = ["train_dqn", "train_ppo", "random_policy"]


def __getattr__(name):  # lazy re-export to avoid importing torch eagerly
    if name == "train_dqn":
        from .dqn import train_dqn
        return train_dqn
    if name == "train_ppo":
        from .ppo import train_ppo
        return train_ppo
    if name == "random_policy":
        from .random_agent import random_policy
        return random_policy
    raise AttributeError(name)
