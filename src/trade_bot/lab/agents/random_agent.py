"""The RL sanity baseline: a uniform-random policy.

Any RL agent that can't beat random action selection has learned nothing.
"""

from __future__ import annotations

import random


def random_policy(num_actions: int, seed: int = 0):
    rng = random.Random(seed)

    def policy(obs):
        return rng.randrange(num_actions)

    return policy
