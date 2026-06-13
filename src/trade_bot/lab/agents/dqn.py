"""Deep Q-Network: experience replay + target network, discrete actions.

Trains across a list of :class:`~trade_bot.lab.env.TradingEnv` (one per training
market) so the policy must generalise across market moods rather than memorising
one price path. Returns a greedy ``policy(obs) -> action`` callable.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .networks import MLP


def train_dqn(
    envs,
    *,
    episodes: int = 200,
    hidden=(64, 64),
    lr: float = 1e-3,
    gamma: float = 0.99,
    batch_size: int = 64,
    buffer_size: int = 20_000,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_frac: float = 0.6,
    target_sync: int = 10,
    grad_clip: float = 5.0,
    seed: int = 0,
    log=None,
):
    if not envs:
        raise ValueError("need at least one training env")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    obs_dim = envs[0].obs_dim
    n_act = envs[0].num_actions

    q = MLP(obs_dim, n_act, hidden)
    tgt = MLP(obs_dim, n_act, hidden)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    replay: deque = deque(maxlen=buffer_size)
    loss_fn = nn.SmoothL1Loss()

    decay_eps = max(1, int(episodes * eps_decay_frac))
    returns_log: list[float] = []

    def act(obs, eps):
        if rng.random() < eps:
            return rng.randrange(n_act)
        with torch.no_grad():
            qv = q(torch.from_numpy(obs).float().unsqueeze(0))
            return int(torch.argmax(qv, dim=1).item())

    def learn():
        batch = rng.sample(replay, batch_size)
        obs = torch.from_numpy(np.array([b[0] for b in batch], dtype=np.float32))
        act_ = torch.tensor([b[1] for b in batch]).long().unsqueeze(1)
        rew = torch.tensor([b[2] for b in batch]).float()
        nobs = torch.from_numpy(np.array([b[3] for b in batch], dtype=np.float32))
        done = torch.tensor([b[4] for b in batch]).float()
        qsa = q(obs).gather(1, act_).squeeze(1)
        with torch.no_grad():
            # Double DQN: SELECT the next action with the online net, EVALUATE it with
            # the target net. Using the target net for both (vanilla DQN) overestimates
            # Q-values via the max operator — a real problem on noisy trading rewards.
            next_actions = q(nobs).argmax(dim=1, keepdim=True)
            next_q = tgt(nobs).gather(1, next_actions).squeeze(1)
            target = rew + gamma * next_q * (1.0 - done)
        loss = loss_fn(qsa, target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), grad_clip)
        opt.step()
        return float(loss.item())

    for ep in range(episodes):
        env = envs[ep % len(envs)] if len(envs) > 1 else envs[0]
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        obs = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            a = act(obs, eps)
            nobs, r, done, _ = env.step(a)
            replay.append((obs, a, r, nobs, float(done)))
            obs = nobs
            ep_ret += r
            if len(replay) >= batch_size:
                learn()
        if ep % target_sync == 0:
            tgt.load_state_dict(q.state_dict())
        returns_log.append(ep_ret)
        if log and ep % max(1, episodes // 10) == 0:
            log(f"DQN ep {ep:>4d}/{episodes}  eps={eps:.2f}  ep_reward={ep_ret:+.3f}")

    q.eval()

    def policy(obs):
        with torch.no_grad():
            qv = q(torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0))
            return int(torch.argmax(qv, dim=1).item())

    return policy, {"episode_returns": returns_log, "model": q}
