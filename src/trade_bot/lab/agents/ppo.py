"""Proximal Policy Optimization (clip) with GAE — discrete actions.

Collects rollouts across the training envs, computes generalized advantage
estimates, and updates the actor-critic with the clipped surrogate objective.
Returns a greedy ``policy(obs) -> argmax action`` callable.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from .networks import ActorCritic, GaussianActorCritic


def _rollout(env, model, steps):
    """Collect up to ``steps`` transitions, resetting envs as episodes end."""
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    obs = env.reset()
    collected = 0
    while collected < steps:
        ot = torch.from_numpy(obs).float().unsqueeze(0)
        with torch.no_grad():
            logits, value = model(ot)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            logp = dist.log_prob(a)
        nobs, r, done, _ = env.step(int(a.item()))
        obs_buf.append(obs)
        act_buf.append(int(a.item()))
        logp_buf.append(float(logp.item()))
        val_buf.append(float(value.item()))
        rew_buf.append(r)
        done_buf.append(float(done))
        obs = nobs
        collected += 1
        if done:
            obs = env.reset()
    # bootstrap value of final state
    with torch.no_grad():
        _, last_v = model(torch.from_numpy(obs).float().unsqueeze(0))
    return obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, float(last_v.item())


def _gae(rew, val, done, last_v, gamma, lam):
    adv = [0.0] * len(rew)
    gae = 0.0
    next_v = last_v
    for t in reversed(range(len(rew))):
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * next_v * nonterminal - val[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
        next_v = val[t]
    ret = [a + v for a, v in zip(adv, val)]
    return adv, ret


def train_ppo(
    envs,
    *,
    iterations: int = 120,
    steps_per_iter: int = 2048,
    hidden=(64, 64),
    lr: float = 3e-4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    epochs: int = 4,
    minibatch: int = 256,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    grad_clip: float = 0.5,
    seed: int = 0,
    log=None,
):
    if not envs:
        raise ValueError("need at least one training env")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    obs_dim = envs[0].obs_dim
    n_act = envs[0].num_actions
    model = ActorCritic(obs_dim, n_act, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    reward_log: list[float] = []

    for it in range(iterations):
        env = envs[it % len(envs)] if len(envs) > 1 else envs[0]
        obs_b, act_b, logp_b, val_b, rew_b, done_b, last_v = _rollout(env, model, steps_per_iter)
        adv, ret = _gae(rew_b, val_b, done_b, last_v, gamma, lam)

        obs_t = torch.from_numpy(np.array(obs_b, dtype=np.float32))
        act_t = torch.tensor(act_b).long()
        logp_old = torch.tensor(logp_b).float()
        val_old = torch.tensor(val_b).float()
        adv_t = torch.tensor(adv).float()
        ret_t = torch.tensor(ret).float()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(obs_b)
        idx = np.arange(n)
        for _ in range(epochs):
            np.random.shuffle(idx)
            for start in range(0, n, minibatch):
                mb = idx[start:start + minibatch]
                mb_t = torch.from_numpy(mb)
                logits, value = model(obs_t[mb_t])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_t[mb_t])
                ratio = torch.exp(logp - logp_old[mb_t])
                a_mb = adv_t[mb_t]
                surr1 = ratio * a_mb
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a_mb
                policy_loss = -torch.min(surr1, surr2).mean()
                # Clipped value loss (PPO): keep the critic from taking large steps
                # away from its rollout prediction, which can destabilise training.
                v_clipped = val_old[mb_t] + (value - val_old[mb_t]).clamp(-clip, clip)
                vl1 = (value - ret_t[mb_t]).pow(2)
                vl2 = (v_clipped - ret_t[mb_t]).pow(2)
                value_loss = 0.5 * torch.max(vl1, vl2).mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

        rollout_return = float(np.sum(rew_b))  # total reward over the rollout (a sum)
        reward_log.append(rollout_return)
        if log and it % max(1, iterations // 10) == 0:
            log(f"PPO iter {it:>4d}/{iterations}  rollout_return={rollout_return:+.3f}")

    model.eval()

    def policy(obs):
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0))
            return int(torch.argmax(logits, dim=1).item())

    return policy, {"rollout_rewards": reward_log, "model": model}


def train_ppo_continuous(
    envs,
    *,
    iterations: int = 120,
    steps_per_iter: int = 2048,
    hidden=(64, 64),
    lr: float = 3e-4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    epochs: int = 4,
    minibatch: int = 256,
    ent_coef: float = 0.0,
    vf_coef: float = 0.5,
    grad_clip: float = 0.5,
    seed: int = 0,
    log=None,
):
    """Continuous-action PPO with a tanh-squashed Gaussian policy. The env must be
    built with ``continuous=True``; the returned policy maps observations to a float
    in [-1,1] (the env scales that onto the action-weight range)."""
    if not envs:
        raise ValueError("need at least one training env")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GaussianActorCritic(envs[0].obs_dim, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    reward_log: list[float] = []

    def _logp(dist, raw, squashed):
        # log N(raw) with the tanh change-of-variables correction
        return dist.log_prob(raw) - torch.log(1.0 - squashed.pow(2) + 1e-6)

    for it in range(iterations):
        env = envs[it % len(envs)] if len(envs) > 1 else envs[0]
        obs = env.reset()
        obs_b, raw_b, logp_b, val_b, rew_b, done_b = [], [], [], [], [], []
        for _ in range(steps_per_iter):
            ot = torch.from_numpy(obs).float().unsqueeze(0)
            with torch.no_grad():
                mean, log_std, value = model(ot)
                dist = torch.distributions.Normal(mean, log_std.exp())
                raw = dist.sample()
                squashed = torch.tanh(raw)
                logp = _logp(dist, raw, squashed)
            nobs, r, done, _ = env.step(float(squashed.item()))
            obs_b.append(obs); raw_b.append(float(raw.item())); logp_b.append(float(logp.item()))
            val_b.append(float(value.item())); rew_b.append(r); done_b.append(float(done))
            obs = nobs
            if done:
                obs = env.reset()
        with torch.no_grad():
            _, _, last_v = model(torch.from_numpy(obs).float().unsqueeze(0))
        adv, ret = _gae(rew_b, val_b, done_b, float(last_v.item()), gamma, lam)

        obs_t = torch.from_numpy(np.array(obs_b, dtype=np.float32))
        raw_t = torch.tensor(raw_b).float()
        logp_old = torch.tensor(logp_b).float()
        val_old = torch.tensor(val_b).float()
        adv_t = torch.tensor(adv).float()
        ret_t = torch.tensor(ret).float()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(obs_b)
        idx = np.arange(n)
        for _ in range(epochs):
            np.random.shuffle(idx)
            for start in range(0, n, minibatch):
                mb = torch.from_numpy(idx[start:start + minibatch])
                mean, log_std, value = model(obs_t[mb])
                dist = torch.distributions.Normal(mean, log_std.exp())
                raw = raw_t[mb]
                logp = _logp(dist, raw, torch.tanh(raw))
                ratio = torch.exp(logp - logp_old[mb])
                a_mb = adv_t[mb]
                surr1 = ratio * a_mb
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a_mb
                policy_loss = -torch.min(surr1, surr2).mean()
                v_clipped = val_old[mb] + (value - val_old[mb]).clamp(-clip, clip)
                value_loss = 0.5 * torch.max((value - ret_t[mb]).pow(2),
                                             (v_clipped - ret_t[mb]).pow(2)).mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

        reward_log.append(float(np.sum(rew_b)))
        if log and it % max(1, iterations // 10) == 0:
            log(f"PPO-cont iter {it:>4d}/{iterations}  rollout_return={reward_log[-1]:+.3f}")

    model.eval()

    def policy(obs):
        with torch.no_grad():
            mean, _, _ = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0))
            return float(torch.tanh(mean).item())  # deterministic action in [-1,1]

    return policy, {"rollout_rewards": reward_log, "model": model}
