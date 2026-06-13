"""Tests for the RL environment, agents, and the RLStrategy engine wrapper.

RL training is kept deliberately tiny here — we test that the pipeline runs,
produces valid actions, and plugs into the real engine, not that it makes money.
"""

from __future__ import annotations

import pytest

from trade_bot.config import Config
from trade_bot.engine import Engine
from trade_bot.lab import markets as M
from trade_bot.lab.env import TradingEnv, envs_from_markets
from trade_bot.lab.features import FeatureExtractor


@pytest.fixture
def closes():
    return M.gbm_closes(300, seed=1)


class TestTradingEnv:
    def test_reset_and_obs_dim(self, closes):
        fe = FeatureExtractor()
        env = TradingEnv(closes, fe)
        obs = env.reset()
        assert obs.shape == (fe.dim,)
        assert env.num_actions == 3

    def test_episode_runs_to_done(self, closes):
        env = TradingEnv(closes, FeatureExtractor())
        env.reset()
        steps = 0
        done = False
        while not done and steps < 10_000:
            _, r, done, info = env.step(steps % env.num_actions)
            steps += 1
        assert done
        assert "equity" in info and info["equity"] > 0

    def test_determinism(self, closes):
        e1, e2 = TradingEnv(closes, FeatureExtractor()), TradingEnv(closes, FeatureExtractor())
        e1.reset(); e2.reset()
        r1, r2, done = [], [], False
        i = 0
        while not done:
            a = i % 3
            _, x, done, _ = e1.step(a)
            _, y, _, _ = e2.step(a)
            r1.append(x); r2.append(y); i += 1
        assert r1 == r2

    def test_dsr_reward_clipped(self, closes):
        env = TradingEnv(closes, FeatureExtractor(), reward="dsr")
        env.reset()
        done = False
        i = 0
        while not done:
            _, r, done, _ = env.step((i // 7) % 3)  # change position periodically
            assert -5.0 <= r <= 5.0
            i += 1

    def test_pnl_reward_mode(self, closes):
        env = TradingEnv(closes, FeatureExtractor(), reward="pnl", cost_bps=0)
        env.reset()
        # holding full weight every step: reward should equal the bar return
        c = env.closes
        t0 = env._t
        _, r, _, _ = env.step(2)  # action 2 -> weight 1.0
        assert r == pytest.approx(c[t0 + 1] / c[t0] - 1.0)

    def test_envs_from_markets(self):
        mkts = M.synthetic_markets(seeds=(1,))
        envs = envs_from_markets(mkts, FeatureExtractor())
        assert len(envs) == len(mkts)  # all single-symbol


class TestRLAgents:
    def test_dqn_trains_and_policy_valid(self, closes):
        from trade_bot.lab.agents.dqn import train_dqn

        env = TradingEnv(closes, FeatureExtractor())
        policy, info = train_dqn([env], episodes=3, seed=0)
        obs = env.reset()
        a = policy(obs)
        assert a in range(env.num_actions)
        assert len(info["episode_returns"]) == 3

    def test_ppo_trains_and_policy_valid(self, closes):
        from trade_bot.lab.agents.ppo import train_ppo

        env = TradingEnv(closes, FeatureExtractor())
        policy, info = train_ppo([env], iterations=2, steps_per_iter=256, seed=0)
        a = policy(env.reset())
        assert a in range(env.num_actions)

    def test_random_policy(self):
        from trade_bot.lab.agents.random_agent import random_policy

        p = random_policy(3, seed=0)
        assert all(p(None) in range(3) for _ in range(20))


class TestRLStrategyInEngine:
    def test_trained_policy_runs_in_real_engine(self):
        from trade_bot.lab.rl_strategy import train_rl_strategy

        train = M.synthetic_markets(seeds=(1,))
        strat, _ = train_rl_strategy("dqn", train, episodes=3, seed=0)
        # evaluate on a held-out market through the real engine
        test_src = M.synthetic_markets(seeds=(2,))[0].source
        result = Engine(test_src, strat, Config()).run()
        assert len(result.equity_curve) > 0
        assert result.final_equity > 0
        # the RL strategy only ever emits weights in its action set (0, .5, 1)
        for sig_w in {round(f.quantity, 6) for f in result.fills}:
            assert sig_w >= 0  # long-only action set -> no shorts
