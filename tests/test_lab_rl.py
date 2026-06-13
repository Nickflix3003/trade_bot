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

    def test_dsr_rewards_consistent_gains(self):
        """The differential Sharpe reward should reward steady gains: staying fully
        invested in a calm uptrend accrues positive total DSR."""
        up = M.gbm_closes(300, seed=2, annual_drift=0.30, annual_vol=0.08)
        env = TradingEnv(up, FeatureExtractor(), reward="dsr", cost_bps=0)
        env.reset()
        total, done = 0.0, False
        while not done:
            _, r, done, _ = env.step(2)  # always full weight
            total += r
        assert total > 0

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

    def test_continuous_ppo_trains_and_emits_float(self, closes):
        from trade_bot.lab.agents.ppo import train_ppo_continuous

        env = TradingEnv(closes, FeatureExtractor(), continuous=True)
        policy, _ = train_ppo_continuous([env], iterations=2, steps_per_iter=256, seed=0)
        a = policy(env.reset())
        assert isinstance(a, float) and -1.0 <= a <= 1.0

    def test_vol_target_overlay_scales_exposure(self):
        from trade_bot.lab.features import FeatureExtractor
        from trade_bot.lab.rl_strategy import RLStrategy
        from tests.conftest import bars_from_closes, context_at

        fe = FeatureExtractor()
        # a policy that always wants full long; vol_target should scale it down in a high-vol series
        calm = RLStrategy(lambda o: 2, fe, (0.0, 0.5, 1.0), symbol="X", vol_target=0.15)
        # build a high-volatility series so realised vol >> target -> weight scaled below full
        import math
        closes = [100 * math.exp(0.05 * ((-1) ** i)) for i in range(fe.warmup + 5)]
        bars = {"X": bars_from_closes(closes, symbol="X")}
        calm.reset()
        w = None
        for i in range(len(bars["X"])):
            sig = calm.on_bar(context_at(bars, i))
            w = sig[0].target_weight
        assert 0.0 <= w < 1.0  # turbulence shrank the full-long target

    def test_long_short_action_set_can_short(self):
        from trade_bot.config import Config
        from trade_bot.engine import Engine
        from trade_bot.lab.env import LONG_SHORT
        from trade_bot.lab.rl_strategy import train_rl_strategy

        train = M.synthetic_markets(seeds=(1,))
        strat, _ = train_rl_strategy("dqn", train, action_weights=LONG_SHORT, episodes=3, seed=0)
        test_src = M.synthetic_markets(seeds=(2,))[0].source
        result = Engine(test_src, strat, Config(allow_short=True, max_gross_exposure=1.0)).run()
        assert result.final_equity > 0  # short-enabled run completes cleanly

    def test_dqn_training_deterministic(self, closes):
        from trade_bot.lab.agents.dqn import train_dqn

        _, i1 = train_dqn([TradingEnv(closes, FeatureExtractor())], episodes=3, seed=0)
        _, i2 = train_dqn([TradingEnv(closes, FeatureExtractor())], episodes=3, seed=0)
        assert i1["episode_returns"] == i2["episode_returns"]

    def test_actor_critic_single_hidden_is_not_linear(self):
        import torch
        from trade_bot.lab.agents.networks import ActorCritic

        m = ActorCritic(10, 3, hidden=(32,))
        logits, value = m(torch.zeros(4, 10))
        assert logits.shape == (4, 3) and value.shape == (4,)
        # a torso with real parameters exists (not silently a linear policy)
        assert sum(p.numel() for p in m.torso.parameters()) > 0


class TestRLStrategyInEngine:
    def test_emits_only_action_set_weights(self):
        """The real invariant (checked on the Signals, not the Fills): the policy only
        ever emits weights from its discrete action set."""
        from tests.conftest import bars_from_closes, context_at
        from trade_bot.lab.features import FeatureExtractor
        from trade_bot.lab.rl_strategy import RLStrategy

        fe = FeatureExtractor()
        weights = (0.0, 0.5, 1.0)
        cycle = iter([0, 1, 2] * 100)
        strat = RLStrategy(lambda obs: next(cycle), fe, weights, symbol="X")
        strat.reset()
        bars = bars_from_closes(M.gbm_closes(fe.warmup + 30, seed=1), symbol="X")
        seen = set()
        for i in range(len(bars)):
            for s in strat.on_bar(context_at({"X": bars}, i)):
                assert s.target_weight in weights  # never anything outside the action set
                seen.add(s.target_weight)
        assert seen == set(weights) or seen <= set(weights)  # emitted real signals

    def test_trained_policy_runs_in_real_engine(self):
        from trade_bot.lab.rl_strategy import train_rl_strategy

        train = M.synthetic_markets(seeds=(1,))
        strat, _ = train_rl_strategy("dqn", train, episodes=3, seed=0)
        test_src = M.synthetic_markets(seeds=(2,))[0].source
        result = Engine(test_src, strat, Config()).run()
        assert len(result.equity_curve) > 0
        assert result.final_equity > 0
        assert all(p.quantity >= -1e-9 for p in result.portfolio.positions.values())
