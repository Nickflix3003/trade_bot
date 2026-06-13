"""Extra TradingEnv tests covering specific gaps.

TG-08  pnl_dd reward mode: reward = pnl - 0.1 * drawdown
TG-09  TradingEnv.__post_init__ raises on a too-short price series;
       envs_from_markets skips multi-symbol markets and raises-ValueError envs.
"""

from __future__ import annotations

import pytest

from trade_bot.data.base import _MaterializedSource, slices_from_bars
from trade_bot.lab.env import TradingEnv, envs_from_markets
from trade_bot.lab.features import FeatureExtractor
from trade_bot.lab.markets import Market

from tests.conftest import bars_from_closes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_market(closes: list[float], symbol: str, name: str) -> Market:
    """Single-symbol Market backed by the given close series."""
    bars = bars_from_closes(closes, symbol=symbol)
    src = _MaterializedSource(
        slices_from_bars({symbol: bars}),
        [symbol],
        name,
    )
    return Market(name, "synthetic", src, "test market")


def _make_multi_market(closes_a: list[float], closes_b: list[float], name: str) -> Market:
    """Two-symbol Market (should be skipped by envs_from_markets)."""
    bars_a = bars_from_closes(closes_a, symbol="A")
    bars_b = bars_from_closes(closes_b, symbol="B")
    src = _MaterializedSource(
        slices_from_bars({"A": bars_a, "B": bars_b}),
        ["A", "B"],
        name,
    )
    return Market(name, "synthetic", src, "two-symbol market")


def _default_fe() -> FeatureExtractor:
    return FeatureExtractor()


def _good_closes(n: int = 200) -> list[float]:
    """Enough bars to satisfy any default-warmup env."""
    return [100.0 + i * 0.5 for i in range(n)]


# ---------------------------------------------------------------------------
# TG-08 — pnl_dd reward mode
# ---------------------------------------------------------------------------

class TestPnlDdReward:
    """reward='pnl_dd' should return pnl - 0.1 * drawdown at every step."""

    def _env(self, closes, **kw) -> TradingEnv:
        return TradingEnv(closes, _default_fe(), reward="pnl_dd", **kw)

    def test_reward_equals_formula_no_drawdown(self):
        """On the first step with rising prices equity == peak so dd == 0,
        and the reward collapses to pnl."""
        env = self._env(_good_closes(), cost_bps=0)
        env.reset()
        _, reward, _, info = env.step(2)  # action 2 → weight 1.0

        pnl = info["pnl"]
        dd = info["drawdown"]
        assert dd == pytest.approx(0.0), "no drawdown yet on first step upward"
        assert reward == pytest.approx(pnl - 0.1 * dd)

    def test_reward_equals_formula_with_drawdown(self):
        """When equity has fallen from its peak, dd > 0 and the penalty applies."""
        # Declining prices → full-long position loses equity → peak > equity
        declining = [100.0 - i * 0.5 for i in range(200)]
        env = self._env(declining, cost_bps=0)
        env.reset()
        _, _, _, info1 = env.step(2)  # step 1: take full long, equity drops
        _, reward, _, info2 = env.step(2)  # step 2: dd is now positive

        pnl = info2["pnl"]
        dd = info2["drawdown"]
        assert dd > 0.0, "equity should be below its peak by step 2"
        assert reward == pytest.approx(pnl - 0.1 * dd)

    def test_reward_formula_holds_across_full_episode(self):
        """The formula reward = pnl - 0.1 * dd must hold at every single step."""
        closes = _good_closes(150)
        env = self._env(closes, cost_bps=5.0)
        env.reset()
        done = False
        step = 0
        while not done:
            action = step % env.num_actions
            _, reward, done, info = env.step(action)
            expected = info["pnl"] - 0.1 * info["drawdown"]
            assert reward == pytest.approx(expected, rel=1e-9), (
                f"step {step}: reward {reward} != pnl - 0.1*dd {expected}"
            )
            step += 1

    def test_pnl_dd_distinct_from_pnl_when_drawdown_nonzero(self):
        """Sanity: pnl_dd and pnl modes must produce different rewards when dd>0."""
        declining = [100.0 - i * 0.5 for i in range(200)]
        fe = _default_fe()
        env_dd = TradingEnv(declining, fe, reward="pnl_dd", cost_bps=0)
        env_pnl = TradingEnv(declining, fe, reward="pnl", cost_bps=0)
        env_dd.reset()
        env_pnl.reset()
        # Take two steps so dd is positive on step 2
        env_dd.step(2); env_pnl.step(2)
        _, r_dd, _, info_dd = env_dd.step(2)
        _, r_pnl, _, _ = env_pnl.step(2)

        dd = info_dd["drawdown"]
        assert dd > 0.0
        assert r_dd != pytest.approx(r_pnl)
        # The dd mode should penalise: r_dd < r_pnl
        assert r_dd < r_pnl


# ---------------------------------------------------------------------------
# TG-09a — __post_init__ raises on a too-short series
# ---------------------------------------------------------------------------

class TestPostInitTooShort:
    """TradingEnv.__post_init__ raises ValueError when len(closes) <= warmup + 2."""

    def test_raises_at_warmup_plus_2(self):
        fe = _default_fe()
        threshold = fe.warmup + 2
        short_closes = [100.0] * threshold  # len == warmup + 2 — should raise
        with pytest.raises(ValueError, match="too short"):
            TradingEnv(short_closes, fe)

    def test_raises_at_warmup_plus_1(self):
        fe = _default_fe()
        short_closes = [100.0] * (fe.warmup + 1)
        with pytest.raises(ValueError, match="too short"):
            TradingEnv(short_closes, fe)

    def test_raises_at_warmup_exactly(self):
        fe = _default_fe()
        short_closes = [100.0] * fe.warmup
        with pytest.raises(ValueError, match="too short"):
            TradingEnv(short_closes, fe)

    def test_does_not_raise_at_warmup_plus_3(self):
        fe = _default_fe()
        ok_closes = [100.0] * (fe.warmup + 3)  # len == warmup + 3 — should succeed
        env = TradingEnv(ok_closes, fe)
        assert env is not None

    def test_error_message_is_informative(self):
        fe = _default_fe()
        with pytest.raises(ValueError) as exc_info:
            TradingEnv([100.0] * (fe.warmup + 2), fe)
        assert "too short" in str(exc_info.value)

    def test_custom_feature_extractor_warmup_respected(self):
        """A slimmer FeatureExtractor has a lower warmup; only its threshold applies."""
        slim_fe = FeatureExtractor(
            return_horizons=(1, 5),
            momentum_windows=(10,),
            vol_window=10,
            rsi_window=10,
            zscore_window=10,
            drawdown_window=20,
        )
        warmup = slim_fe.warmup
        # exactly at the boundary — should raise
        with pytest.raises(ValueError):
            TradingEnv([100.0] * (warmup + 2), slim_fe)
        # one more — should succeed
        env = TradingEnv([100.0] * (warmup + 3), slim_fe)
        assert env is not None


# ---------------------------------------------------------------------------
# TG-09b — envs_from_markets skips multi-symbol and ValueError markets
# ---------------------------------------------------------------------------

class TestEnvsFromMarkets:
    """envs_from_markets: multi-symbol markets and too-short markets are silently skipped."""

    def test_multi_symbol_market_is_skipped(self):
        closes = _good_closes()
        multi = _make_multi_market(closes, closes, "multi")
        fe = _default_fe()
        envs = envs_from_markets([multi], fe)
        assert envs == [], "multi-symbol market must be skipped"

    def test_too_short_market_is_skipped(self):
        fe = _default_fe()
        # len == warmup + 2 triggers ValueError in TradingEnv
        short_closes = [100.0] * (fe.warmup + 2)
        short_mkt = _make_market(short_closes, "X", "short")
        envs = envs_from_markets([short_mkt], fe)
        assert envs == [], "too-short market must be skipped"

    def test_good_market_is_kept(self):
        fe = _default_fe()
        good_mkt = _make_market(_good_closes(), "G", "good")
        envs = envs_from_markets([good_mkt], fe)
        assert len(envs) == 1
        assert isinstance(envs[0], TradingEnv)

    def test_mixed_list_keeps_only_valid_single_symbol_markets(self):
        """Three markets: 1 good, 1 multi-symbol, 1 too-short → only 1 env returned."""
        fe = _default_fe()
        good_mkt = _make_market(_good_closes(), "G", "good")
        multi_mkt = _make_multi_market(_good_closes(), _good_closes(), "multi")
        short_mkt = _make_market([100.0] * (fe.warmup + 2), "S", "short")

        envs = envs_from_markets([good_mkt, multi_mkt, short_mkt], fe)
        assert len(envs) == 1

    def test_empty_market_list_returns_empty(self):
        envs = envs_from_markets([], _default_fe())
        assert envs == []

    def test_all_multi_symbol_returns_empty(self):
        fe = _default_fe()
        markets = [
            _make_multi_market(_good_closes(), _good_closes(), f"multi{i}")
            for i in range(3)
        ]
        envs = envs_from_markets(markets, fe)
        assert envs == []

    def test_all_too_short_returns_empty(self):
        fe = _default_fe()
        markets = [
            _make_market([100.0] * (fe.warmup + 2), f"S{i}", f"short{i}")
            for i in range(3)
        ]
        envs = envs_from_markets(markets, fe)
        assert envs == []

    def test_kwargs_forwarded_to_env(self):
        """Extra kwargs (e.g. reward mode, cost_bps) are forwarded to each TradingEnv."""
        fe = _default_fe()
        good_mkt = _make_market(_good_closes(), "G", "good")
        envs = envs_from_markets([good_mkt], fe, reward="pnl_dd", cost_bps=0.0)
        assert len(envs) == 1
        assert envs[0].reward == "pnl_dd"
        assert envs[0].cost_bps == 0.0
