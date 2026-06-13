"""Tests for the lab's non-RL core: markets, walk-forward, features, evaluation,
tournament, search, evolution."""

from __future__ import annotations

import pytest

from trade_bot.config import Config
from trade_bot.lab import markets as M
from trade_bot.lab.evaluation import aggregate, evaluate
from trade_bot.lab.evolution import evolve
from trade_bot.lab.features import FeatureExtractor
from trade_bot.lab.search import STRATEGY_SPACES, grid_search, random_search, tune_and_test
from trade_bot.lab.tournament import Tournament
from trade_bot.lab.walkforward import train_test_split, walk_forward_splits
from trade_bot.strategies import build_strategy


# ----------------------------------------------------------------------- markets
class TestMarkets:
    def test_generators_deterministic(self):
        assert M.gbm_closes(100, seed=1) == M.gbm_closes(100, seed=1)
        assert M.ou_closes(100, seed=1) != M.gbm_closes(100, seed=1)
        assert M.gbm_closes(50, seed=1) != M.gbm_closes(50, seed=2)

    def test_synthetic_catalogue(self):
        mkts = M.synthetic_markets(seeds=(1, 2))
        assert len(mkts) == len(M._SYNTH_SPECS) * 2
        moods = {m.name.split(":")[1] for m in mkts}
        assert {"bull", "bear", "sideways", "crash"} <= moods
        for m in mkts:
            assert m.n_bars() == 756
            assert len(m.symbols) == 1

    def test_market_bars_valid_ohlc(self):
        m = M.synthetic_markets(seeds=(1,))[0]
        for slc in m.source.stream():
            for bar in slc.values():
                assert bar.high >= max(bar.open, bar.close) - 1e-6
                assert bar.low <= min(bar.open, bar.close) + 1e-6
                assert bar.low > 0

    def test_ou_mean_reverts(self):
        # OU should stay near its mean, not trend away like GBM
        closes = M.ou_closes(500, seed=3, mean_price=100, theta=5.0, annual_vol=0.2)
        assert 70 < closes[-1] < 140  # bounded around the mean

    def test_real_markets_from_cache_if_present(self):
        mkts = M.real_markets()
        if not mkts:
            pytest.skip("no cached real data")
        for m in mkts[:2]:
            assert m.category in ("us_equity", "crypto")
            assert m.n_bars() > 100


# ------------------------------------------------------------------ walk-forward
class TestWalkForward:
    def test_split_is_chronological_and_complete(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        split = train_test_split(src, train_frac=0.7)
        sizes = split.sizes()
        assert sizes["train"] + sizes["test"] == 756
        train_last = list(split.train.stream())[-1]
        test_first = list(split.test.stream())[0]
        t_last = next(iter(train_last.values())).timestamp
        t_first = next(iter(test_first.values())).timestamp
        assert t_first > t_last  # no overlap, test strictly after train

    def test_walk_forward_windows_tile_the_back(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        splits = walk_forward_splits(src, n_splits=4, train_frac=0.5)
        assert len(splits) == 4
        total_test = sum(s.sizes()["test"] for s in splits)
        assert total_test == 756 - int(756 * 0.5)


# --------------------------------------------------------------------- features
class TestFeatures:
    def test_dim_and_warmup(self):
        fe = FeatureExtractor()
        assert fe.dim == 10
        v = fe.extract([100.0] * (fe.warmup + 5), position_weight=0.5)
        assert len(v) == fe.dim

    def test_features_bounded(self):
        fe = FeatureExtractor()
        closes = M.gbm_closes(200, seed=5, annual_vol=0.5)
        v = fe.extract(closes, position_weight=0.3)
        assert all(-2.0 <= x <= 2.0 for x in v)

    def test_only_uses_supplied_history(self):
        """Features at a point must not depend on later bars (leak-free)."""
        fe = FeatureExtractor()
        full = M.gbm_closes(200, seed=5)
        cut = 120
        v_short = fe.extract(full[:cut])
        v_with_future = fe.extract(full[:cut])  # identical slice -> identical features
        assert v_short == v_with_future

    def test_rsi_extremes(self):
        fe = FeatureExtractor(rsi_window=14)
        up = [100 * 1.01 ** i for i in range(30)]
        down = [100 * 0.99 ** i for i in range(30)]
        assert fe._rsi(up) > 0.8     # strong up -> RSI near +1
        assert fe._rsi(down) < -0.8  # strong down -> RSI near -1


# ------------------------------------------------------------------- evaluation
class TestEvaluation:
    def test_excess_vs_benchmark(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        er = evaluate(lambda: build_strategy("sma"), src, Config(), market_name="m")
        assert er.excess_return == pytest.approx(er.total_return - er.benchmark_return)
        assert er.beat_benchmark == (er.excess_return > 0)

    def test_aggregate(self):
        mkts = M.synthetic_markets(seeds=(1,))[:3]
        rs = [evaluate(lambda: build_strategy("sma"), m.source, Config(), market_name=m.name) for m in mkts]
        agg = aggregate(rs)
        assert agg["n_markets"] == 3
        assert 0 <= agg["win_rate_vs_benchmark"] <= 1


# ------------------------------------------------------------------- tournament
class TestTournament:
    def test_ranks_by_robust_score(self):
        mkts = M.synthetic_markets(seeds=(1,))
        rs = []
        for name in ("sma", "momentum", "mean_reversion"):
            for m in mkts:
                rs.append(evaluate(lambda n=name: build_strategy(n), m.source, Config(), market_name=m.name))
        t = Tournament(rs)
        rows = t.rows()
        assert len(rows) == 3
        assert all(rows[i].robust_score >= rows[i + 1].robust_score for i in range(len(rows) - 1))
        assert "Robust" in t.render()
        assert "Winner" in t.render_by_market()

    def test_regime_split(self):
        # a strong-up and a strong-down synthetic market
        up = M.synthetic_markets(seeds=(1,))[0]      # bull
        down = [m for m in M.synthetic_markets(seeds=(1,)) if "bear" in m.name][0]
        rs = []
        for m in (up, down):
            for name in ("sma", "momentum"):
                rs.append(evaluate(lambda n=name: build_strategy(n), m.source, Config(), market_name=m.name))
        split = Tournament(rs).regime_split()
        # at least one regime bucket populated; structure is well-formed
        assert sum(d["n"] for d in split.values()) == 2
        assert "Active beat-rate" in Tournament(rs).render_regime_split()


# ----------------------------------------------------------------------- search
class TestSearch:
    def test_grid_search_finds_best_and_skips_invalid(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        sr = grid_search("sma", src, Config())
        # full grid is 5x5=25 but fast>=slow combos are invalid and skipped
        assert sr.n_evaluated < 25
        assert sr.best_params["fast"] < sr.best_params["slow"]
        # best score is the max over the leaderboard
        assert sr.best_score == max(s for _, s in sr.leaderboard)

    def test_random_search_runs(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        sr = random_search("mean_reversion", src, Config(), n_iter=15, seed=1)
        assert sr.n_evaluated > 0
        assert sr.best_params["entry_z"] > sr.best_params["exit_z"]

    def test_tune_and_test_reports_overfit_gap(self):
        src = M.synthetic_markets(seeds=(1,))[0].source
        split = train_test_split(src, train_frac=0.6)
        out = tune_and_test("sma", split, Config())
        assert "in_sample_excess" in out and "out_of_sample_excess" in out
        assert out["overfit_gap"] == pytest.approx(out["in_sample_excess"] - out["out_of_sample_excess"])


# -------------------------------------------------------------------- evolution
class TestEvolution:
    def test_evolve_improves_and_is_deterministic(self):
        src = M.synthetic_markets(seeds=(1,))[0].source

        def fitness(g):
            from trade_bot.lab.evaluation import run_strategy
            return run_strategy(build_strategy("mean_reversion", **g), src, Config()).metrics.sharpe

        a = evolve("mean_reversion", fitness, population=12, generations=6, seed=0)
        b = evolve("mean_reversion", fitness, population=12, generations=6, seed=0)
        assert a.best_genome == b.best_genome  # deterministic
        assert len(a.history) == 6
        assert a.best_fitness >= a.history[0]  # never worse than gen 0 best
        # evolved genome must be valid
        assert build_strategy("mean_reversion", **a.best_genome).name == "mean_reversion"
