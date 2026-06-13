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
from trade_bot.lab.significance import (
    beat_rate_pvalue,
    binom_tail_ge,
    binom_tail_le,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    prob_at_least_one,
    probabilistic_sharpe_ratio,
)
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

    def test_higher_theta_reverts_faster(self):
        import statistics as st
        slow = M.ou_closes(500, seed=3, theta=2.0)
        fast = M.ou_closes(500, seed=3, theta=15.0)
        # faster reversion -> tighter spread around the mean
        assert st.pstdev(fast) < st.pstdev(slow)

    def test_crash_mood_is_not_a_bear(self):
        # the 'crash' spec must be a calm uptrend with crashes, NOT net-negative drift
        import math
        ratios = []
        for s in range(1, 11):
            c = M.jump_diffusion_closes(756, seed=s, annual_drift=0.48, jump_prob=0.012, jump_mean=-0.14)
            ratios.append(c[-1] / c[0])
        # mean 3-year growth should be clearly positive (target ~+6%/yr net)
        assert sum(ratios) / len(ratios) > 1.0

    def test_stochvol_has_volatility_clustering(self):
        def ac1_sq_returns(closes):
            rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
            sq = [r * r for r in rets]
            m = sum(sq) / len(sq)
            num = sum((sq[i] - m) * (sq[i - 1] - m) for i in range(1, len(sq)))
            den = sum((x - m) ** 2 for x in sq)
            return num / den if den else 0.0
        sv = ac1_sq_returns(M.stochvol_closes(2000, seed=1))
        gbm = ac1_sq_returns(M.gbm_closes(2000, seed=1))
        assert sv > 0.05          # real clustering
        assert sv > gbm + 0.03    # clearly more than plain GBM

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

    def test_every_split_train_precedes_test(self):
        """For ALL splits (rolling and anchored): train ends strictly before test
        begins, and consecutive test windows are contiguous and non-overlapping."""
        src = M.synthetic_markets(seeds=(1,))[0].source
        for anchored in (False, True):
            splits = walk_forward_splits(src, n_splits=4, train_frac=0.5, anchored=anchored)
            prev_test_last = None
            for s in splits:
                tr = [next(iter(x.values())).timestamp for x in s.train.stream()]
                te = [next(iter(x.values())).timestamp for x in s.test.stream()]
                assert tr[-1] < te[0]  # no look-ahead within a split
                if prev_test_last is not None:
                    assert te[0] > prev_test_last  # test windows advance, no overlap
                prev_test_last = te[-1]
            if anchored:
                # anchored: every train window starts at the very first bar
                firsts = [next(iter(next(s.train.stream()).values())).timestamp for s in splits]
                assert len(set(firsts)) == 1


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

    def test_uses_only_a_bounded_recent_window(self):
        """A real leak-free check: features depend only on the recent window, never on
        full-sample statistics. Perturbing a bar far in the past (beyond every window)
        must NOT change the current feature vector."""
        fe = FeatureExtractor()
        full = M.gbm_closes(200, seed=5)
        v1 = fe.extract(full, position_weight=0.4)
        # halve a bar in the distant past (index 0, well beyond the 60-bar max window)
        perturbed = [full[0] * 0.5] + full[1:]
        v2 = fe.extract(perturbed, position_weight=0.4)
        assert v1 == v2  # no full-sample / future dependence
        # ...whereas changing the most recent bar DOES move the features (sanity)
        moved = full[:-1] + [full[-1] * 1.05]
        assert fe.extract(moved, 0.4) != v1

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
        er = evaluate(lambda: build_strategy("sma"), src, Config(), market_name="m", keep_run=True)
        assert er.excess_return == pytest.approx(er.total_return - er.benchmark_return)
        assert er.beat_benchmark == (er.excess_return > 0)
        # strategy was evaluated over the FULL source timeline (same data the
        # benchmark sees, since both run the same source through the same engine)
        n_bars = sum(1 for _ in src.stream())
        assert len(er.run.equity_curve) == n_bars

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

    def test_regime_split_buckets_and_significance(self):
        # a strong-up (bull) and a strong-down (bear) synthetic market
        up = M.synthetic_markets(seeds=(1,))[0]      # bull
        down = [m for m in M.synthetic_markets(seeds=(1,)) if "bear" in m.name][0]
        rs = []
        for m in (up, down):
            rs.append(evaluate(lambda: build_strategy("sma"), m.source, Config(), market_name=m.name))
        split = Tournament(rs).regime_split(method="sma")
        # each market lands in the correct regime bucket
        assert "up (≥ +10%)" in split and split["up (≥ +10%)"]["n"] == 1
        assert "down (≤ −10%)" in split and split["down (≤ −10%)"]["n"] == 1
        # significance fields present and sane
        for d in split.values():
            assert 0.0 <= d["pvalue"] <= 1.0
            assert 0.0 <= d["beat_rate"] <= 1.0
        assert "p (vs 50%)" in Tournament(rs).render_regime_split()

    def test_leaderboard_reports_pvalue(self):
        mkts = M.synthetic_markets(seeds=(1,))
        rs = [evaluate(lambda: build_strategy("sma"), m.source, Config(), market_name=m.name) for m in mkts]
        row = Tournament(rs).rows()[0]
        assert 0.0 <= row.beat_pvalue <= 1.0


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


# ----------------------------------------------------------------- significance
class TestSignificance:
    def test_binom_tail(self):
        assert binom_tail_ge(0, 5) == pytest.approx(1.0)
        assert binom_tail_ge(6, 5) == 0.0
        assert binom_tail_ge(5, 5, 0.5) == pytest.approx(0.5 ** 5)

    def test_beat_rate_pvalue(self):
        # 8/8 under a coin flip is 0.5^8 -- small but NOT the "100%" the artifact gave
        assert beat_rate_pvalue(8, 8, 0.5) == pytest.approx(0.5 ** 8)
        assert beat_rate_pvalue(4, 8, 0.5) > 0.5  # at chance

    def test_any_of_n_is_near_certain(self):
        # the multiple-comparisons trap: any-of-11 beats ~100% of the time under null
        assert prob_at_least_one(11, 0.5) > 0.999

    def test_binom_tail_le_boundaries(self):
        assert binom_tail_le(5, 5) == pytest.approx(1.0)   # k >= n
        assert binom_tail_le(-1, 5) == 0.0                 # k < 0
        assert binom_tail_le(0, 5, 0.5) == pytest.approx(0.5 ** 5)

    def test_probabilistic_sharpe_ratio(self):
        assert probabilistic_sharpe_ratio(0.0, 100) == pytest.approx(0.5)   # SR 0 -> 50/50
        assert probabilistic_sharpe_ratio(0.3, 100) > 0.99                  # strong + many obs

    def test_expected_max_sharpe_rises_with_trials(self):
        # trying more configs raises the bar a strategy must clear
        assert expected_max_sharpe(100, 0.1) > expected_max_sharpe(10, 0.1) > 0

    def test_deflated_sharpe_punishes_selection(self):
        psr = probabilistic_sharpe_ratio(0.3, 100)
        dsr = deflated_sharpe_ratio(0.3, 100, n_trials=50, sharpe_std=0.2)
        assert dsr < psr      # deflating for 50 trials lowers confidence
        assert dsr < 0.5      # a 0.3 Sharpe found among 50 trials is likely overfit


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
        # best-fitness history must be monotonically non-decreasing (elitism works)
        assert all(a.history[i + 1] >= a.history[i] - 1e-9 for i in range(len(a.history) - 1))
        # and the evolved result must beat the worst genome in the search space
        worst = min(fitness(g) for g in [{"lookback": 40, "entry_z": 0.5, "exit_z": 0.0}])
        assert a.best_fitness >= worst
        assert build_strategy("mean_reversion", **a.best_genome).name == "mean_reversion"
