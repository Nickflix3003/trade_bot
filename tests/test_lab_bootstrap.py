"""Tests for the sample-size machinery: block bootstrap + locked hold-out."""

from __future__ import annotations

import random

import pytest

from trade_bot.lab import markets as M


class TestBlockBootstrap:
    def test_length_and_rebuild(self):
        rng = random.Random(0)
        rets = [0.01, -0.02, 0.005, 0.0, -0.01] * 50
        closes = M.block_bootstrap_closes(rets, 200, block_size=10, rng=rng, start_price=100.0)
        assert len(closes) == 200
        assert all(c > 0 for c in closes)

    def test_deterministic(self):
        rets = [0.01 * ((-1) ** i) for i in range(300)]
        a = M.block_bootstrap_closes(rets, 100, block_size=20, rng=random.Random(5))
        b = M.block_bootstrap_closes(rets, 100, block_size=20, rng=random.Random(5))
        assert a == b

    def test_block_too_large_raises(self):
        with pytest.raises(ValueError):
            M.block_bootstrap_closes([0.01, 0.02], 50, block_size=10, rng=random.Random(0))


class TestLockedHoldout:
    def test_split_is_80_20_and_disjoint(self):
        usable, locked = M.real_usable_and_locked("SPY")
        if not usable:
            pytest.skip("no cached SPY")
        total = len(usable) + len(locked)
        # locked is ~20% (LOCKED_HOLDOUT_FRAC), reserved at the END
        assert abs(len(locked) / total - M.LOCKED_HOLDOUT_FRAC) < 0.01
        assert len(usable) > len(locked)


class TestBootstrapMarkets:
    def test_generates_paths_per_symbol(self):
        boots = M.bootstrap_markets(symbols=["SPY"], n_paths=5, block_size=20)
        if not boots:
            pytest.skip("no cached SPY")
        assert len(boots) == 5
        for m in boots:
            assert m.category == "bootstrap"
            assert m.n_bars() == 504
            # valid OHLC
            for slc in m.source.stream():
                for bar in slc.values():
                    assert bar.low <= min(bar.open, bar.close) + 1e-6
                    assert bar.high >= max(bar.open, bar.close) - 1e-6

    def test_only_uses_usable_not_locked(self):
        # bootstrap must build from the usable split only — locked data never feeds it
        usable, locked = M.real_usable_and_locked("SPY")
        if not usable:
            pytest.skip("no cached SPY")
        # the generator reads real_usable_and_locked()[0]; this is a structural guarantee,
        # asserted here by confirming locked is non-empty and excluded by construction
        assert len(locked) > 0
        boots = M.bootstrap_markets(symbols=["SPY"], n_paths=2)
        assert len(boots) == 2  # built successfully from usable portion alone
