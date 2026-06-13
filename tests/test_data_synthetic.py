"""Tests for the deterministic synthetic data source."""

from __future__ import annotations

from datetime import datetime

import pytest

from trade_bot.data.synthetic import Regime, SyntheticDataSource


def closes(source):
    out = {}
    for slc in source.stream():
        for sym, bar in slc.items():
            out.setdefault(sym, []).append(bar.close)
    return out


class TestDeterminism:
    def test_same_seed_identical(self):
        a = SyntheticDataSource(["AAA", "BBB"], n_bars=100, seed=99)
        b = SyntheticDataSource(["AAA", "BBB"], n_bars=100, seed=99)
        assert closes(a) == closes(b)

    def test_different_seed_differs(self):
        a = SyntheticDataSource(["AAA"], n_bars=100, seed=1)
        b = SyntheticDataSource(["AAA"], n_bars=100, seed=2)
        assert closes(a) != closes(b)

    def test_stream_is_repeatable(self):
        s = SyntheticDataSource(["AAA"], n_bars=50, seed=5)
        assert closes(s) == closes(s)  # second pass identical


class TestStructure:
    def test_bar_count(self):
        s = SyntheticDataSource(["AAA"], n_bars=42, seed=1)
        assert len(closes(s)["AAA"]) == 42

    def test_business_days_only(self):
        s = SyntheticDataSource(["AAA"], n_bars=30, seed=1, start_date=datetime(2021, 1, 1))
        for slc in s.stream():
            for bar in slc.values():
                assert bar.timestamp.weekday() < 5

    def test_ohlc_consistency(self):
        s = SyntheticDataSource(["AAA", "BBB"], n_bars=200, seed=7)
        for slc in s.stream():
            for bar in slc.values():
                assert bar.high >= max(bar.open, bar.close) - 1e-9
                assert bar.low <= min(bar.open, bar.close) + 1e-9
                assert bar.low > 0
                assert bar.volume > 0

    def test_timestamps_strictly_increasing(self):
        s = SyntheticDataSource(["AAA"], n_bars=100, seed=3)
        ts = [next(iter(slc.values())).timestamp for slc in s.stream()]
        assert all(b > a for a, b in zip(ts, ts[1:]))

    def test_validation(self):
        with pytest.raises(ValueError):
            SyntheticDataSource([], n_bars=10)
        with pytest.raises(ValueError):
            SyntheticDataSource(["AAA"], n_bars=1)
        with pytest.raises(ValueError):
            SyntheticDataSource(["AAA", "AAA"], n_bars=10)  # duplicate symbols
        with pytest.raises(ValueError):
            SyntheticDataSource(["AAA"], n_bars=10, start_price={})  # empty param dict


class TestPresets:
    def test_demo(self):
        s = SyntheticDataSource.demo(seed=42)
        c = closes(s)
        assert set(c) == {"ALFA", "BRVO", "CHRL", "DLTA"}
        assert all(len(v) == 504 for v in c.values())

    def test_single(self):
        s = SyntheticDataSource.single("XYZ", n_bars=60)
        assert s.symbols == ["XYZ"]
        assert len(closes(s)["XYZ"]) == 60

    def test_regimes_applied(self):
        # a strong bull regime then a strong bear should leave a visible peak
        regimes = [Regime(50, drift_mult=5.0, vol_mult=0.5), Regime(50, drift_mult=-5.0, vol_mult=0.5)]
        s = SyntheticDataSource(["AAA"], n_bars=100, seed=11, annual_drift=0.1, regimes=regimes)
        prices = closes(s)["AAA"]
        # the bull half should generally end higher than the start
        assert prices[49] > prices[0]
