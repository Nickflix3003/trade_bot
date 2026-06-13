"""Tests for the RiskManager (caps + drawdown kill switch)."""

from __future__ import annotations

import pytest

from trade_bot.config import Config
from trade_bot.risk import RiskManager


class TestDrawdownKillSwitch:
    def test_no_stop_never_halts(self):
        rm = RiskManager(Config(starting_cash=100_000, max_drawdown_stop=None))
        rm.observe(100_000)
        rm.observe(50_000)  # -50% but no stop configured
        assert not rm.halted

    def test_trips_at_threshold(self):
        rm = RiskManager(Config(starting_cash=100_000, max_drawdown_stop=0.10))
        rm.observe(100_000)
        rm.observe(110_000)  # peak now 110k
        assert not rm.halted
        rm.observe(99_500)  # dd = 1 - 99500/110000 = 9.5%
        assert not rm.halted
        rm.observe(98_000)  # dd = 1 - 98000/110000 = 10.9%
        assert rm.halted
        assert "kill switch" in rm.halt_reason

    def test_stays_halted_after_recovery(self):
        rm = RiskManager(Config(starting_cash=100_000, max_drawdown_stop=0.10))
        rm.observe(100_000)
        rm.observe(85_000)  # -15% -> halt
        assert rm.halted
        rm.observe(120_000)  # recovers, but kill switch is sticky
        assert rm.halted

    def test_halt_forces_flat(self):
        rm = RiskManager(Config(starting_cash=100_000, max_drawdown_stop=0.10))
        rm.observe(100_000)
        rm.observe(80_000)
        adjusted = rm.adjust({"AAA": 0.5, "BBB": 0.5})
        assert adjusted == {"AAA": 0.0, "BBB": 0.0}


class TestExposureCaps:
    def test_long_only_zeros_negative(self):
        rm = RiskManager(Config(allow_short=False))
        assert rm.adjust({"AAA": -0.5}) == {"AAA": 0.0}

    def test_short_allowed_when_configured(self):
        rm = RiskManager(Config(allow_short=True, max_gross_exposure=2.0))
        assert rm.adjust({"AAA": -0.5})["AAA"] == pytest.approx(-0.5)

    def test_per_symbol_cap(self):
        rm = RiskManager(Config(max_position_weight=0.3))
        assert rm.adjust({"AAA": 0.9})["AAA"] == pytest.approx(0.3)

    def test_gross_exposure_scaled_down(self):
        rm = RiskManager(Config(max_gross_exposure=1.0, max_position_weight=1.0))
        out = rm.adjust({"AAA": 1.0, "BBB": 1.0})  # gross 2.0 -> scale to 1.0
        assert out["AAA"] == pytest.approx(0.5)
        assert out["BBB"] == pytest.approx(0.5)
        assert sum(out.values()) == pytest.approx(1.0)

    def test_under_cap_untouched(self):
        rm = RiskManager(Config(max_gross_exposure=1.0))
        out = rm.adjust({"AAA": 0.3, "BBB": 0.3})
        assert out == {"AAA": pytest.approx(0.3), "BBB": pytest.approx(0.3)}

    def test_none_passes_through(self):
        rm = RiskManager(Config())
        out = rm.adjust({"AAA": None, "BBB": 0.5})
        assert out["AAA"] is None
        assert out["BBB"] == pytest.approx(0.5)

    def test_leverage_scaling(self):
        rm = RiskManager(Config(target_leverage=0.5, max_gross_exposure=1.0))
        assert rm.adjust({"AAA": 1.0})["AAA"] == pytest.approx(0.5)


class TestDrawdownGovernor:
    def test_taper_scales_exposure_linearly(self):
        rm = RiskManager(Config(starting_cash=100_000, drawdown_taper_start=0.10,
                                max_drawdown_stop=0.30))
        rm.observe(100_000)  # peak
        rm.observe(95_000)   # dd 5% < taper start -> full size
        assert rm.adjust({"AAA": 1.0})["AAA"] == pytest.approx(1.0)
        rm.observe(80_000)   # dd 20% -> halfway through the taper band -> 0.5x
        assert rm.adjust({"AAA": 1.0})["AAA"] == pytest.approx(0.5)

    def test_no_taper_when_unconfigured(self):
        rm = RiskManager(Config(max_drawdown_stop=0.30))  # no taper start
        rm.observe(100_000)
        rm.observe(80_000)
        assert rm.adjust({"AAA": 1.0})["AAA"] == pytest.approx(1.0)  # full until hard stop
