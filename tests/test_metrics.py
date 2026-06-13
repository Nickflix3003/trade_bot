"""Tests for performance/risk metric formulas."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from trade_bot.metrics import compute_metrics
from trade_bot.types import Trade

START = datetime(2021, 1, 1)


def curve(values, step_days=1):
    return [(START + timedelta(days=i * step_days), v) for i, v in enumerate(values)]


def trade(pnl):
    return Trade("AAA", 1, 100, 100 + pnl, 1, pnl)


class TestReturns:
    def test_total_return(self):
        m = compute_metrics(curve([100_000, 120_000]))
        assert m.total_return == pytest.approx(0.20)

    def test_cagr_doubling_in_one_year(self):
        c = [(START, 100_000.0), (START + timedelta(days=365), 200_000.0)]
        m = compute_metrics(c)
        assert m.total_return == pytest.approx(1.0)
        assert m.cagr == pytest.approx(1.0, rel=0.01)

    def test_flat_curve(self):
        m = compute_metrics(curve([100_000, 100_000, 100_000]))
        assert m.total_return == 0.0
        assert m.sharpe == 0.0
        assert m.max_drawdown == 0.0


class TestDrawdown:
    def test_known_max_drawdown(self):
        m = compute_metrics(curve([100, 120, 90, 130]))
        assert m.max_drawdown == pytest.approx((120 - 90) / 120)  # 0.25

    def test_drawdown_duration(self):
        # peak at index1, underwater for indices 2,3,4, recovers at 5
        m = compute_metrics(curve([100, 120, 110, 105, 115, 130]))
        assert m.max_drawdown_duration == 3


class TestSharpe:
    def test_annualization_uses_sqrt_periods(self):
        c = curve([100, 101, 99, 103, 102, 105])
        daily = compute_metrics(c, periods_per_year=1).sharpe
        annual = compute_metrics(c, periods_per_year=252).sharpe
        assert annual == pytest.approx(daily * math.sqrt(252))

    def test_zero_variance_is_zero(self):
        # exactly-constant returns (each +100%) -> zero stdev -> sharpe defined as 0
        m = compute_metrics(curve([100, 200, 400, 800]))
        assert m.sharpe == 0.0

    def test_risk_free_reduces_sharpe(self):
        c = curve([100, 101, 102, 103, 104])
        s0 = compute_metrics(c, risk_free_rate=0.0).sharpe
        s1 = compute_metrics(c, risk_free_rate=0.5).sharpe
        assert s1 < s0


class TestTradeStats:
    def test_profit_factor_and_win_rate(self):
        m = compute_metrics(curve([100, 110]), [trade(100), trade(50), trade(-50)])
        assert m.num_trades == 3
        assert m.win_rate == pytest.approx(2 / 3)
        assert m.profit_factor == pytest.approx(150 / 50)
        assert m.avg_win == pytest.approx(75)
        assert m.avg_loss == pytest.approx(-50)
        assert m.best_trade == 100
        assert m.worst_trade == -50

    def test_all_wins_infinite_profit_factor(self):
        m = compute_metrics(curve([100, 110]), [trade(10), trade(20)])
        assert math.isinf(m.profit_factor)

    def test_no_trades(self):
        m = compute_metrics(curve([100, 110]), [])
        assert m.num_trades == 0
        assert m.win_rate == 0.0
        assert m.profit_factor == 0.0


class TestEdgeCases:
    def test_empty_curve_does_not_raise(self):
        m = compute_metrics([])
        assert m.total_return == 0.0
        assert m.max_drawdown == 0.0

    def test_single_point_does_not_raise(self):
        m = compute_metrics(curve([100]))
        assert m.total_return == 0.0
        assert m.sharpe == 0.0

    def test_non_finite_equity_raises(self):
        with pytest.raises(ValueError):
            compute_metrics(curve([100_000, float("nan")]))
