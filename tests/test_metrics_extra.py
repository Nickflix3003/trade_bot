"""Extra targeted tests for Metrics — covering gaps TG-15.

TG-15a: Metrics.as_dict() round-trips all fields.
TG-15b: _per_period_returns with a zero equity value yields 0.0 for that step (no div-by-zero).
TG-15c: calmar = cagr / max_dd > 0 on a curve with a real drawdown.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from trade_bot.metrics import _per_period_returns, compute_metrics

START = datetime(2021, 1, 1)


def _curve(values, step_days=1):
    """Build an equity curve list[(datetime, float)] from a plain list of values."""
    return [(START + timedelta(days=i * step_days), v) for i, v in enumerate(values)]


# ---------------------------------------------------------------------------
# TG-15a: Metrics.as_dict() round-trips all fields
# ---------------------------------------------------------------------------

class TestAsDict:
    def test_as_dict_contains_all_fields(self):
        """as_dict() must return every declared field of the Metrics dataclass."""
        m = compute_metrics(_curve([100_000, 110_000, 105_000, 120_000]))
        d = m.as_dict()

        expected_keys = {
            "start_equity",
            "end_equity",
            "total_return",
            "cagr",
            "ann_volatility",
            "sharpe",
            "sortino",
            "max_drawdown",
            "max_drawdown_duration",
            "calmar",
            "num_trades",
            "win_rate",
            "profit_factor",
            "avg_win",
            "avg_loss",
            "best_trade",
            "worst_trade",
        }
        assert set(d.keys()) == expected_keys

    def test_as_dict_values_match_attributes(self):
        """Every value in as_dict() must equal the corresponding attribute on the object."""
        m = compute_metrics(_curve([100_000, 110_000, 105_000, 120_000]))
        d = m.as_dict()

        for key, value in d.items():
            attr = getattr(m, key)
            if isinstance(value, float) and math.isfinite(value):
                assert value == pytest.approx(attr), f"field {key!r} mismatch"
            else:
                assert value == attr, f"field {key!r} mismatch"

    def test_as_dict_is_plain_dict(self):
        """as_dict() must return a plain dict (not a subclass or proxy)."""
        m = compute_metrics(_curve([100_000, 110_000]))
        d = m.as_dict()
        assert type(d) is dict  # noqa: E721

    def test_as_dict_independent_copy(self):
        """Mutations to the dict must not affect the frozen dataclass."""
        m = compute_metrics(_curve([100_000, 110_000]))
        d = m.as_dict()
        d["start_equity"] = -999_999.0
        # Original is unchanged (frozen dataclass)
        assert m.start_equity == pytest.approx(100_000.0)


# ---------------------------------------------------------------------------
# TG-15b: _per_period_returns with a zero equity value yields 0.0 (no div-by-zero)
# ---------------------------------------------------------------------------

class TestPerPeriodReturnsZeroEquity:
    def test_zero_prev_yields_zero_return(self):
        """When prev equity is 0, the step should return 0.0 rather than raise."""
        # equity[0] = 0  → step 0→1 has prev=0
        result = _per_period_returns([0.0, 100.0])
        assert result == [0.0]

    def test_zero_in_the_middle_yields_zero(self):
        """A zero in the middle of the series should also produce 0.0 for that step."""
        result = _per_period_returns([100.0, 0.0, 50.0])
        # step 0→1: prev=100 → (0/100 - 1) = -1.0
        # step 1→2: prev=0   → 0.0  (guard)
        assert result[0] == pytest.approx(-1.0)
        assert result[1] == pytest.approx(0.0)

    def test_all_zeros_no_exception(self):
        """All-zero equity must not raise any exception."""
        result = _per_period_returns([0.0, 0.0, 0.0])
        assert result == [0.0, 0.0]

    def test_length_is_n_minus_one(self):
        """Output length is always len(equity) - 1, including the zero-guard branch."""
        equity = [0.0, 100.0, 200.0, 0.0, 50.0]
        result = _per_period_returns(equity)
        assert len(result) == len(equity) - 1


# ---------------------------------------------------------------------------
# TG-15c: calmar = cagr / max_dd > 0 on a curve with a real drawdown
# ---------------------------------------------------------------------------

class TestCalmar:
    def test_calmar_positive_on_profitable_curve_with_drawdown(self):
        """calmar must be > 0 when cagr > 0 and there is a real drawdown."""
        # Curve: rises to 120, dips to 90, recovers to 150 — genuine drawdown of 25%
        # and a net gain, so cagr > 0 and max_dd > 0.
        closes = [100.0, 120.0, 90.0, 150.0]
        m = compute_metrics(_curve(closes))

        assert m.max_drawdown > 0.0, "expected a real drawdown"
        assert m.cagr > 0.0, "expected positive CAGR on a net-winning curve"
        assert m.calmar > 0.0, "calmar should be positive when cagr > 0 and max_dd > 0"

    def test_calmar_equals_cagr_over_max_dd(self):
        """calmar must equal cagr / max_dd exactly (within float precision)."""
        closes = [100.0, 120.0, 90.0, 150.0]
        m = compute_metrics(_curve(closes))

        expected = m.cagr / m.max_drawdown
        assert m.calmar == pytest.approx(expected)

    def test_calmar_zero_when_no_drawdown(self):
        """calmar is 0 when max_drawdown is 0 (monotonically rising curve)."""
        # Pure monotonic rise — no drawdown at all
        closes = [100.0, 110.0, 120.0, 130.0]
        m = compute_metrics(_curve(closes))

        assert m.max_drawdown == 0.0
        assert m.calmar == 0.0

    def test_calmar_negative_on_losing_curve_with_drawdown(self):
        """calmar must be negative when cagr < 0 and there is a real drawdown."""
        # Curve falls from 100 to 40 — cagr is negative, max_dd is positive
        closes = [100.0, 80.0, 60.0, 40.0]
        m = compute_metrics(_curve(closes))

        assert m.max_drawdown > 0.0
        assert m.cagr < 0.0
        assert m.calmar < 0.0
