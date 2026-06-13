"""TG-12 — StrategyContext and Strategy._equal_weight gap coverage.

Covers:
- StrategyContext.bar() returns the current bar
- StrategyContext.stdev() with n <= 1 -> None
- StrategyContext.trailing_return() when first close is zero -> None
- Strategy._equal_weight with empty sequence -> {}; even split
"""

from __future__ import annotations

import pytest

from trade_bot.strategies.base import Strategy, StrategyContext

from tests.conftest import bars_from_closes, context_at, make_bar


# ---------------------------------------------------------------------------
# StrategyContext.bar()
# ---------------------------------------------------------------------------


class TestStrategyContextBar:
    def test_bar_returns_current_bar(self):
        """bar() should return the Bar at the current index (the market-slice bar)."""
        from datetime import datetime

        bars = bars_from_closes([100.0, 101.0, 102.0], symbol="AAPL")
        ctx = context_at({"AAPL": bars}, i=1)
        result = ctx.bar("AAPL")
        assert result is not None
        assert result.close == pytest.approx(101.0)
        assert result.symbol == "AAPL"

    def test_bar_unknown_symbol_returns_none(self):
        bars = bars_from_closes([100.0, 101.0], symbol="AAPL")
        ctx = context_at({"AAPL": bars}, i=0)
        assert ctx.bar("ZZZZ") is None

    def test_bar_at_first_index(self):
        """bar() at index 0 should return the very first bar."""
        bars = bars_from_closes([50.0, 60.0], symbol="SPY")
        ctx = context_at({"SPY": bars}, i=0)
        result = ctx.bar("SPY")
        assert result is not None
        assert result.close == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# StrategyContext.stdev()
# ---------------------------------------------------------------------------


class TestStrategyContextStdev:
    def test_stdev_n_equals_1_returns_none(self):
        """stdev with n=1 is undefined — must return None."""
        bars = bars_from_closes([100.0], symbol="X")
        ctx = context_at({"X": bars}, i=0)
        assert ctx.stdev("X", 1) is None

    def test_stdev_n_zero_returns_none(self):
        """stdev with n=0 should return None (n <= 1 guard)."""
        bars = bars_from_closes([100.0, 101.0], symbol="X")
        ctx = context_at({"X": bars}, i=1)
        # n=0: closes() returns [] which has len 0 != 0 (len == n is satisfied
        # but n > 1 is not), so result is None
        assert ctx.stdev("X", 0) is None

    def test_stdev_n_2_with_sufficient_history_returns_float(self):
        """stdev with n=2 and exactly 2 bars returns a non-None float."""
        bars = bars_from_closes([100.0, 110.0], symbol="X")
        ctx = context_at({"X": bars}, i=1)
        result = ctx.stdev("X", 2)
        assert result is not None
        assert isinstance(result, float)

    def test_stdev_insufficient_history_returns_none(self):
        """stdev with n=5 but only 2 bars in history returns None."""
        bars = bars_from_closes([100.0, 101.0], symbol="X")
        ctx = context_at({"X": bars}, i=1)
        assert ctx.stdev("X", 5) is None


# ---------------------------------------------------------------------------
# StrategyContext.trailing_return()
# ---------------------------------------------------------------------------


class TestStrategyContextTrailingReturn:
    def test_trailing_return_first_close_zero_returns_none(self):
        """When the oldest close in the window is 0, trailing_return -> None."""
        # closes[0] == 0 triggers the guard
        bars = bars_from_closes([0.0, 10.0, 20.0], symbol="Y")
        ctx = context_at({"Y": bars}, i=2)
        # n=2 -> need n+1=3 closes; closes are [0.0, 10.0, 20.0]; cs[0]==0 -> None
        assert ctx.trailing_return("Y", 2) is None

    def test_trailing_return_insufficient_history_returns_none(self):
        """Fewer than n+1 bars -> None."""
        bars = bars_from_closes([100.0, 110.0], symbol="Y")
        ctx = context_at({"Y": bars}, i=1)
        # n=5 needs 6 bars; only 2 available
        assert ctx.trailing_return("Y", 5) is None

    def test_trailing_return_normal_case(self):
        """Sanity check: normal return is computed correctly."""
        bars = bars_from_closes([100.0, 110.0], symbol="Y")
        ctx = context_at({"Y": bars}, i=1)
        result = ctx.trailing_return("Y", 1)
        assert result is not None
        assert result == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# Strategy._equal_weight
# ---------------------------------------------------------------------------


class TestEqualWeight:
    def test_empty_sequence_returns_empty_dict(self):
        result = Strategy._equal_weight([])
        assert result == {}

    def test_single_symbol_gets_full_gross_weight(self):
        result = Strategy._equal_weight(["AAPL"])
        assert result == {"AAPL": pytest.approx(1.0)}

    def test_two_symbols_split_evenly(self):
        result = Strategy._equal_weight(["AAPL", "GOOG"])
        assert len(result) == 2
        assert result["AAPL"] == pytest.approx(0.5)
        assert result["GOOG"] == pytest.approx(0.5)

    def test_three_symbols_split_evenly(self):
        result = Strategy._equal_weight(["A", "B", "C"])
        for w in result.values():
            assert w == pytest.approx(1.0 / 3)

    def test_custom_gross_weight(self):
        result = Strategy._equal_weight(["A", "B"], gross=0.6)
        assert result["A"] == pytest.approx(0.3)
        assert result["B"] == pytest.approx(0.3)

    def test_returns_dict_with_all_symbols(self):
        syms = ["X", "Y", "Z"]
        result = Strategy._equal_weight(syms)
        assert set(result.keys()) == set(syms)
