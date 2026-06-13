"""Extra tests for trade_bot.lab.markets (TG-16 gap coverage).

Covers:
- TG-16: _estimate_daily_vol with <2 returns -> 0.01 fallback
- all_markets(include_real=False) returns only synthetic markets
- market_by_name finds a known synthetic market; raises KeyError on unknown
- portfolio_markets builds a 2-symbol pair and a 4-symbol basket
"""

from __future__ import annotations

import pytest

from trade_bot.lab.markets import (
    _estimate_daily_vol,
    all_markets,
    market_by_name,
    portfolio_markets,
)


# --------------------------------------------------------------------------- #
# TG-16: _estimate_daily_vol fallback when <2 returns
# --------------------------------------------------------------------------- #

class TestEstimateDailyVol:
    def test_empty_closes_returns_fallback(self):
        """No closes -> 0 returns -> fallback 0.01."""
        assert _estimate_daily_vol([]) == 0.01

    def test_single_close_returns_fallback(self):
        """One close -> 0 returns -> fallback 0.01."""
        assert _estimate_daily_vol([100.0]) == 0.01

    def test_two_closes_returns_fallback(self):
        """Two closes -> exactly 1 return -> len(rets) < 2 -> fallback 0.01."""
        assert _estimate_daily_vol([100.0, 105.0]) == 0.01

    def test_three_closes_computes_vol(self):
        """Three closes -> 2 returns -> normal computation (no fallback)."""
        result = _estimate_daily_vol([100.0, 101.0, 102.0])
        # Result is deterministic and should NOT equal the fallback of 0.01
        assert result != 0.01
        # Should be non-negative
        assert result >= 0.0

    def test_result_is_non_negative(self):
        """Volatility estimate is always >= 0."""
        closes = [100.0 * (1.01 ** i) for i in range(30)]
        assert _estimate_daily_vol(closes) >= 0.0


# --------------------------------------------------------------------------- #
# all_markets with include_real=False returns only synthetic
# --------------------------------------------------------------------------- #

class TestAllMarketsIncludeReal:
    def test_include_real_false_returns_only_synthetic(self):
        """When include_real=False, every market in the list is synthetic."""
        markets = all_markets(include_real=False, seeds=(1,))
        assert len(markets) > 0
        categories = {m.category for m in markets}
        assert categories == {"synthetic"}

    def test_include_real_false_no_portfolio_by_default(self):
        """include_portfolio defaults to False, so no portfolio markets."""
        markets = all_markets(include_real=False, seeds=(1,))
        categories = {m.category for m in markets}
        assert "portfolio" not in categories

    def test_seeds_control_count(self):
        """Passing seeds=(1,) vs seeds=(1,2) doubles the number of markets."""
        m1 = all_markets(include_real=False, seeds=(1,))
        m2 = all_markets(include_real=False, seeds=(1, 2))
        assert len(m2) == 2 * len(m1)


# --------------------------------------------------------------------------- #
# market_by_name: finds known synthetic; raises on unknown
# --------------------------------------------------------------------------- #

class TestMarketByName:
    def test_finds_known_synthetic_market(self):
        """market_by_name returns the correct Market object for a known name."""
        m = market_by_name("synth:bull:s1", include_real=False)
        assert m.name == "synth:bull:s1"
        assert m.category == "synthetic"

    def test_finds_another_known_synthetic_market(self):
        """Works for a different mood / seed combo."""
        m = market_by_name("synth:crash:s2", include_real=False)
        assert m.name == "synth:crash:s2"

    def test_raises_key_error_on_unknown_name(self):
        """KeyError is raised when no market matches the given name."""
        with pytest.raises(KeyError):
            market_by_name("nonexistent:market:s99", include_real=False)

    def test_key_error_message_contains_name(self):
        """The KeyError message includes the missing market name."""
        with pytest.raises(KeyError, match="totally_unknown"):
            market_by_name("totally_unknown", include_real=False)


# --------------------------------------------------------------------------- #
# portfolio_markets: 2-symbol pair + 4-symbol basket
# --------------------------------------------------------------------------- #

class TestPortfolioMarkets:
    def test_returns_markets_per_seed(self):
        """Each seed produces one pair and one basket -> 2 markets per seed."""
        markets = portfolio_markets(seeds=(1, 2))
        assert len(markets) == 4  # 2 seeds * 2 market types

    def test_pair_market_has_two_symbols(self):
        """The pair market has exactly 2 symbols (PAIRA, PAIRB)."""
        markets = portfolio_markets(seeds=(1,))
        pairs = [m for m in markets if "pair" in m.name]
        assert len(pairs) == 1
        assert pairs[0].source.symbols == ["PAIRA", "PAIRB"]

    def test_basket_market_has_four_symbols(self):
        """The basket market has exactly 4 symbols."""
        markets = portfolio_markets(seeds=(1,))
        baskets = [m for m in markets if "basket" in m.name]
        assert len(baskets) == 1
        assert len(baskets[0].source.symbols) == 4

    def test_basket_symbol_names(self):
        """Basket symbols are BKA, BKB, BKC, BKD."""
        markets = portfolio_markets(seeds=(1,))
        baskets = [m for m in markets if "basket" in m.name]
        assert baskets[0].source.symbols == ["BKA", "BKB", "BKC", "BKD"]

    def test_all_portfolio_markets_have_portfolio_category(self):
        """All markets produced by portfolio_markets are category 'portfolio'."""
        markets = portfolio_markets(seeds=(1, 2))
        for m in markets:
            assert m.category == "portfolio"

    def test_market_names_include_seed(self):
        """Market names encode the seed for traceability."""
        markets = portfolio_markets(seeds=(1,))
        names = {m.name for m in markets}
        assert "synth:pair:s1" in names
        assert "synth:basket:s1" in names
