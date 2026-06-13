"""Extra portfolio tests covering TG-13 gaps:

* Portfolio(starting_cash < 0) raises ValueError.
* Portfolio.snapshot() returns the expected dict shape with cash / equity /
  realized_pnl / unrealized_pnl / positions, and only includes *open* positions
  (flat positions are excluded).
"""

from __future__ import annotations

from datetime import datetime

import pytest

from trade_bot.portfolio import Portfolio
from trade_bot.types import Fill, Side

TS = datetime(2023, 6, 1)


def fill(symbol: str, side: Side, qty: float, price: float, comm: float = 0.0) -> Fill:
    return Fill(0, symbol, side, qty, price, comm, TS)


# ---------------------------------------------------------------------------
# TG-13a: negative starting_cash guard
# ---------------------------------------------------------------------------


class TestNegativeStartingCash:
    def test_negative_cash_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            Portfolio(-1.0)

    def test_zero_starting_cash_is_allowed(self):
        """Boundary: exactly 0 is non-negative and must not raise."""
        p = Portfolio(0.0)
        assert p.cash == 0.0

    def test_positive_starting_cash_is_allowed(self):
        p = Portfolio(500.0)
        assert p.cash == pytest.approx(500.0)

    def test_very_negative_cash_raises(self):
        with pytest.raises(ValueError):
            Portfolio(-1_000_000.0)


# ---------------------------------------------------------------------------
# TG-13b: snapshot() structure and content
# ---------------------------------------------------------------------------


class TestSnapshot:
    def test_snapshot_keys_present_no_positions(self):
        """With no fills the snapshot has the five expected keys."""
        p = Portfolio(10_000.0)
        snap = p.snapshot({})
        assert set(snap.keys()) == {"cash", "equity", "realized_pnl", "unrealized_pnl", "positions"}

    def test_snapshot_cash_equals_portfolio_cash(self):
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100.0))
        snap = p.snapshot({"AAA": 100.0})
        assert snap["cash"] == pytest.approx(p.cash)

    def test_snapshot_equity_matches_equity_method(self):
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100.0))
        prices = {"AAA": 110.0}
        snap = p.snapshot(prices)
        assert snap["equity"] == pytest.approx(p.equity(prices))

    def test_snapshot_positions_contains_open_position(self):
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 5, 100.0))
        snap = p.snapshot({"AAA": 105.0})
        assert "AAA" in snap["positions"]
        pos_entry = snap["positions"]["AAA"]
        assert pos_entry["qty"] == pytest.approx(5.0)
        assert pos_entry["avg"] == pytest.approx(100.0)
        assert pos_entry["price"] == pytest.approx(105.0)

    def test_snapshot_positions_excludes_flat_position(self):
        """After a full close the position must not appear in snapshot."""
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 5, 100.0))
        p.apply_fill(fill("AAA", Side.SELL, 5, 110.0))  # full close -> flat
        snap = p.snapshot({"AAA": 110.0})
        assert "AAA" not in snap["positions"]

    def test_snapshot_positions_only_open_when_mixed(self):
        """When one symbol is open and another is flat, only the open one appears."""
        p = Portfolio(50_000.0)
        # Open AAA
        p.apply_fill(fill("AAA", Side.BUY, 10, 100.0))
        # Open then fully close BBB
        p.apply_fill(fill("BBB", Side.BUY, 20, 50.0))
        p.apply_fill(fill("BBB", Side.SELL, 20, 55.0))
        snap = p.snapshot({"AAA": 102.0, "BBB": 55.0})
        assert "AAA" in snap["positions"]
        assert "BBB" not in snap["positions"]

    def test_snapshot_realized_pnl_after_trade(self):
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100.0))
        p.apply_fill(fill("AAA", Side.SELL, 10, 120.0))
        snap = p.snapshot({"AAA": 120.0})
        # gross realized = (120-100)*10 = 200
        assert snap["realized_pnl"] == pytest.approx(200.0)

    def test_snapshot_unrealized_pnl_open_long(self):
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100.0))
        snap = p.snapshot({"AAA": 110.0})
        # unrealized = (110-100)*10 = 100
        assert snap["unrealized_pnl"] == pytest.approx(100.0)

    def test_snapshot_no_positions_returns_empty_positions_dict(self):
        p = Portfolio(5_000.0)
        snap = p.snapshot({})
        assert snap["positions"] == {}

    def test_snapshot_price_field_is_from_prices_dict(self):
        """The 'price' field in each position entry comes from the supplied prices dict."""
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 3, 50.0))
        snap = p.snapshot({"AAA": 75.0})
        assert snap["positions"]["AAA"]["price"] == pytest.approx(75.0)

    def test_snapshot_missing_held_price_raises(self):
        """snapshot() calls equity() which calls holdings_value(); if a held symbol is
        absent from the prices dict a KeyError is raised — same as calling equity() directly."""
        p = Portfolio(10_000.0)
        p.apply_fill(fill("AAA", Side.BUY, 3, 50.0))
        with pytest.raises(KeyError):
            p.snapshot({})
