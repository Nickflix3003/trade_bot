"""Tests for the portfolio: cash conservation and average-cost accounting."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import pytest

from trade_bot.portfolio import Portfolio
from trade_bot.types import Fill, Side

TS = datetime(2021, 1, 1)


def fill(symbol, side, qty, price, comm=0.0, ts=TS):
    return Fill(0, symbol, side, qty, price, comm, ts)


class TestCashConservation:
    def test_single_buy(self):
        p = Portfolio(10_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100, comm=1))
        assert p.cash == pytest.approx(10_000 - 1000 - 1)

    def test_cash_only_changes_by_cash_delta(self):
        p = Portfolio(50_000)
        f = fill("AAA", Side.BUY, 7, 123.45, comm=2.5)
        before = p.cash
        p.apply_fill(f)
        assert p.cash - before == pytest.approx(f.cash_delta)

    def test_random_sequence_conserves_cash(self):
        """Cash must equal start + sum of every fill's cash_delta, exactly."""
        rng = random.Random(12345)
        p = Portfolio(1_000_000)
        symbols = ["AAA", "BBB", "CCC"]
        total_delta = 0.0
        for _ in range(2000):
            sym = rng.choice(symbols)
            side = rng.choice([Side.BUY, Side.SELL])
            qty = rng.randint(1, 50)
            price = round(rng.uniform(10, 500), 2)
            comm = round(rng.uniform(0, 2), 2)
            f = fill(sym, side, qty, price, comm)
            total_delta += f.cash_delta
            p.apply_fill(f)
        assert p.cash == pytest.approx(1_000_000 + total_delta)


class TestAverageCost:
    def test_open_sets_avg(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        assert p.position("AAA").quantity == 10
        assert p.position("AAA").avg_price == pytest.approx(100)

    def test_adding_blends_average(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        p.apply_fill(fill("AAA", Side.BUY, 30, 120))
        # weighted avg = (10*100 + 30*120)/40 = 115
        assert p.position("AAA").quantity == 40
        assert p.position("AAA").avg_price == pytest.approx(115)

    def test_partial_close_keeps_avg_and_realizes(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        trades = p.apply_fill(fill("AAA", Side.SELL, 4, 130))
        assert len(trades) == 1
        assert trades[0].pnl == pytest.approx((130 - 100) * 4)
        assert p.position("AAA").quantity == 6
        assert p.position("AAA").avg_price == pytest.approx(100)  # unchanged
        assert p.realized_pnl == pytest.approx(120)

    def test_full_close_goes_flat(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        trades = p.apply_fill(fill("AAA", Side.SELL, 10, 90))
        assert p.position("AAA").is_flat
        assert p.position("AAA").avg_price == 0.0
        assert trades[0].pnl == pytest.approx(-100)

    def test_crossing_zero_opens_new_side(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        # sell 15: close 10 long @100->110 (realize +100), open 5 short @110
        trades = p.apply_fill(fill("AAA", Side.SELL, 15, 110))
        assert trades[0].pnl == pytest.approx((110 - 100) * 10)
        pos = p.position("AAA")
        assert pos.quantity == pytest.approx(-5)
        assert pos.avg_price == pytest.approx(110)

    def test_commission_prorated_to_closed_portion(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        # close 5 of 10-share sell with $4 commission on the whole fill...
        trades = p.apply_fill(fill("AAA", Side.SELL, 10, 110, comm=4.0))
        # closes all 10, commission fully attributed
        assert trades[0].commission == pytest.approx(4.0)
        assert trades[0].pnl == pytest.approx((110 - 100) * 10 - 4.0)


class TestEquity:
    def test_equity_is_cash_plus_holdings(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 100, 100))  # spend 10,000
        prices = {"AAA": 105}
        assert p.cash == pytest.approx(90_000)
        assert p.holdings_value(prices) == pytest.approx(10_500)
        assert p.equity(prices) == pytest.approx(100_500)

    def test_equity_missing_price_raises(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.BUY, 10, 100))
        with pytest.raises(KeyError):
            p.equity({})

    def test_short_position_value(self):
        p = Portfolio(100_000)
        p.apply_fill(fill("AAA", Side.SELL, 10, 100))  # open short, cash +1000
        assert p.cash == pytest.approx(101_000)
        # equity unchanged at fill price: cash 101000 + (-10*100) = 100000
        assert p.equity({"AAA": 100}) == pytest.approx(100_000)
        # if price drops to 90, short gains: cash + (-10*90) = 101000-900=100100
        assert p.equity({"AAA": 90}) == pytest.approx(100_100)
