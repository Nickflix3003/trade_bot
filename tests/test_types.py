"""Tests for the core value types."""

from __future__ import annotations

from datetime import datetime

import pytest

from trade_bot.types import Bar, Fill, Order, OrderType, Position, Side, Signal, Trade

TS = datetime(2021, 1, 1)


class TestSide:
    def test_signs(self):
        assert Side.BUY.sign == 1
        assert Side.SELL.sign == -1


class TestBar:
    def test_valid_bar(self):
        b = Bar(TS, "AAA", open=100, high=105, low=99, close=104, volume=10)
        assert b.high >= max(b.open, b.close)
        assert b.low <= min(b.open, b.close)

    def test_high_below_body_rejected(self):
        with pytest.raises(ValueError):
            Bar(TS, "AAA", open=100, high=101, low=99, close=104)  # high < close

    def test_low_above_body_rejected(self):
        with pytest.raises(ValueError):
            Bar(TS, "AAA", open=100, high=105, low=101, close=104)  # low > open... open=100<101

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError):
            Bar(TS, "AAA", open=-1, high=5, low=-2, close=1)

    def test_non_finite_price_rejected(self):
        nan = float("nan")
        inf = float("inf")
        with pytest.raises(ValueError):
            Bar(TS, "AAA", open=nan, high=nan, low=nan, close=nan)
        with pytest.raises(ValueError):
            Bar(TS, "AAA", open=100, high=inf, low=99, close=104)

    def test_frozen(self):
        b = Bar(TS, "AAA", 100, 105, 99, 104)
        with pytest.raises(Exception):
            b.close = 200  # type: ignore[misc]


class TestFill:
    def test_buy_cash_delta_is_negative(self):
        f = Fill(1, "AAA", Side.BUY, quantity=10, price=100, commission=1, timestamp=TS)
        assert f.notional == 1000
        assert f.signed_quantity == 10
        assert f.cash_delta == -1001  # -notional - commission

    def test_sell_cash_delta_is_positive(self):
        f = Fill(1, "AAA", Side.SELL, quantity=10, price=100, commission=1, timestamp=TS)
        assert f.signed_quantity == -10
        assert f.cash_delta == 1000 - 1  # +notional - commission


class TestOrder:
    def test_positive_quantity_required(self):
        with pytest.raises(ValueError):
            Order("AAA", Side.BUY, quantity=0)
        with pytest.raises(ValueError):
            Order("AAA", Side.BUY, quantity=-5)

    def test_defaults(self):
        o = Order("AAA", Side.BUY, 5)
        assert o.type is OrderType.MARKET
        assert o.id == 0


class TestPosition:
    def test_states(self):
        assert Position("AAA", 0).is_flat
        assert Position("AAA", 5).is_long
        assert Position("AAA", -5).is_short

    def test_market_value_and_pnl(self):
        p = Position("AAA", quantity=10, avg_price=100)
        assert p.market_value(110) == 1100
        assert p.unrealized_pnl(110) == 100  # (110-100)*10

    def test_short_pnl(self):
        p = Position("AAA", quantity=-10, avg_price=100)
        assert p.unrealized_pnl(90) == 100  # (90-100)*-10


class TestSignal:
    def test_hold_is_none(self):
        s = Signal("AAA", None)
        assert s.target_weight is None

    def test_weight(self):
        s = Signal("AAA", 0.5, reason="x")
        assert s.target_weight == 0.5
        assert s.reason == "x"


class TestTrade:
    def test_long_win(self):
        t = Trade("AAA", quantity=10, entry_price=100, exit_price=110, direction=1, pnl=100)
        assert t.is_win
        assert t.return_pct == pytest.approx(0.10)

    def test_short_return(self):
        t = Trade("AAA", quantity=10, entry_price=100, exit_price=90, direction=-1, pnl=100)
        assert t.return_pct == pytest.approx(0.10)
        assert t.is_win
