"""Tests for the PaperBroker fill/cost model."""

from __future__ import annotations

from datetime import datetime

import pytest

from trade_bot.broker import PaperBroker
from trade_bot.config import Config
from trade_bot.types import Order, Side

TS = datetime(2021, 1, 4)


def bar(symbol="AAA", o=100.0):
    from tests.conftest import make_bar

    return make_bar(TS, symbol, o=o)


class TestSlippage:
    def test_buy_fills_above_reference(self):
        broker = PaperBroker(Config(slippage_bps=5))
        fill = broker.execute(Order("AAA", Side.BUY, 10), bar(o=100))
        assert fill.price == pytest.approx(100 * 1.0005)

    def test_sell_fills_below_reference(self):
        broker = PaperBroker(Config(slippage_bps=5))
        fill = broker.execute(Order("AAA", Side.SELL, 10), bar(o=100))
        assert fill.price == pytest.approx(100 * 0.9995)

    def test_zero_slippage(self):
        broker = PaperBroker(Config(slippage_bps=0))
        assert broker.execute(Order("AAA", Side.BUY, 10), bar(o=100)).price == 100


class TestCommission:
    def test_per_share(self):
        broker = PaperBroker(Config(slippage_bps=0, commission_per_share=0.01))
        fill = broker.execute(Order("AAA", Side.BUY, 100), bar(o=50))
        assert fill.commission == pytest.approx(1.0)  # 100 * 0.01

    def test_bps(self):
        broker = PaperBroker(Config(slippage_bps=0, commission_bps=10))  # 10 bps
        fill = broker.execute(Order("AAA", Side.BUY, 10), bar(o=100))
        assert fill.commission == pytest.approx(0.001 * 1000)  # 10bps of 1000

    def test_minimum_floor(self):
        broker = PaperBroker(Config(slippage_bps=0, commission_per_share=0.001, commission_min=1.0))
        fill = broker.execute(Order("AAA", Side.BUY, 10), bar(o=100))
        assert fill.commission == pytest.approx(1.0)  # floor wins over 0.01

    def test_commission_free_default(self):
        broker = PaperBroker(Config(slippage_bps=0))
        assert broker.execute(Order("AAA", Side.BUY, 10), bar()).commission == 0.0


class TestExecute:
    def test_symbol_mismatch_raises(self):
        broker = PaperBroker(Config())
        with pytest.raises(ValueError):
            broker.execute(Order("AAA", Side.BUY, 1), bar("BBB"))

    def test_fill_carries_order_metadata(self):
        broker = PaperBroker(Config(slippage_bps=0))
        order = Order("AAA", Side.BUY, 7, id=42)
        fill = broker.execute(order, bar("AAA", o=100))
        assert fill.order_id == 42
        assert fill.quantity == 7
        assert fill.symbol == "AAA"
        assert fill.timestamp == TS
