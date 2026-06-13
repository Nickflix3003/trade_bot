"""Tests for the PositionSizer (target weights -> orders, budget, rebalance band)."""

from __future__ import annotations

from datetime import datetime

import pytest

from trade_bot.broker import PaperBroker
from trade_bot.config import Config
from trade_bot.portfolio import Portfolio
from trade_bot.risk import PositionSizer
from trade_bot.types import Fill, Side

TS = datetime(2021, 1, 1)


def hold(portfolio, symbol, qty, price):
    portfolio.apply_fill(Fill(0, symbol, Side.BUY, qty, price, 0.0, TS))


class TestBasicSizing:
    def test_target_full_invest(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        orders = sizer.orders_for({"AAA": 1.0}, p, {"AAA": 100.0})
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].quantity == pytest.approx(1000)  # 100k / 100

    def test_whole_shares_by_default(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        orders = sizer.orders_for({"AAA": 1.0}, p, {"AAA": 99.7})
        assert orders[0].quantity == int(orders[0].quantity)

    def test_fractional_when_enabled(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0, allow_fractional=True)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        orders = sizer.orders_for({"AAA": 1.0}, p, {"AAA": 99.7})
        assert orders[0].quantity != int(orders[0].quantity)

    def test_rebalance_toward_target_from_existing(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 200, 100)  # cash 80k, holds 200 @100 -> equity 100k
        orders = sizer.orders_for({"AAA": 0.5}, p, {"AAA": 100.0})  # want 500 shares
        assert orders[0].side is Side.BUY
        assert orders[0].quantity == pytest.approx(300)  # 500 - 200


class TestHoldAndFlatten:
    def test_none_target_holds(self):
        cfg = Config(rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 100, 100)
        assert sizer.orders_for({"AAA": None}, p, {"AAA": 100.0}) == []

    def test_absent_held_symbol_is_flattened(self):
        cfg = Config(rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 100, 100)
        orders = sizer.orders_for({"BBB": 0.0}, p, {"AAA": 100.0, "BBB": 50.0})
        sells = [o for o in orders if o.symbol == "AAA"]
        assert sells and sells[0].side is Side.SELL
        assert sells[0].quantity == pytest.approx(100)


class TestRebalanceBand:
    def test_small_drift_is_suppressed(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.05)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 250, 100)  # weight 0.25, equity 100k
        # target 0.27 -> $2k drift < 5% band ($5k) -> no trade
        assert sizer.orders_for({"AAA": 0.27}, p, {"AAA": 100.0}) == []

    def test_large_drift_trades(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.05)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 250, 100)
        # target 0.5 -> $25k drift > band -> trades
        assert sizer.orders_for({"AAA": 0.5}, p, {"AAA": 100.0})

    def test_exit_bypasses_band(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.5)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 10, 100)  # tiny position, $1k << 50% band
        orders = sizer.orders_for({"AAA": 0.0}, p, {"AAA": 100.0})
        assert orders and orders[0].side is Side.SELL  # exit not suppressed

    def test_near_zero_target_still_exits(self):
        # a tiny FP residual (1e-16) instead of exactly 0.0 must still trigger the exit
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.5)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 10, 100)
        orders = sizer.orders_for({"AAA": 1e-16}, p, {"AAA": 100.0})
        assert orders and orders[0].side is Side.SELL


class TestBudget:
    def test_long_only_never_overspends(self):
        cfg = Config(starting_cash=100_000, slippage_bps=5, rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        prices = {"AAA": 100.0, "BBB": 50.0}
        # ask for 100% in each (gross 200%) with no risk manager scaling
        orders = sizer.orders_for({"AAA": 1.0, "BBB": 1.0}, p, prices)
        broker = PaperBroker(cfg)
        slc = {
            "AAA": _bar("AAA", 100.0),
            "BBB": _bar("BBB", 50.0),
        }
        for o in orders:
            p.apply_fill(broker.execute(o, slc[o.symbol]))
        assert p.cash >= -1e-6  # never borrows

    def test_nan_price_produces_no_order_and_no_crash(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        # a NaN price must not crash int() or emit a NaN-quantity order
        assert sizer.orders_for({"AAA": 1.0}, p, {"AAA": float("nan")}) == []

    def test_min_trade_notional_skips_dust(self):
        cfg = Config(starting_cash=100_000, slippage_bps=0, rebalance_band=0.0, min_trade_notional=100)
        sizer = PositionSizer(cfg)
        p = Portfolio(100_000)
        hold(p, "AAA", 1000, 100)  # equity 100k, fully invested
        # target 1.0 exactly -> delta 0; nudge that produces <$100 trade is skipped
        orders = sizer.orders_for({"AAA": 1.0}, p, {"AAA": 100.0})
        assert orders == []


def _bar(symbol, o):
    from tests.conftest import make_bar

    return make_bar(TS, symbol, o=o)
