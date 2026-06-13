"""Tests added from the adversarial review pass — closing real coverage gaps.

Each test here maps to a verified finding: shorting end-to-end, kill-switch
stickiness on recovery, order expiry on missing bars, all-cash / two-bar edge
runs, gross-exposure measurement, entry-side commission attribution, the
drawdown-duration tail, and the backtest entry-point safety guard.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from tests.conftest import make_bar
from trade_bot import config as config_mod
from trade_bot.backtest import run_backtest
from trade_bot.config import Config, LiveTradingForbidden
from trade_bot.data.base import DataSource, slices_from_bars
from trade_bot.data.synthetic import Regime, SyntheticDataSource
from trade_bot.engine import Engine
from trade_bot.metrics import compute_metrics
from trade_bot.portfolio import Portfolio
from trade_bot.strategies.base import Strategy, StrategyContext
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.types import Fill, Side, Signal


class ListSource(DataSource):
    def __init__(self, bars_by_symbol, name="list"):
        self._slices = slices_from_bars(bars_by_symbol)
        self._symbols = list(bars_by_symbol)
        self.name = name

    @property
    def symbols(self):
        return list(self._symbols)

    def stream(self):
        yield from self._slices


class AlwaysShort(Strategy):
    name = "always_short"

    def __init__(self, weight=-0.5):
        self.weight = weight

    def on_bar(self, ctx: StrategyContext):
        return [Signal(s, self.weight) for s in ctx.symbols]


class AllCash(Strategy):
    name = "all_cash"

    def on_bar(self, ctx: StrategyContext):
        return [Signal(s, 0.0) for s in ctx.symbols]


# ---------------------------------------------------------------------------- #
# [7] shorting end-to-end
# ---------------------------------------------------------------------------- #
class TestShortingEndToEnd:
    def test_engine_actually_goes_short(self):
        src = SyntheticDataSource(["AAA"], n_bars=60, seed=5)
        cfg = Config(allow_short=True, max_gross_exposure=1.0, slippage_bps=0)
        result = Engine(src, AlwaysShort(-0.5), cfg).run()
        # at least one bar held a short position
        assert any(f.side is Side.SELL for f in result.fills)
        final = result.portfolio.position("AAA")
        assert final.quantity < 0  # ends short

    def test_short_accounting_closes(self):
        src = SyntheticDataSource(["AAA"], n_bars=60, seed=5)
        cfg = Config(allow_short=True, max_gross_exposure=1.0, slippage_bps=5,
                     commission_per_share=0.01)
        result = Engine(src, AlwaysShort(-0.5), cfg).run()
        p = result.portfolio
        expected = 100_000 + p.realized_pnl - p.total_commission + p.unrealized_pnl(result.final_prices)
        assert result.final_equity == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------- #
# [8] kill switch is sticky across a full recovery
# ---------------------------------------------------------------------------- #
class TestKillSwitchRecovery:
    def test_no_reentry_after_halt(self):
        regimes = [Regime(15, 2.0, 0.5), Regime(35, -12.0, 2.5), Regime(40, 10.0, 0.8)]
        src = SyntheticDataSource(["AAA"], n_bars=90, seed=3, annual_drift=0.1, regimes=regimes)
        halt_ts = []

        def hook(ev):
            if ev["type"] == "halt":
                halt_ts.append(ev["ts"])

        result = Engine(src, BuyAndHold(), Config(max_drawdown_stop=0.15, slippage_bps=0),
                        on_event=hook).run()
        assert result.halted and halt_ts
        ht = halt_ts[0]
        # despite the strong recovery regime afterward, NO buy ever fills after the halt
        post_halt_buys = [f for f in result.fills if f.timestamp > ht and f.side is Side.BUY]
        assert post_halt_buys == []
        assert all(p.is_flat for p in result.portfolio.positions.values())


# ---------------------------------------------------------------------------- #
# [15] order expiry when a symbol is missing from its execution bar
# ---------------------------------------------------------------------------- #
class TestOrderExpiry:
    def test_missing_symbol_expires_order(self):
        t = [datetime(2021, 1, 4) + timedelta(days=i) for i in range(3)]
        bars = {
            "AAA": [make_bar(t[0], "AAA", 100, c=100), make_bar(t[1], "AAA", 101, c=101),
                    make_bar(t[2], "AAA", 102, c=102)],
            "BBB": [make_bar(t[0], "BBB", 50, c=50), make_bar(t[2], "BBB", 52, c=52)],  # gap at t[1]
        }
        events = []
        Engine(ListSource(bars), BuyAndHold(), Config(slippage_bps=0, rebalance_band=0.0),
               on_event=events.append).run()
        expired = [e for e in events if e["type"] == "order_expired"]
        assert any(e["order"].symbol == "BBB" for e in expired)
        fills = [e["fill"] for e in events if e["type"] == "fill"]
        assert not any(f.symbol == "BBB" for f in fills)  # BBB never actually traded
        assert any(f.symbol == "AAA" for f in fills)


# ---------------------------------------------------------------------------- #
# [17] degenerate runs
# ---------------------------------------------------------------------------- #
class TestDegenerateRuns:
    def test_all_cash_strategy(self):
        src = SyntheticDataSource(["AAA"], n_bars=40, seed=1)
        result = Engine(src, AllCash(), Config(starting_cash=100_000)).run()
        assert result.fills == []
        assert all(e == pytest.approx(100_000) for e in result.equity_values())
        assert result.metrics.total_return == 0.0
        assert result.metrics.num_trades == 0

    def test_two_bar_minimal_run(self):
        t0, t1 = datetime(2021, 1, 4), datetime(2021, 1, 5)
        bars = {"AAA": [make_bar(t0, "AAA", 100, c=100), make_bar(t1, "AAA", 100, c=101)]}
        result = Engine(ListSource(bars), BuyAndHold(), Config(slippage_bps=0, rebalance_band=0.0)).run()
        assert len(result.equity_curve) == 2
        assert len(result.fills) == 1  # exactly one fill at bar-2 open


# ---------------------------------------------------------------------------- #
# [14] gross exposure measurement
# ---------------------------------------------------------------------------- #
class TestGrossExposure:
    def test_all_cash_is_zero(self):
        assert Portfolio(100_000).gross_exposure({}) == 0.0

    def test_single_long(self):
        p = Portfolio(100_000)
        p.apply_fill(Fill(0, "AAA", Side.BUY, 100, 100, 0.0, datetime(2021, 1, 1)))
        # equity 100k, position notional 10k -> 0.1
        assert p.gross_exposure({"AAA": 100}) == pytest.approx(0.1)

    def test_zero_equity_guard(self):
        assert Portfolio(0).gross_exposure({}) == 0.0


# ---------------------------------------------------------------------------- #
# [4] entry-side commission flows into Trade.pnl
# ---------------------------------------------------------------------------- #
class TestEntryCommission:
    def test_trade_pnl_nets_entry_and_exit_commission(self):
        p = Portfolio(100_000)
        ts = datetime(2021, 1, 1)
        p.apply_fill(Fill(0, "AAA", Side.BUY, 10, 100, 5.0, ts))   # entry commission 5
        trades = p.apply_fill(Fill(0, "AAA", Side.SELL, 10, 110, 3.0, ts))  # exit commission 3
        t = trades[0]
        assert t.commission == pytest.approx(8.0)               # 5 entry + 3 exit
        assert t.pnl == pytest.approx((110 - 100) * 10 - 8.0)   # gross 100 minus both
        assert p.realized_pnl == pytest.approx(100.0)           # realized_pnl stays GROSS


# ---------------------------------------------------------------------------- #
# [23] unrealized_pnl missing-price error
# ---------------------------------------------------------------------------- #
def test_unrealized_pnl_missing_price_raises():
    p = Portfolio(100_000)
    p.apply_fill(Fill(0, "AAA", Side.BUY, 10, 100, 0.0, datetime(2021, 1, 1)))
    with pytest.raises(KeyError):
        p.unrealized_pnl({})


# ---------------------------------------------------------------------------- #
# [19] drawdown duration for a tail that never recovers
# ---------------------------------------------------------------------------- #
def test_drawdown_duration_unrecovered_tail():
    curve = [(datetime(2021, 1, 1) + timedelta(days=i), v)
             for i, v in enumerate([100, 120, 110, 105, 100, 95])]
    m = compute_metrics(curve)
    assert m.max_drawdown_duration == 4  # underwater for the 4 bars after the peak
    assert m.max_drawdown == pytest.approx((120 - 95) / 120)


# ---------------------------------------------------------------------------- #
# [12] backtest entry point also passes the paper-only guard (via Engine.__init__)
# ---------------------------------------------------------------------------- #
def test_backtest_trips_guard_when_live(monkeypatch):
    monkeypatch.setattr(config_mod, "LIVE_TRADING_ENABLED", True)
    src = SyntheticDataSource(["AAA"], n_bars=10, seed=1)
    with pytest.raises(LiveTradingForbidden):
        run_backtest(src, BuyAndHold(), Config())
