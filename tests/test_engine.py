"""Engine tests: execution timing, no-look-ahead, kill switch, determinism."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from tests.conftest import make_bar
from trade_bot.config import Config
from trade_bot.data.base import DataSource, slices_from_bars
from trade_bot.data.synthetic import Regime, SyntheticDataSource
from trade_bot.engine import Engine
from trade_bot.strategies.base import Strategy, StrategyContext
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.strategies.sma_crossover import SmaCrossover
from trade_bot.types import Signal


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


class TestExecutionTiming:
    def test_fills_at_next_bar_open(self):
        t0 = datetime(2021, 1, 4)
        t1 = datetime(2021, 1, 5)
        bars = {
            "AAA": [
                make_bar(t0, "AAA", o=100, c=100),
                make_bar(t1, "AAA", o=102, h=103, l=101, c=103),
            ]
        }
        eng = Engine(ListSource(bars), BuyAndHold(), Config(slippage_bps=0, rebalance_band=0.0))
        result = eng.run()
        assert len(result.fills) == 1
        fill = result.fills[0]
        # Decision was made on bar t0, but the fill is at bar t1's OPEN (102), not t0 close (100).
        assert fill.timestamp == t1
        assert fill.price == pytest.approx(102)

    def test_no_fill_on_first_bar(self):
        t0 = datetime(2021, 1, 4)
        bars = {"AAA": [make_bar(t0, "AAA", o=100, c=100)]}
        eng = Engine(ListSource(bars), BuyAndHold(), Config())
        result = eng.run()
        # only one bar -> decision made but never executed (no next bar)
        assert result.fills == []


class TestNoLookAhead:
    def test_strategy_only_sees_past_and_present(self):
        """At decision time the context history must contain exactly the bars seen so far."""
        seen_lengths = []

        class Recorder(Strategy):
            name = "recorder"

            def on_bar(self, ctx: StrategyContext):
                seen_lengths.append(len(ctx.history("AAA")))
                # also assert the last visible bar is the current one
                assert ctx.history("AAA")[-1].timestamp == ctx.timestamp
                return [Signal("AAA", 0.0)]

        src = SyntheticDataSource(["AAA"], n_bars=20, seed=1)
        Engine(src, Recorder(), Config()).run()
        # history grows by exactly one each bar: 1,2,3,...,20 (never jumps ahead)
        assert seen_lengths == list(range(1, 21))


class TestKillSwitch:
    def test_halt_flattens_and_records(self):
        # a brutal crash so the drawdown stop trips
        regimes = [Regime(20, drift_mult=2.0, vol_mult=0.5), Regime(60, drift_mult=-12.0, vol_mult=2.5)]
        src = SyntheticDataSource(["AAA"], n_bars=80, seed=3, annual_drift=0.1, regimes=regimes)
        cfg = Config(max_drawdown_stop=0.15, slippage_bps=0)
        result = Engine(src, BuyAndHold(), cfg).run()
        assert result.halted
        assert result.halt_reason
        # after a halt the book is liquidated to cash
        assert all(p.is_flat for p in result.portfolio.positions.values())


class TestEquityCurve:
    def test_one_point_per_bar(self):
        src = SyntheticDataSource(["AAA", "BBB"], n_bars=50, seed=2)
        result = Engine(src, SmaCrossover(), Config()).run()
        assert len(result.equity_curve) == 50

    def test_starts_near_starting_cash(self):
        src = SyntheticDataSource(["AAA"], n_bars=30, seed=2)
        result = Engine(src, SmaCrossover(), Config(starting_cash=100_000)).run()
        # first bar: no position yet, so equity == starting cash
        assert result.equity_curve[0][1] == pytest.approx(100_000)


class TestDeterminism:
    def test_identical_runs(self):
        def run():
            src = SyntheticDataSource.demo(seed=42)
            return Engine(src, SmaCrossover(), Config()).run().final_equity

        assert run() == run()


class TestEmptyData:
    def test_no_bars_raises(self):
        class Empty(DataSource):
            symbols = []

            def stream(self):
                return iter(())

        with pytest.raises(ValueError):
            Engine(Empty(), BuyAndHold(), Config()).run()
