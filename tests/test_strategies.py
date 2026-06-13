"""Unit tests for each strategy's decision logic on crafted histories."""

from __future__ import annotations

import pytest

from tests.conftest import bars_from_closes, context_at
from trade_bot.strategies import build_strategy
from trade_bot.strategies.bollinger import BollingerBands
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.strategies.mean_reversion import MeanReversion
from trade_bot.strategies.momentum import Momentum
from trade_bot.strategies.pairs import PairsTrading
from trade_bot.strategies.sma_crossover import SmaCrossover


def weights(signals):
    return {s.symbol: s.target_weight for s in signals}


class TestBuyAndHold:
    def test_allocates_once_then_holds(self):
        bars = {"AAA": bars_from_closes([100, 101, 102]), "BBB": bars_from_closes([50, 51, 52])}
        s = BuyAndHold()
        s.reset()
        first = weights(s.on_bar(context_at(bars, 0)))
        assert first["AAA"] == pytest.approx(0.5)
        assert first["BBB"] == pytest.approx(0.5)
        second = weights(s.on_bar(context_at(bars, 1)))
        assert second == {"AAA": None, "BBB": None}  # hold

    def test_reset_reallocates(self):
        bars = {"AAA": bars_from_closes([100, 101])}
        s = BuyAndHold()
        s.reset()
        s.on_bar(context_at(bars, 0))
        s.reset()
        assert weights(s.on_bar(context_at(bars, 0)))["AAA"] == pytest.approx(1.0)


class TestSmaCrossover:
    def test_invalid_params(self):
        with pytest.raises(ValueError):
            SmaCrossover(fast=50, slow=20)

    def test_warmup_is_flat(self):
        bars = {"AAA": bars_from_closes([100] * 20)}
        s = SmaCrossover(fast=5, slow=10)
        assert weights(s.on_bar(context_at(bars, 3)))["AAA"] == 0.0  # not enough history

    def test_uptrend_goes_long(self):
        closes = [100 * (1.02 ** i) for i in range(30)]
        bars = {"AAA": bars_from_closes(closes)}
        s = SmaCrossover(fast=5, slow=10)
        assert weights(s.on_bar(context_at(bars, 29)))["AAA"] == pytest.approx(1.0)

    def test_downtrend_is_flat(self):
        closes = [100 * (0.98 ** i) for i in range(30)]
        bars = {"AAA": bars_from_closes(closes)}
        s = SmaCrossover(fast=5, slow=10)
        assert weights(s.on_bar(context_at(bars, 29)))["AAA"] == 0.0


class TestMomentum:
    def test_positive_momentum_selected(self):
        closes = [100 * (1.01 ** i) for i in range(60)]
        bars = {"AAA": bars_from_closes(closes)}
        s = Momentum(lookback=20)
        assert weights(s.on_bar(context_at(bars, 59)))["AAA"] == pytest.approx(1.0)

    def test_negative_momentum_flat(self):
        closes = [100 * (0.99 ** i) for i in range(60)]
        bars = {"AAA": bars_from_closes(closes)}
        s = Momentum(lookback=20)
        assert weights(s.on_bar(context_at(bars, 59)))["AAA"] == 0.0

    def test_top_k_selects_strongest(self):
        bars = {
            "AAA": bars_from_closes([100 * (1.02 ** i) for i in range(40)]),
            "BBB": bars_from_closes([100 * (1.005 ** i) for i in range(40)]),
            "CCC": bars_from_closes([100 * (0.99 ** i) for i in range(40)]),
        }
        s = Momentum(lookback=20, top_k=1)
        w = weights(s.on_bar(context_at(bars, 39)))
        assert w["AAA"] == pytest.approx(1.0)  # strongest
        assert w["BBB"] == 0.0
        assert w["CCC"] == 0.0


class TestMeanReversion:
    def test_invalid_params(self):
        with pytest.raises(ValueError):
            MeanReversion(entry_z=0.5, exit_z=1.0)

    def test_enters_on_dip_exits_on_revert(self):
        closes = [100, 100, 100, 100, 100, 95, 100, 100]
        bars = {"AAA": bars_from_closes(closes)}
        s = MeanReversion(lookback=5, entry_z=1.0, exit_z=0.25)
        s.reset()
        # feed bars in order so internal state evolves
        for i in range(5):
            s.on_bar(context_at(bars, i))
        enter = weights(s.on_bar(context_at(bars, 5)))  # price dips to 95
        assert enter["AAA"] > 0
        exit_ = weights(s.on_bar(context_at(bars, 6)))  # reverts to 100
        assert exit_["AAA"] == 0.0


class TestBollinger:
    def test_invalid_params(self):
        with pytest.raises(ValueError):
            BollingerBands(lookback=1)
        with pytest.raises(ValueError):
            BollingerBands(num_std=0)

    def test_enters_on_lower_band_exits_at_mid(self):
        closes = [100, 100, 100, 100, 100, 90, 100, 100]
        bars = {"AAA": bars_from_closes(closes)}
        s = BollingerBands(lookback=5, num_std=2.0)
        s.reset()
        for i in range(5):
            s.on_bar(context_at(bars, i))
        enter = weights(s.on_bar(context_at(bars, 5)))   # touches lower band
        assert enter["AAA"] > 0
        exit_ = weights(s.on_bar(context_at(bars, 6)))    # back to the middle band
        assert exit_["AAA"] == 0.0


class TestPairs:
    def test_invalid_params(self):
        with pytest.raises(ValueError):
            PairsTrading(entry_z=0.5, exit_z=1.0)

    def test_single_symbol_is_flat(self):
        bars = {"AAA": bars_from_closes([100] * 30)}
        s = PairsTrading(lookback=5)
        assert weights(s.on_bar(context_at(bars, 29)))["AAA"] == 0.0

    def test_long_short_on_low_spread(self):
        # B constant, A dips -> spread low -> long A, short B
        bars = {"A": bars_from_closes([100, 100, 100, 100, 100, 90], "A"),
                "B": bars_from_closes([100] * 6, "B")}
        s = PairsTrading(symbol_a="A", symbol_b="B", lookback=5, entry_z=1.0)
        s.reset()
        for i in range(5):
            s.on_bar(context_at(bars, i))
        w = weights(s.on_bar(context_at(bars, 5)))
        assert w["A"] > 0 and w["B"] < 0  # long the cheap leg, short the rich one

    def test_reverse_on_high_spread(self):
        bars = {"A": bars_from_closes([100, 100, 100, 100, 100, 112], "A"),
                "B": bars_from_closes([100] * 6, "B")}
        s = PairsTrading(symbol_a="A", symbol_b="B", lookback=5, entry_z=1.0)
        s.reset()
        for i in range(5):
            s.on_bar(context_at(bars, i))
        w = weights(s.on_bar(context_at(bars, 5)))
        assert w["A"] < 0 and w["B"] > 0  # short the rich leg, long the cheap one


class TestRegimeSwitch:
    def test_invalid_params(self):
        from trade_bot.strategies.regime_switch import RegimeSwitch
        with pytest.raises(ValueError):
            RegimeSwitch(entry_z=0.5, exit_z=1.0)

    def test_bull_rides_bear_goes_cash(self):
        from trade_bot.strategies.regime_switch import RegimeSwitch, detect_regime
        up = {"AAA": bars_from_closes([100 * 1.01 ** i for i in range(40)])}
        down = {"AAA": bars_from_closes([100 * 0.99 ** i for i in range(40)])}
        s = RegimeSwitch(trend_window=20)
        assert detect_regime(context_at(up, 39), "AAA", 20) == "bull"
        assert detect_regime(context_at(down, 39), "AAA", 20) == "bear"
        s.reset()
        assert weights(s.on_bar(context_at(up, 39)))["AAA"] > 0    # bull -> ride
        s.reset()
        assert weights(s.on_bar(context_at(down, 39)))["AAA"] == 0.0  # bear -> cash


class TestTeamOfBots:
    def test_blends_and_adapts(self):
        from trade_bot.strategies.team import TeamOfBots
        bars = {"AAA": bars_from_closes([100 * 1.01 ** i for i in range(80)])}
        s = TeamOfBots()
        s.reset()
        # feed the series; the team should end invested in a clean uptrend
        w = None
        for i in range(80):
            w = weights(s.on_bar(context_at(bars, i)))
        assert w["AAA"] >= 0  # long-only blend in an uptrend
        # allocation weights are a valid distribution
        alloc = s._alloc()
        assert abs(sum(alloc.values()) - 1.0) < 1e-9

    def test_gross_capped(self):
        from trade_bot.strategies.team import TeamOfBots
        bars = {"AAA": bars_from_closes([100 * 1.01 ** i for i in range(80)])}
        s = TeamOfBots(gross=1.0)
        s.reset()
        for i in range(80):
            sigs = s.on_bar(context_at(bars, i))
        assert sum(abs(x.target_weight) for x in sigs) <= 1.0 + 1e-9


def test_registry_builds_all():
    for name in ("buy_and_hold", "sma", "momentum", "mean_reversion", "bollinger",
                 "pairs", "regime_switch", "team"):
        assert build_strategy(name).name == name
    with pytest.raises(KeyError):
        build_strategy("nope")
