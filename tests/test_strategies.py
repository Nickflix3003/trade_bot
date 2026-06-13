"""Unit tests for each strategy's decision logic on crafted histories."""

from __future__ import annotations

import pytest

from tests.conftest import bars_from_closes, context_at
from trade_bot.strategies import build_strategy
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.strategies.mean_reversion import MeanReversion
from trade_bot.strategies.momentum import Momentum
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


def test_registry_builds_all():
    for name in ("buy_and_hold", "sma", "momentum", "mean_reversion"):
        assert build_strategy(name).name == name
    with pytest.raises(KeyError):
        build_strategy("nope")
