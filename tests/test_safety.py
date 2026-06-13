"""Tests for the PAPER-ONLY safety guarantees."""

from __future__ import annotations

import pytest

from trade_bot import config as config_mod
from trade_bot.config import LiveTradingForbidden, assert_paper_only


def test_paper_only_constants():
    assert config_mod.PAPER_ONLY is True
    assert config_mod.LIVE_TRADING_ENABLED is False


def test_assert_paper_only_passes_by_default():
    assert assert_paper_only() is None  # does not raise


def test_guard_trips_if_live_enabled(monkeypatch):
    monkeypatch.setattr(config_mod, "LIVE_TRADING_ENABLED", True)
    with pytest.raises(LiveTradingForbidden):
        assert_paper_only()


def test_guard_trips_if_paper_disabled(monkeypatch):
    monkeypatch.setattr(config_mod, "PAPER_ONLY", False)
    with pytest.raises(LiveTradingForbidden):
        assert_paper_only()


def test_cli_main_calls_guard(monkeypatch):
    """The CLI must refuse to run if the paper-only guard is tripped."""
    import trade_bot.cli as cli

    monkeypatch.setattr(config_mod, "LIVE_TRADING_ENABLED", True)
    with pytest.raises(LiveTradingForbidden):
        cli.main(["list-strategies"])


def test_paper_trader_calls_guard(monkeypatch):
    from trade_bot.data.synthetic import SyntheticDataSource
    from trade_bot.paper import PaperTrader
    from trade_bot.strategies.buy_and_hold import BuyAndHold

    monkeypatch.setattr(config_mod, "LIVE_TRADING_ENABLED", True)
    with pytest.raises(LiveTradingForbidden):
        PaperTrader(SyntheticDataSource(["AAA"], n_bars=10), BuyAndHold())
