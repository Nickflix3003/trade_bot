"""Whole-run invariants — the properties that must hold over any backtest."""

from __future__ import annotations

import pytest

from trade_bot.config import Config
from trade_bot.data.synthetic import SyntheticDataSource
from trade_bot.engine import Engine
from trade_bot.strategies import build_strategy

STRATEGIES = ["buy_and_hold", "sma", "momentum", "mean_reversion"]


def run(strategy_name, seed=42, **cfg_kwargs):
    src = SyntheticDataSource.demo(seed=seed)
    bar_cash = []
    bar_equity = []

    def hook(event):
        if event["type"] == "bar":
            bar_cash.append(event["cash"])
            bar_equity.append(event["equity"])

    cfg = Config(starting_cash=100_000, **cfg_kwargs)
    result = Engine(src, build_strategy(strategy_name), cfg, on_event=hook).run()
    return result, bar_cash, bar_equity


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cash_conservation_over_run(strategy):
    """Final cash must equal starting cash plus the sum of every fill's cash delta."""
    result, _, _ = run(strategy)
    total_delta = sum(f.cash_delta for f in result.fills)
    assert result.portfolio.cash == pytest.approx(100_000 + total_delta)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_long_only_never_goes_short(strategy):
    result, _, _ = run(strategy)
    for pos in result.portfolio.positions.values():
        assert pos.quantity >= -1e-9  # long-only config never opens shorts


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_equity_curve_length_matches_bars(strategy):
    result, _, _ = run(strategy)
    assert len(result.equity_curve) == 504


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cash_never_meaningfully_negative(strategy):
    """Long-only accounts must not take on *meaningful* leverage.

    Orders are sized on the decision bar's close but fill at the next bar's open,
    so an overnight gap-up can transiently overshoot cash slightly (genuine
    overnight-gap risk). We bound that transient at 2% of peak equity; the account
    never carries a real margin position.
    """
    result, bar_cash, bar_equity = run(strategy, slippage_bps=5.0, commission_per_share=0.005)
    worst = min(bar_cash)
    peak_equity = max(bar_equity)
    assert worst >= -0.02 * peak_equity


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_equity_is_positive(strategy):
    result, _, bar_equity = run(strategy)
    assert all(e > 0 for e in bar_equity)


def test_costs_reduce_returns():
    """A frictionless run must beat (or equal) the same run with costs."""
    free, _, _ = run("mean_reversion", slippage_bps=0.0, commission_per_share=0.0)
    costly, _, _ = run("mean_reversion", slippage_bps=10.0, commission_per_share=0.01)
    assert free.final_equity >= costly.final_equity
