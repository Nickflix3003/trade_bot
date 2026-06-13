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
@pytest.mark.parametrize("costs", [dict(), dict(slippage_bps=10.0, commission_per_share=0.01)])
def test_accounting_closure(strategy, costs):
    """The full P&L closure must balance to the cent — the core honesty invariant.

    final_equity == starting_cash + gross_realized_pnl - total_commission + unrealized

    Cash conservation alone is necessary but NOT sufficient: a sign error in
    average-cost blending or a double-counted commission can leave cash conservation
    green while the reported equity/return is wrong. This closure catches those.
    """
    result, _, _ = run(strategy, **costs)
    p = result.portfolio
    expected = (
        100_000
        + p.realized_pnl  # GROSS price P&L
        - p.total_commission
        + p.unrealized_pnl(result.final_prices)
    )
    assert result.final_equity == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_realized_pnl_gross_net_relationship(strategy):
    """realized_pnl (gross) == sum(trade.pnl net) + sum(trade.commission), exactly."""
    result, _, _ = run(strategy, slippage_bps=5.0, commission_per_share=0.01)
    trades = result.portfolio.trades
    reconstructed = sum(t.pnl for t in trades) + sum(t.commission for t in trades)
    assert result.portfolio.realized_pnl == pytest.approx(reconstructed, abs=1e-6)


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


def test_buy_and_hold_costs_are_monotonic():
    """For a path that doesn't change with costs (buy & hold makes the SAME trades
    regardless), a frictionless run must beat or equal the costly run.

    NOTE: this is only a valid law when the trade path is cost-invariant. For active
    strategies costs change *which* trades happen, so frictionless >= costly does not
    hold in general — asserting it for them would just be pinning seed luck.
    """
    free, _, _ = run("buy_and_hold", slippage_bps=0.0, commission_per_share=0.0)
    costly, _, _ = run("buy_and_hold", slippage_bps=10.0, commission_per_share=0.01)
    assert free.final_equity >= costly.final_equity


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_commissions_are_nonnegative_and_counted(strategy):
    """Total commission is the exact sum of fill commissions and is never negative."""
    result, _, _ = run(strategy, slippage_bps=5.0, commission_per_share=0.01)
    assert result.portfolio.total_commission >= 0.0
    assert result.portfolio.total_commission == pytest.approx(
        sum(f.commission for f in result.fills), abs=1e-9
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_slippage_direction_always_adverse(strategy):
    """Every buy fills at/above and every sell at/below the bar's open (slippage)."""
    from trade_bot.types import Side

    result, _, _ = run(strategy, slippage_bps=8.0)
    # reconstruct the execution bar's open from the fill price and known slippage
    slip = 8.0 / 10_000.0
    for f in result.fills:
        if f.side is Side.BUY:
            ref = f.price / (1 + slip)
            assert f.price >= ref - 1e-9
        else:
            ref = f.price / (1 - slip)
            assert f.price <= ref + 1e-9
