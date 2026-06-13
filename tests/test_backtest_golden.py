"""Golden / regression tests: pin the exact deterministic results of the demo.

If a change to the engine, sizing, cost model, or strategies shifts these numbers,
that is either a real regression or a deliberate change that must be re-pinned.
Seeded synthetic data + a stdlib-only engine make the values reproducible to the
cent across machines and Python builds.
"""

from __future__ import annotations

import pytest

from trade_bot.backtest import run_backtest
from trade_bot.config import Config
from trade_bot.data.synthetic import SyntheticDataSource
from trade_bot.strategies import build_strategy

# Captured from a clean run with Config() defaults on SyntheticDataSource.demo(seed=42).
GOLDEN = {
    "buy_and_hold": dict(final_equity=124057.311642, total_return=0.240573, sharpe=0.539302, max_dd=0.299002, trades=0),
    "sma": dict(final_equity=92002.965436, total_return=-0.079970, sharpe=-0.124026, max_dd=0.342292, trades=26),
    "momentum": dict(final_equity=94252.330535, total_return=-0.057477, sharpe=0.019828, max_dd=0.384225, trades=86),
    "mean_reversion": dict(final_equity=119141.805870, total_return=0.191418, sharpe=0.779348, max_dd=0.186568, trades=75),
}


@pytest.mark.parametrize("strategy", sorted(GOLDEN))
def test_golden_metrics(strategy):
    expected = GOLDEN[strategy]
    src = SyntheticDataSource.demo(seed=42)
    result = run_backtest(src, build_strategy(strategy), Config())
    m = result.metrics
    assert result.final_equity == pytest.approx(expected["final_equity"], abs=1e-4)
    assert m.total_return == pytest.approx(expected["total_return"], abs=1e-6)
    assert m.sharpe == pytest.approx(expected["sharpe"], abs=1e-6)
    assert m.max_drawdown == pytest.approx(expected["max_dd"], abs=1e-6)
    assert m.num_trades == expected["trades"]


def test_demo_story_holds():
    """The qualitative lesson the demo teaches must stay true."""
    src = SyntheticDataSource.demo(seed=42)
    cfg = Config()
    runs = {n: run_backtest(SyntheticDataSource.demo(seed=42), build_strategy(n), cfg)
            for n in GOLDEN}
    # mean reversion has the best risk-adjusted return (Sharpe) of the active set...
    active = ["sma", "momentum", "mean_reversion"]
    best_sharpe = max(active, key=lambda n: runs[n].metrics.sharpe)
    assert best_sharpe == "mean_reversion"
    # ...and the lowest drawdown of all four.
    lowest_dd = min(GOLDEN, key=lambda n: runs[n].metrics.max_drawdown)
    assert lowest_dd == "mean_reversion"
