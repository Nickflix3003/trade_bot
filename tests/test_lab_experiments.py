"""Smoke + invariant tests for the top-level bake-off orchestrator."""

from __future__ import annotations

import pytest

from trade_bot.config import Config
from trade_bot.lab.experiments import run_experiment
from trade_bot.lab.markets import synthetic_markets


def test_run_experiment_classical_only():
    mkts = [m for m in synthetic_markets(seeds=(1,)) if m.name.split(":")[1] in ("bull", "bear")]
    exp = run_experiment(mkts, Config(), train_frac=0.6, do_evolve=False, rl_methods=())
    # default + tuned for each of 3 classical strategies + buy_and_hold, per market
    names = {r.strategy_name for r in exp.results}
    assert {"sma", "sma_tuned", "buy_and_hold"} <= names
    # every result is on a test window and well-formed
    for r in exp.results:
        assert r.market_name.startswith("synth:")
        assert r.excess_return == pytest.approx(r.total_return - r.benchmark_return)
    # report renders with the honesty caveats
    report = exp.render()
    assert "selection" in report.lower()
    assert "p(>50%)" in report


def test_run_experiment_with_tiny_rl():
    mkts = synthetic_markets(seeds=(1,))[:2]
    exp = run_experiment(mkts, Config(), train_frac=0.6, do_evolve=False,
                         rl_methods=("dqn",), rl_kwargs={"dqn": {"episodes": 2}})
    assert any(r.strategy_name == "rl_dqn" for r in exp.results)
    assert "dqn" in exp.rl_info
    # honesty fix: RL is charged an implicit-trial count so it pays the deflation tax
    assert exp.trials_by_method.get("rl_dqn", 1) > 1
    # RL evaluated on every market's test window
    rl_markets = {r.market_name for r in exp.results if r.strategy_name == "rl_dqn"}
    assert len(rl_markets) == len(mkts)
