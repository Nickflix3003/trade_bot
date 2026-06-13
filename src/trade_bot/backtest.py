"""Convenience runners for backtesting over historical/synthetic data."""

from __future__ import annotations

from .config import Config
from .data.base import DataSource
from .engine import Engine, RunResult
from .strategies.base import Strategy
from .strategies.buy_and_hold import BuyAndHold


def run_backtest(
    data_source: DataSource,
    strategy: Strategy,
    config: Config | None = None,
) -> RunResult:
    """Run one strategy over one data source and return the result."""
    return Engine(data_source, strategy, config or Config()).run()


def run_with_benchmark(
    data_source: DataSource,
    strategy: Strategy,
    config: Config | None = None,
    benchmark: Strategy | None = None,
) -> tuple[RunResult, RunResult]:
    """Run ``strategy`` and a benchmark (default buy-and-hold) over the same data.

    Each run gets its own fresh portfolio, so they are fully independent.
    """
    config = config or Config()
    result = Engine(data_source, strategy, config).run()
    bench = benchmark or BuyAndHold()
    bench_result = Engine(data_source, bench, config).run()
    return result, bench_result
