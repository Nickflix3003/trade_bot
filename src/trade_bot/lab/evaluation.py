"""Evaluate a strategy on a market — always through the *real* engine.

Every method in the lab (hand-tuned, searched, evolved, or RL-trained) ultimately
produces a :class:`~trade_bot.strategies.base.Strategy`, and that strategy is run
through the exact same event-driven engine as everyone else: same next-bar-open
fills, same costs, same no-look-ahead. That is what makes the comparison fair.

The headline score is **excess over buy-and-hold** — return and risk-adjusted —
because "did the bot beat doing nothing?" is the only question that matters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..config import Config
from ..data.base import DataSource
from ..engine import Engine, RunResult
from ..strategies.base import Strategy
from ..strategies.buy_and_hold import BuyAndHold

StrategyLike = Strategy | Callable[[], Strategy]


def _instantiate(s: StrategyLike) -> Strategy:
    return s() if callable(s) and not isinstance(s, Strategy) else s


@dataclass
class EvalResult:
    strategy_name: str
    market_name: str
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    num_trades: int
    benchmark_return: float
    benchmark_sharpe: float
    excess_return: float        # strategy total return minus buy-and-hold
    excess_sharpe: float        # strategy Sharpe minus buy-and-hold Sharpe
    beat_benchmark: bool        # excess_return > 0
    beat_sharpe: bool           # excess_sharpe > 0
    n_periods: int = 0          # length of the (test) equity curve, for DSR
    run: RunResult | None = None

    def as_row(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "market": self.market_name,
            "total_return": self.total_return,
            "sharpe": self.sharpe,
            "max_dd": self.max_drawdown,
            "excess_return": self.excess_return,
            "excess_sharpe": self.excess_sharpe,
            "beat": self.beat_benchmark,
            "beat_sharpe": self.beat_sharpe,
            "benchmark_return": self.benchmark_return,
            "trades": self.num_trades,
        }


def run_strategy(strategy: StrategyLike, source: DataSource, config: Config | None = None) -> RunResult:
    return Engine(source, _instantiate(strategy), config or Config()).run()


def benchmark_metrics(source: DataSource, config: Config | None = None,
                      benchmark: StrategyLike | None = None):
    """The benchmark's Metrics on a source — precompute once, reuse across many
    strategies on the same market (avoids rerunning buy-and-hold per evaluation)."""
    config = config or Config()
    return Engine(source, _instantiate(benchmark) if benchmark else BuyAndHold(), config).run().metrics


def evaluate(
    strategy: StrategyLike,
    source: DataSource,
    config: Config | None = None,
    *,
    market_name: str | None = None,
    benchmark: StrategyLike | None = None,
    bench_metrics=None,
    keep_run: bool = False,
) -> EvalResult:
    """Run ``strategy`` and a benchmark (default buy-and-hold) on the same data.

    Pass ``bench_metrics`` (from :func:`benchmark_metrics`) to skip rerunning the
    benchmark when evaluating many strategies on one market.
    """
    config = config or Config()
    run = Engine(source, _instantiate(strategy), config).run()
    bm = bench_metrics if bench_metrics is not None else benchmark_metrics(source, config, benchmark)
    m = run.metrics
    excess_return = m.total_return - bm.total_return
    return EvalResult(
        strategy_name=run.strategy_name,
        market_name=market_name or source.name,
        total_return=m.total_return,
        cagr=m.cagr,
        sharpe=m.sharpe,
        sortino=m.sortino,
        max_drawdown=m.max_drawdown,
        num_trades=m.num_trades,
        benchmark_return=bm.total_return,
        benchmark_sharpe=bm.sharpe,
        excess_return=excess_return,
        excess_sharpe=m.sharpe - bm.sharpe,
        beat_benchmark=excess_return > 0,
        beat_sharpe=(m.sharpe - bm.sharpe) > 0,
        n_periods=len(run.equity_curve),
        run=run if keep_run else None,
    )


# evaluate_excess is a plain alias for evaluate (kept for readability at call sites
# that want to emphasise the excess-over-benchmark framing). Identical behaviour.
evaluate_excess = evaluate


def evaluate_on_markets(strategy_factory: Callable[[], Strategy], markets, config: Config | None = None):
    """Evaluate a strategy across many markets; returns list[EvalResult].

    ``strategy_factory`` is called fresh per market so stateful strategies never
    leak state between markets.
    """
    return [
        evaluate(strategy_factory, m.source, config, market_name=m.name)
        for m in markets
    ]


def aggregate(results: list[EvalResult]) -> dict:
    """Summary stats across a set of EvalResults (one strategy, many markets)."""
    if not results:
        return {}
    n = len(results)
    return {
        "n_markets": n,
        "mean_excess_return": sum(r.excess_return for r in results) / n,
        "median_excess_return": sorted(r.excess_return for r in results)[n // 2],
        "mean_sharpe": sum(r.sharpe for r in results) / n,
        "mean_excess_sharpe": sum(r.excess_sharpe for r in results) / n,
        "win_rate_vs_benchmark": sum(r.beat_benchmark for r in results) / n,
        "worst_excess_return": min(r.excess_return for r in results),
        "worst_max_dd": max(r.max_drawdown for r in results),
    }
