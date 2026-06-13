"""Grid / random search over strategy parameters — the simplest "many versions".

Tune on a *training* window, then the caller scores the winner on a held-out
*test* window. The gap between the two is the overfitting tax, and reporting both
is how we avoid fooling ourselves (see :mod:`trade_bot.lab.walkforward`).
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from ..config import Config
from ..data.base import DataSource
from ..strategies import build_strategy
from ..strategies.base import Strategy
from ..strategies.buy_and_hold import BuyAndHold
from .evaluation import EvalResult, evaluate

# Parameter grids per strategy. Invalid combinations (e.g. fast >= slow) are
# skipped automatically when the strategy constructor raises.
STRATEGY_SPACES: dict[str, dict[str, list]] = {
    "sma": {
        "fast": [5, 10, 20, 30, 50],
        "slow": [40, 50, 100, 150, 200],
    },
    "momentum": {
        "lookback": [20, 40, 60, 90, 120, 180],
        "top_k": [None, 1, 2],
        "min_momentum": [0.0, 0.02, 0.05],
    },
    "mean_reversion": {
        "lookback": [10, 15, 20, 30, 40],
        "entry_z": [0.5, 1.0, 1.5, 2.0],
        "exit_z": [0.0, 0.25, 0.5],
    },
    "bollinger": {
        "lookback": [10, 15, 20, 30, 40],
        "num_std": [1.5, 2.0, 2.5, 3.0],
    },
}


def iter_grid(space: dict[str, list]) -> Iterator[dict]:
    keys = list(space)
    for combo in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, combo))


def build_safe(name: str, params: dict) -> Strategy | None:
    """Build a strategy, returning None if the params are invalid for it."""
    try:
        return build_strategy(name, **params)
    except (ValueError, TypeError):
        return None


@dataclass
class SearchResult:
    strategy: str
    best_params: dict
    best_score: float
    n_evaluated: int
    leaderboard: list[tuple[dict, float]] = field(default_factory=list)

    def build(self) -> Strategy:
        return build_strategy(self.strategy, **self.best_params)


def _benchmark_return(source: DataSource, config: Config) -> float:
    from .evaluation import run_strategy

    return run_strategy(BuyAndHold(), source, config).metrics.total_return


def default_metric(result, benchmark_return: float) -> float:
    """Excess total return over buy-and-hold (the thing we actually care about)."""
    return result.metrics.total_return - benchmark_return


def _score(name, params, source, config, benchmark_return, metric) -> float | None:
    from .evaluation import run_strategy

    strat = build_safe(name, params)
    if strat is None:
        return None
    run = run_strategy(strat, source, config)
    return metric(run, benchmark_return)


def grid_search(
    strategy: str,
    source: DataSource,
    config: Config | None = None,
    *,
    space: dict | None = None,
    metric: Callable = default_metric,
    top_n: int = 10,
) -> SearchResult:
    config = config or Config()
    space = space or STRATEGY_SPACES[strategy]
    bench = _benchmark_return(source, config)
    scored: list[tuple[dict, float]] = []
    for params in iter_grid(space):
        s = _score(strategy, params, source, config, bench, metric)
        if s is not None:
            scored.append((params, s))
    scored.sort(key=lambda t: t[1], reverse=True)
    best_params, best_score = scored[0]
    return SearchResult(strategy, best_params, best_score, len(scored), scored[:top_n])


def random_search(
    strategy: str,
    source: DataSource,
    config: Config | None = None,
    *,
    space: dict | None = None,
    n_iter: int = 50,
    seed: int = 0,
    metric: Callable = default_metric,
    top_n: int = 10,
) -> SearchResult:
    config = config or Config()
    space = space or STRATEGY_SPACES[strategy]
    rng = random.Random(seed)
    bench = _benchmark_return(source, config)
    seen: set = set()
    scored: list[tuple[dict, float]] = []
    keys = list(space)
    attempts = 0
    while len(scored) < n_iter and attempts < n_iter * 20:
        attempts += 1
        params = {k: rng.choice(space[k]) for k in keys}
        sig = tuple(sorted(params.items(), key=lambda kv: kv[0]))
        if sig in seen:
            continue
        seen.add(sig)
        s = _score(strategy, params, source, config, bench, metric)
        if s is not None:
            scored.append((params, s))
    scored.sort(key=lambda t: t[1], reverse=True)
    best_params, best_score = scored[0]
    return SearchResult(strategy, best_params, best_score, len(scored), scored[:top_n])


def tune_and_test(
    strategy: str,
    split,
    config: Config | None = None,
    *,
    method: str = "grid",
    **kwargs,
) -> dict:
    """Tune on ``split.train`` and report in-sample vs out-of-sample (``split.test``).

    Returns the best params, the in-sample score, and the held-out EvalResult — so
    the overfitting gap is explicit.
    """
    config = config or Config()
    searcher = grid_search if method == "grid" else random_search
    sr = searcher(strategy, split.train, config, **kwargs)
    oos = evaluate(lambda: build_strategy(strategy, **sr.best_params), split.test, config,
                   market_name=f"{split.name}#test")
    return {
        "strategy": strategy,
        "best_params": sr.best_params,
        "in_sample_excess": sr.best_score,
        "out_of_sample_excess": oos.excess_return,
        "overfit_gap": sr.best_score - oos.excess_return,
        "oos": oos,
        "n_evaluated": sr.n_evaluated,
    }
