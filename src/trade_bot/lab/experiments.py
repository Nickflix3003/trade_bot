"""Orchestrate the whole bake-off: baselines vs tuned vs evolved vs RL, fairly.

Protocol (out-of-sample by construction):

* Each market's timeline is split into a **train** window and a held-out **test**
  window. *Every* reported number is on the test window.
* **Baselines** (default-parameter strategies + buy-and-hold) just run on test.
* **Tuned** strategies grid-search their parameters on that market's train window,
  then run the winner on test (walk-forward optimisation).
* **Evolved** strategies run a genetic search on the train window, then test.
* **RL** agents (PPO, DQN) train on the *pooled* synthetic train windows (many
  moods at once) and are then tested on every market's test window — including the
  real markets they never trained on.

All of them are scored the same way, through the same engine, by excess over
buy-and-hold, and ranked by robustness across markets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Config
from ..strategies import build_strategy
from ..strategies.base import Strategy
from .evaluation import EvalResult, evaluate
from .evolution import evolve
from .features import FeatureExtractor
from .markets import Market, synthetic_markets
from .search import STRATEGY_SPACES, grid_search
from .tournament import Tournament
from .walkforward import train_test_split

CLASSICAL = ["sma", "momentum", "mean_reversion"]


def _named(strategy: Strategy, name: str) -> Strategy:
    strategy.name = name
    return strategy


@dataclass
class ExperimentResult:
    results: list[EvalResult]
    rl_info: dict = field(default_factory=dict)

    def tournament(self) -> Tournament:
        return Tournament(self.results)

    def render(self) -> str:
        t = self.tournament()
        parts = [
            "# trade_bot lab — method bake-off",
            "",
            "> ⚠️  PAPER TRADING — fake money. Every number below is on **held-out test "
            "data** (the back of each market's timeline), scored by excess return over "
            "buy-and-hold, through the same engine. See `SAFETY.md`.",
            "",
            t.render_regime_split(),
            "",
            t.render(),
            "",
            t.render_by_market(),
            "",
        ]
        return "\n".join(parts)


def _classical_results(markets, config, *, train_frac, do_evolve, log) -> list[EvalResult]:
    out: list[EvalResult] = []
    for m in markets:
        try:
            split = train_test_split(m.source, train_frac=train_frac)
        except ValueError:
            continue
        # baselines: default params on test
        for name in CLASSICAL:
            out.append(evaluate(lambda n=name: build_strategy(n), split.test, config,
                                market_name=m.name))
        out.append(evaluate(lambda: build_strategy("buy_and_hold"), split.test, config,
                            market_name=m.name))
        # tuned (grid) on train -> test
        for name in CLASSICAL:
            sr = grid_search(name, split.train, config)
            out.append(evaluate(lambda n=name, p=sr.best_params: _named(build_strategy(n, **p), f"{n}_tuned"),
                                split.test, config, market_name=m.name))
        # evolved on train -> test
        if do_evolve:
            for name in CLASSICAL:
                def fitness(g, n=name, src=split.train):
                    from .evaluation import run_strategy
                    s = build_strategy(n, **g)
                    return run_strategy(s, src, config).metrics.sharpe

                ev = evolve(name, fitness, population=16, generations=8, seed=0)
                out.append(evaluate(lambda n=name, p=ev.best_genome: _named(build_strategy(n, **p), f"{n}_evolved"),
                                    split.test, config, market_name=m.name))
        if log:
            log(f"classical done: {m.name}")
    return out


def _rl_results(markets, config, *, train_frac, methods, features, rl_kwargs, log) -> tuple[list[EvalResult], dict]:
    from .rl_strategy import train_rl_strategy

    # Train on pooled synthetic train windows (diverse moods).
    train_markets = []
    test_splits = {}
    for m in markets:
        try:
            split = train_test_split(m.source, train_frac=train_frac)
        except ValueError:
            continue
        test_splits[m.name] = (m, split)
        if m.category == "synthetic":
            train_markets.append(Market(f"{m.name}#train", "synthetic", split.train, "train window"))

    out: list[EvalResult] = []
    info: dict = {}
    for method in methods:
        if log:
            log(f"training RL: {method}")
        strat, tinfo = train_rl_strategy(method, train_markets, features=features,
                                         log=log, **(rl_kwargs.get(method, {})))
        info[method] = {k: v for k, v in tinfo.items() if k != "model"}
        for name, (m, split) in test_splits.items():
            # fresh strategy state per market via reset() inside the engine
            er = evaluate(strat, split.test, config, market_name=name)
            er.strategy_name = f"rl_{method}"
            out.append(er)
    return out, info


def run_experiment(
    markets=None,
    config: Config | None = None,
    *,
    train_frac: float = 0.6,
    do_evolve: bool = True,
    rl_methods=("ppo", "dqn"),
    rl_kwargs: dict | None = None,
    features: FeatureExtractor | None = None,
    log=None,
) -> ExperimentResult:
    config = config or Config()
    markets = markets if markets is not None else synthetic_markets()
    features = features or FeatureExtractor()
    rl_kwargs = rl_kwargs or {}

    results = _classical_results(markets, config, train_frac=train_frac, do_evolve=do_evolve, log=log)
    rl_info: dict = {}
    if rl_methods:
        rl_results, rl_info = _rl_results(markets, config, train_frac=train_frac,
                                          methods=rl_methods, features=features,
                                          rl_kwargs=rl_kwargs, log=log)
        results += rl_results
    return ExperimentResult(results, rl_info)
