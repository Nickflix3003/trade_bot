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
from ..engine import Engine
from ..metrics import compute_metrics
from ..strategies.buy_and_hold import BuyAndHold
from .evaluation import EvalResult, benchmark_metrics, evaluate
from .evolution import evolve
from .features import FeatureExtractor
from .markets import Market, synthetic_markets
from .search import grid_search
from .tournament import Tournament
from .walkforward import concat_results_equity, train_test_split, walk_forward_splits

CLASSICAL = ["sma", "momentum", "mean_reversion", "bollinger"]  # have search grids
BASELINES = CLASSICAL + ["regime_switch", "team"]  # default-params (no tuning grid)


def _named(strategy: Strategy, name: str) -> Strategy:
    strategy.name = name
    return strategy


@dataclass
class ExperimentResult:
    results: list[EvalResult]
    rl_info: dict = field(default_factory=dict)
    trials_by_method: dict = field(default_factory=dict)  # method -> configs searched (for DSR)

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
            "> 🔬  **Read the statistics, not the headline.** We try many methods and many "
            "configs; the *best* of them looks good by selection alone. The honest signal "
            "is the binomial p-values and the pre-registered single-method regime table — "
            "not the top of the leaderboard. `_tuned`/`_evolved` rows are best-of-many fits "
            "and their apparent edge is inflated; treat a beat-rate as skill only when it "
            "is large, consistent, AND survives the p-value.",
            "",
            t.render_regime_split(),
            "",
            t.render(),
            "",
            t.render_overfitting_check(self.trials_by_method),
            "",
            t.render_by_mood(),
            "",
            t.render_by_market(),
            "",
        ]
        return "\n".join(parts)


def walk_forward_eval(strategy_name, source, config, *, n_splits, market_name, tune=False):
    """Roll a train/test window across the history, (optionally) re-tuning on each
    train window, and stitch the held-out test segments into one continuous OOS
    curve. Returns a single EvalResult over that stitched curve vs buy-and-hold —
    a more robust read than a single 60/40 split."""
    splits = walk_forward_splits(source, n_splits=n_splits, train_frac=0.5)
    seg, bench_seg, trades = [], [], []
    for sp in splits:
        params = grid_search(strategy_name, sp.train, config).best_params if tune else {}
        run = Engine(sp.test, build_strategy(strategy_name, **params), config).run()
        seg.append(run.equity_curve)
        trades.extend(run.trades)
        bench_seg.append(Engine(sp.test, BuyAndHold(), config).run().equity_curve)
    eq = concat_results_equity(seg)
    bench_eq = concat_results_equity(bench_seg)
    m = compute_metrics(eq, trades, periods_per_year=config.periods_per_year,
                        risk_free_rate=config.risk_free_rate)
    bm = compute_metrics(bench_eq, [], periods_per_year=config.periods_per_year)
    name = f"{strategy_name}_tuned" if tune else strategy_name
    return EvalResult(
        strategy_name=name, market_name=market_name,
        total_return=m.total_return, cagr=m.cagr, sharpe=m.sharpe, sortino=m.sortino,
        max_drawdown=m.max_drawdown, num_trades=m.num_trades,
        benchmark_return=bm.total_return, benchmark_sharpe=bm.sharpe,
        excess_return=m.total_return - bm.total_return, excess_sharpe=m.sharpe - bm.sharpe,
        beat_benchmark=(m.total_return - bm.total_return) > 0,
        beat_sharpe=(m.sharpe - bm.sharpe) > 0, n_periods=len(eq))


def _classical_results(markets, config, *, train_frac, do_evolve, log, trials,
                       walk_forward=1) -> list[EvalResult]:
    out: list[EvalResult] = []
    for m in markets:
        if walk_forward > 1:
            # walk-forward: stitch several rolling OOS windows per market
            try:
                for name in BASELINES:
                    out.append(walk_forward_eval(name, m.source, config, n_splits=walk_forward,
                                                 market_name=m.name, tune=False))
                for name in CLASSICAL:  # tuned (regime_switch has no grid)
                    out.append(walk_forward_eval(name, m.source, config, n_splits=walk_forward,
                                                 market_name=m.name, tune=True))
            except ValueError:
                pass
            if log:
                log(f"walk-forward done: {m.name}")
            continue
        try:
            split = train_test_split(m.source, train_frac=train_frac)
        except ValueError:
            continue
        bm = benchmark_metrics(split.test, config)  # compute the benchmark once per market
        # baselines: default params on test
        for name in BASELINES:
            out.append(evaluate(lambda n=name: build_strategy(n), split.test, config,
                                market_name=m.name, bench_metrics=bm))
        out.append(evaluate(lambda: build_strategy("buy_and_hold"), split.test, config,
                            market_name=m.name, bench_metrics=bm))
        # tuned (grid) on train -> test
        for name in CLASSICAL:
            sr = grid_search(name, split.train, config)
            trials[f"{name}_tuned"] = max(trials.get(f"{name}_tuned", 0), sr.n_evaluated)
            out.append(evaluate(lambda n=name, p=sr.best_params: _named(build_strategy(n, **p), f"{n}_tuned"),
                                split.test, config, market_name=m.name, bench_metrics=bm))
        # evolved on train -> test. Use the SAME training objective as grid search
        # (train excess return over buy-and-hold) so the two are a fair head-to-head.
        if do_evolve:
            from .evaluation import run_strategy
            train_bench = run_strategy(build_strategy("buy_and_hold"), split.train, config).metrics.total_return
            for name in CLASSICAL:
                def fitness(g, n=name, src=split.train, b=train_bench):
                    s = build_strategy(n, **g)
                    return run_strategy(s, src, config).metrics.total_return - b

                ev = evolve(name, fitness, population=16, generations=8, seed=0)
                trials[f"{name}_evolved"] = max(trials.get(f"{name}_evolved", 0), ev.evaluations)
                out.append(evaluate(lambda n=name, p=ev.best_genome: _named(build_strategy(n, **p), f"{n}_evolved"),
                                    split.test, config, market_name=m.name, bench_metrics=bm))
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
    # Train the agent against the same friction the evaluation engine charges, so the
    # reward it optimises tracks realised P&L (the env still uses a close-to-close
    # approximation of the engine's next-open fills — documented in env.py).
    env_cost_bps = config.slippage_bps + config.commission_bps
    # benchmark per test window, computed once and shared by every RL method
    bench_by_market = {name: benchmark_metrics(split.test, config)
                       for name, (m, split) in test_splits.items()}
    for method in methods:
        if log:
            log(f"training RL: {method}")
        strat, tinfo = train_rl_strategy(method, train_markets, features=features,
                                         cost_bps=env_cost_bps, log=log,
                                         **(rl_kwargs.get(method, {})))
        info[method] = {k: v for k, v in tinfo.items() if k != "model"}
        for name, (m, split) in test_splits.items():
            # fresh strategy state per market via reset() inside the engine
            er = evaluate(strat, split.test, config, market_name=name,
                          bench_metrics=bench_by_market[name])
            er.strategy_name = f"rl_{method}"
            out.append(er)
    return out, info


def run_experiment(
    markets=None,
    config: Config | None = None,
    *,
    train_frac: float = 0.6,
    do_evolve: bool = True,
    walk_forward: int = 1,
    rl_methods=("ppo", "dqn"),
    rl_kwargs: dict | None = None,
    rl_implicit_trials: int = 30,  # honest count of RL's implicit search (seeds, archs,
    #                                reward variants, LR, training length, cross-session runs)
    features: FeatureExtractor | None = None,
    log=None,
) -> ExperimentResult:
    config = config or Config()
    markets = markets if markets is not None else synthetic_markets()
    features = features or FeatureExtractor()
    rl_kwargs = rl_kwargs or {}

    trials: dict = {}
    results = _classical_results(markets, config, train_frac=train_frac, do_evolve=do_evolve,
                                 log=log, trials=trials, walk_forward=walk_forward)
    rl_info: dict = {}
    if rl_methods:
        rl_results, rl_info = _rl_results(markets, config, train_frac=train_frac,
                                          methods=rl_methods, features=features,
                                          rl_kwargs=rl_kwargs, log=log)
        results += rl_results
        # HONESTY FIX (research-flagged): RL was scored as 1 trial, so it skipped the
        # multiple-testing tax that collapsed every tuned classical strategy. Charge RL
        # a conservative implicit-trial count so the deflated Sharpe treats it fairly.
        for m in rl_methods:
            trials[f"rl_{m}"] = rl_implicit_trials
    return ExperimentResult(results, rl_info, trials)
