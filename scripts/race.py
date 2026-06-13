#!/usr/bin/env python
"""The race — #2 (deep RL) vs #3 (team of bots) vs baselines, head-to-head.

Trains the RL contenders on synthetic train windows, then evaluates every
contender on every market's held-out test window (synthetic + real), and writes a
comparison table + a race chart. PAPER TRADING — fake money.

Usage: python scripts/race.py [--quick]
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

from trade_bot.config import Config
from trade_bot.lab.dashboard import make_race_chart
from trade_bot.lab.evaluation import benchmark_metrics, evaluate
from trade_bot.lab.markets import Market, all_markets
from trade_bot.lab.rl_strategy import train_rl_strategy
from trade_bot.lab.walkforward import train_test_split
from trade_bot.strategies import build_strategy

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "lab")


def main(quick: bool = False) -> int:
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    cfg = Config()
    seeds = (1, 2, 3) if quick else tuple(range(1, 7))
    markets = [m for m in all_markets(seeds=seeds, include_real=True) if len(m.symbols) == 1]
    splits, train_markets = {}, []
    for m in markets:
        try:
            sp = train_test_split(m.source, train_frac=0.6)
        except ValueError:
            continue
        splits[m.name] = (m, sp)
        if m.category == "synthetic":
            train_markets.append(Market(m.name + "#train", "synthetic", sp.train, "train"))
    log(f"{len(splits)} markets ({len(train_markets)} synthetic train windows)")

    iters = 30 if quick else 150
    log("training RL: continuous PPO")
    rl_cont, _ = train_rl_strategy("ppo_continuous", train_markets, iterations=iters,
                                   steps_per_iter=1024 if quick else 2048, seed=0, log=log)
    log("training RL: continuous PPO + vol-target")
    rl_volt, _ = train_rl_strategy("ppo_continuous", train_markets, iterations=iters,
                                   steps_per_iter=1024 if quick else 2048, vol_target=0.15, seed=0, log=log)

    contenders = {
        "Buy & hold": lambda: build_strategy("buy_and_hold"),
        "Trend (sma)": lambda: build_strategy("sma"),
        "Team of bots": lambda: build_strategy("team"),
        "RL (cont. PPO)": rl_cont,
        "RL + vol-target": rl_volt,
    }

    rows = {n: [] for n in contenders}
    for mname, (m, sp) in splits.items():
        bm = benchmark_metrics(sp.test, cfg)
        for name, strat in contenders.items():
            rows[name].append(evaluate(strat, sp.test, cfg, market_name=mname, bench_metrics=bm))
    log("evaluation done")

    stats = {}
    for name, ers in rows.items():
        n = len(ers)
        stats[name] = dict(
            mean_sharpe=statistics.fmean(e.sharpe for e in ers),
            mean_excess=statistics.fmean(e.excess_return for e in ers),
            beat=sum(e.beat_benchmark for e in ers) / n,
            markets=n,
        )

    # table
    ranked = sorted(stats, key=lambda n: stats[n]["mean_sharpe"], reverse=True)
    lines = ["# The race — deep RL vs the team of bots", "",
             "> Fake money. Each contender evaluated on every market's held-out test window "
             f"({stats[ranked[0]]['markets']} markets). Ranked by mean Sharpe (steadiness).", "",
             "| Rank | Contender | Mean Sharpe | Beat-rate vs hold | Mean excess return |",
             "| ---: | --- | ---: | ---: | ---: |"]
    for i, n in enumerate(ranked, 1):
        s = stats[n]
        lines.append(f"| {i} | {n} | {s['mean_sharpe']:.2f} | {s['beat']*100:.0f}% | {s['mean_excess']*100:+.1f}% |")
    winner = ranked[0]
    lines += ["", f"**Winner on risk-adjusted return: {winner}** (mean Sharpe "
              f"{stats[winner]['mean_sharpe']:.2f}). See `race.png`.", ""]
    open(os.path.join(OUT, "race.md"), "w").write("\n".join(lines))
    json.dump(stats, open(os.path.join(OUT, "race.json"), "w"), indent=2)
    make_race_chart(stats, os.path.join(OUT, "race.png"))

    log(f"done in {time.time()-t0:.0f}s — winner: {winner}")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(quick="--quick" in sys.argv))
