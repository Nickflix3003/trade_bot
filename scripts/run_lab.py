#!/usr/bin/env python
"""Run the full lab bake-off across all markets (synthetic + cached real) and write
the report to docs/lab/. PAPER TRADING — fake money.

Usage: python scripts/run_lab.py [--quick]
"""

from __future__ import annotations

import json
import os
import sys
import time

from trade_bot.config import Config
from trade_bot.lab.experiments import run_experiment
from trade_bot.lab.markets import all_markets

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "lab")


def main(quick: bool = False) -> int:
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # OPP-07: more seeds per mood -> mean ± std (a real confidence interval)
    seeds = (1, 2, 3) if quick else tuple(range(1, 9))
    markets = all_markets(seeds=seeds, include_real=True)
    # keep only single-symbol markets (RL + clean comparison)
    markets = [m for m in markets if len(m.symbols) == 1]
    log(f"{len(markets)} markets: "
        f"{sum(m.category == 'synthetic' for m in markets)} synthetic, "
        f"{sum(m.category == 'us_equity' for m in markets)} equity, "
        f"{sum(m.category == 'crypto' for m in markets)} crypto")

    if quick:
        rl_kwargs = {"ppo": {"iterations": 20, "steps_per_iter": 1024},
                     "dqn": {"episodes": 30},
                     "ppo_continuous": {"iterations": 20, "steps_per_iter": 1024}}
        rl_methods = ("ppo", "dqn", "ppo_continuous")
    else:
        rl_kwargs = {"ppo": {"iterations": 150, "steps_per_iter": 2048},
                     "dqn": {"episodes": 250},
                     "ppo_continuous": {"iterations": 150, "steps_per_iter": 2048}}
        rl_methods = ("ppo", "dqn", "ppo_continuous")

    exp = run_experiment(markets, Config(), train_frac=0.6, do_evolve=True,
                         rl_methods=rl_methods, rl_kwargs=rl_kwargs, log=log)

    report = exp.render()
    with open(os.path.join(OUTDIR, "bakeoff-report.md"), "w") as fh:
        fh.write(report)
    rows = [r.as_row() for r in exp.results]
    with open(os.path.join(OUTDIR, "bakeoff-results.json"), "w") as fh:
        json.dump(rows, fh, indent=2)

    log(f"done in {time.time() - t0:.1f}s; wrote report + {len(rows)} result rows to {OUTDIR}")
    print("\n" + exp.tournament().render())
    return 0


if __name__ == "__main__":
    sys.exit(main(quick="--quick" in sys.argv))
