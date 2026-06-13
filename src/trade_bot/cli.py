"""Command-line interface: ``trade-bot demo | backtest | paper | list-strategies``.

Every entry point calls :func:`assert_paper_only` first, as a standing reminder
that this tool never touches real money.
"""

from __future__ import annotations

import argparse
import os
import sys

from .config import Config, assert_paper_only
from .backtest import run_backtest, run_with_benchmark
from .data.synthetic import SyntheticDataSource
from .data.csv_source import CsvDataSource
from .paper import run_paper
from .reporting import render_leaderboard, render_report
from .strategies import STRATEGIES, build_strategy
from .strategies.buy_and_hold import BuyAndHold


# --------------------------------------------------------------------------- #
# data-source construction
# --------------------------------------------------------------------------- #
def _build_data_source(args):
    if args.source == "synthetic":
        if args.symbols:
            return SyntheticDataSource(args.symbols, n_bars=args.bars, seed=args.seed)
        return SyntheticDataSource.demo(seed=args.seed)
    if args.source == "csv":
        if not args.csv_dir:
            raise SystemExit("--csv-dir is required for --source csv")
        return CsvDataSource.from_dir(args.csv_dir)
    if args.source == "yfinance":
        from .data.yfinance_source import YFinanceDataSource

        if not args.symbols:
            raise SystemExit("--symbols is required for --source yfinance")
        return YFinanceDataSource(args.symbols, start=args.start or "2018-01-01", end=args.end)
    raise SystemExit(f"unknown source {args.source!r}")


def _config_from_args(args) -> Config:
    return Config(
        starting_cash=args.cash,
        slippage_bps=args.slippage_bps,
        commission_per_share=args.commission,
        max_drawdown_stop=args.max_dd_stop,
    )


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_list_strategies(args) -> int:
    print("Available strategies:")
    for name in sorted(STRATEGIES):
        print(f"  - {name}")
    return 0


def cmd_backtest(args) -> int:
    data = _build_data_source(args)
    config = _config_from_args(args)
    strategy = build_strategy(args.strategy)
    result, bench = run_with_benchmark(data, strategy, config, benchmark=BuyAndHold())
    report = render_report(result, benchmark=bench)
    print(report)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
        with open(args.report, "w") as fh:
            fh.write(report)
        print(f"\n[report written to {args.report}]")
    return 0


def cmd_paper(args) -> int:
    data = _build_data_source(args)
    config = _config_from_args(args)
    strategy = build_strategy(args.strategy)
    run_paper(data, strategy, config, verbose=True, delay=args.delay)
    return 0


def cmd_lab(args) -> int:
    """Run the research-lab method bake-off (baselines vs tuned vs evolved vs RL)."""
    from .lab.experiments import run_experiment
    from .lab.markets import all_markets, synthetic_markets

    if args.synthetic_only:
        markets = synthetic_markets(seeds=tuple(args.seeds))
    else:
        markets = [m for m in all_markets(seeds=tuple(args.seeds), include_real=True)
                   if len(m.symbols) == 1]
    print(f"Running lab over {len(markets)} markets "
          f"(RL={'off' if args.no_rl else 'on'}, evolve={'off' if args.no_evolve else 'on'})...")
    rl_methods = () if args.no_rl else ("ppo", "dqn")
    rl_kwargs = {"ppo": {"iterations": 30, "steps_per_iter": 1024}, "dqn": {"episodes": 40}} \
        if args.quick else {}
    exp = run_experiment(markets, Config(), train_frac=0.6, do_evolve=not args.no_evolve,
                         rl_methods=rl_methods, rl_kwargs=rl_kwargs, log=print)
    report = exp.render()
    print("\n" + exp.tournament().render())
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        path = os.path.join(args.outdir, "bakeoff-report.md")
        with open(path, "w") as fh:
            fh.write(report)
        print(f"\n[report written to {path}]")
    return 0


def cmd_watch(args) -> int:
    """Watch a bot trade day-by-day with a live-updating ASCII chart."""
    import time

    from .engine import Engine
    from .reporting import ascii_equity_curve, sparkline
    from .strategies import build_strategy

    data = _build_data_source(args)
    config = _config_from_args(args)
    strategy = build_strategy(args.strategy)
    equities: list[float] = []
    state = {"trades": 0, "last": ""}

    def on_event(ev):
        if ev["type"] == "fill":
            f = ev["fill"]
            state["trades"] += 1
            state["last"] = f"{f.side.value.upper()} {f.quantity:.0f} {f.symbol} @ {f.price:.2f}"
        if ev["type"] != "bar":
            return
        equities.append(ev["equity"])
        start = config.starting_cash
        pnl = ev["equity"] / start - 1.0
        invested = sum(w for w in ev["targets"].values() if w) if ev["targets"] else 0.0
        pos = "IN MARKET" if invested > 0.01 else "in cash"
        print("\033[2J\033[H", end="")  # clear screen
        print("=" * 72)
        print(f"  trade_bot LIVE — FAKE MONEY   strategy: {args.strategy}")
        print("=" * 72)
        print(f"  {ev['ts'].date()}   day {len(equities)}   "
              f"equity ${ev['equity']:>11,.0f}  ({pnl*100:+.1f}%)   [{pos}]")
        print(f"  trades so far: {state['trades']}   last: {state['last']}")
        print()
        print(ascii_equity_curve(equities, width=68, height=14))
        print()
        print("  " + sparkline(equities, width=68))
        if args.delay > 0:
            time.sleep(args.delay)

    Engine(data, strategy, config, on_event=on_event).run()
    print(f"\n  Done — {len(equities)} days, {state['trades']} trades, "
          f"final ${equities[-1]:,.0f} ({(equities[-1]/config.starting_cash-1)*100:+.1f}%).  (fake money)\n")
    return 0


def cmd_dashboard(args) -> int:
    """Render the visual story to a PNG."""
    from .lab.dashboard import make_dashboard

    results = args.results
    if results is None:
        default = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))), "docs", "lab", "bakeoff-results.json")
        results = default if os.path.exists(default) else None
    path = make_dashboard(args.out, seed=args.seed, results_json=results)
    print(f"[dashboard written to {path}]")
    return 0


def cmd_demo(args) -> int:
    print("=" * 72)
    print("  trade_bot DEMO — PAPER TRADING (fake money, simulated market)")
    print("=" * 72)
    data = SyntheticDataSource.demo(seed=args.seed)
    config = Config(starting_cash=args.cash, slippage_bps=args.slippage_bps)

    benchmark = run_backtest(data, BuyAndHold(), config)
    results = []
    for name in ("sma", "momentum", "mean_reversion"):
        results.append(run_backtest(data, build_strategy(name), config))
    all_runs = results + [benchmark]

    print("\nLEADERBOARD (synthetic 2-year multi-regime market):\n")
    print(render_leaderboard(all_runs))

    best = max(results, key=lambda r: r.metrics.total_return)
    print("\n" + "=" * 72)
    print(f"  Best active strategy: {best.strategy_name}")
    print("=" * 72 + "\n")
    print(render_report(best, benchmark=benchmark, title=f"Demo — {best.strategy_name}"))

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        for r in all_runs:
            path = os.path.join(args.outdir, f"report_{r.strategy_name}.md")
            with open(path, "w") as fh:
                fh.write(render_report(r, benchmark=benchmark))
        print(f"\n[per-strategy reports written to {args.outdir}/]")
        try:
            from .reporting import save_equity_plot

            save_equity_plot(best, os.path.join(args.outdir, "equity.png"), benchmark=benchmark)
            print(f"[equity plot written to {args.outdir}/equity.png]")
        except ImportError:
            print("[matplotlib not installed; skipping PNG]")
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trade-bot",
        description="A PAPER-ONLY (fake money) algorithmic stock trading bot.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--source", choices=["synthetic", "csv", "yfinance"], default="synthetic")
        sp.add_argument("--symbols", nargs="*", default=None, help="ticker symbols")
        sp.add_argument("--bars", type=int, default=504, help="synthetic bars to generate")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--cash", type=float, default=100_000.0)
        sp.add_argument("--slippage-bps", type=float, default=5.0)
        sp.add_argument("--commission", type=float, default=0.0, help="commission per share")
        sp.add_argument("--max-dd-stop", type=float, default=None, help="e.g. 0.25 to flatten at -25%%")
        sp.add_argument("--csv-dir", default=None)
        sp.add_argument("--start", default=None, help="yfinance start date YYYY-MM-DD")
        sp.add_argument("--end", default=None, help="yfinance end date YYYY-MM-DD")

    sp_demo = sub.add_parser("demo", help="run the multi-strategy showcase")
    sp_demo.add_argument("--seed", type=int, default=42)
    sp_demo.add_argument("--cash", type=float, default=100_000.0)
    sp_demo.add_argument("--slippage-bps", type=float, default=5.0)
    sp_demo.add_argument("--outdir", default=None, help="write reports + plot here")
    sp_demo.set_defaults(func=cmd_demo)

    sp_bt = sub.add_parser("backtest", help="backtest one strategy vs buy-and-hold")
    sp_bt.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    add_common(sp_bt)
    sp_bt.add_argument("--report", default=None, help="write the markdown report to this path")
    sp_bt.set_defaults(func=cmd_backtest)

    sp_paper = sub.add_parser("paper", help="simulated live paper-trading session")
    sp_paper.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    add_common(sp_paper)
    sp_paper.add_argument("--delay", type=float, default=0.0, help="seconds between bars")
    sp_paper.set_defaults(func=cmd_paper)

    sp_ls = sub.add_parser("list-strategies", help="list available strategies")
    sp_ls.set_defaults(func=cmd_list_strategies)

    sp_lab = sub.add_parser("lab", help="run the method bake-off (search/evolve/RL vs baselines)")
    sp_lab.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    sp_lab.add_argument("--synthetic-only", action="store_true", help="skip cached real markets")
    sp_lab.add_argument("--no-rl", action="store_true", help="skip the RL agents (no torch)")
    sp_lab.add_argument("--no-evolve", action="store_true", help="skip the genetic search")
    sp_lab.add_argument("--quick", action="store_true", help="short RL training (fast, rough)")
    sp_lab.add_argument("--outdir", default=None, help="write the bake-off report here")
    sp_lab.set_defaults(func=cmd_lab)

    sp_dash = sub.add_parser("dashboard", help="render the visual story to a PNG")
    sp_dash.add_argument("--out", default="artifacts/dashboard.png")
    sp_dash.add_argument("--seed", type=int, default=7)
    sp_dash.add_argument("--results", default=None, help="bake-off results.json for the regime panel")
    sp_dash.set_defaults(func=cmd_dashboard)

    sp_watch = sub.add_parser("watch", help="watch a bot trade day-by-day (live ASCII chart)")
    sp_watch.add_argument("--strategy", default="regime_switch", choices=sorted(STRATEGIES))
    add_common(sp_watch)
    sp_watch.add_argument("--delay", type=float, default=0.04, help="seconds between days")
    sp_watch.set_defaults(func=cmd_watch)

    return p


def main(argv: list[str] | None = None) -> int:
    assert_paper_only()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
