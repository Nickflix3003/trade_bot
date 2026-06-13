"""TG-14: run_experiment with do_evolve=True — evolved rows, trials_by_method, log callback."""

from __future__ import annotations

from trade_bot.config import Config
from trade_bot.lab.experiments import CLASSICAL, run_experiment
from trade_bot.lab.markets import synthetic_markets


def test_do_evolve_produces_evolved_rows_and_trials_and_log():
    """TG-14: do_evolve=True must:
    - produce *_evolved strategy rows in results
    - populate trials_by_method with {name}_evolved keys having positive counts
    - invoke the log callback at least once per market processed
    """
    # Tiny: 2 moods, single seed, no RL
    all_synth = synthetic_markets(seeds=(1,))
    mkts = [m for m in all_synth if m.name.split(":")[1] in ("bull", "bear")]
    assert len(mkts) == 2, f"expected 2 markets, got {len(mkts)}"

    log_calls: list[str] = []

    exp = run_experiment(
        mkts,
        Config(),
        train_frac=0.6,
        do_evolve=True,
        rl_methods=(),
        log=log_calls.append,
    )

    # --- evolved rows exist ---
    strategy_names = {r.strategy_name for r in exp.results}
    evolved_names = {n for n in strategy_names if n.endswith("_evolved")}
    assert evolved_names, "expected at least one *_evolved strategy row"
    # every CLASSICAL strategy should have an evolved variant
    for name in CLASSICAL:
        assert f"{name}_evolved" in evolved_names, (
            f"{name}_evolved missing from results; got {evolved_names}"
        )

    # --- trials_by_method populated ---
    assert exp.trials_by_method, "trials_by_method must be non-empty when do_evolve=True"
    for name in CLASSICAL:
        key = f"{name}_evolved"
        assert key in exp.trials_by_method, f"{key} missing from trials_by_method"
        assert exp.trials_by_method[key] > 0, f"{key} evaluations must be > 0"

    # --- log callback was invoked ---
    assert log_calls, "log callback was never called"
    # one "classical done: ..." message per market
    done_msgs = [m for m in log_calls if m.startswith("classical done:")]
    assert len(done_msgs) == len(mkts), (
        f"expected {len(mkts)} 'classical done' log messages, got {done_msgs}"
    )
