# Lab adversarial review — findings & dispositions

A 4-dimension review (leakage/fairness, RL correctness, quant validity, test adequacy) raised **31**, **28** verified against live code. This pass found the lab's central claim was overstated by selection bias — exactly what an honesty audit is for.

## Applied

| Sev | Area | Finding | Resolution |
| --- | --- | --- | --- |
| high | quant-validity | No multiple-testing / overfitting accounting; measured in-sample→OOS ... | ADDRESSED — leaderboard now shows a binomial p(beat>50%) per method; report + FINDINGS state plainly that tuned/evolved are best-of-many fits whose edge is inflated; significance.py added. |
| high | quant-validity | Headline regime table ('8/8 down = 100%') is a multiple-comparison ar... | FIXED — regime_split now uses a single pre-registered method (default `sma`, untuned) with a binomial p-value vs 50%; the misleading 'any of 11' definition is gone. |
| high | test-adequacy | RLStrategy action-set / no-shorts assertion is vacuously true (tests ... | FIXED — test now inspects emitted Signal.target_weight (was vacuously checking Fill.quantity). |
| high | test-adequacy | Leak-free feature test extracts the identical slice twice (tautology,... | FIXED — now perturbs a distant-past bar and asserts features are unchanged (bounded-window), plus that the latest bar does move them. |
| high | test-adequacy | Walk-forward 'train precedes test for ALL splits' invariant is not te... | FIXED — test asserts per-split train_last < test_first and contiguous non-overlapping test windows, for rolling AND anchored. |
| high | test-adequacy | experiments.py (run_experiment) -- the top-level bake-off orchestrato... | FIXED — added test_lab_experiments.py (classical-only + tiny-RL smoke/invariants). |
| medium | leakage-fairness | robust_score conflates two different 'beat' definitions: excess-Sharp... | FIXED — win-rate term now uses excess-Sharpe (beat_sharpe), consistent with the mean/spread terms. |
| medium | rl-correctness | Cost model in env differs from engine costs (different params and ref... | ADDRESSED — RL env cost derived from the same Config (slippage+commission); residual close-vs-open approximation documented. |
| medium | quant-validity | Stochastic-vol generator is degenerate — ~50-80× too little volatilit... | FIXED — removed the sqrt(dt) on the log-vol innovation; AC1(ret²) now meaningfully positive (tested). |
| medium | quant-validity | 'Crash' mood is mislabeled — net drift ≈ -34%/yr makes it a bear, not... | FIXED — raised drift to net ~+6%/yr so it's a calm uptrend with crashes, not a bear (tested). |
| medium | quant-validity | OU 'sideways' mean-reversion is invisible at the timescale strategies... | FIXED — theta 4→15 (half-life ~44d→~12d); tested faster reversion. |
| medium | test-adequacy | Tournament.regime_split test does not verify markets land in the corr... | FIXED — test now asserts markets land in the correct regime bucket + significance fields. |
| low | leakage-fairness | Tuned (grid) and evolved strategies optimize DIFFERENT training objec... | FIXED — evolution now optimizes the same objective as grid (train excess return). |
| low | rl-correctness | ActorCritic ignores the hidden spec when len(hidden)==1, silently pro... | FIXED — always builds a torso; 1-layer spec is no longer a silent linear policy (tested). |
| low | quant-validity | Mild look-ahead: whole-series volatility used to size test-window OHL... | FIXED — wick vol estimated on the early window only (and high/low are unused by the engine anyway). |
| low | test-adequacy | evaluate() excess == strategy - benchmark is checked, but not that bo... | FIXED — test now also asserts the run covers the full source timeline. |
| low | test-adequacy | Several lab modules/branches untested: networks.py, 3 price generator... | ADDRESSED — added generator-behavior, ActorCritic, significance, and anchored-walk-forward tests. |
| low | test-adequacy | Evolution 'improves' assertion is trivially satisfiable (best >= gen-... | FIXED — now asserts monotonic non-decreasing best-fitness history. |
| low | test-adequacy | DQN/PPO training determinism across seeds is not asserted (only that ... | FIXED — added a DQN same-seed determinism test. |
| low | test-adequacy | DSR reward only bounds-checked; its incremental-Sharpe formula is nev... | FIXED — added a test that steady gains accrue positive total DSR. |

## Deferred (documented; future work)

- **Train/eval execution-model mismatch: env uses close-to-close instant fills, engi** — Documented in env.py: training uses a close-to-close approximation; evaluation is the exact engine. Aligning the env to next-open fills is future work.
- **Sample size too small for the per-mood 'specialist' and RL claims; single-seed o** — Addressed via p-values + explicit 'suggestive not proven' caveats and the single-method regime table; raising seeds to 10-20 is future work.
- **RL agent is trained and tested on the SAME synthetic price paths (same seed/regi** — Documented: synthetic RL test is time-held-out (train window vs later test window of the same path), not regime-held-out; the REAL markets are fully held-out and are the honest generalization test.
- **RL training cost/fill model differs from the evaluation engine's — env cost is s** — Same as above — costs aligned in magnitude; fill-timing approximation documented.
- **RL is structurally handicapped vs buy-and-hold by a 60-bar warmup at the start o** — Documented as a known asymmetry; a shared scored-from-bar-N harness is future work.
- **DQN updates only once per env step and syncs target net by episode count, coupli** — Minor; documented. Global gradient-step target-sync is future work.

After this pass the central finding was rewritten honestly (see FINDINGS.md): the corrected, significance-aware result is far more sober than the original draft.
