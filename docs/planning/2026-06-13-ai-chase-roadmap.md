# AI-Chase Roadmap — does the RL bot have a *real* edge?

> Status: planning (2026-06-13). Owner decision: chase the AI path (#2) — it won the
> race (RL+vol-target Sharpe 0.41 vs team-of-bots 0.05, ~tied buy-and-hold 0.43).

## The honest goal

**Not** "build a winning bot." The goal is a **rigorous, un-foolable answer** to one
question: *does the AI agent have a real, validated edge over buy-and-hold?* The most
likely honest outcome is *"competitive on risk-adjusted return, but not a proven edge
after accounting for how hard we searched."* That is a legitimate, valuable result — the
whole project's value is that it refuses to fool us. We are hunting for the truth, not a
number that flatters us.

## Guardrails (decided before we start — these are what keep us honest)

1. **Locked final hold-out.** Carve off the **last ~20% of every real market right now**
   and never train, tune, peek at, or iterate against it. It is touched **exactly once**,
   at Phase E, for the final verdict. (This is the single most important rule — the way
   researchers fool themselves is by iterating against their "test" set until it looks good.)
2. **Honest trial-counting.** Every seed and config we try counts as a *trial* in the
   deflated-Sharpe gate. RL is no longer "1 trial."
3. **Null / leak check.** Train the agent on **shuffled, signal-free returns**. If it shows
   an "edge" on those, our pipeline is leaking — stop and fix before trusting anything.
4. **No look-ahead.** Features stay bounded-window + leak-free (already enforced + tested).
5. **Paper-only, always.** No real money, ever. (Unchanged, by construction.)

## Phases

| Phase | What | Deliverable | Success check |
| --- | --- | --- | --- |
| **A. Real-data training** | The agent currently practices only on *synthetic* markets. Build time-held-out real train/val/test splits (train on early history, test on later) and train on real prices (real-only, and real+synthetic mixed). | `real_split_markets()`; an RL agent trained including real data, scored on held-out real test windows. | Trains cleanly; a first honest real-data number. |
| **B. Honest validation** | Apply the deflated Sharpe to RL with **real trial counts** (N seeds × M configs). Add the **null baseline** (shuffled returns). | A DSR-for-RL figure + a passing null check. | Null shows ~0 edge (no leak); DSR computed honestly. |
| **C. Better agents** | Longer training, LR schedule, **seed-ensembling** (average several agents for stability), light honest hyperparameter search (counted per guardrail #2), maybe reward shaping. | The best *honest* RL config, on validation (not the locked hold-out). | Validation Sharpe improves vs the race baseline (0.41). |
| **D. RL report card** | A dashboard panel: the agent's equity curve on held-out real data vs hold, its DSR, and *what it actually does* (when it's in/out of the market, exposure over time). | `make_rl_report_card()` PNG. | A picture a non-trader can read. |
| **E. Verdict** | **Touch the locked hold-out once.** Honest writeup: real edge, or not? | `docs/lab/AI-VERDICT.md` + a final dashboard. | A truthful green/amber/red call. |

## Outcomes (all three are acceptable — that's the point)

- 🟢 **Green:** RL beats hold on risk-adjusted return on the locked hold-out **and** survives
  deflation. A genuinely notable result — we'd document it carefully and skeptically.
- 🟡 **Amber (most likely):** competitive but not significant after deflation. A clean, honest
  finding — "the AI is as steady as holding, but no proven edge."
- 🔴 **Red:** no edge, or the null check leaks. Also fine — we'd have *proven* it honestly,
  which is worth more than a mirage.

## Effort & shape

Background runs (RL training is CPU-bound, minutes–tens-of-minutes per phase). Each phase
ends with a committed artifact + a dashboard so progress stays visible. We go phase by
phase; you can stop or redirect after any one.

## Out of scope (explicitly)
Live/real-money trading (paper-only, forever) · high-frequency / intraday · anything that
needs the locked hold-out before Phase E.
