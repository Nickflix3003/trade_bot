# Lab findings — can we build a bot that beats buy-and-hold?

**Honest answer, after a statistics audit: mostly no — and the *way* it fails is the
most valuable lesson here.** An earlier draft of this file overstated the result; an
adversarial review caught it (see `docs/design/lab-review-findings.md`). This is the
corrected version.

We ran a fair, out-of-sample bake-off across **29 markets** — 21 synthetic "moods"
(bull, bear, sideways-mean-reverting, sudden-crash, vol-clustering panic,
regime-switching, low-vol grind × 3 seeds) plus 8 real markets (SPY, QQQ, AAPL,
MSFT, JPM, XOM, BTC, ETH; 2015–2024). Methods: default strategies, grid-tuned,
genetically-evolved, and deep-RL agents (PPO + DQN). Each was judged only on
**held-out test data**, scored by excess return over buy-and-hold, through the same
engine.

## 1. The overfitting smoking gun (the headline)

Across all 29 markets, the **grid-tuned strategies beat buy-and-hold only 31% of the
time out-of-sample** (27 of 87 fits) — *worse than a coin flip.* In-sample they looked
great; out-of-sample they lost. That gap **is** overfitting: when you try ~140
parameter sets and keep the best on training data, the "winner" is mostly luck that
doesn't survive into the future.

**No method had a positive mean excess return across the 29 markets.** Buy-and-hold's
mean Sharpe (0.34) beat every active method's. This matches reality: most retail/algo
strategies do not beat a simple benchmark after costs and honest out-of-sample testing.

| Method | Mean excess ret | OOS beat-rate | Mean Sharpe |
| --- | ---: | ---: | ---: |
| **buy_and_hold** (baseline) | +0.0% | — | **+0.34** |
| sma_tuned | −16.1% | 31% | +0.17 |
| momentum_tuned | −17.1% | 28% | +0.22 |
| sma_evolved | −18.2% | 34% | +0.17 |
| rl_dqn | −20.7% | 28% | +0.09 |
| rl_ppo | −29.0% | 31% | +0.02 |

(Full table + p-values in `bakeoff-report.md`.)

## 2. The one real signal: trend-following is crash insurance

Using a **single, pre-registered** method (default-parameter trend follower `sma`,
chosen *before* looking — no cherry-picking), split by how buy-and-hold itself did:

| Market regime | Markets | Trend bot beat buy-and-hold | Mean excess | p vs coin-flip |
| --- | ---: | ---: | ---: | ---: |
| **up** (≥ +10%) | 16 | 0 / 16 (0%) | −60.7% | 1.00 |
| **flat** | 6 | 2 / 6 (33%) | −4.5% | 0.89 |
| **down** (≤ −10%) | 7 | 6 / 7 (86%) | +31.4% | **0.06** |

The trend filter **only earns its keep in falling markets** — there it beat
buy-and-hold 6 of 7 times by +31% on average (p≈0.06, *suggestive, not proven* at this
sample size). In rising markets it beat holding **zero** times and gave up 60%. This is
exactly what the real-world literature says about trend-following / managed futures:
it's *crisis alpha* — insurance you pay for in calm bull markets and collect in crashes.

That, properly stated, is the answer to "is buy-and-hold the point?": **no — but the
edge isn't "make more money in general," it's "lose much less in the bad times."** The
bot's job is risk, not greed.

## 3. Did deep RL make a better bot? No (this time).

PPO and DQN landed at the bottom of the pack (beat-rate 28–31%, negative mean excess) —
*exactly what the research brief predicted*: markets are noisy and non-stationary, the
effective sample is tiny, and RL overfits. They were trained briefly on synthetic data
only. RL here is a working, fair-tested scaffold, **not** a money-maker. (An earlier
draft trumpeted a "+228% on ETH" — that was a single outlier under buggy market
generators; with the corrected generators it does not stand, and headlining one lucky
run is the very cherry-picking this lab exists to avoid.)

## 4. Why "buy-and-hold won overall" — and why that's not the whole story

Averaged across 29 markets, buy-and-hold wins, partly because the set is bull-heavy
(real 2015–2024 was a historic bull run, won 6/8 real markets). But buy-and-hold's
*worst-case drawdown across these markets was ~70%+* — it's a great bull strategy and a
brutal bear one. The regime table (§2) is the honest lens: **which markets you test on
decides the verdict.**

## Honest caveats (so we don't fool ourselves — for real this time)

- **Small samples.** A handful of markets per regime; the p=0.06 down-market signal is
  suggestive, not established. Raising to 10–20 seeds/mood is future work.
- **Selection bias is real.** Tuned/evolved numbers are best-of-many; their in-sample
  edge is inflated. We report OOS beat-rates and binomial p-values precisely so the
  leaderboard top isn't mistaken for skill. No deflated-Sharpe / PBO yet (future work).
- **RL train/eval gaps.** The training env approximates the engine (close-to-close vs
  next-open fills); synthetic RL tests are time-held-out, not regime-held-out (the real
  markets are the fully-held-out test). A `warmup` start mildly handicaps active bots vs
  buy-and-hold. All documented in `docs/design/lab-review-findings.md`.
- **Real data is one path; synthetic moods are models, not reality.**

## Reproduce

```bash
python scripts/run_lab.py            # full run (writes this folder)
python -m trade_bot lab --quick      # fast, rough RL
python -m trade_bot lab --no-rl      # classical methods only, no torch
```
