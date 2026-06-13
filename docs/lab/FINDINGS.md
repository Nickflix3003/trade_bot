# Lab findings — can we build a bot that beats buy-and-hold?

**Honest answer: not reliably on raw return — but the rigour is the point, and a few
real signals survive scrutiny.** This is the v2 run (8 seeds/mood, 64 markets, the full
strategy roster + 3 RL agents, with a deflated-Sharpe overfitting gate). An earlier draft
overstated things; an adversarial review caught it (`docs/design/lab-review-findings.md`),
and the statistics here are built to keep us honest.

The bake-off spans **64 markets** — 56 synthetic moods (bull / bear / sideways /
crash / vol-clustering / regime-switch / low-vol grind × 8 seeds) + 8 real markets
(SPY, QQQ, AAPL, MSFT, JPM, XOM, BTC, ETH; 2015–2024). Methods: default,
grid-tuned, genetically-evolved classical strategies (sma, momentum, mean-reversion,
bollinger), a regime-switch manager, and deep-RL agents (PPO, DQN, continuous PPO).
Every number is on **held-out test data**, scored through the same engine.

## 1. Tuning is overfitting — now proved with the deflated Sharpe

Every grid-tuned and evolved strategy looks good in-sample (Probabilistic Sharpe
≈ 0.54–0.60) but its **Deflated Sharpe — which discounts for the number of configs
searched — collapses to ≈ 0.01–0.06** (DSR < 0.5 ⇒ likely overfit):

| Method | Configs searched | PSR | **DSR** | Verdict |
| --- | ---: | ---: | ---: | --- |
| `momentum_tuned` | 54 | 0.60 | **0.01** | likely overfit |
| `mean_reversion_tuned` | 55 | 0.57 | **0.01** | likely overfit |
| `sma_evolved` | 21 | 0.59 | **0.06** | likely overfit |
| `bollinger_tuned` | 20 | 0.54 | **0.03** | likely overfit |

This is the headline lesson of quant trading, made quantitative: **searching many
strategies and reporting the best manufactures an edge that isn't there.** No tuned or
evolved method beat buy-and-hold's mean Sharpe (0.32) out-of-sample.

## 2. Trend-following is *statistically significant* crash insurance

Using a **single pre-registered** method (default trend follower `sma`, chosen before
looking), split by how buy-and-hold itself did:

| Market regime | Markets | Trend bot beats hold | Mean excess | p vs coin-flip |
| --- | ---: | ---: | ---: | ---: |
| **up** (≥ +10%) | 30 | 0 / 30 (0%) | −45.1% | 1.00 |
| **flat** | 14 | 3 / 14 (21%) | −7.1% | 0.99 |
| **down** (≤ −10%) | 20 | **15 / 20 (75%)** | **+22.6%** | **0.02** ✓ |

With 8 seeds the down-market edge is now **significant at p < 0.05** (up from "suggestive"
at 3 seeds). The trend filter earns its keep precisely when buy-and-hold hurts you — and
**loses badly in rising markets (0/30)**. That is the honest shape of the bot's value:
*crisis alpha*, not a general money machine.

## 3. Deep RL improved — and is now competitive on a risk-adjusted basis

This session's RL fixes (Double DQN, PPO value-clipping, Wilder/sample-variance
features, and **continuous-action PPO**) moved RL from "mediocre" to the **top of the
mean-Sharpe table**:

| Method | Mean Sharpe | OOS beat-rate (excess return) |
| --- | ---: | ---: |
| **`rl_ppo_continuous`** | **0.38** | 28/64 (44%) |
| buy_and_hold | 0.32 | — |
| `rl_dqn` | 0.27 | 26/64 (41%) |
| `rl_ppo` | 0.25 | 26/64 (41%) |

Continuous PPO posts the **best mean Sharpe of any method, edging buy-and-hold** — which
looked like the most promising lead. So we did the honest thing and asked whether chasing
it was worth the time (`docs/research/rl-worth-it-verdict.md`). The verdict, high
confidence: **no — and the "edge" was a measurement artifact.**

**The honest close (2026-06-13).** The deflated-Sharpe gate had been scoring RL as
*1 trial*, so it skipped the multiple-testing tax that collapsed every tuned classical
strategy. RL's real implicit search (seeds, architecture, reward variants, learning rate,
training length, cross-session runs) is realistically *dozens*. Charging it an honest
trial count:

| RL scored as… | Deflated Sharpe | Verdict |
| --- | ---: | --- |
| 1 trial (the bug) | 0.64 | "survives" |
| ~30 trials (honest) | **0.10** | **likely overfit** |
| ~100 trials | 0.05 | likely overfit |

So the AI **deflates to the same overfit-noise level (~0.05–0.10) as the tuned bots.** Its
apparent edge does not survive an honest accounting. Combined with the literature
(single-asset daily-bar RL is a documented dead end; the wins all come from 50+-asset
portfolios) and the tiny effect size (a 0.06 Sharpe gap needs ~6 years of data just to
detect), we **closed the RL question and redirected.** The one part of the RL stack that
genuinely earned its keep was the **volatility-targeting overlay** (risk management, not
edge) — kept as a reusable risk tool.

## 4. Why "buy-and-hold wins overall" — and why that's not the whole story

Averaged across 64 markets, buy-and-hold has the best mean excess return (everything
else is negative) — partly because the set is bull-heavy (real 2015–2024 was a historic
bull run). But its worst-case drawdown is brutal (~70%+), and the regime table (§2) shows
*which* markets each approach is for. **The verdict depends on which markets you test —
which is exactly why we report regimes, p-values, and deflated Sharpe rather than a single
headline.**

## Honest caveats
- Small samples per regime; the p=0.02 down-market signal is significant but not
  definitive. Synthetic moods are models; real data is one historical path.
- Tuned/evolved in-sample edges are inflated by selection — that's the whole point of §1.
- RL's DSR is computed with n_trials=1 (it isn't grid-searched), which *under*-counts the
  implicit search inside training; treat the RL "survives" with that grain of salt.

## Reproduce
```bash
python scripts/run_lab.py            # full run (8 seeds, all strategies + 3 RL agents)
python -m trade_bot lab --quick      # fast, rough RL
python -m trade_bot lab --no-rl      # classical only, no torch
```
Full tables (leaderboard, per-method DSR, per-mood ± std, per-market winners) in
`docs/lab/bakeoff-report.md`.
