# Lab findings — does a smarter bot beat buy-and-hold?

**Short answer: it depends entirely on the market, and that's the whole point.**

We ran a fair, out-of-sample bake-off across **29 markets** — 21 synthetic "moods"
(bull, bear, sideways, crash, high-vol, regime-switching, low-vol grind × 3 seeds)
plus 8 real markets (SPY, QQQ, AAPL, MSFT, JPM, XOM, BTC, ETH; 2015–2024). Every
method — default strategies, grid-tuned, genetically-evolved, and deep-RL agents
(PPO + DQN) — was judged only on **held-out test data** it never trained on, scored
by excess return over buy-and-hold, all through the same engine.

## The headline

| Market regime (how buy-and-hold itself did) | Markets | An active bot beat buy-and-hold | Avg excess when it does |
| --- | ---: | ---: | ---: |
| **Up (≥ +10%)** | 15 | 4 / 15 (27%) | −10.6% |
| **Flat (−10%…+10%)** | 6 | 4 / 6 (67%) | +4.5% |
| **Down (≤ −10%)** | 8 | **8 / 8 (100%)** | **+36.5%** |

**Active trading earns its keep precisely when buy-and-hold hurts you.** In falling
markets, *some* active method beat holding in every single market, by +36% on
average — because a trend filter or a kill switch gets you out of the carnage. In
flat/choppy markets it wins about two-thirds of the time. In strong up-markets,
holding usually wins — you can't beat "just own it" when it only goes up.

This is exactly why "buy-and-hold forever" isn't the goal: it's a great *bull-market*
strategy and a terrible *bear-market* one. Its worst drawdown across these markets was
**~72%**; the tuned active strategies' worst was far smaller. The bot's job is the
risk control and the bad markets, not the easy ones.

## Why buy-and-hold "won" the overall leaderboard

Averaged across all 29 markets, buy-and-hold ranks first — but only because the
market set is bull-heavy: the real 2015–2024 data was a historic bull run (stocks
*and* crypto), so holding won 6 of 8 real markets and dragged every active method's
*average* excess negative. Split by regime (the table above), the real story is clear.
Lesson: **your backtest's verdict is dominated by which markets you test on.** Test
only bull markets and you'll "prove" active trading is worthless; test bear markets
and you'll "prove" it's magic. The truth needs both.

## How the methods did

- **Grid-tuning and evolution helped** modestly and roughly tied each other — the
  parameter grids are small, so they often find the same optimum. Tuned beat the
  default versions on risk-adjusted terms.
- **Per-mood specialists are real:** trend-following (`sma`) wins bear &
  regime-switch markets; mean-reversion wins crashes & sideways chop; momentum wins
  some real equities (QQQ +13%). No single method wins everywhere.
- **Deep RL underwhelmed overall but wasn't useless.** `rl_dqn` and `rl_ppo` landed
  mid-to-bottom of the pack — *exactly what the research predicted*: RL on markets is
  noisy, sample-starved, and overfits, and rarely beats simple baselines without much
  more training and care. But `rl_dqn` did post the single best result of the whole
  run — **+228% excess on ETH-USD** — by trading the wild swings the agents *did*
  train on (synthetic high-vol/crash moods transferred to crypto). Promising, not
  proven.

## Honest caveats (so we don't fool ourselves)

- RL was trained briefly (PPO 150 iters, DQN 250 episodes) on synthetic data only.
  More training / better features / continuous actions / a turbulence gate (per the
  research brief) would be the next step before trusting it.
- Real data is one historical path; synthetic moods are models, not reality.
- "Excess return" against a market that 5×'d (BTC) can be hugely negative for a bot
  that sat out — that's the cost of caution in a melt-up, not a bug.

## Reproduce

```bash
python scripts/run_lab.py            # full run (writes this folder)
python -m trade_bot lab --quick      # fast, rough RL
python -m trade_bot lab --no-rl      # classical methods only, no torch
```
