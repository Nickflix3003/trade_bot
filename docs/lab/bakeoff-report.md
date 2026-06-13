# trade_bot lab — method bake-off

> ⚠️  PAPER TRADING — fake money. Every number below is on **held-out test data** (the back of each market's timeline), scored by excess return over buy-and-hold, through the same engine. See `SAFETY.md`.

> 🔬  **Read the statistics, not the headline.** We try many methods and many configs; the *best* of them looks good by selection alone. The honest signal is the binomial p-values and the pre-registered single-method regime table — not the top of the leaderboard. `_tuned`/`_evolved` rows are best-of-many fits and their apparent edge is inflated; treat a beat-rate as skill only when it is large, consistent, AND survives the p-value.

## Does one pre-registered bot earn its keep by regime?

A single, a-priori-chosen method (`sma`, default parameters — **not** cherry-picked) vs buy-and-hold, by how buy-and-hold itself did. p = one-sided binomial vs a coin flip; under the null the beat-rate is 50%.

| Market regime | Markets | Beat-rate | Mean excess | p (vs 50%) |
| --- | ---: | ---: | ---: | ---: |
| up (≥ +10%) | 16 | 0/16 (0%) | -60.7% | 1.00 |
| flat (−10%..+10%) | 6 | 2/6 (33%) | -4.5% | 0.89 |
| down (≤ −10%) | 7 | 6/7 (86%) | +31.4% | 0.06 |

_\* significant at p<0.05. With only a handful of markets per regime, treat these as suggestive, not proven._

## Tournament — robustness leaderboard

Ranked by **robust score** = mean excess Sharpe − ½·spread + ½·(win-rate − 50%). Higher = beats buy-and-hold more *reliably* across markets.

| Rank | Method | Markets | Robust | Mean exc. ret | Median exc. ret | Mean Sharpe | Beat-rate | p(>50%) | Worst exc. | Worst DD |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `buy_and_hold` | 29 | -0.25 | +0.0% | +0.0% | 0.34 | 0% | 1.00 | +0.0% | 80.8% |
| 2 | `momentum_tuned` | 29 | -0.57 | -17.1% | -7.9% | 0.22 | 28% | 1.00 | -191.0% | 66.5% |
| 3 | `mean_reversion_tuned` | 29 | -0.64 | -23.4% | -6.8% | 0.16 | 34% | 0.97 | -177.0% | 68.6% |
| 4 | `sma_tuned` | 29 | -0.64 | -16.1% | -9.9% | 0.17 | 31% | 0.99 | -160.8% | 57.6% |
| 5 | `momentum_evolved` | 29 | -0.65 | -19.7% | -9.9% | 0.16 | 24% | 1.00 | -191.0% | 66.5% |
| 6 | `sma_evolved` | 29 | -0.66 | -18.2% | -9.9% | 0.17 | 34% | 0.97 | -160.8% | 57.6% |
| 7 | `mean_reversion_evolved` | 29 | -0.75 | -23.5% | -7.0% | 0.12 | 31% | 0.99 | -177.0% | 68.6% |
| 8 | `rl_ppo` | 29 | -0.76 | -29.0% | -14.7% | 0.02 | 31% | 0.99 | -197.6% | 74.4% |
| 9 | `rl_dqn` | 29 | -0.78 | -20.7% | -6.2% | 0.09 | 28% | 1.00 | -158.5% | 59.4% |
| 10 | `momentum` | 29 | -0.80 | -17.1% | -12.9% | 0.02 | 31% | 0.99 | -188.4% | 46.3% |
| 11 | `mean_reversion` | 29 | -0.82 | -28.7% | -11.9% | 0.06 | 31% | 0.99 | -183.6% | 73.9% |
| 12 | `sma` | 29 | -0.86 | -26.8% | -13.6% | 0.01 | 28% | 1.00 | -203.6% | 54.1% |

_`p(>50%)` = one-sided binomial that the method beats buy-and-hold more than half the time (\* p<0.05). Tuned/evolved rows are the **best of many** configs picked on training data, so their edge is inflated by selection — a high beat-rate here is necessary but not sufficient evidence of real skill._

## Who wins each market mood?

| Market | Winner | Excess return | Sharpe | Trades |
| --- | --- | ---: | ---: | ---: |
| `crypto:BTC-USD` | `buy_and_hold` | +0.0% | 0.63 | 0 |
| `crypto:ETH-USD` | `momentum` | +42.2% | 0.55 | 19 |
| `synth:bear:s1` | `sma` | +53.6% | -0.17 | 1 |
| `synth:bear:s2` | `rl_dqn` | +34.8% | 1.17 | 44 |
| `synth:bear:s3` | `momentum` | +44.1% | -0.06 | 6 |
| `synth:bull:s1` | `buy_and_hold` | +0.0% | 0.32 | 0 |
| `synth:bull:s2` | `buy_and_hold` | +0.0% | 2.31 | 0 |
| `synth:bull:s3` | `sma_tuned` | +8.1% | 1.94 | 0 |
| `synth:crash:s1` | `rl_ppo` | +25.8% | 0.54 | 25 |
| `synth:crash:s2` | `mean_reversion_tuned` | +23.2% | 3.06 | 12 |
| `synth:crash:s3` | `buy_and_hold` | +0.0% | 1.09 | 0 |
| `synth:high_vol:s1` | `rl_dqn` | +59.6% | 0.85 | 41 |
| `synth:high_vol:s2` | `sma_tuned` | +70.1% | 0.00 | 0 |
| `synth:high_vol:s3` | `buy_and_hold` | +0.0% | 0.97 | 0 |
| `synth:low_vol_grind:s1` | `buy_and_hold` | +0.0% | -0.18 | 0 |
| `synth:low_vol_grind:s2` | `buy_and_hold` | +0.0% | 1.80 | 0 |
| `synth:low_vol_grind:s3` | `momentum` | +4.2% | 1.34 | 0 |
| `synth:regime_switch:s1` | `sma` | +37.7% | -1.67 | 3 |
| `synth:regime_switch:s2` | `sma_evolved` | +2.4% | 0.44 | 4 |
| `synth:regime_switch:s3` | `buy_and_hold` | +0.0% | 2.02 | 0 |
| `synth:sideways:s1` | `mean_reversion_evolved` | +36.7% | 2.07 | 8 |
| `synth:sideways:s2` | `mean_reversion_evolved` | +12.9% | 1.74 | 9 |
| `synth:sideways:s3` | `mean_reversion_evolved` | +19.6% | 1.29 | 5 |
| `us_equity:AAPL` | `buy_and_hold` | +0.0% | 0.75 | 0 |
| `us_equity:JPM` | `buy_and_hold` | +0.0% | 0.91 | 0 |
| `us_equity:MSFT` | `buy_and_hold` | +0.0% | 0.79 | 0 |
| `us_equity:QQQ` | `momentum` | +13.4% | 1.15 | 9 |
| `us_equity:SPY` | `buy_and_hold` | +0.0% | 0.87 | 0 |
| `us_equity:XOM` | `buy_and_hold` | +0.0% | 1.13 | 0 |
