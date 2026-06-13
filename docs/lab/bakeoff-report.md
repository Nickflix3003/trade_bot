# trade_bot lab — method bake-off

> ⚠️  PAPER TRADING — fake money. Every number below is on **held-out test data** (the back of each market's timeline), scored by excess return over buy-and-hold, through the same engine. See `SAFETY.md`.

> 🔬  **Read the statistics, not the headline.** We try many methods and many configs; the *best* of them looks good by selection alone. The honest signal is the binomial p-values and the pre-registered single-method regime table — not the top of the leaderboard. `_tuned`/`_evolved` rows are best-of-many fits and their apparent edge is inflated; treat a beat-rate as skill only when it is large, consistent, AND survives the p-value.

## Does one pre-registered bot earn its keep by regime?

A single, a-priori-chosen method (`sma`, default parameters — **not** cherry-picked) vs buy-and-hold, by how buy-and-hold itself did. p = one-sided binomial vs a coin flip; under the null the beat-rate is 50%.

| Market regime | Markets | Beat-rate | Mean excess | p (vs 50%) |
| --- | ---: | ---: | ---: | ---: |
| up (≥ +10%) | 30 | 0/30 (0%) | -45.1% | 1.00 |
| flat (−10%..+10%) | 14 | 3/14 (21%) | -7.1% | 0.99 |
| down (≤ −10%) | 20 | 15/20 (75%) | +22.6% | 0.02 * |

_\* significant at p<0.05. With only a handful of markets per regime, treat these as suggestive, not proven._

## Tournament — robustness leaderboard

Ranked by **robust score** = mean excess Sharpe − ½·spread + ½·(win-rate − 50%). Higher = beats buy-and-hold more *reliably* across markets.

| Rank | Method | Markets | Robust | Mean exc. ret | Median exc. ret | Mean Sharpe | Beat-rate | p(>50%) | Worst exc. | Worst DD |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `buy_and_hold` | 64 | -0.25 | +0.0% | +0.0% | 0.32 | 0% | 1.00 | +0.0% | 80.8% |
| 2 | `rl_ppo_continuous` | 64 | -0.34 | -15.6% | -5.5% | 0.38 | 44% | 0.87 | -186.4% | 71.9% |
| 3 | `rl_dqn` | 64 | -0.47 | -8.5% | -4.6% | 0.27 | 41% | 0.95 | -174.9% | 49.5% |
| 4 | `rl_ppo` | 64 | -0.48 | -16.3% | -4.2% | 0.25 | 41% | 0.95 | -215.9% | 77.6% |
| 5 | `momentum_tuned` | 64 | -0.58 | -8.8% | -7.3% | 0.23 | 39% | 0.97 | -191.0% | 66.5% |
| 6 | `momentum_evolved` | 64 | -0.61 | -9.0% | -7.3% | 0.22 | 39% | 0.97 | -191.0% | 66.5% |
| 7 | `mean_reversion_tuned` | 64 | -0.61 | -14.9% | -4.0% | 0.16 | 42% | 0.92 | -177.0% | 68.6% |
| 8 | `sma_evolved` | 64 | -0.67 | -8.9% | -6.5% | 0.21 | 34% | 1.00 | -160.8% | 57.6% |
| 9 | `sma_tuned` | 64 | -0.69 | -9.7% | -8.0% | 0.18 | 36% | 0.99 | -160.8% | 57.6% |
| 10 | `mean_reversion_evolved` | 64 | -0.70 | -16.5% | -4.3% | 0.12 | 39% | 0.97 | -186.9% | 68.6% |
| 11 | `mean_reversion` | 64 | -0.72 | -17.8% | -6.0% | 0.08 | 41% | 0.95 | -183.6% | 73.9% |
| 12 | `bollinger_evolved` | 64 | -0.75 | -15.9% | -4.9% | 0.11 | 39% | 0.97 | -189.8% | 64.5% |
| 13 | `bollinger_tuned` | 64 | -0.77 | -16.2% | -4.9% | 0.09 | 39% | 0.97 | -189.8% | 76.3% |
| 14 | `bollinger` | 64 | -0.77 | -17.4% | -8.4% | 0.07 | 36% | 0.99 | -193.9% | 66.9% |
| 15 | `sma` | 64 | -0.78 | -15.6% | -7.1% | 0.08 | 28% | 1.00 | -203.6% | 54.1% |
| 16 | `momentum` | 64 | -0.89 | -11.3% | -11.6% | -0.00 | 31% | 1.00 | -188.4% | 46.3% |
| 17 | `regime_switch` | 64 | -0.98 | -12.3% | -10.4% | -0.06 | 31% | 1.00 | -202.5% | 42.1% |

_`p(>50%)` = one-sided binomial that the method beats buy-and-hold more than half the time (\* p<0.05). Tuned/evolved rows are the **best of many** configs picked on training data, so their edge is inflated by selection — a high beat-rate here is necessary but not sufficient evidence of real skill._

## Overfitting check — deflated Sharpe

Sharpe deflated for the number of configurations searched (Bailey & López de Prado). PSR = P(true Sharpe > 0); DSR = P(Sharpe > the best-of-N-trials you'd expect by luck). **DSR < 0.50 ⇒ likely overfit.**

| Method | Trials | Mean Sharpe | PSR | DSR | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `sma` | 1 | 0.08 | 0.53 | 0.53 | survives |
| `momentum` | 1 | -0.00 | 0.50 | 0.50 | likely overfit |
| `mean_reversion` | 1 | 0.08 | 0.54 | 0.54 | survives |
| `bollinger` | 1 | 0.07 | 0.53 | 0.53 | survives |
| `regime_switch` | 1 | -0.06 | 0.47 | 0.47 | likely overfit |
| `sma_tuned` | 23 | 0.18 | 0.58 | 0.06 | likely overfit |
| `momentum_tuned` | 54 | 0.23 | 0.60 | 0.01 | likely overfit |
| `mean_reversion_tuned` | 55 | 0.16 | 0.57 | 0.01 | likely overfit |
| `bollinger_tuned` | 20 | 0.09 | 0.54 | 0.03 | likely overfit |
| `sma_evolved` | 21 | 0.21 | 0.59 | 0.06 | likely overfit |
| `momentum_evolved` | 39 | 0.22 | 0.60 | 0.01 | likely overfit |
| `mean_reversion_evolved` | 40 | 0.12 | 0.55 | 0.01 | likely overfit |
| `bollinger_evolved` | 18 | 0.11 | 0.55 | 0.04 | likely overfit |
| `rl_ppo` | 1 | 0.25 | 0.61 | 0.61 | survives |
| `rl_dqn` | 1 | 0.27 | 0.62 | 0.62 | survives |
| `rl_ppo_continuous` | 1 | 0.38 | 0.66 | 0.66 | survives |

## Per-mood consistency (mean ± std across seeds)

Method `sma` (default params). ± is the standard deviation across seeds.

| Mood | Seeds | Mean excess | Std | Min..Max |
| --- | ---: | ---: | ---: | ---: |
| bear | 8 | +28.2% | 25.7% | -11.0%..+66.2% |
| bull | 8 | -12.9% | 13.9% | -39.3%..-0.5% |
| crash | 8 | -10.4% | 10.1% | -23.3%..+6.8% |
| high_vol | 8 | -20.6% | 73.3% | -178.2%..+60.5% |
| low_vol_grind | 8 | -4.2% | 6.1% | -16.6%..+3.5% |
| regime_switch | 8 | +4.1% | 27.8% | -61.1%..+37.7% |
| sideways | 8 | -18.5% | 9.9% | -34.5%..-5.3% |

## Who wins each market mood?

| Market | Winner | Excess return | Sharpe | Trades |
| --- | --- | ---: | ---: | ---: |
| `crypto:BTC-USD` | `buy_and_hold` | +0.0% | 0.63 | 0 |
| `crypto:ETH-USD` | `regime_switch` | +79.9% | 0.71 | 24 |
| `synth:bear:s1` | `regime_switch` | +56.6% | 0.00 | 0 |
| `synth:bear:s2` | `rl_ppo_continuous` | +20.6% | 0.51 | 45 |
| `synth:bear:s3` | `momentum` | +44.1% | -0.06 | 6 |
| `synth:bear:s4` | `momentum_tuned` | +6.8% | 1.55 | 9 |
| `synth:bear:s5` | `momentum` | +54.3% | 0.10 | 4 |
| `synth:bear:s6` | `momentum` | +31.8% | 0.83 | 2 |
| `synth:bear:s7` | `rl_ppo` | +69.0% | 1.82 | 15 |
| `synth:bear:s8` | `momentum` | +69.6% | 0.00 | 0 |
| `synth:bull:s1` | `buy_and_hold` | +0.0% | 0.32 | 0 |
| `synth:bull:s2` | `buy_and_hold` | +0.0% | 2.31 | 0 |
| `synth:bull:s3` | `sma_tuned` | +8.1% | 1.94 | 0 |
| `synth:bull:s4` | `buy_and_hold` | +0.0% | 3.52 | 0 |
| `synth:bull:s5` | `buy_and_hold` | +0.0% | 0.52 | 0 |
| `synth:bull:s6` | `buy_and_hold` | +0.0% | 1.98 | 0 |
| `synth:bull:s7` | `rl_dqn` | +3.1% | 2.51 | 26 |
| `synth:bull:s8` | `bollinger_tuned` | +16.2% | 0.44 | 3 |
| `synth:crash:s1` | `mean_reversion` | +25.0% | 0.41 | 9 |
| `synth:crash:s2` | `mean_reversion_tuned` | +23.2% | 3.06 | 12 |
| `synth:crash:s3` | `buy_and_hold` | +0.0% | 1.09 | 0 |
| `synth:crash:s4` | `buy_and_hold` | +0.0% | 1.43 | 0 |
| `synth:crash:s5` | `momentum_tuned` | +16.7% | 1.14 | 12 |
| `synth:crash:s6` | `rl_ppo` | +31.9% | 0.62 | 17 |
| `synth:crash:s7` | `rl_dqn` | +18.2% | 0.21 | 40 |
| `synth:crash:s8` | `buy_and_hold` | +0.0% | 1.14 | 0 |
| `synth:high_vol:s1` | `sma` | +49.8% | 0.56 | 3 |
| `synth:high_vol:s2` | `sma_tuned` | +70.1% | 0.00 | 0 |
| `synth:high_vol:s3` | `buy_and_hold` | +0.0% | 0.97 | 0 |
| `synth:high_vol:s4` | `momentum_tuned` | +10.5% | 1.79 | 15 |
| `synth:high_vol:s5` | `rl_dqn` | +39.3% | 0.65 | 25 |
| `synth:high_vol:s6` | `buy_and_hold` | +0.0% | 1.79 | 0 |
| `synth:high_vol:s7` | `rl_dqn` | +93.9% | 1.62 | 36 |
| `synth:high_vol:s8` | `mean_reversion` | +19.0% | 1.36 | 9 |
| `synth:low_vol_grind:s1` | `regime_switch` | +0.2% | -0.46 | 5 |
| `synth:low_vol_grind:s2` | `buy_and_hold` | +0.0% | 1.80 | 0 |
| `synth:low_vol_grind:s3` | `regime_switch` | +4.3% | 1.37 | 1 |
| `synth:low_vol_grind:s4` | `buy_and_hold` | +0.0% | 3.01 | 0 |
| `synth:low_vol_grind:s5` | `bollinger_tuned` | +0.7% | 0.08 | 6 |
| `synth:low_vol_grind:s6` | `buy_and_hold` | +0.0% | 1.46 | 0 |
| `synth:low_vol_grind:s7` | `rl_ppo` | +0.0% | 2.36 | 16 |
| `synth:low_vol_grind:s8` | `sma_tuned` | +9.8% | -0.44 | 1 |
| `synth:regime_switch:s1` | `bollinger_tuned` | +46.4% | -0.19 | 1 |
| `synth:regime_switch:s2` | `sma` | +0.3% | 0.34 | 2 |
| `synth:regime_switch:s3` | `buy_and_hold` | +0.0% | 2.02 | 0 |
| `synth:regime_switch:s4` | `regime_switch` | +40.4% | 0.00 | 0 |
| `synth:regime_switch:s5` | `regime_switch` | +33.3% | 0.30 | 3 |
| `synth:regime_switch:s6` | `rl_ppo_continuous` | +5.1% | 0.01 | 43 |
| `synth:regime_switch:s7` | `sma_tuned` | +25.1% | 0.69 | 3 |
| `synth:regime_switch:s8` | `buy_and_hold` | +0.0% | 0.60 | 0 |
| `synth:sideways:s1` | `mean_reversion` | +34.5% | 1.72 | 16 |
| `synth:sideways:s2` | `bollinger_tuned` | +16.1% | 1.11 | 5 |
| `synth:sideways:s3` | `rl_dqn` | +26.3% | 1.42 | 30 |
| `synth:sideways:s4` | `mean_reversion_tuned` | +23.1% | 1.15 | 26 |
| `synth:sideways:s5` | `bollinger` | +27.7% | 1.59 | 8 |
| `synth:sideways:s6` | `mean_reversion_tuned` | +12.5% | 1.16 | 23 |
| `synth:sideways:s7` | `mean_reversion` | +17.6% | 1.38 | 12 |
| `synth:sideways:s8` | `rl_dqn` | +40.7% | 1.45 | 34 |
| `us_equity:AAPL` | `buy_and_hold` | +0.0% | 0.75 | 0 |
| `us_equity:JPM` | `buy_and_hold` | +0.0% | 0.91 | 0 |
| `us_equity:MSFT` | `buy_and_hold` | +0.0% | 0.79 | 0 |
| `us_equity:QQQ` | `momentum` | +13.4% | 1.15 | 9 |
| `us_equity:SPY` | `buy_and_hold` | +0.0% | 0.87 | 0 |
| `us_equity:XOM` | `buy_and_hold` | +0.0% | 1.13 | 0 |
