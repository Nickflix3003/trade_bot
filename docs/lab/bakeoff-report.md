# trade_bot lab — method bake-off (full run)

> ⚠️  PAPER TRADING — fake money. Every number is on **held-out test data** (the back of each market's timeline), scored by excess return over buy-and-hold, through the same engine. 29 markets (21 synthetic moods + 8 real, 2015–2024). RL agents trained only on synthetic data, tested on everything including real markets.

## Where does an active bot earn its keep?

Markets grouped by how buy-and-hold itself did. “Active beat-rate” = share of markets where *some* active method beat buy-and-hold.

| Market regime | Markets | Active beat-rate | Avg best active excess |
| --- | ---: | ---: | ---: |
| up (≥ +10%) | 15 | 4/15 (27%) | -10.6% |
| flat (−10%..+10%) | 6 | 4/6 (67%) | +4.5% |
| down (≤ −10%) | 8 | 8/8 (100%) | +36.5% |

## Tournament — robustness leaderboard

Ranked by **robust score** = mean excess Sharpe − ½·spread + ½·(win-rate − 50%). Higher = beats buy-and-hold more *reliably* across markets.

| Rank | Method | Markets | Robust | Mean exc. ret | Median exc. ret | Mean Sharpe | Beat-rate | Worst exc. | Worst DD |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `buy_and_hold` | 29 | -0.25 | +0.0% | +0.0% | 0.32 | 0% | +0.0% | 72.0% |
| 2 | `momentum_tuned` | 29 | -0.56 | -17.2% | -7.9% | 0.21 | 38% | -191.0% | 66.5% |
| 3 | `momentum_evolved` | 29 | -0.64 | -19.8% | -9.7% | 0.15 | 34% | -191.0% | 66.5% |
| 4 | `sma_tuned` | 29 | -0.67 | -16.8% | -7.6% | 0.17 | 38% | -160.8% | 57.6% |
| 5 | `sma_evolved` | 29 | -0.68 | -18.5% | -6.8% | 0.15 | 41% | -160.8% | 57.6% |
| 6 | `momentum` | 29 | -0.77 | -16.4% | -6.1% | 0.05 | 41% | -188.4% | 41.3% |
| 7 | `rl_dqn` | 29 | -0.80 | -17.5% | -9.3% | -0.01 | 31% | -152.6% | 51.9% |
| 8 | `sma` | 29 | -0.87 | -28.0% | -8.6% | -0.02 | 31% | -203.6% | 54.1% |
| 9 | `mean_reversion_tuned` | 29 | -0.87 | -27.6% | -11.6% | -0.04 | 28% | -177.0% | 61.1% |
| 10 | `rl_ppo` | 29 | -0.92 | -31.8% | -17.1% | -0.13 | 28% | -190.1% | 64.8% |
| 11 | `mean_reversion` | 29 | -1.00 | -32.7% | -18.7% | -0.17 | 24% | -183.6% | 62.4% |
| 12 | `mean_reversion_evolved` | 29 | -1.03 | -26.8% | -15.8% | -0.06 | 28% | -177.0% | 61.0% |

## Who wins each market mood?

| Market | Winner | Excess return | Sharpe | Trades |
| --- | --- | ---: | ---: | ---: |
| `crypto:BTC-USD` | `buy_and_hold` | +0.0% | 0.63 | 0 |
| `crypto:ETH-USD` | `rl_dqn` | +228.5% | 1.04 | 152 |
| `synth:bear:s1` | `sma` | +53.6% | -0.17 | 1 |
| `synth:bear:s2` | `mean_reversion_tuned` | +18.6% | 0.35 | 5 |
| `synth:bear:s3` | `momentum` | +44.1% | -0.06 | 6 |
| `synth:bull:s1` | `buy_and_hold` | +0.0% | 0.32 | 0 |
| `synth:bull:s2` | `buy_and_hold` | +0.0% | 2.31 | 0 |
| `synth:bull:s3` | `sma_tuned` | +8.1% | 1.94 | 0 |
| `synth:crash:s1` | `momentum` | +49.6% | 0.00 | 0 |
| `synth:crash:s2` | `mean_reversion_evolved` | +48.0% | 1.84 | 11 |
| `synth:crash:s3` | `mean_reversion` | +16.3% | 0.23 | 11 |
| `synth:high_vol:s1` | `buy_and_hold` | +0.0% | 1.57 | 0 |
| `synth:high_vol:s2` | `mean_reversion_tuned` | +23.7% | 1.40 | 2 |
| `synth:high_vol:s3` | `buy_and_hold` | +0.0% | 1.99 | 0 |
| `synth:low_vol_grind:s1` | `buy_and_hold` | +0.0% | -0.18 | 0 |
| `synth:low_vol_grind:s2` | `buy_and_hold` | +0.0% | 1.80 | 0 |
| `synth:low_vol_grind:s3` | `momentum` | +4.2% | 1.34 | 0 |
| `synth:regime_switch:s1` | `sma` | +37.7% | -1.67 | 3 |
| `synth:regime_switch:s2` | `sma_evolved` | +2.4% | 0.44 | 4 |
| `synth:regime_switch:s3` | `buy_and_hold` | +0.0% | 2.02 | 0 |
| `synth:sideways:s1` | `sma_tuned` | +15.9% | 0.81 | 4 |
| `synth:sideways:s2` | `mean_reversion_evolved` | +4.3% | 1.01 | 4 |
| `synth:sideways:s3` | `sma_tuned` | +10.8% | 0.64 | 0 |
| `us_equity:AAPL` | `buy_and_hold` | +0.0% | 0.75 | 0 |
| `us_equity:JPM` | `buy_and_hold` | +0.0% | 0.91 | 0 |
| `us_equity:MSFT` | `buy_and_hold` | +0.0% | 0.79 | 0 |
| `us_equity:QQQ` | `momentum` | +13.4% | 1.15 | 9 |
| `us_equity:SPY` | `buy_and_hold` | +0.0% | 0.87 | 0 |
| `us_equity:XOM` | `buy_and_hold` | +0.0% | 1.13 | 0 |
