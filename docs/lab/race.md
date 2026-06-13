# The race — deep RL vs the team of bots

> Fake money. Each contender evaluated on every market's held-out test window (50 markets). Ranked by mean Sharpe (steadiness).

| Rank | Contender | Mean Sharpe | Beat-rate vs hold | Mean excess return |
| ---: | --- | ---: | ---: | ---: |
| 1 | Buy & hold | 0.43 | 0% | +0.0% |
| 2 | RL + vol-target | 0.41 | 40% | -19.9% |
| 3 | RL (cont. PPO) | 0.36 | 40% | -19.7% |
| 4 | Trend (sma) | 0.09 | 26% | -21.9% |
| 5 | Team of bots | 0.05 | 30% | -20.5% |

**Winner on risk-adjusted return: Buy & hold** (mean Sharpe 0.43). See `race.png`.
