# Backtest report — momentum

> ⚠️  **PAPER TRADING — FAKE MONEY.** These results are a simulation. Backtest/paper profit is *not* real profit. See `SAFETY.md`.

- **Strategy:** `momentum`
- **Data source:** `synthetic-demo`
- **Period:** 2018-01-02 → 2019-12-06  (504 bars)
- **Starting equity:** $100,000.00
- **Final equity:** $94,252.33
- **Net P&L:** $-5,747.67 (-5.75%)

## Metrics

| Metric | Strategy | Benchmark |
| --- | ---: | ---: |
| Total return | -5.75% | 24.06% |
| CAGR | -3.03% | 11.85% |
| Ann. volatility | 26.50% | 26.52% |
| Sharpe | 0.02 | 0.54 |
| Sortino | 0.03 | 0.79 |
| Max drawdown | 38.42% | 29.90% |
| Max DD duration (bars) | 282 | 282 |
| Calmar | -0.08 | 0.40 |
| Trades | 86 | 0 |
| Win rate | 44.19% | 0.00% |
| Profit factor | 0.88 | 0.00 |
| Avg win / loss | $1,589.29 / $-1,428.65 | $0.00 / $0.00 |

## Equity curve

```
      141,742                                ●    ●                                 
                                            ● ●           ●                         
                                                 ●         ●                        
                                        ● ●●    ●        ●                          
                                     ●●  ●         ●    ●   ●                       
                                    ●  ●       ●                                    
                                 ●●●                ●●●●     ●                      
                                ●                                 ● ●               
                              ●                                ● ● ●                
                            ●● ●                              ● ●    ● ●  ●         
                                                                      ● ●●          
              ●●●●●●●●●●●●●●                                               ●        
                                                                              ●     
       92,864                                                               ●● ●●●●●
```

Sparkline: `▁▁▁▁▁▁▁▁▁▁▁▁▃▃▃▃▄▄▄▄▅▅▅▅▅▆█▇▅▅▆▇▄▅▄▄▅▅▆▆▄▃▂▃▃▃▃▃▂▂▂▂▁▁▁▁▁▁▁▁`

**vs benchmark (`buy_and_hold`):** strategy trailed the benchmark by 29.80% total return.

## Notes

- Costs modelled: slippage 5.0 bps, commission $0.00/share.
- 177 fills, 86 closed round-trip trades.
- Open positions at the end are marked-to-market in final equity.
