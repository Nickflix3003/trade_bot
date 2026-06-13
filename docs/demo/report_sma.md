# Backtest report — sma

> ⚠️  **PAPER TRADING — FAKE MONEY.** These results are a simulation. Backtest/paper profit is *not* real profit. See `SAFETY.md`.

- **Strategy:** `sma`
- **Data source:** `synthetic-demo`
- **Period:** 2018-01-02 → 2019-12-06  (504 bars)
- **Starting equity:** $100,000.00
- **Final equity:** $92,002.97
- **Net P&L:** $-7,997.03 (-8.00%)

## Metrics

| Metric | Strategy | Benchmark |
| --- | ---: | ---: |
| Total return | -8.00% | 24.06% |
| CAGR | -4.24% | 11.85% |
| Ann. volatility | 19.04% | 26.50% |
| Sharpe | -0.12 | 0.54 |
| Sortino | -0.17 | 0.79 |
| Max drawdown | 34.23% | 29.90% |
| Max DD duration (bars) | 303 | 282 |
| Calmar | -0.12 | 0.40 |
| Trades | 26 | 0 |
| Win rate | 38.46% | 0.00% |
| Profit factor | 0.82 | 0.00 |
| Avg win / loss | $3,495.89 / $-2,667.06 | $0.00 / $0.00 |

## Equity curve

```
      132,525                                ●                                      
                                            ●                                       
                                        ● ●●  ●                                     
                                      ●  ●                                          
                                     ● ●                                            
                                 ●●●●          ●                                    
                                                ●●●                                 
                              ● ●                  ●      ●●                        
                            ●  ●                    ●●●●●●  ●●                      
                           ● ●                                ●●●●● ●               
              ●●●●●●●    ●●                                        ● ●    ●         
                     ●●●●                                             ●●●● ●  ●●    
                                                                            ●●  ●   
       92,003                                                                    ●●●
```

Sparkline: `▂▂▂▂▂▂▂▂▁▂▂▂▃▃▃▃▄▄▄▅▅▅▅▅▆▆█▇▅▄▄▄▃▃▃▃▃▃▃▃▃▂▂▂▂▂▂▂▂▂▂▂▁▁▁▁▁▁▁▁`

**vs benchmark (`buy_and_hold`):** strategy trailed the benchmark by 32.05% total return.

## Notes

- Costs modelled: slippage 5.0 bps, commission $0.00/share.
- 51 fills, 26 closed round-trip trades.
- Open positions at the end are marked-to-market in final equity.
