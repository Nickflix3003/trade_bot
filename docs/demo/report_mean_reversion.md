# Backtest report — mean_reversion

> ⚠️  **PAPER TRADING — FAKE MONEY.** These results are a simulation. Backtest/paper profit is *not* real profit. See `SAFETY.md`.

- **Strategy:** `mean_reversion`
- **Data source:** `synthetic-demo`
- **Period:** 2018-01-02 → 2019-12-06  (504 bars)
- **Starting equity:** $100,000.00
- **Final equity:** $119,141.81
- **Net P&L:** $19,141.81 (19.14%)

## Metrics

| Metric | Strategy | Benchmark |
| --- | ---: | ---: |
| Total return | 19.14% | 24.06% |
| CAGR | 9.53% | 11.85% |
| Ann. volatility | 12.20% | 26.50% |
| Sharpe | 0.78 | 0.54 |
| Sortino | 1.15 | 0.79 |
| Max drawdown | 18.66% | 29.90% |
| Max DD duration (bars) | 266 | 282 |
| Calmar | 0.51 | 0.40 |
| Trades | 75 | 0 |
| Win rate | 72.00% | 0.00% |
| Profit factor | 1.50 | 0.00 |
| Avg win / loss | $1,053.92 / $-1,806.69 | $0.00 / $0.00 |

## Equity curve

```
      130,702                                 ●                                     
                                            ●●                                      
                                                ●                                   
                                           ●   ●                                    
                                          ●       ●                                 
                                         ●       ●                                ●●
                                                                    ●     ●   ●●●●  
                                     ●●●●          ●             ●●● ●● ●●   ●      
                                    ●               ●●●●● ●●●●  ●      ●   ●●       
                                 ●●●                     ●    ●●                    
                            ●●●●●                                                   
                         ●●●                                                        
                      ● ●                                                           
      100,000 ●●●●●●●● ●                                                            
```

Sparkline: `▁▁▁▁▁▁▁▁▁▁▁▂▂▂▂▂▃▃▃▃▄▄▄▅▅▆▇█▇▆▅▅▃▄▃▃▃▃▃▃▃▃▃▄▄▄▄▄▄▄▄▄▃▃▄▄▄▅▄▅`

**vs benchmark (`buy_and_hold`):** strategy trailed the benchmark by 4.92% total return.

## Notes

- Costs modelled: slippage 5.0 bps, commission $0.00/share.
- 153 fills, 75 closed round-trip trades.
- Open positions at the end are marked-to-market in final equity.
