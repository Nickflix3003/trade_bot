# Backtest report — buy_and_hold

> ⚠️  **PAPER TRADING — FAKE MONEY.** These results are a simulation. Backtest/paper profit is *not* real profit. See `SAFETY.md`.

- **Strategy:** `buy_and_hold`
- **Data source:** `synthetic-demo`
- **Period:** 2018-01-02 → 2019-12-06  (504 bars)
- **Starting equity:** $100,000.00
- **Final equity:** $124,057.31
- **Net P&L:** $24,057.31 (24.06%)

## Metrics

| Metric | Strategy | Benchmark |
| --- | ---: | ---: |
| Total return | 24.06% | 24.06% |
| CAGR | 11.85% | 11.85% |
| Ann. volatility | 26.50% | 26.50% |
| Sharpe | 0.54 | 0.54 |
| Sortino | 0.79 | 0.79 |
| Max drawdown | 29.90% | 29.90% |
| Max DD duration (bars) | 282 | 282 |
| Calmar | 0.40 | 0.40 |
| Trades | 0 | 0 |
| Win rate | 0.00% | 0.00% |
| Profit factor | 0.00 | 0.00 |
| Avg win / loss | $0.00 / $0.00 | $0.00 / $0.00 |

## Equity curve

```
      159,520                                ●                                      
                                            ● ●                                     
                                                                                    
                                           ●                                        
                                      ● ●●●     ●                                   
                                     ● ●       ●  ●       ●●      ●●●     ●         
                                 ●●●●            ●      ●●  ●●   ●   ●●● ●          
                                                   ●  ●       ● ●       ●  ●  ●●    
                              ● ●                   ●● ●       ●            ●●  ●●●●
                            ●● ●                                                    
                           ●                                                        
                        ●●●                                                         
                ●●●●●●●●                                                            
      100,000 ●●                                                                    
```

Sparkline: `▁▁▁▁▁▁▁▁▁▁▁▂▃▃▃▃▄▄▄▄▅▅▅▅▅▆█▇▆▅▄▅▃▃▃▃▄▄▄▄▄▃▃▃▄▄▄▄▄▄▄▄▃▃▃▄▃▃▃▃`

**vs benchmark (`buy_and_hold`):** strategy trailed the benchmark by 0.00% total return.

## Notes

- Costs modelled: slippage 5.0 bps, commission $0.00/share.
- 4 fills, 0 closed round-trip trades.
- Open positions at the end are marked-to-market in final equity.
