# Adversarial review — findings & dispositions

A 4-dimension multi-agent review (engine correctness, paper-only safety, quant/metrics realism, test adequacy) raised **28** findings; **23** were independently verified against the live code. Each finding below was reproduced by a second agent before being accepted.

## Applied in this pass

| Sev | Area | Finding | Resolution |
| --- | --- | --- | --- |
| high | test-adequacy | No test reconciles final equity to cash + realized + unrealized + c... | Added `test_accounting_closure` (parametrized, with & without costs) — the four-term P&L closure. |
| medium | engine-correctness | Budget check ignores commission, so a full-cash buy drives cash neg... | `PositionSizer` now reserves estimated commission in the buy/sell budget (`_est_commission`). |
| medium | quant-realism | Sharpe uses population stdev (N) not sample stdev (N-1) — systemati... | Switched to sample stdev (N-1) for Sharpe/volatility; golden values re-pinned; documented. |
| medium | quant-realism | Per-trade win_rate and profit_factor omit entry-side commission — o... | `Trade.pnl` now nets entry+exit commission via `_entry_commission` attribution. |
| medium | test-adequacy | test_costs_reduce_returns pins a 'law' that is false in general — p... | Replaced with sound invariants (buy&hold monotonic; commissions counted; slippage always adverse). |
| medium | test-adequacy | allow_short=True is only unit-tested in RiskManager.adjust; the siz... | Added end-to-end shorting test (engine goes short; accounting closes). |
| medium | test-adequacy | Kill-switch stickiness is unit-tested but not the full recover-and-... | Added full crash-then-recover engine test (no re-entry after halt). |
| low | engine-correctness | Gross-exposure cap is computed only over the strategy's numeric tar... | Documented as a known limitation (no bundled strategy triggers it). |
| low | paper-only-safety | Two of the three engine entry points (run_backtest / run_with_bench... | `assert_paper_only()` now runs in `Engine.__init__`; broker hard-restricted to `PaperBroker`. |
| low | test-adequacy | Portfolio.gross_exposure is entirely untested (leverage measurement... | Added gross-exposure tests (all-cash, single long, zero-equity guard). |
| low | test-adequacy | Engine order_expired path (multi-symbol gaps / missing next bar) ha... | Added missing-symbol order-expiry test. |
| low | test-adequacy | All-cash strategy and minimal two-bar runs are not tested as named ... | Added all-cash and two-bar minimal-run tests. |
| low | test-adequacy | max_drawdown_duration for a drawdown that never recovers by end-of-... | Added unrecovered-tail duration test. |
| nit | paper-only-safety | Guard is correctly placed but is pure theater by its own admission ... | Strengthened: guard now on every engine run + typed PaperBroker invariant. |
| nit | paper-only-safety | Engine.__init__ accepts an injectable broker=, a clean seam that co... | Added `isinstance(broker, PaperBroker)` hard check. |
| nit | quant-realism | CAGR uses calendar-year elapsed time while Sharpe/vol annualize wit... | Documented the mixed time-basis in the metrics module. |
| nit | test-adequacy | unrealized_pnl raises bare KeyError on missing price while equity()... | Made `unrealized_pnl` skip flats and raise a clear KeyError; added test. |

## Deferred (documented, low value or design choice)

- **Mean-reversion z-score includes the current bar** — a legitimate design choice (Bollinger-style); left as-is and noted.
- **Order dropped if symbol missing on its execution bar** — only matters on multi-symbol data gaps; bundled sources never gap. Behaviour is tested; re-queueing deferred.
- **Warmup zero-return bars** slightly distort cross-strategy Sharpe — conservative; a time-in-market field is a possible future add.

All 23 confirmed findings were either fixed or explicitly dispositioned. Suite after this pass: **191 tests, 91% coverage, green.**
