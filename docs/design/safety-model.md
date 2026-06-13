## trade_bot — Safety Model (PAPER-ONLY)

> **This bot trades fake money only. It has no live-order code path and no broker credentials. It cannot place a real trade.** This document states the hard guarantees, how they are enforced, the disclaimers, and the deliberate, guarded path a user would have to walk — much later — to ever reach live trading.

### 1. The one-sentence guarantee

`trade_bot` simulates trading with fake money. There is **no function anywhere in this package that submits an order to a real broker**, and there are **no credentials** for one. Profit shown by this tool is **simulated profit, not real profit.**

### 2. Hard guarantees (and how each is enforced)

**G1 — No live-order path exists.** The package contains no code that connects to a brokerage order API. The only execution venue is `broker.PaperBroker`, which is a pure function: given an `Order` and the `Bar` it should price against, it returns a `Fill`. It never opens a socket, never reads a credential, never calls the network.

**G2 — No broker credentials.** There is no API-key handling, no secrets, no auth in the core. Real-data adapters (see G4) are *read-only* market-data clients, not trading clients. The repo never reads, prints, or commits `.env` or secrets; placeholder keys only.

**G3 — DRY-by-design / paper-only tripwire.** `config.py` defines module-level constants `PAPER_ONLY = True` and `LIVE_TRADING_ENABLED = False`, and a guard:

```python
def assert_paper_only() -> None:
    if LIVE_TRADING_ENABLED or not PAPER_ONLY:
        raise LiveTradingForbidden(
            "trade_bot is paper-only. There is no live broker integration in this "
            "package. Re-enabling live trading is a deliberate act ... "
            "Backtest/paper profit is NOT real profit."
        )
```

These are **module-level constants, not `Config` fields**, so they cannot be flipped by passing a different `Config` object around — there is no runtime knob, accidental or otherwise, that turns on live trading. `assert_paper_only()` is called at the entry points (e.g. `paper.PaperTrader.__init__`) as a tripwire and as documentation: anyone who later wires a live broker must *consciously remove the guard*. A test asserts no live-broker path is reachable under the default config.

**G4 — Real-data adapters stay read-only.** When real market data is used (e.g. cached CSVs seeded from Tiingo, or the quarantined `data/yfinance_source.py`), the data flows **in only**. These adapters fetch OHLCV bars; they have no order-submission surface. yfinance is quarantined to `data/yfinance_source.py` (coverage-omitted, exercised manually) and `scripts/download_data.py`; it is **never imported by the engine or the tests**. CI runs fully offline on `SyntheticDataSource`. Using real prices changes *what* the simulator sees — it never changes *that* the simulator is fake-money-only.

**G5 — Determinism makes the guarantee auditable.** Identical inputs produce byte-identical fill logs and equity curves, so the "what did the bot do" question always has a single, reproducible, inspectable answer. There is no hidden state and no nondeterminism that could mask a behavior change.

### 3. Explicit disclaimers (state these in every report and the README)

- **Backtest/paper profit is NOT real profit.** A profitable simulation proves the *plumbing* works on a *model of the past*. It does not predict, promise, or imply real-money results.
- **Synthetic data is a model, not reality.** Profit on `SyntheticDataSource` proves the engine accounts correctly under a chosen stochastic process — nothing about any real market.
- **Even on real historical data, results are optimistic by construction.** Real fills suffer liquidity limits, queue position, partial fills, halts, gaps, borrow costs, taxes, and slippage that a bar-level simulator only approximates. The included cost models are deliberately conservative *and still optimistic versus live execution.*
- **Most strategies are regime-conditional and most retail bots lose to overfitting + costs.** In-sample Sharpe is a poor predictor of out-of-sample performance. Treat every result as a hypothesis, not an edge.
- **No advice.** This is research/education software, not financial advice and not a solicitation to trade.

### 4. Why this is structural, not just policy

- **Look-ahead is impossible**, not merely discouraged: orders decided on bar *t* sit on a `pending` list and execute against bar *t+1*'s open; the strategy's `StrategyContext` is populated only up to the current bar. A strategy literally cannot request a future bar.
- **Strategies cannot touch money:** they emit `Signal(target_weight)` only. The single mutator of cash is `Portfolio.apply_fill`. The risk manager and sizer sit between intent and execution.
- **The kill switch is engine-evaluated**, independent of strategy state (HFT independence principle): a bug that corrupts a strategy cannot disable the safety. The hard drawdown kill latches and (in the roadmap tiered governor) requires an *explicit* reset.
- **No accidental leverage / no negative cash:** a gross-exposure cap and a sells-before-buys cash budget mean a long-only account can never borrow.

### 5. Graduating to live — the deliberate, guarded path (NOT a default, NOT now)

Live trading is **out of scope** for this project and intentionally hard to reach. If a user ever chooses to pursue it — much later, knowingly, at their own risk — every one of the following guardrails must be satisfied *in order*. None is optional.

1. **Validate the simulator first.** The full test suite is green: zero-friction equivalence oracle, self-reconciliation, all invariants, golden curves, risk-limit and kill-switch tests. If the *fake* accounting isn't provably correct, real money is off the table.
2. **Keep the simulator as the oracle.** A live adapter (the roadmap `broker_live.py` Alpaca **paper** integration) is *plumbing validation only* — it proves submit/cancel/fill/reconcile against a **paper** account. Its fills are optimistic and are **never** the backtest ground truth. A test asserts it is unreachable under the default config.
3. **Consciously remove the tripwire.** Live trading requires editing the `PAPER_ONLY`/`LIVE_TRADING_ENABLED` constants and deleting `assert_paper_only()` guards — a loud, reviewed, intentional act, never a config flip.
4. **Build a real, credentialed, risk-reviewed execution layer behind a `Broker` ABC**, with: independent pre-trade risk checks (max qty, max notional, price collar, rate limit — 15c3-5 style), an engine-side kill switch that halts on the *real* account, secrets handled out-of-band (never in the repo), and reconciliation against the broker on every poll.
5. **Start at paper, then trivial size.** Run live-paper for a long observation window; reconcile every fill against the simulator; then graduate to the smallest possible real size, with the daily-loss limit and drawdown kill switch active and tested against the *live* account.
6. **Accept the irreversibility.** Real orders cost real money and cannot be unwound by re-running with a different seed. This is the line the project draws on purpose; crossing it is the user's deliberate decision and sole responsibility.

Until and unless all of the above are done knowingly, the answer is the one-sentence guarantee in §1: **this bot trades fake money only and cannot place a real trade.**
