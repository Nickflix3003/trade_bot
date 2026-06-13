## trade_bot — Architecture

> The chosen architecture for a paper-only, event-driven, deterministic backtester. This documents the **code as it actually exists today** plus the additive roadmap layers. Anchored to the real scaffold under `src/trade_bot/`; the public import surface (`trade_bot.__init__`) is the contract and must not change.

### 1. Design principles

1. **One engine, two modes.** Backtest and paper trading share `engine.Engine`; they differ *only* in the injected `DataSource`. Identical code ⇒ identical decisions.
2. **Strategies emit intent, never side effects.** A strategy returns a complete desired portfolio as a list of `Signal(symbol, target_weight)`. It holds no cash/position state and computes no share counts.
3. **Risk-before-Execution.** Targets pass through `RiskManager.adjust` → `PositionSizer.orders_for` → broker. The strategy can never bypass a limit.
4. **Look-ahead is structurally impossible.** Orders decided on bar *t* sit on a `pending` list and only execute against bar *t+1*'s open. `StrategyContext` history is only ever populated up to the current bar.
5. **Pure-stdlib core.** Types, portfolio, broker, risk, engine, metrics, reporting, strategies, and synthetic/CSV data depend only on the standard library — hermetic and deterministic. Third-party packages (yfinance, matplotlib) are optional, lazily-imported adapters.

### 2. Module layout (current + roadmap)

```
src/trade_bot/
  __init__.py        Public API (CONTRACT — do not change import surface):
                       Bar/Fill/Order/OrderType/Position/Side/Signal/Trade,
                       Config, Portfolio, PaperBroker, PositionSizer, RiskManager,
                       Engine, RunResult, Metrics, compute_metrics
  types.py           Frozen value objects + Position/Trade; cash_delta/notional math
  config.py          Config dataclass + PAPER_ONLY/LIVE_TRADING_ENABLED + assert_paper_only()
  portfolio.py       Cash + signed avg-cost positions; apply_fill (the only cash mutator)
  broker.py          PaperBroker: prices a staged order against the bar it is handed
  risk.py            RiskManager (gate) + PositionSizer (diff→orders)
  engine.py          The event loop; Engine + RunResult
  metrics.py         Pure performance functions + Metrics dataclass
  reporting.py       render markdown + stdlib ASCII/sparkline equity curve
  backtest.py        run_backtest / run_with_benchmark convenience runners
  paper.py           PaperTrader / run_paper (same engine, narrated; assert_paper_only first)
  data/
    base.py          DataSource ABC + slices_from_bars + _MaterializedSource (the swap-seam)
    synthetic.py     SyntheticDataSource (GBM + regimes; byte-identical per seed) — CI default
    csv_source.py    CsvDataSource + load/save_bars_csv (offline cached real data)
    yfinance_source.py  Quarantined network adapter (coverage-omitted; never imported by engine/tests)
  strategies/
    base.py          Strategy ABC + StrategyContext (read-only point-in-time window + indicator helpers)
    buy_and_hold.py, sma_crossover.py, momentum.py, mean_reversion.py  + STRATEGIES registry

  --- ROADMAP (additive, behind existing seams) ---
  clock.py           Injectable Clock (SimClock / WallClock); engine never calls datetime.now()
  indicators.py      Pure warmup-safe sma/ema/rsi/bollinger/zscore/atr/rolling_return
  cli.py             argparse run / list-strategies (pyproject [project.scripts] trade-bot)
  strategies/        + random_entry, tsmom, cross_sectional_momentum, pairs
  research/          walk_forward.py, deflated_sharpe.py, pbo.py, cost_sensitivity.py (OUTSIDE core graph)
  broker_live.py     Alpaca paper adapter behind a Broker ABC — LAST, integration-plumbing only
scripts/download_data.py  One-time Tiingo/yfinance → CSV seeding (never imported by engine/tests)
```

### 3. Components and public APIs

**types.Signal (contract anchor).** `Signal(symbol, target_weight, reason='')` — frozen. Default path is a target weight (fraction of equity); negative honored only when `Config.allow_short`. *Roadmap:* additively extend with optional `intent`/`stop_price`/`atr` (default `None`) so a strategy may emit a stop-bearing entry intent for ATR sizing — without retiring the target-weight rebalancer.

**Portfolio (financial source of truth).** The only mutator of cash is `apply_fill(fill) -> list[Trade]` (`cash += fill.cash_delta`). Average-cost accounting, with cross-through-zero handled correctly (realize old side, open new at fill price). Public: `apply_fill`, `equity(prices)`, `gross_exposure(prices)`, `quantity(sym)`, `position(sym)`, `holdings_value`, `unrealized_pnl`, `snapshot(prices)`. Float + epsilon comparisons throughout.

**PaperBroker (pure execution venue).** `PaperBroker(config)`; `execute(order, exec_bar) -> Fill`, `fill_price(side, ref)`, `commission(qty, price)`. Never touches portfolio/network and **never chooses the bar** — the engine hands it the *next* bar, which is what makes look-ahead structural. Zero-friction mode (`slippage_bps=0, commission=0`) is the equivalence-oracle fixture. *Roadmap:* injected `rng` for seeded slippage jitter; volume-cap partial fills.

**RiskManager + PositionSizer (hard pre-execution gate).**
- `RiskManager(config)`: `observe(equity) -> drawdown` (updates peak, trips kill switch); `adjust(targets) -> dict` (leverage scale → long-only gate → per-symbol cap → gross-exposure cap); `.halted`, `.halt_reason`.
- `PositionSizer(config)`: `orders_for(targets, portfolio, prices) -> list[Order]` — diffs adjusted targets into orders, **sells before buys**, with a cash budget so a long-only account can never borrow.
- *Roadmap (additive, behind these seams):* tiered `DrawdownGovernor` (soft taper / medium block-new-entries / hard kill+latch+explicit-reset) gated behind optional `Config` fields (`None` ⇒ today's single-kill); order-level `RiskCheck` validators (MaxQty/MaxNotional/PriceCollar/RateLimit) returning `accept | clamp(shares) | reject(reason_code)`; `FixedFractionalSizer`/`VolatilityTargetSizer`/`FractionalKellySizer(ceiling-only)`.

**Engine + RunResult (the heartbeat).** `Engine(data_source, strategy, config=None, *, broker=, risk_manager=, sizer=, portfolio=, on_event=)`; `run() -> RunResult`. `RunResult` carries `strategy_name`, `data_source_name`, `config`, `equity_curve`, `trades`, `fills`, `metrics`, `portfolio`, `halted`, `halt_reason`, `final_prices`, plus `final_equity` / `equity_values()` / `dates()` helpers. The optional `on_event` hook emits `bar`/`fill`/`halt`/`order_expired` dicts (used by `paper.py` for narration).

**StrategyContext + Strategy (no-look-ahead plugin contract).** `Strategy.on_bar(ctx) -> list[Signal]`, `reset()`. `StrategyContext` exposes `price`, `closes(sym, n)`, `history(sym)`, `has_history(sym, n)`, `sma/stdev/trailing_return` — a read-only window populated only up to the current bar. *Roadmap:* indicator helpers delegate to `indicators.py`.

**DataSource ABC + sources (the only swap-seam).** `DataSource.stream() -> Iterator[MarketSlice]` (strictly time-ordered), `.symbols`. `slices_from_bars` aligns per-symbol series and rejects out-of-order timestamps. Synthetic/CSV/(quarantined) yfinance are interchangeable; CI runs fully offline on synthetic.

**metrics.compute_metrics (pure performance layer).** `compute_metrics(equity_curve, trades=None, *, periods_per_year=252, risk_free_rate=0.0) -> Metrics`. Annualization asymmetry encoded once; arithmetic-mean Sharpe with rf at matched frequency; Sortino over total n; MDD + duration; Calmar; trade stats.

**reporting / backtest / paper.** `reporting` renders deterministic markdown + ASCII sparkline (golden-fixture-friendly); `backtest` offers `run_backtest`/`run_with_benchmark`; `paper` offers `PaperTrader`/`run_paper` (calls `assert_paper_only()` first).

### 4. Event-loop data flow (the canonical per-bar ordering)

For each `market_slice` yielded by `data_source.stream()` (one timestamp), `engine.run()` does, in strict order:

```
1. EXECUTE pending orders  → broker.execute(order, this_bar) → portfolio.apply_fill   (x+1: fills at THIS open,
                                                                                       decided on the PREVIOUS bar)
2. APPEND this bar to history; refresh last_prices (= bar.close)
3. MARK    equity = portfolio.equity(last_prices); record (ts, equity)
4. RISK    risk.observe(equity)  → may latch halt
5. DECIDE  signals = strategy.on_bar(StrategyContext(ts, slice, history)) → targets
6. GATE    targets = risk.adjust(targets)
7. SIZE    new_orders = sizer.orders_for(targets, portfolio, last_prices)  (sells before buys)
8. QUEUE   pending = new_orders   (executed at step 1 of the NEXT slice)
```

The `pending` list is *the* x+1 mechanism: a decision physically cannot act on the bar that produced it because the order does not exist until the next slice. End-of-data orders that have no next bar are emitted as `order_expired` (never silently filled). At run end, `compute_metrics` runs over the equity curve and trades, and a `RunResult` is returned.

### 5. Build order

```
0. GREEN GATE — keep the six __init__-imported modules (engine, metrics, + roadmap clock)
   at their EXACT names so `python -c "import trade_bot"` succeeds. First passing test.   [DONE for engine/metrics]
1. Engine skeleton + determinism harness; golden-master passes on buy-and-hold.            [DONE]
2. Wire DataSource/Synthetic/Csv into the engine; confirm same-seed byte-identical curve.  [DONE]
3. Broker x+1 + cost models: fill-timing test + zero-friction equivalence oracle.          [code DONE, tests TODO]
4. Portfolio invariants + self-reconciliation accountant.                                  [code DONE, tests TODO]
5. RiskManager + PositionSizer boundary tests; THEN additively layer tiered
   DrawdownGovernor + RiskCheck validators + FixedFractional/VolTarget/Kelly-ceiling.      [single-kill DONE; tiers TODO]
6. metrics + empyrical cross-check; reporting; cli.py (assert_paper_only first).           [metrics/reporting DONE; cli TODO]
7. Remaining strategies: random_entry, tsmom, cross_sectional_momentum, pairs.             [TODO]
8. research/ harness: walk-forward (purged+embargoed), DSR, PBO/CSCV, cost-sensitivity.    [TODO]
9. broker_live Alpaca paper adapter LAST, behind a Broker ABC, with the unreachability test. [TODO]
```

**Resolved architectural calls:** event-driven core over vectorized; Risk-before-Execution; Alpaca-as-integration-target-not-oracle; Tiingo-over-yfinance (quarantined); Kelly-as-ceiling; injected RNG/Clock + pinned `PYTHONHASHSEED`; **float + epsilon ledger** with `rtol≈1e-9` golden tolerance (the one reversible decision — revisit only on cross-platform golden drift).
