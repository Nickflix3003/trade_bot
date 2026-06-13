I'll synthesize these findings into a tight engineering brief. The research is consistent across all five reports, which lets me resolve the few conflicts confidently and produce opinionated, concrete guidance.

# Engineering Brief: Paper-Only Event-Driven Trading Backtester

**Audience:** implementation team. **Mandate:** a deterministic, paper-only Python backtester with pluggable strategies, a risk manager, and a heavy pytest suite. **Stance:** this is a research/education sandbox to study *why* strategies behave as they do — not a money-printer. Build the simulator and its tests before any strategy.

---

## 1. Non-Negotiables (the five rules that define "not a toy")

These are settled across all five research streams. Treat them as invariants enforced by tests, not conventions enforced by discipline.

1. **Event-driven core, not vectorized.** Bars are drip-fed one at a time through a FIFO queue (`collections.deque`). The strategy only ever sees data up to the current bar. This makes look-ahead bias *structurally impossible* rather than something reviewers must catch. Vectorized is an optional fast pre-screen only — never the core.
2. **Next-bar-open fills (the x+1 rule).** A signal computed from bar *t*'s close fills at bar *t+1*'s open at the earliest. Same-bar "cheat-on-close" fills are a loudly-named, default-OFF debug flag. This single rule prevents the most common silent return-inflator (~2-3% fake win rate).
3. **Costs modeled from day one.** A frictionless backtest is the #1 way to fool yourself. Commission + half-spread + slippage are pluggable and conservative-by-default. Zero-cost is a *test fixture*, never the production default.
4. **Risk manager is a hard pre-trade gate** sitting *between sizing and execution* (Lean's Risk-before-Execution ordering). Strategies emit only intent; they never size, never touch cash, never bypass a limit.
5. **Determinism is a first-class requirement.** Identical inputs → byte-identical fill logs and equity curves. This is the precondition for the entire pytest suite. Seed one injected RNG; inject the clock; use `Decimal` for money; pin `PYTHONHASHSEED`.

---

## 2. Architecture

### Event flow (the canonical pipeline)

```
DataHandler ──MarketEvent──▶ Strategy ──SignalEvent──▶ Portfolio(sizing)
                                                            │
                                                       OrderEvent (proposed)
                                                            ▼
                                                       RiskManager (gate)
                                                            │
                                                       OrderEvent (approved/clamped/vetoed)
                                                            ▼
                                                  ExecutionHandler ──FillEvent──▶ Portfolio(state update)
```

**Loop structure:** outer heartbeat calls `DataHandler.update_bars()` (pushes a MarketEvent, advances one bar); inner loop drains the deque routing by type: `MARKET → Strategy + Portfolio.mark`, `SIGNAL → Portfolio.size`, `ORDER → RiskManager → ExecutionHandler`, `FILL → Portfolio.update`. When the queue empties, advance the heartbeat. Strict FIFO ordering is what makes it deterministic.

### Module layout

```
events.py       Event base + Market/Signal/Order/Fill (frozen dataclasses)
data.py         DataHandler ABC; HistoricCSVDataHandler, SyntheticDataHandler, LiveDataHandler
strategy.py     Strategy ABC (emits ONLY SignalEvents; holds no cash/position state)
portfolio.py    Positions/cash/equity; Signal→Order conversion; mark-to-market; PositionSizer hook
risk.py         RiskManager pipeline + individual RiskCheck classes + DrawdownGovernor
execution.py    SimulatedExecutionHandler + CommissionModel + SlippageModel
performance.py  Pure-function metrics over (returns, equity_curve, trades)
engine.py       Event queue + nested heartbeat/dispatch loop; holds RunConfig, Clock, RNG
config.py       Typed RunConfig (pydantic Settings); TRADING_DAYS_PER_YEAR=252; DRY_RUN default
```

### Component contracts

- **Strategy:** `on_bar(market_view) -> list[Signal]`. Receives a **read-only, point-in-time** view (no access to future bars). Exposes parameters explicitly (`fast`, `slow`, `rsi_period`, `z_threshold`). Stateless about money.
- **DataHandler ABC:** `get_latest_bars(symbol, N=1)` and `update_bars()`. The *only* seam between backtest, synthetic, and live — swapping data sources is one component, not a rewrite.
- **PositionSizer:** consumes `(equity, price, atr)`, returns integer share count.
- **RiskCheck:** returns `accept | clamp(shares) | reject(reason_code)` — pure, individually testable.
- **CostModel:** `CommissionModel` + `SlippageModel`, both pluggable and pure given a seeded RNG.

---

## 3. Risk Manager (the heaviest-tested subsystem)

Separate the three orthogonal questions and assign each a distinct, testable component:

| Question | Owner | Mechanism |
|---|---|---|
| How much do I risk per trade? | RiskManager policy | Fixed-fractional % of equity |
| How many shares is that? | PositionSizer (derived) | `floor(equity * risk_pct / stop_distance)` |
| Is this order allowed? | RiskCheck gauntlet | clamp or veto post-sizer |

**Default sizer:** fixed-fractional at **1% equity-at-risk**, ATR-based stop = **2× ATR(14)**.
`shares = floor((equity * risk_pct) / (atr_mult * ATR))`, then `shares = min(risk_shares, floor(equity * max_pos_pct / price))`. Hold dollar-risk constant; let share count float inversely with volatility.

**Critical distinction:** per-trade risk % is NOT position notional. A 1%-risk trade with a 5%-away stop is a 20%-of-equity position. The notional/exposure caps are a **separate** control.

**Ship three sizers behind one interface:** `FixedFractionalSizer` (default), `VolatilityTargetSizer(target_vol=10-15%, max_leverage)`, `FractionalKellySizer(fraction ≤ 0.5, used only as a size *ceiling*)`. **Never full Kelly** — it produces ~60% average / ~82% tail drawdowns and assumes you know win-prob exactly. Treat Kelly as a sanity ceiling, not the primary sizer.

**Ordered RiskManager pipeline** (each stage pure, each unit-tested):
```
size → min(risk_shares, max_position_cap) → gross/net exposure check
     → 15c3-5-style validators (max qty, max notional, price collar, rate limit)
     → DrawdownGovernor tier check → emit OrderEvent OR vetoed(reason_code)
```

**DrawdownGovernor (tiered, lives in the engine — NOT in any strategy):**
- Soft tier: `risk_multiplier = max(0, 1 - dd/max_dd)` — taper size linearly as drawdown deepens.
- Medium tier (daily loss limit hit): `block_new_entries = True`.
- Hard tier (peak-to-trough ≥ kill threshold): `kill = True`, halt all new orders.
- **Independence requirement (HFT principle):** the kill switch must be evaluated by the engine on every event, before any order is accepted — a bug that corrupts strategy state must not be able to disable the safety.

**Default config (typed pydantic Settings, conservative, never silently loosened):**
```
risk_pct=0.01  atr_period=14  atr_mult=2.0  max_position_pct=0.10
max_gross_exposure=1.0  daily_loss_limit=0.02  max_drawdown_kill=0.20
soft_dd_taper_start=0.10
```

---

## 4. Execution & Cost Models

**Fill timing:** next-bar open + slippage. Order lifecycle: Created→Submitted→Accepted→Partial→Completed (also Rejected/Cancelled).

**Cost stack (conservative defaults):**
- **Commission:** flat or per-share, or ~3 bps. Easy, deterministic.
- **Half-spread:** buys pay the ask, sells hit the bid — minimum one tick.
- **Slippage:** ~10 bps baseline; allow volatility/spread-scaled. Pure function of a seeded RNG.
- **Market impact (later):** square-root law `impact ≈ k·σ·sqrt(qty/ADV)`. Start linear; add quadratic later.

**Fill realism:** market orders fill at open ± slippage; limit BUY fills only if `bar.low <= limit_price`; cap filled quantity at a configurable fraction of bar volume (partial fills). Never fill more than the bar traded.

**Cost-model bug traps to regression-test** (from the multi-engine arXiv study): commission-rate-÷100 undercharge (Backtrader), double-charge (NautilusTrader wrapper + internal), silent truncation (stopped at day 62/1258 with no error), HEDGING-vs-NETTING (a sell opening a short instead of reducing a long), and numerical overflow at large notionals. **Pin position semantics (netting) and assert net-position consistency.**

---

## 5. Strategies (ship 5, ordered by implementation risk)

Frame honestly in docs: every strategy here is **regime-conditional** and most retail bots lose to overfitting + costs, not bad ideas (in-sample Sharpe predicts out-of-sample with R² < 0.025). Defaults below are **documented constants, not optimization targets**.

| # | Strategy | Default params | Edge / failure mode |
|---|---|---|---|
| 1 | SMA/EMA crossover | 20/50 (also 50/200) | Trend filter, not alpha; dies by whipsaw in chop. Great first plugin + whipsaw test case. |
| 2 | Single-asset TSMOM | lookback 252d, vol-target 10% | "Trend done right." On one instrument it's just a laggy crossover — diversification is what gives TSMOM its Sharpe. |
| 3 | Mean reversion | RSI 14 (offer RSI(2)); BB 20/2.0σ; z-score 20-30d / \|z\|>2 entry, z→0 exit | High win rate, fat left tail ("pennies in front of a steamroller"). **Hard stop is non-negotiable.** |
| 4 | Long-only cross-sectional momentum | top-N by trailing return, skip last 1mo | Robust anomaly but rare catastrophic momentum crashes (WML fell ~73% in 2009). |
| 5 | Pairs trading | 2σ spread entry, mean exit, ADF/cointegration check at formation | Market-neutral but edge has decayed; cointegration breaks permanently → one-way loss. Needs spread-blowout stop. |

**Two mandatory baselines:** buy-and-hold (any real strategy must beat it *net of costs*) and a random/coin-flip entry (a strategy a random entry reliably beats should be flagged). These are cheap built-in overfitting smell tests.

---

## 6. Determinism (the suite's foundation)

- **RNG:** one injected `np.random.default_rng(seed)` passed explicitly into the slippage model. **Never** the legacy global `np.random.seed()` (breaks under `pytest-xdist`).
- **Clock:** inject a `Clock`; never call `datetime.now()` in the engine. Freeze with `time-machine` in tests.
- **Money:** `decimal.Decimal` from strings, one module-wide rounding mode (`ROUND_HALF_UP`). Never let float touch the ledger; never compare cash with `==`. Float only for analytics/plots.
- **Ordering:** sort all collections before iteration; pin `PYTHONHASHSEED`; avoid float-accumulation-order dependence where it matters.
- **Frozen `RunConfig`:** date range, universe, starting cash, cost models, risk limits, RNG seed — one object threaded through the engine.

---

## 7. Metrics (pure functions, mirror empyrical)

Build a stateless `performance.py`: every function takes `(returns, equity_curve, trades, rf=0.0, periods_per_year=252)` and returns a float. Centralize `TRADING_DAYS_PER_YEAR=252` in one place; never inline `252`/`sqrt(252)`.

**Get the annualization asymmetry right (the most common error):** return scales **linearly** (×252), volatility scales with the **square root** (×√252). Encode once in a helper.

- **Returns:** report `total_return` AND `cagr` (geometric). Sharpe numerator uses the **arithmetic** mean (geometric double-corrects vol drag).
- **Sharpe:** `mean(excess)/std(excess, ddof=1) × sqrt(252)`. Risk-free subtracted at the same frequency: `rf_daily = (1+rf_annual)^(1/252) - 1` (not `/252`). Default `rf=0.0`, stated in the report header.
- **Sortino:** downside deviation divides by **total n**, not the count of negative periods (the classic mistake).
- **Drawdown:** `MDD = min(equity/cummax(equity) - 1)`; report MDD AND drawdown duration (longest + current).
- **Calmar:** `cagr / |MDD|` (NaN if MDD ≥ 0).
- **Volatility:** `std(ddof=1) × sqrt(252)`.
- **Trade stats:** win rate, profit factor (`gross_profit/gross_loss`), avg win/loss, payoff ratio, expectancy. Require a minimum trade count before reporting (tiny samples are meaningless).
- **Benchmark relatives:** alpha, beta, information ratio, tracking error — computed by the SAME functions over the SAME dates/capital as SPY buy-and-hold, side-by-side.

**Cross-check against `empyrical`/`QuantStats` on a fixed series in CI** (skip-if-not-installed) so formula drift fails the build.

---

## 8. Anti-Overfitting Harness (ON TOP of the engine, not inside it)

A thin orchestration layer that reuses the deterministic core:

- **Walk-forward** (Pardo): rolling in-sample optimize → immediately-following out-of-sample test, stitch OOS results. Use **purged + embargoed** splits so no train bar leaks into an adjacent test bar. Naive k-fold and naive walk-forward leak and are over-optimistic.
- **Out-of-sample vault:** 60/20/20 train/validation/test. Guard the test slice behind a data accessor the optimizer cannot read; run the final pass once, record it.
- **Deflated Sharpe Ratio:** count and log **N = number of trials**; deflate by `SR_0 = sqrt(V[SR]) · ((1-γ)·Φ⁻¹[1-1/N] + γ·Φ⁻¹[1-1/(Ne)])`, γ≈0.5772. A Sharpe of 2.5 from 100 trials is noise.
- **PBO** (via CSCV/CPCV) for a distribution, not a point estimate.
- **Cost sensitivity:** if doubling costs flips the strategy negative, the edge is too thin — flag it.

---

## 9. Data Layer

**Default `DATA_SOURCE=synthetic` for the pytest suite; `cached` for backtests; `live` only for occasional refresh. CI runs fully offline.**

| Source | Role | Limits / caveat |
|---|---|---|
| **Tiingo (free)** | Primary historical/cache feed | 50/hr, 1000/day, 500 symbols/mo; 30+ yrs split/div-adjusted EOD. Best free adjusted daily bars. Pull once → Parquet/CSV. |
| **yfinance** | One-time offline seeding only | Unofficial, fragile, 429-prone, needs `curl_cffi`. **Quarantine in `scripts/download_data.py`; never in the engine or tests.** |
| **Alpaca paper** | Integration target only | Free. Proves order submit/cancel/fill/reconcile plumbing. Fills are **optimistic** (no liquidity check, marketable-only, no dividends) — NOT the backtest ground truth. |
| **Polygon/Massive** | Paid upgrade path | Starter $29/mo or flat-file EOD for point-in-time, survivorship-aware history. |
| Alpha Vantage | Skip as backbone | 25 req/day free — unusable. |

**Three `DataSource` subclasses now:** `SyntheticDataSource(seed, model='gbm')`, `CachedCSVDataSource(path)`, `LiveDataSource(vendor)`. All share one **Bar schema** (timestamp UTC, OHLCV, adjusted flag) — own the per-vendor normalization. Add caching + exponential backoff + a local rate limiter to every live source.

**Bias hygiene:** store split/div-adjusted, point-in-time bars; reconstruct index membership as-of-date (never "is this in the index today"); include delisted tickers at their real un-restated values (survivorship bias inflates returns ~1.5-2%/yr). Fixtures must include a known-delisted ticker that gets force-closed at delist price, not silently dropped.

---

## 10. The pytest Suite (the project's center of gravity)

Five tiers. Tier 1 must run sub-second as the pre-commit gate; mark the rest `@pytest.mark.slow`.

```
tests/unit/      Per-component pure tests (each event type, each cost/slippage/commission
                 model, each risk check, each indicator vs hand-computed values, each metric)
tests/property/  Hypothesis RuleBasedStateMachine for portfolio accounting + risk manager
tests/golden/    Regression: fixed strategy + fixed fixture + fixed seed → committed equity
                 curve + trade blotter (pytest-regressions rtol=1e-5, or syrupy w/ scrubbed ids)
tests/e2e/       Full run + self-reconciliation
tests/fixtures/  Small point-in-time datasets: split, dividend, gap-up, zero-volume/halt,
                 delisted ticker
```

**Mandatory invariant tests (the heavy core):**
1. `equity == cash + Σ(qty × mark_price)` at every bar.
2. Long-only ⇒ all qty > 0 (parametrize a `shorting=True` variant).
3. Per-trade cash delta == `qty×price + commission` (no double-charge).
4. Cash never goes negative mid-step — **sells applied before buys** in a rebalance.
5. **Zero-friction equivalence oracle:** zero commission + zero slippage must reproduce a hand-computed buy-and-hold to the cent. (Engines only agree to 0.0000% at zero cost — this isolates all cost-model bugs.)
6. **Self-reconciliation:** replay the FillEvent stream through a 10-line independent accountant; assert it matches the live Portfolio's cash/positions/equity at every timestamp — zero breaks.
7. No NaN/inf; equity curve has the expected length (catches silent truncation).

**Bias-trap tests (a named category):**
- A strategy that reads the next bar must be **inexpressible** via the public Strategy API (or fail a test).
- **Leakage probe:** NaN/corrupt future bars; assert the signal at *t* is unchanged.
- **Fill-timing:** spike a single bar's close; assert the fill equals the NEXT bar's open + slippage.
- A zero-edge random strategy over many seeds yields Deflated Sharpe ≈ 0 / PBO ≈ 0.5 (proves the metrics layer punishes noise).
- Cost-sensitivity: a marginal strategy goes net-negative when costs double.

**Risk-manager tests:** table-driven boundary cases at `limit-1` (allow) / `limit` (per spec) / `limit+1` (deny) for each cap; a Hypothesis state machine proving no random order sequence breaches a limit; kill-switch latch (all subsequent orders blocked) + explicit-reset release. Golden hand-computed sizing cases, e.g. *"equity=$100k, risk=1%, ATR=$2, mult=2 → exactly 250 shares; ATR doubles → exactly 125 shares; order over max_position_pct clamped (not rejected); price 12% from last → rejected PRICE_COLLAR; DD hits 20% → kill=True and all subsequent orders vetoed."* Property test: higher vol ⇒ never larger size (monotonicity).

**CI gates (block merge on):** any golden-curve drift, any invariant failure, any reconciliation break, any NaN/inf or unexpected-length curve. Run under 2-3 seeds. **A test must assert no live-broker code path is reachable in the default config** — the paper-only/DRY_RUN guarantee is an invariant tests enforce, never a flag that can be flipped accidentally.

**Tooling:** Hypothesis, pytest-regressions and/or syrupy, time-machine, numpy `default_rng`, `decimal.Decimal`, pytest-xdist (safe only because RNG/clock are injected). Weight the coverage gate toward the accounting/risk modules.

---

## 11. Build Order (opinionated)

1. **Engine skeleton + determinism harness** (events, deque loop, RunConfig, injected Clock/RNG, Decimal money). Golden-master test passes on an empty run.
2. **DataHandler ABC + SyntheticDataSource + CachedCSVDataSource.** Bar schema + normalization.
3. **CostModel + SimulatedExecutionHandler** with the x+1 rule. Fill-timing + zero-friction tests.
4. **Portfolio + self-reconciliation + invariant tests.**
5. **RiskManager + sizers + DrawdownGovernor.** Heaviest test coverage here.
6. **Strategy ABC + the 5 reference strategies + 2 baselines.**
7. **performance.py** + empyrical cross-check.
8. **Walk-forward / DSR / PBO harness** on top.
9. **Alpaca paper integration** behind the Broker ABC (plumbing validation only).

**Resolved conflicts / opinionated calls:** (a) Event-driven core is unanimous — vectorized stays an optional pre-screen, never the engine. (b) Alpaca paper is an *integration target*, never the backtest oracle (its fills are optimistic) — the deterministic simulator is always ground truth. (c) Tiingo over yfinance for any cached/runtime path; yfinance quarantined to a one-time offline script. (d) Kelly is a ceiling, never the primary sizer. (e) Fixed-fractional + ATR is the default sizer; vol-targeting is for the portfolio level. All findings agree on the x+1 rule, Risk-before-Execution ordering, determinism, and the four-tier-plus-bias-trap test structure — those are settled.
