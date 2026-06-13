## trade_bot — Research Report: Building a Paper-Only Event-Driven Backtester

> Consolidated research findings and best practices for a deterministic, paper-only Python backtester. This is the *why* behind the architecture; the *what* and *how* live in `ARCHITECTURE.md`, `SAFETY.md`, and `TEST_PLAN.md`. Synthesized from five concordant research streams; conflicts are resolved with an explicit opinionated call and rationale in each section.

### 0. Stance

This is a **research/education sandbox** to study *why* strategies behave as they do under realistic frictions — not a money-printer. Every finding below is treated as an **invariant enforced by tests**, not a convention enforced by discipline. Backtest profit is not real profit (see `SAFETY.md`).

### 1. The five non-negotiables ("not a toy")

1. **Event-driven core, not vectorized.** Bars are drip-fed one timestamp at a time; the strategy only ever sees data up to the current bar. This makes look-ahead bias *structurally impossible* rather than something reviewers must catch. Vectorized math is an optional pre-screen, never the engine. *(In our code this is realized as a per-bar `for market_slice in data_source.stream()` loop in `engine.py`; the strategy receives a `StrategyContext` whose history is only ever populated up to the current bar.)*
2. **Next-bar-open fills (the x+1 rule).** A signal computed from bar *t*'s close fills at bar *t+1*'s open at the earliest. Same-bar "cheat-on-close" fills are a loudly-named, default-OFF debug option. This single rule prevents the most common silent return-inflator (~2–3% fake win rate). *(Realized structurally: orders are placed on a `pending` list and only executed against the **next** slice's open — the broker is handed the bar; it never chooses it.)*
3. **Costs modeled from day one.** A frictionless backtest is the #1 way to fool yourself. Commission + half-spread/slippage are pluggable and conservative-by-default (`slippage_bps=5.0`). Zero-cost is a *test fixture*, never the production default.
4. **Risk manager is a hard pre-trade gate** sitting *between sizing decisions and execution* (Lean's Risk-before-Execution ordering). Strategies emit only intent (target weights); they never size, never touch cash, never bypass a limit.
5. **Determinism is a first-class requirement.** Identical inputs → byte-identical fill logs and equity curves. This is the precondition for the whole test suite. Seed every RNG explicitly; inject the clock; pin `PYTHONHASHSEED`; never compare money with `==`.

### 2. Event flow and look-ahead avoidance

The canonical pipeline is `Data → Strategy(intent) → Risk(gate) → Sizer(shares) → Broker(fill) → Portfolio(state)`. The ordering inside one bar is the whole ballgame:

1. Execute orders queued on the *previous* bar against *this* bar's open.
2. Append this bar to history; refresh last prices.
3. Mark-to-market equity at this bar's close and record the equity-curve point.
4. Risk observes equity (drawdown / kill switch).
5. Strategy sees history up to and including this bar; emits target weights.
6. Risk adjusts targets; sizer diffs them into orders.
7. Queue those orders for the next bar's open. Repeat.

Because a backtest and a paper session differ *only* in their `DataSource`, identical code produces identical decisions — the data layer is the single swap-seam.

**Finding:** look-ahead is the dominant, silent source of inflated backtests. Making it *inexpressible through the public API* (the strategy literally cannot request a future bar) beats trying to catch it in review.

### 3. Execution and cost-model best practices

- **Fill timing:** market orders fill at next-bar open ± slippage. Buys fill above, sells below the reference (half-spread). Minimum one tick where modeled.
- **Slippage:** ~5–10 bps baseline, conservative; should be a pure function of a seeded RNG when jitter is added (so it stays deterministic under parallel test runners).
- **Commission:** flat / per-share / per-notional (~3 bps) with a per-order floor — all easy and deterministic.
- **Market impact (later):** square-root law `impact ≈ k·σ·√(qty/ADV)`; start linear, add curvature later.
- **Partial fills (later):** never fill more than a configurable fraction of the bar's traded volume.

**Documented cost-model bug traps** (from a multi-engine arXiv comparison; each becomes a regression test): commission-rate-÷100 undercharge, double-charging commission, silent truncation (a run that stops at bar 62/1258 with no error), HEDGING-vs-NETTING confusion (a sell opening a short instead of reducing a long), and numerical overflow at large notionals. **Pin netting semantics and assert net-position consistency.**

### 4. Risk management and position sizing

Separate three orthogonal questions, each with a distinct testable owner:

| Question | Owner | Mechanism |
|---|---|---|
| How much do I risk per trade? | RiskManager policy | fixed-fractional % of equity |
| How many shares is that? | PositionSizer | `floor(equity·risk_pct / (atr_mult·ATR))` |
| Is this order allowed? | RiskCheck gauntlet | clamp or veto post-sizer |

- **Default sizer:** fixed-fractional **1% equity-at-risk** with an ATR-based stop (`2× ATR(14)`). Hold dollar-risk constant; let share count float inversely with volatility (**monotonicity invariant:** higher vol ⇒ never larger size).
- **Critical distinction:** per-trade risk % is **not** position notional. A 1%-risk trade with a 5%-away stop is a 20%-of-equity position. Notional/exposure caps are a *separate* control (`max_position_weight`, `max_gross_exposure`).
- **Three sizers behind one interface:** FixedFractional (default), VolatilityTarget (target 10–15% vol, capped leverage), FractionalKelly (≤0.5, **ceiling only**). **Never full Kelly** — ~60% average / ~82% tail drawdowns, and it assumes you know win-probability exactly. Kelly is a sanity ceiling, never the primary sizer.
- **DrawdownGovernor (tiered):** soft tier tapers size (`risk_mult = max(0, 1 − dd/max_dd)`); medium tier blocks new entries on a daily-loss limit; hard tier latches a kill that halts all new orders until an explicit reset. **HFT independence principle:** the kill switch is evaluated by the *engine* on every bar, before any order is accepted — a bug that corrupts strategy state must not be able to disable the safety. *(Today's code ships the hard single-kill `max_drawdown_stop` tier; soft/medium tiers are the additive roadmap.)*

### 5. Determinism (the suite's foundation)

- **RNG:** one explicitly-seeded generator passed into the slippage model; never a hidden global. *(Core today uses stdlib `random.Random(seed)` seeded deterministically per symbol in synthetic data; if numpy is ever introduced use `np.random.default_rng(seed)`, never the legacy `np.random.seed()` which breaks under `pytest-xdist`.)*
- **Clock:** inject a clock; never call `datetime.now()` in the engine (the engine derives timestamps from bars).
- **Money:** the committed ledger uses **float + epsilon comparisons** with golden tolerance `rtol≈1e-9`. *(Resolved conflict — see §10. `Decimal` is the documented reversible alternative if cross-platform golden drift ever appears.)* Never compare cash with `==`.
- **Ordering:** sort collections before iteration; pin `PYTHONHASHSEED`.

### 6. Performance metrics (the most-commonly-botched formulas)

`metrics.compute_metrics` is stateless: `(equity_curve, trades, periods_per_year=252, risk_free_rate)` → `Metrics`. `periods_per_year` is centralized (in `Config`), never inlined.

- **Annualization asymmetry (the #1 error):** returns scale **linearly** (×252); volatility scales with the **square root** (×√252). Sharpe/Sortino annualize by multiplying the per-period ratio by `√252` — *not* by scaling mean and stdev separately.
- **Sharpe:** arithmetic-mean numerator; subtract the per-period risk-free rate at matched frequency first. Geometric mean would double-correct for vol drag.
- **Sortino:** downside deviation divides by **total n**, not the count of negative periods (the classic mistake). *(Our implementation squares `min(0, r−rf)` over all returns — correct.)*
- **Drawdown:** `MDD = min(equity/cummax − 1)`; report MDD **and** duration (longest / current).
- **Calmar:** `cagr / |MDD|` (0/NaN-safe when MDD ≥ 0).
- **CAGR:** uses actual elapsed wall-time from timestamps when available, not naive `periods/252`.
- **Trade stats:** win rate, profit factor (`gross_profit/gross_loss`), avg win/loss, payoff, expectancy — gated on a minimum trade count (tiny samples are meaningless).
- **Benchmark relatives:** alpha/beta/IR/tracking-error computed by the *same* functions over the *same* dates as buy-and-hold.
- **CI cross-check:** compare against `empyrical`/`QuantStats` on a fixed series, skip-if-not-installed, so formula drift fails the build.

### 7. Strategies (regime-conditional, framed honestly)

Most retail bots lose to overfitting + costs, not bad ideas (in-sample Sharpe predicts OOS with R² < 0.025). Defaults are **documented constants, not optimization targets.**

| Strategy | Default params | Edge / failure mode |
|---|---|---|
| SMA/EMA crossover | 20/50 (also 50/200) | trend filter, not alpha; dies by whipsaw in chop |
| Single-asset TSMOM | lookback 252d, 10% vol target | "trend done right"; on one instrument it's a laggy crossover |
| Mean reversion | RSI(14)/RSI(2), BB 20/2.0σ, z>2 entry → z→0 exit | high win rate, fat left tail — **hard stop non-negotiable** |
| Cross-sectional momentum | top-N trailing return, skip last month | robust anomaly, rare catastrophic crashes (WML −73% in 2009) |
| Pairs | 2σ spread entry, mean exit, cointegration check at formation | market-neutral; cointegration breaks permanently → one-way loss; needs spread-blowout stop |

**Two mandatory baselines:** buy-and-hold (any real strategy must beat it *net of costs*) and a seeded random/coin-flip entry (a strategy a random entry reliably beats should be flagged). These are cheap built-in overfitting smell tests. *(Repo currently ships `buy_and_hold`, `sma`, `momentum`, `mean_reversion`; `random_entry`, `tsmom`, `cross_sectional_momentum`, `pairs` are the additive roadmap.)*

### 8. Anti-overfitting harness (on top of the engine, not inside it)

A thin orchestration layer reusing fresh deterministic engine runs:

- **Walk-forward** (Pardo): rolling in-sample optimize → immediately-following OOS test, stitched. Use **purged + embargoed** splits so no train bar leaks into an adjacent test bar (naive k-fold/walk-forward leak and are over-optimistic).
- **OOS vault:** 60/20/20 train/val/test behind a data accessor the optimizer cannot read; final pass runs once, recorded.
- **Deflated Sharpe Ratio:** log **N = number of trials** and deflate (`SR_0` with `γ≈0.5772`). A Sharpe of 2.5 from 100 trials is noise.
- **PBO** via CSCV/CPCV for a distribution, not a point estimate.
- **Cost sensitivity:** if doubling costs flips the strategy negative, the edge is too thin — flag it.

### 9. Data layer findings

| Source | Role | Caveat |
|---|---|---|
| Tiingo (free) | primary historical/cache | 50/hr, 1000/day; 30+ yrs split/div-adjusted EOD; pull once → CSV/Parquet |
| yfinance | one-time offline seeding only | unofficial, 429-prone; **quarantine in `scripts/`, never in engine/tests** (already coverage-omitted) |
| Alpaca paper | integration target only | free; proves submit/cancel/fill plumbing; fills are **optimistic**, *not* backtest ground truth |
| Polygon/Massive | paid upgrade path | point-in-time, survivorship-aware |
| Alpha Vantage | skip | 25 req/day — unusable |

**Bias hygiene:** store split/div-adjusted point-in-time bars; reconstruct index membership as-of-date; include delisted tickers at real un-restated values (survivorship inflates returns ~1.5–2%/yr). Fixtures must include a known-delisted ticker that is **force-closed at delist price, never silently dropped.** CI runs fully offline on `SyntheticDataSource` (byte-identical per seed).

### 10. Resolved conflicts (opinionated calls)

- **Event-driven > vectorized** for the core (unanimous). Vectorized stays an optional pre-screen.
- **Alpaca paper is an integration *target*, never the backtest oracle** — its fills are optimistic; the deterministic simulator is always ground truth.
- **Tiingo > yfinance** for any cached/runtime path; yfinance quarantined to a one-time script.
- **Kelly is a ceiling, never primary**; full Kelly forbidden.
- **Fixed-fractional + ATR is the default sizer**; vol-targeting belongs at the portfolio level.
- **Float + epsilon over Decimal** (the one judge-flagged reversible call): the committed ledger keeps float with `rtol≈1e-9` golden tolerance because converting it is the single biggest cost for the least sandbox value. Revisit only if cross-platform golden drift appears.

### Sources / notes

Findings are a synthesis of five concordant research streams: a multi-engine cost-model comparison (arXiv) for the bug-trap catalogue; Pardo for walk-forward; Bailey & López de Prado for Deflated Sharpe / PBO / purging-embargo; QuantStart/`empyrical` conventions for metric formulas; QuantConnect Lean for Risk-before-Execution ordering; and HFT-systems practice for kill-switch independence. Where streams agreed (x+1, Risk-before-Execution, determinism, the four-tier-plus-bias-trap test structure) the finding is treated as settled.
