## trade_bot — Test Plan (pytest)

> The test suite is the project's center of gravity. The simulator and its tests are built before any strategy. Five tiers; Tier 1 is the sub-second pre-commit gate, the rest are `@pytest.mark.slow`. Tests are anchored to the real modules under `src/trade_bot/`. (No `tests/` directory exists yet — this is the plan to build it.)

### 1. Layout

```
tests/
  unit/          per-component pure tests (each value type, each cost/slippage/commission
                 path, each risk check at boundaries, each indicator vs hand-computed, each metric)
  property/      Hypothesis state machines: portfolio accounting + risk-manager no-breach + sizer monotonicity
  golden/        regression: fixed strategy + fixed synthetic seed → committed equity curve + trade
                 blotter + reporting text snapshot (rtol≈1e-9); run under 2–3 seeds
  e2e/           full run + self-reconciliation accountant; equity-curve length; no NaN/inf
  fixtures/      small point-in-time datasets: split, dividend, gap-up, zero-volume/halt, delisted
  conftest.py    seeded fixtures, PYTHONHASHSEED pin, zero-friction Config factory
```

**Determinism harness (shared):** pin `PYTHONHASHSEED=0` for the session; build all data from `SyntheticDataSource(seed=...)` (byte-identical per seed); a `zero_friction_config()` factory returns `Config(slippage_bps=0, commission_per_share=0, commission_bps=0, commission_min=0)`. `pytest-xdist` is safe **only because** RNG and clock are injected/seeded — never rely on a hidden global RNG. Money is float + epsilon; golden comparisons use `rtol≈1e-9`, never `==`.

### 2. Tier 1 — unit (sub-second, pre-commit gate)

- **Value types (`types.py`):** `Fill.cash_delta` (negative for buys, positive for sells, minus commission), `signed_quantity`, `notional`; `Bar.__post_init__` rejects inconsistent OHLC and negative prices; `Order` rejects non-positive quantity; `Trade.return_pct`/`is_win`.
- **Cost models (`broker.py`):** `fill_price` — buys fill *above*, sells *below* reference by exactly `slippage_bps`; `commission` — per-share + per-notional + per-order floor, table-driven; symbol/bar-mismatch raises. Bug-trap regressions: no ÷100 undercharge, no double-charge, `max(min, comm)` floor honored.
- **Risk checks (`risk.py`):** table-driven boundary cases at `limit-1` (allow) / `limit` (per spec) / `limit+1` (deny) for `max_position_weight`, `max_gross_exposure`, long-only gate, `target_leverage`. Halt ⇒ `adjust` returns all-zero targets.
- **Sizer (`risk.py`):** whole-share rounding toward zero (never sizes up past budget); `min_trade_notional` dust filter; sells-before-buys ordering; long-only budget so buys never exceed cash + sell proceeds.
- **Indicators (`strategies/base.py`, roadmap `indicators.py`):** `sma`/`stdev`/`trailing_return` vs hand-computed values; **return `None` during warmup** (insufficient history) — never a partial-window number.
- **Metrics (`metrics.py`):** each formula vs a hand-computed fixture. Annualization asymmetry (return×252, vol×√252); Sharpe arithmetic-mean numerator with rf at matched per-period frequency; **Sortino downside over total n** (not count of negatives); MDD + duration; Calmar 0-safe; profit factor `∞` when no losses; graceful 0.0 on short/flat curves.

### 3. Tier 2 — property (Hypothesis, skip-if-absent)

- **Portfolio accounting state machine (`RuleBasedStateMachine`):** random sequences of fills; after every step assert `equity == cash + Σ(qty·mark)`; cash changes by exactly `Σ cash_delta`; avg-cost correctness across add / partial-close / full-close / **cross-through-zero**.
- **Risk-manager no-breach:** over any random order sequence, adjusted gross exposure never exceeds `max_gross_exposure` and no per-symbol weight exceeds `max_position_weight`.
- **Sizer monotonicity:** higher volatility ⇒ never a larger ATR-sized position (for the roadmap fixed-fractional sizer); larger `min_trade_notional` ⇒ never more orders.
- **No-borrow invariant:** for a long-only config, generated orders never make projected cash negative.

### 4. Tier 3 — golden / regression

- Fixed strategy (`buy_and_hold`, `sma`, `mean_reversion`) + fixed `SyntheticDataSource` seed ⇒ committed **equity curve + trade blotter** compared at `rtol≈1e-9` (use `pytest-regressions`, or `syrupy` with scrubbed ids/timestamps).
- **Reporting text snapshot:** `reporting.render_markdown` + ASCII sparkline are deterministic and snapshotted (catches accidental format/number drift).
- Run each golden under **2–3 seeds**; drift on any blocks merge.

### 5. Tier 4 — e2e / invariant (the heavy core)

1. **Equity identity every bar:** `equity == cash + Σ(qty·mark_price)`.
2. **Per-trade cash delta** equals `±qty·price − commission` (no double-charge).
3. **Cash never negative mid-step** (sells applied before buys in the sizer's budget).
4. **Zero-friction equivalence oracle:** with `zero_friction_config()`, a buy-and-hold run reproduces a hand-computed buy-and-hold equity curve **to ~`rtol 1e-9`**. Engines only agree exactly at zero cost — this isolates all cost-model bugs.
5. **Self-reconciliation accountant:** replay the `RunResult.fills` stream through a ~10-line independent accountant (cash and signed positions only) and assert it matches the live `Portfolio` cash / positions / equity at every timestamp — **zero breaks**.
6. **No NaN/inf** anywhere in the equity curve or metrics.
7. **Equity-curve length** equals the number of non-empty slices (catches the silent-truncation bug class — a run that stops at bar 62/1258 with no error).
8. **Long-only ⇒ all qty > 0** (parametrize a `shorting=True` variant).
9. **Netting semantics pinned:** a sell reduces a long, never silently opens a short; assert net-position consistency through `apply_fill`.

### 6. Bias-trap tests (named category)

- **t+1 inexpressibility:** a strategy attempting to read the next bar cannot do so through the public `StrategyContext` API (history is only populated up to the current bar) — assert by construction / by test.
- **Leakage probe:** corrupt/NaN *future* bars in the source; assert the signal at *t* is unchanged.
- **Fill-timing:** spike a single bar's close; assert the resulting fill equals the **next** bar's open + slippage (verifies the `pending`-list x+1 mechanism, not cheat-on-close).
- **Random-strategy null:** the seeded `random_entry` baseline over many seeds yields Deflated Sharpe ≈ 0 / PBO ≈ 0.5 (proves the metrics/harness layer punishes noise) — runs against the roadmap `research/` harness.
- **Cost sensitivity:** a marginal strategy goes net-negative when costs are doubled (`Config.with_costs`).

### 7. Risk-manager golden cases (hand-computed)

Roadmap sizer/governor, asserted exactly:
- equity=$100k, risk=1%, ATR=$2, mult=2 ⇒ **exactly 250 shares**; ATR doubles ⇒ **exactly 125** (monotonic, dollar-risk held constant).
- order over `max_position_weight` ⇒ **clamped, not rejected**.
- price 12% from last ⇒ **rejected PRICE_COLLAR** (±10% collar).
- drawdown ≥ 20% ⇒ `kill=True` and **all subsequent orders vetoed until explicit reset**.
- kill-switch latch test: once tripped, every later order is blocked; release only via explicit `reset()`.

Current code (single-kill `max_drawdown_stop`): assert `observe` trips `halted` exactly at the threshold and `adjust` returns all-zero targets thereafter for the rest of the run.

### 8. Fixtures (point-in-time)

Small committed datasets, each its own bias trap: a **split**, a **dividend**, a **gap-up**, a **zero-volume/halt** bar, and a **delisted ticker** that must be **force-closed at the delist price, never silently dropped** (assert the position is flattened at delist, and that `order_expired` is emitted when an order has no next bar).

### 9. CI gates & coverage

**Block merge on:** any golden-curve drift, any invariant failure, any reconciliation break, any NaN/inf, any unexpected-length curve, and **assert no live-broker path is reachable under default config** (the paper-only guarantee is a test-enforced invariant, never a flag). Run the suite under 2–3 seeds.

**Coverage:** branch coverage via `pytest-cov` (`source = trade_bot`, `omit = data/yfinance_source.py`). Weight the gate toward the accounting/risk core — target **100% on `portfolio.py`, `risk.py`, `broker.py`, `metrics.py`**, ≥90% overall. `empyrical`/`QuantStats` cross-check on a fixed series is a skip-if-not-installed CI step so metric-formula drift fails the build.

**Tooling:** `pytest`, `pytest-cov`, Hypothesis, `pytest-regressions` and/or `syrupy`, `pytest-xdist` (safe because RNG/clock are injected). Note `pyproject` sets `filterwarnings = ["error::DeprecationWarning"]` — tests must run clean of deprecations.
