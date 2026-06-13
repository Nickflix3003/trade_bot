# trade_bot — a paper-only algorithmic trading bot 🧪💵

> ## ⚠️ This bot trades **FAKE MONEY ONLY.**
> There is **no live-broker code path** anywhere in this repository, no API
> credentials, and nothing that can place a real order. It exists to *simulate*
> what algorithmic trading would be like — to research strategies, measure them
> honestly, and learn — without risking a cent. **Backtest/paper profit is not
> real profit.** See [`SAFETY.md`](SAFETY.md).

> ### 🎓 What this project is really about
> We tried to build a bot that beats the market — and built an **honest lab** that kept
> proving we couldn't (and showed us *why*). The real value isn't a winning bot; it's the
> rigor that catches self-deception: a deflated-Sharpe lie-detector, pre-registration,
> and adversarial review that caught our own wishful thinking — twice. **Read the
> story in plain English: [`LESSONS.md`](LESSONS.md).** Verdict on "can a hobbyist beat
> the market?": almost certainly not — and that's the honest, evidence-backed finding.

A small, dependency-light, heavily-tested trading simulator built the way the
research says a *realistic* one should be: an **event-driven engine** that decides
on bar *t* and fills on bar *t+1*'s open (so it structurally cannot peek at the
future), conservative **cost modelling** (slippage + commission), a real **risk
manager** with a drawdown kill switch, and a **single engine** shared by
backtesting and paper trading.

The core engine is **pure Python standard library** — no numpy, no pandas — so it
is hermetic, deterministic, and runs anywhere. Optional extras add real data
(`yfinance`, read-only) and PNG plots (`matplotlib`).

---

## Quick start

```bash
# 1. create an environment (uv shown; venv/pip works too)
uv venv .venv -p 3.12 && uv pip install -p .venv -e ".[dev]"

# 2. run the showcase — runs every strategy on a 2-year synthetic market
.venv/bin/python -m trade_bot demo

# 3. backtest one strategy vs buy-and-hold
.venv/bin/python -m trade_bot backtest --strategy mean_reversion --symbols AAA BBB

# 4. watch a simulated "live" paper session narrate its fills
.venv/bin/python -m trade_bot paper --strategy sma --bars 252 --delay 0.01

# 5. run the test suite
.venv/bin/python -m pytest
```

### Example demo output

```
| Rank | Strategy        | Total return | CAGR   | Sharpe | Max DD | Trades |
| ---: | ---             | ---:         | ---:   | ---:   | ---:   | ---:   |
| 1    | buy_and_hold    | 24.06%       | 11.85% | 0.54   | 29.90% | 0      |
| 2    | mean_reversion  | 19.14%       | 9.53%  | 0.78   | 18.66% | 75     |
| 3    | momentum        | -5.75%       | -3.03% | 0.02   | 38.42% | 86     |
| 4    | sma             | -8.00%       | -4.24% | -0.12  | 34.23% | 26     |
```

Note what the simulation honestly shows: in this bull-heavy synthetic market
**buy-and-hold wins on raw return**, but **mean-reversion delivers the best
risk-adjusted return** (Sharpe 0.78 vs 0.54) with **far lower drawdown** — while
the trend strategies *lose money after costs*. That last point is the most
important lesson in retail algo trading, and the simulator reproduces it.

---

## Architecture

One event loop, consumed by both backtest and paper trading. Per bar:

```
   ┌─────────────┐   next-bar-open fills    ┌───────────┐
   │ DataSource  │ ───────────────────────► │  Broker   │  slippage + commission
   │ (synthetic/ │                          │ (paper)   │
   │  csv/yf)    │        ┌───────────┐     └─────┬─────┘
   └──────┬──────┘        │ Strategy  │ targets   │ fills
          │ bar           │ (weights) │           ▼
          ▼               └─────┬─────┘     ┌───────────┐
   1. execute queued orders     │ signals   │ Portfolio │ cash + avg-cost positions
   2. update history + marks    ▼           └───────────┘
   3. record equity      ┌───────────┐            ▲
   4. risk kill switch   │   Risk    │ caps,      │ equity
   5. strategy decides   │  Manager  │ kill switch│
   6. risk adjusts       └─────┬─────┘            │
   7. sizer → orders ──────────┴──── queued for next bar's open
```

| Module | Responsibility |
| --- | --- |
| `types` | Bars, orders, fills, positions, signals, trades (small dataclasses) |
| `config` | All tunables + the **paper-only guard** (`assert_paper_only`) |
| `data/` | `DataSource` ABC; `synthetic` (deterministic GBM+regimes), `csv`, optional read-only `yfinance` |
| `strategies/` | `buy_and_hold`, `sma` crossover, `momentum`, `mean_reversion` — emit **target weights**, never touch cash |
| `portfolio` | Cash + average-cost position accounting (cash-conservation invariant) |
| `broker` | `PaperBroker` — simulated fills with slippage + commission |
| `risk` | `RiskManager` (exposure caps, drawdown kill switch) + `PositionSizer` (weights → orders, budget, no-trade band) |
| `engine` | The event loop that ties it together; produces a `RunResult` |
| `metrics` | Sharpe / Sortino / Calmar / max-DD / CAGR / profit factor (formulas done right) |
| `reporting` | Markdown report + ASCII equity curve + optional PNG |
| `cli` | `demo`, `backtest`, `paper`, `list-strategies` |

Design and research write-ups live in [`docs/`](docs/) — produced by a research +
design agent team and the source for the decisions above:
[`docs/research/`](docs/research/) and [`docs/design/architecture.md`](docs/design/architecture.md).

---

## What makes the simulation *honest* (and not a toy)

These are the documented backtest traps the engine is built to avoid:

- **No look-ahead.** Strategies see history only up to the current bar; orders fill
  on the **next** bar's open. Enforced by construction and tested
  (`tests/test_engine.py::TestNoLookAhead`).
- **Costs are modelled.** Slippage (buys fill above, sells below) and commission are
  on by default and budgeted so a long-only account never borrows; slippage is
  always adverse and commissions are fully accounted (`tests/test_invariants.py`).
- **A real benchmark.** Every active strategy is reported against true buy-and-hold —
  the baseline most strategies fail to beat after costs.
- **Deterministic & pinned.** Seeded data + a pure-stdlib engine make results
  reproducible to the cent; `tests/test_backtest_golden.py` regression-pins them.
- **Risk is separate and tested.** Sizing, exposure caps, and the drawdown kill
  switch live outside the strategies so every strategy inherits the same discipline.

Still missing (deliberately, and noted so as not to mislead): survivorship-bias-free
point-in-time data, intraday/partial fills, and market-impact for large orders.
(Walk-forward parameter validation *is* implemented — see `trade_bot.lab`.) See
[`docs/design/test-plan.md`](docs/design/test-plan.md).

---

## The research lab (v0.2) — many bots, many markets, one fair fight

`trade_bot.lab` turns the simulator into a research platform: it runs *many versions
of the bot* across *many different markets* and ranks them fairly, out-of-sample.

```bash
python -m trade_bot lab --no-rl      # classical bake-off (no torch needed)
python -m trade_bot lab              # + deep-RL agents (PPO, DQN)
python scripts/run_lab.py            # the full run -> docs/lab/
```

- **Markets** (`lab/markets.py`) — synthetic "moods" with genuinely different
  dynamics (GBM trend, Ornstein-Uhlenbeck mean-reversion, Markov regime-switch,
  jump-diffusion crashes, GARCH-like vol clustering) **plus cached real data**
  (SPY/QQQ/AAPL/MSFT/JPM/XOM + BTC/ETH, read-only yfinance).
- **Fair evaluation** (`lab/walkforward.py`, `evaluation.py`, `tournament.py`) —
  tune/train on a *train* window, score only on a held-out *test* window, rank by
  **excess over buy-and-hold** and by *robustness across markets*.
- **Methods** — grid/random search (`search.py`), a genetic algorithm
  (`evolution.py`), and **deep RL** (`env.py` + `agents/dqn.py`, `agents/ppo.py`):
  a gym-style env with the differential-Sharpe reward, trained in PyTorch, whose
  policy is wrapped as a normal `Strategy` (`rl_strategy.py`) and run through the
  **same engine** as everyone else — so RL competes on a level field.

**What it found** ([`docs/lab/FINDINGS.md`](docs/lab/FINDINGS.md), v2 over 64 markets,
statistics-audited) — three honest results: (1) **tuning is overfitting, proven with the
deflated Sharpe** — every tuned/evolved method has a great in-sample Sharpe (PSR ≈ 0.6) but
a **Deflated Sharpe ≈ 0.01–0.06** once you discount for the configs searched; (2) a
*pre-registered* trend follower is **statistically-significant crash insurance** — it beat
buy-and-hold in **75% of falling markets (+22.6% avg, p = 0.02)** but **0% of rising ones**;
(3) this session's RL fixes paid off — **continuous-action PPO posts the best mean Sharpe of
any method (0.38, edging buy-and-hold's 0.32)**, though it still doesn't beat holding on raw
return. The bot's edge, where real, is *losing less in bad markets* — not making more in
general.

Design + research write-ups: [`docs/design/lab-design.md`](docs/design/lab-design.md),
[`docs/research/rl-research-brief.md`](docs/research/rl-research-brief.md).

## Using real (read-only) market data

```bash
uv pip install -p .venv -e ".[data]"          # adds yfinance
.venv/bin/python -m trade_bot backtest --strategy momentum \
    --source yfinance --symbols AAPL MSFT SPY --start 2018-01-01
```

`yfinance` is the **only** module that touches the network, and it only *reads*
public historical prices. It never authenticates and never trades. Cache it to CSV
for reproducible offline runs.

---

## Tests

```bash
.venv/bin/python -m pytest            # ~239 tests, hermetic, no network
.venv/bin/python -m pytest --cov=trade_bot --cov-report=term-missing
```

Covered: type validation, cash-conservation (incl. a randomized property test),
average-cost accounting through zero-crossings, slippage/commission models, risk
caps + kill switch, sizing budget (no negative cash), data determinism, every
strategy's decision logic, no-look-ahead, metric formulas, reporting, the CLI,
whole-run invariants, the paper-only guard, and golden regression values.

---

## License

MIT. Educational software. **Not financial advice. Not a live trading system.**
