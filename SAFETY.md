# SAFETY — this bot is paper-only

## The one-sentence guarantee

**`trade_bot` simulates trading with fake money. It cannot place a real order,
because no code to do so exists in this repository.**

## What that means concretely

1. **No broker integration.** There is no module that connects to Alpaca,
   Interactive Brokers, Robinhood, a crypto exchange, or any order-submission API.
   The "broker" in this project — `trade_bot.broker.PaperBroker` — is a pure
   function that prices a simulated fill against a historical bar. It has no
   network access and no credentials.

2. **No credentials, ever.** The project reads no API keys, secrets, or `.env`
   files. The only network-capable module, `data/yfinance_source.py`, performs
   **read-only** downloads of public historical prices and is excluded from the
   default test run. It cannot trade.

3. **A code-level tripwire.** `trade_bot.config` defines:
   ```python
   PAPER_ONLY = True
   LIVE_TRADING_ENABLED = False
   ```
   and `assert_paper_only()`, which raises `LiveTradingForbidden` if either is ever
   flipped. The CLI (`cli.main`) and the paper trader (`PaperTrader.__init__`) call
   it on entry. These are guarded by tests (`tests/test_safety.py`). The guard is a
   tripwire, not a feature switch: flipping the constant does **not** enable live
   trading — there is nothing to enable — it just makes the bot refuse to run.

## Profit here is not profit there

A good backtest result is **not** evidence you would make money live. This
simulator deliberately models the costs that destroy most retail strategies
(slippage, commission, the next-bar-open fill rule) and reports every strategy
against true buy-and-hold — and *still* the trend strategies in the demo lose
money after costs. Even so, simulated results omit real-world frictions:

- **Survivorship bias** — synthetic and yfinance data don't include delisted names.
- **Market impact** — your real orders move the price; the sim assumes they don't.
- **Liquidity / partial fills / halts / gaps** — modelled crudely or not at all.
- **Overfitting** — tuning a strategy until the backtest looks good is the single
  easiest way to lose money live. The demo numbers are an illustration, not an edge.
- **Regime change** — the future is not a resample of the past.

Treat any positive number in this repo as "the plumbing works," not "this prints
money."

## If you ever wanted to go live (you should not, lightly)

Going live is a deliberate, high-stakes engineering project that is **out of scope**
for this repository and intentionally not implemented. It would require, at minimum:
a real broker integration with credentials handled securely; a separate, audited
order-management and reconciliation layer; pre-trade risk checks wired to real
buying power; extensive paper-trading on *live* data first; small real size; and an
explicit, reviewed removal of the `assert_paper_only` guard. None of that exists
here, by design.

Per this workspace's standing rules, this project stays paper-only unless its owner
explicitly decides otherwise — and even then, never by editing a constant.

## TL;DR

Run it, learn from it, break it, study the reports. It will never spend your money.
A detailed threat-model-style writeup is in
[`docs/design/safety-model.md`](docs/design/safety-model.md).
