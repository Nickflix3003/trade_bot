"""Paper trading: the same engine, driven bar-by-bar with live-style logging.

A "paper" session is mechanically identical to a backtest — same engine, same
strategy, same accounting — it just narrates each fill and the running equity as
it goes, optionally pacing itself to feel live. There is **no live broker**: the
data source can be synthetic, cached CSV, or read-only yfinance history. Nothing
here can place a real order.
"""

from __future__ import annotations

import time

from .config import Config, assert_paper_only
from .data.base import DataSource
from .engine import Engine, RunResult
from .strategies.base import Strategy


def _format_event(event: dict) -> str | None:
    etype = event["type"]
    ts = event.get("ts")
    day = ts.date() if ts is not None else "?"
    if etype == "fill":
        f = event["fill"]
        return (
            f"{day}  {f.side.value.upper():4s} {f.quantity:>8.2f} {f.symbol:<6s} "
            f"@ {f.price:>10.2f}  (comm {f.commission:.2f})"
        )
    if etype == "halt":
        return f"{day}  🛑 RISK HALT — {event['reason']}"
    if etype == "order_expired":
        o = event["order"]
        return f"{day}  ⚠️  order expired (no bar): {o.side.value} {o.symbol}"
    return None


class PaperTrader:
    def __init__(
        self,
        data_source: DataSource,
        strategy: Strategy,
        config: Config | None = None,
        *,
        verbose: bool = True,
        delay: float = 0.0,
    ) -> None:
        assert_paper_only()
        self.config = config or Config()
        self.data_source = data_source
        self.strategy = strategy
        self.verbose = verbose
        self.delay = delay
        self._last_equity_log = 0

    def _on_event(self, event: dict) -> None:
        line = _format_event(event)
        if line and self.verbose:
            print("  " + line)
        if event["type"] == "bar" and self.verbose:
            # periodic equity heartbeat (every ~21 bars / ~monthly)
            self._last_equity_log += 1
            if self._last_equity_log % 21 == 0:
                print(
                    f"  {event['ts'].date()}  ── equity {event['equity']:,.2f}  "
                    f"cash {event['cash']:,.2f}  dd {event['drawdown'] * 100:.1f}%"
                )
        if self.delay > 0:
            time.sleep(self.delay)

    def run(self) -> RunResult:
        if self.verbose:
            print(
                f"\n▶ PAPER TRADING (fake money) — strategy={self.strategy.name} "
                f"source={self.data_source.name} starting_cash="
                f"${self.config.starting_cash:,.0f}\n"
            )
        engine = Engine(self.data_source, self.strategy, self.config, on_event=self._on_event)
        result = engine.run()
        if self.verbose:
            print(
                f"\n■ Done. Final equity ${result.final_equity:,.2f} "
                f"({result.metrics.total_return * 100:+.2f}%), "
                f"{result.metrics.num_trades} trades, "
                f"Sharpe {result.metrics.sharpe:.2f}.\n"
            )
        return result


def run_paper(
    data_source: DataSource,
    strategy: Strategy,
    config: Config | None = None,
    *,
    verbose: bool = True,
    delay: float = 0.0,
) -> RunResult:
    return PaperTrader(data_source, strategy, config, verbose=verbose, delay=delay).run()
