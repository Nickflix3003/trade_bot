"""The event-driven engine — one loop, shared by backtest and paper trading.

The ordering inside each bar is the whole ballgame for realism:

1. **Execute** orders queued on the *previous* bar against *this* bar's open.
   (Decisions never act on the same bar they were made — no look-ahead.)
2. **Append** this bar to history and refresh marks.
3. **Mark-to-market** equity at this bar's close and record it.
4. **Risk** observes equity (drawdown kill switch).
5. **Strategy** sees history up to and including this bar and emits target weights.
6. **Risk** adjusts the targets; the **sizer** turns them into orders.
7. Those orders are **queued** for the next bar's open. Repeat.

Because a backtest and a live paper session only differ in their
:class:`~trade_bot.data.DataSource`, identical code produces identical decisions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from .broker import PaperBroker
from .config import Config, assert_paper_only
from .data.base import DataSource
from .metrics import Metrics, compute_metrics
from .portfolio import Portfolio
from .risk import PositionSizer, RiskManager
from .strategies.base import Strategy, StrategyContext
from .types import Bar, Fill, Trade

EventHook = Callable[[dict], None]


@dataclass
class RunResult:
    """Everything produced by a single engine run."""

    strategy_name: str
    data_source_name: str
    config: Config
    equity_curve: list[tuple[datetime, float]]
    trades: list[Trade]
    fills: list[Fill]
    metrics: Metrics
    portfolio: Portfolio
    halted: bool = False
    halt_reason: str | None = None
    final_prices: dict[str, float] = field(default_factory=dict)

    @property
    def starting_equity(self) -> float:
        return self.config.starting_cash

    @property
    def final_equity(self) -> float:
        return self.equity_curve[-1][1] if self.equity_curve else self.config.starting_cash

    def equity_values(self) -> list[float]:
        return [e for _, e in self.equity_curve]

    def dates(self) -> list[datetime]:
        return [d for d, _ in self.equity_curve]


class Engine:
    def __init__(
        self,
        data_source: DataSource,
        strategy: Strategy,
        config: Config | None = None,
        *,
        broker: PaperBroker | None = None,
        risk_manager: RiskManager | None = None,
        sizer: PositionSizer | None = None,
        portfolio: Portfolio | None = None,
        on_event: EventHook | None = None,
    ) -> None:
        # Every engine run — CLI, library, backtest, or paper — passes the
        # paper-only tripwire here, so the guard cannot be bypassed by calling the
        # engine directly. And execution is hard-restricted to a PaperBroker: there
        # is no seam through which a live venue could be injected unnoticed.
        assert_paper_only()
        self.config = config or Config()
        self.data_source = data_source
        self.strategy = strategy
        self.broker = broker or PaperBroker(self.config)
        if not isinstance(self.broker, PaperBroker):
            raise TypeError(
                "Engine only executes through a PaperBroker (paper-only). "
                f"Refusing broker of type {type(self.broker).__name__}."
            )
        self.risk = risk_manager or RiskManager(self.config)
        self.sizer = sizer or PositionSizer(self.config)
        self.portfolio = portfolio or Portfolio(self.config.starting_cash)
        self.on_event = on_event

    def _emit(self, event: dict) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def run(self) -> RunResult:
        self.strategy.reset()
        history: dict[str, list[Bar]] = {}
        last_prices: dict[str, float] = {}
        pending: list = []  # orders queued for the next bar's open
        equity_curve: list[tuple[datetime, float]] = []
        order_id = 0
        saw_data = False

        for market_slice in self.data_source.stream():
            if not market_slice:
                continue
            saw_data = True
            ts: datetime = next(iter(market_slice.values())).timestamp

            # 1. Execute orders queued on the previous bar at THIS bar's open.
            for order in pending:
                bar = market_slice.get(order.symbol)
                if bar is None:
                    self._emit({"type": "order_expired", "ts": ts, "order": order})
                    continue
                fill = self.broker.execute(order, bar)
                realized = self.portfolio.apply_fill(fill)
                self._emit({"type": "fill", "ts": ts, "fill": fill, "trades": realized})
            pending = []

            # 2 & 3. Update history and marks with this bar.
            for sym, bar in market_slice.items():
                history.setdefault(sym, []).append(bar)
                last_prices[sym] = bar.close

            # 4. Mark-to-market and record equity at this bar's close.
            equity = self.portfolio.equity(last_prices)
            equity_curve.append((ts, equity))

            # 5. Risk: drawdown kill switch.
            was_halted = self.risk.halted
            self.risk.observe(equity)
            if self.risk.halted and not was_halted:
                self._emit({"type": "halt", "ts": ts, "reason": self.risk.halt_reason})

            # 6. Strategy decision on history up to and including this bar.
            ctx = StrategyContext(ts, market_slice, history)
            signals = self.strategy.on_bar(ctx)
            targets = {sig.symbol: sig.target_weight for sig in signals}

            # 7. Risk adjustment + sizing.
            targets = self.risk.adjust(targets)
            new_orders = self.sizer.orders_for(targets, self.portfolio, last_prices)
            for order in new_orders:
                order_id += 1
                order.id = order_id
                order.created_ts = ts
            pending = new_orders

            self._emit(
                {
                    "type": "bar",
                    "ts": ts,
                    "equity": equity,
                    "drawdown": self.risk.current_drawdown,
                    "cash": self.portfolio.cash,
                    "targets": targets,
                    "queued_orders": len(new_orders),
                }
            )

        if not saw_data:
            raise ValueError("data source produced no bars")

        metrics = compute_metrics(
            equity_curve,
            self.portfolio.trades,
            periods_per_year=self.config.periods_per_year,
            risk_free_rate=self.config.risk_free_rate,
        )
        return RunResult(
            strategy_name=self.strategy.name,
            data_source_name=self.data_source.name,
            config=self.config,
            equity_curve=equity_curve,
            trades=list(self.portfolio.trades),
            fills=list(self.portfolio.fills),
            metrics=metrics,
            portfolio=self.portfolio,
            halted=self.risk.halted,
            halt_reason=self.risk.halt_reason,
            final_prices=dict(last_prices),
        )
