"""PaperBroker — a deterministic simulated execution venue (fake money only).

The broker is *pure*: given an order and the bar it should execute against, it
returns a :class:`Fill`. It never touches a portfolio or the network. Realism
comes from two conservative, configurable frictions:

* **Slippage** — buys fill *above* and sells fill *below* the reference price by
  ``slippage_bps``. This models the bid/ask spread and market impact, and is the
  single most important defence against a backtest that flatters itself.
* **Commission** — a per-share + per-notional + per-order-floor model that covers
  both classic ($/share) and modern (commission-free, spread-only) brokers.

Orders are always executed against the **next** bar's open relative to the bar on
which the strategy made its decision — that scheduling lives in the engine, which
is what prevents look-ahead. The broker just prices whatever bar it is handed.
"""

from __future__ import annotations

from .config import Config
from .types import Bar, Fill, Order, Side


class PaperBroker:
    def __init__(self, config: Config) -> None:
        self.config = config

    def fill_price(self, side: Side, reference_price: float) -> float:
        """Reference price adjusted adversely by slippage."""
        slip = self.config.slippage_bps / 10_000.0
        if side is Side.BUY:
            return reference_price * (1.0 + slip)
        return reference_price * (1.0 - slip)

    def commission(self, quantity: float, price: float) -> float:
        c = self.config
        comm = c.commission_per_share * quantity + (c.commission_bps / 10_000.0) * (price * quantity)
        return max(c.commission_min, comm)

    def execute(self, order: Order, exec_bar: Bar) -> Fill:
        """Execute ``order`` against ``exec_bar`` (its open is the reference price)."""
        if order.symbol != exec_bar.symbol:
            raise ValueError(
                f"Order/bar symbol mismatch: {order.symbol!r} vs {exec_bar.symbol!r}"
            )
        price = self.fill_price(order.side, exec_bar.open)
        commission = self.commission(order.quantity, price)
        return Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=price,
            commission=commission,
            timestamp=exec_bar.timestamp,
        )
