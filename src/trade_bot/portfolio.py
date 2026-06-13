"""The portfolio / account: cash, positions, and average-cost P&L accounting.

This is the financial source of truth for the simulator. It is intentionally
small and heavily invariant-tested:

* **Cash conservation** — every ``apply_fill`` changes cash by exactly
  ``fill.cash_delta`` (the signed notional minus commission), never anything else.
* **Average-cost accounting** — adding to a position blends the average price;
  reducing it realises P&L on the closed shares at the stored average; crossing
  through zero realises the old side and opens the new side at the fill price.
* **No look-ahead** — the portfolio only ever sees prices that are handed to it.
"""

from __future__ import annotations

from datetime import datetime

from .types import Fill, Position, Side, Trade


class Portfolio:
    def __init__(self, starting_cash: float) -> None:
        if starting_cash < 0:
            raise ValueError("starting_cash must be non-negative")
        self.starting_cash: float = float(starting_cash)
        self.cash: float = float(starting_cash)
        self.positions: dict[str, Position] = {}
        self.realized_pnl: float = 0.0
        self.total_commission: float = 0.0
        self.trades: list[Trade] = []
        self.fills: list[Fill] = []
        self._entry_ts: dict[str, datetime | None] = {}

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def position(self, symbol: str) -> Position:
        return self.positions.get(symbol, Position(symbol))

    def quantity(self, symbol: str) -> float:
        return self.position(symbol).quantity

    def holdings_value(self, prices: dict[str, float]) -> float:
        """Mark-to-market value of all open positions."""
        total = 0.0
        for sym, pos in self.positions.items():
            if pos.is_flat:
                continue
            if sym not in prices:
                raise KeyError(f"No price supplied for held symbol {sym!r}")
            total += pos.market_value(prices[sym])
        return total

    def equity(self, prices: dict[str, float]) -> float:
        """Total account value = cash + mark-to-market holdings."""
        return self.cash + self.holdings_value(prices)

    def unrealized_pnl(self, prices: dict[str, float]) -> float:
        return sum(
            pos.unrealized_pnl(prices[pos.symbol])
            for pos in self.positions.values()
            if not pos.is_flat
        )

    def gross_exposure(self, prices: dict[str, float]) -> float:
        eq = self.equity(prices)
        if eq <= 0:
            return 0.0
        gross = sum(
            abs(pos.market_value(prices[pos.symbol]))
            for pos in self.positions.values()
            if not pos.is_flat
        )
        return gross / eq

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def apply_fill(self, fill: Fill) -> list[Trade]:
        """Apply a fill, updating cash and positions; return any realised trades.

        Returns the (possibly empty) list of :class:`Trade` records produced when
        this fill *reduces* or *flips* an existing position.
        """
        pos = self.positions.setdefault(fill.symbol, Position(fill.symbol))
        self.fills.append(fill)

        # --- cash: the single source of monetary truth --------------------
        self.cash += fill.cash_delta
        self.total_commission += fill.commission

        old_qty = pos.quantity
        old_avg = pos.avg_price
        signed = fill.signed_quantity  # +shares for BUY, -shares for SELL
        new_qty = old_qty + signed

        realized: list[Trade] = []

        opening_from_flat = abs(old_qty) < 1e-12
        same_direction = (old_qty > 0 and signed > 0) or (old_qty < 0 and signed < 0)

        if opening_from_flat:
            pos.avg_price = fill.price
            self._entry_ts[fill.symbol] = fill.timestamp
        elif same_direction:
            # Adding to an existing position: blend the average entry price.
            pos.avg_price = (old_qty * old_avg + signed * fill.price) / new_qty
        else:
            # Opposite direction: we are closing some/all of the old position.
            direction = 1 if old_qty > 0 else -1
            closing_qty = min(abs(signed), abs(old_qty))
            pnl = direction * (fill.price - old_avg) * closing_qty
            comm_share = fill.commission * (closing_qty / fill.quantity)
            self.realized_pnl += pnl
            realized.append(
                Trade(
                    symbol=fill.symbol,
                    quantity=closing_qty,
                    entry_price=old_avg,
                    exit_price=fill.price,
                    direction=direction,
                    pnl=pnl - comm_share,
                    entry_ts=self._entry_ts.get(fill.symbol),
                    exit_ts=fill.timestamp,
                    commission=comm_share,
                )
            )
            if abs(signed) > abs(old_qty) + 1e-12:
                # Crossed through zero: the remainder opens a new position.
                pos.avg_price = fill.price
                self._entry_ts[fill.symbol] = fill.timestamp
            elif abs(new_qty) < 1e-12:
                pos.avg_price = 0.0
                self._entry_ts[fill.symbol] = None
            # else: partial close, avg_price unchanged.

        pos.quantity = 0.0 if abs(new_qty) < 1e-12 else new_qty
        self.trades.extend(realized)
        return realized

    def snapshot(self, prices: dict[str, float]) -> dict:
        """A plain-dict view for logging/reporting (no behaviour)."""
        return {
            "cash": self.cash,
            "equity": self.equity(prices),
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl(prices),
            "positions": {
                sym: {"qty": p.quantity, "avg": p.avg_price, "price": prices.get(sym)}
                for sym, p in self.positions.items()
                if not p.is_flat
            },
        }
