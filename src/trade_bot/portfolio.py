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
        # NOTE: realized_pnl is GROSS of commission (price P&L only). Commissions are
        # tracked separately in ``total_commission``. Per-trade ``Trade.pnl`` is NET
        # of both entry- and exit-side commission. The whole-run closure is therefore
        #   equity == starting_cash + realized_pnl - total_commission + unrealized_pnl
        # and equivalently realized_pnl == sum(t.pnl) + sum(t.commission) over trades.
        self.realized_pnl: float = 0.0
        self.total_commission: float = 0.0
        self.trades: list[Trade] = []
        self.fills: list[Fill] = []
        self._entry_ts: dict[str, datetime | None] = {}
        # commission paid building the currently-open position, awaiting attribution
        # to the trade(s) that eventually close it.
        self._entry_commission: dict[str, float] = {}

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
        total = 0.0
        for pos in self.positions.values():
            if pos.is_flat:
                continue
            if pos.symbol not in prices:
                raise KeyError(f"No price supplied for held symbol {pos.symbol!r}")
            total += pos.unrealized_pnl(prices[pos.symbol])
        return total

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
            self._entry_commission[fill.symbol] = fill.commission
        elif same_direction:
            # Adding to an existing position: blend the average entry price and
            # accrue this fill's commission against the open position.
            pos.avg_price = (old_qty * old_avg + signed * fill.price) / new_qty
            self._entry_commission[fill.symbol] = (
                self._entry_commission.get(fill.symbol, 0.0) + fill.commission
            )
        else:
            # Opposite direction: we are closing some/all of the old position.
            direction = 1 if old_qty > 0 else -1
            closing_qty = min(abs(signed), abs(old_qty))
            pnl = direction * (fill.price - old_avg) * closing_qty
            # Commission attributed to this close = the prorated exit-side commission
            # PLUS the prorated entry-side commission paid to build the closed shares.
            comm_close = fill.commission * (closing_qty / fill.quantity)
            entry_comm_pool = self._entry_commission.get(fill.symbol, 0.0)
            closed_fraction = closing_qty / abs(old_qty)
            comm_entry = entry_comm_pool * closed_fraction
            self._entry_commission[fill.symbol] = entry_comm_pool - comm_entry
            total_comm = comm_close + comm_entry
            self.realized_pnl += pnl  # GROSS (price P&L); commission tracked separately
            realized.append(
                Trade(
                    symbol=fill.symbol,
                    quantity=closing_qty,
                    entry_price=old_avg,
                    exit_price=fill.price,
                    direction=direction,
                    pnl=pnl - total_comm,  # NET of entry + exit commission
                    entry_ts=self._entry_ts.get(fill.symbol),
                    exit_ts=fill.timestamp,
                    commission=total_comm,
                )
            )
            if abs(signed) > abs(old_qty) + 1e-12:
                # Crossed through zero: the remainder opens a new position; the
                # un-attributed part of this fill's commission becomes its entry cost.
                pos.avg_price = fill.price
                self._entry_ts[fill.symbol] = fill.timestamp
                self._entry_commission[fill.symbol] = fill.commission - comm_close
            elif abs(new_qty) < 1e-12:
                pos.avg_price = 0.0
                self._entry_ts[fill.symbol] = None
                self._entry_commission[fill.symbol] = 0.0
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
