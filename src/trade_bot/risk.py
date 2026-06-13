"""Risk management and position sizing.

Two collaborators sit between a strategy's *intent* (target weights) and the
orders the engine actually queues:

* :class:`RiskManager` enforces portfolio-level limits — per-symbol weight caps,
  a gross-exposure cap (no accidental leverage), a long-only gate, and a
  max-drawdown **kill switch** that flattens everything and halts trading for the
  rest of the run once breached.
* :class:`PositionSizer` turns adjusted target weights into concrete share orders,
  diffing against current holdings and refusing to spend cash the account does not
  have (so a long-only account can never go to negative cash / implicit margin).

Keeping this logic out of the strategies means every strategy automatically
inherits the same, separately-tested risk discipline.
"""

from __future__ import annotations

import math

from .config import Config
from .portfolio import Portfolio
from .types import Order, Side


class RiskManager:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.peak_equity: float = config.starting_cash
        self.current_drawdown: float = 0.0
        self.halted: bool = False
        self.halt_reason: str | None = None

    def observe(self, equity: float) -> float:
        """Update peak equity / drawdown; trip the kill switch if breached."""
        if equity > self.peak_equity:
            self.peak_equity = equity
        self.current_drawdown = (
            0.0 if self.peak_equity <= 0 else 1.0 - equity / self.peak_equity
        )
        stop = self.config.max_drawdown_stop
        if stop is not None and not self.halted and self.current_drawdown >= stop:
            self.halted = True
            self.halt_reason = (
                f"max-drawdown kill switch: drawdown {self.current_drawdown:.1%} "
                f">= limit {stop:.1%}"
            )
        return self.current_drawdown

    def _exposure_scale(self) -> float:
        """Tiered drawdown governor: 1.0 until ``drawdown_taper_start``, then linearly
        down to 0.0 at ``max_drawdown_stop`` (the hard halt). No taper configured -> 1.0."""
        c = self.config
        start = c.drawdown_taper_start
        stop = c.max_drawdown_stop
        if start is None or stop is None or stop <= start:
            return 1.0
        dd = self.current_drawdown
        if dd <= start:
            return 1.0
        if dd >= stop:
            return 0.0
        return 1.0 - (dd - start) / (stop - start)

    def adjust(self, targets: dict[str, float | None]) -> dict[str, float | None]:
        """Apply leverage scaling, long-only gating, and exposure caps.

        ``None`` targets mean "hold, do not rebalance" and pass through untouched
        (and are excluded from the gross-exposure calculation). If the kill switch
        has tripped, every target is forced flat (0.0) to liquidate.

        Known limitation: the gross-exposure cap here only sees the strategy's
        *numeric* targets this bar. A position left as ``None`` (hold) is not folded
        into the gross calculation, so a strategy that holds some symbols via ``None``
        while adding new numeric targets could exceed ``max_gross_exposure`` in the
        realized book. None of the bundled strategies do this (they emit either all
        numeric weights or all ``None``), but a custom strategy mixing the two should
        resolve holds to explicit weights to stay capped.
        """
        if self.halted:
            return {sym: 0.0 for sym in targets}

        c = self.config
        taper = self._exposure_scale()
        adjusted: dict[str, float | None] = {}
        for sym, w in targets.items():
            if w is None:
                adjusted[sym] = None
                continue
            w = w * c.target_leverage * taper
            if not c.allow_short and w < 0:
                w = 0.0
            # per-symbol magnitude cap
            cap = c.max_position_weight
            if w > cap:
                w = cap
            elif w < -cap:
                w = -cap
            adjusted[sym] = w

        gross = sum(abs(w) for w in adjusted.values() if w is not None)
        if gross > c.max_gross_exposure and gross > 0:
            scale = c.max_gross_exposure / gross
            adjusted = {
                sym: (w * scale if w is not None else None) for sym, w in adjusted.items()
            }
        return adjusted


class PositionSizer:
    def __init__(self, config: Config) -> None:
        self.config = config

    def _round_shares(self, qty: float) -> float:
        if not math.isfinite(qty):
            return 0.0  # never let a NaN/inf price produce an order (or crash int())
        if self.config.allow_fractional:
            return qty
        # round toward zero so we never size *up* past a budget
        return float(int(qty))

    def _est_commission(self, qty: float, price: float) -> float:
        """Mirror PaperBroker.commission so the budget reserves enough for fees."""
        c = self.config
        comm = c.commission_per_share * qty + (c.commission_bps / 10_000.0) * (price * qty)
        return max(c.commission_min, comm)

    def orders_for(
        self,
        targets: dict[str, float | None],
        portfolio: Portfolio,
        prices: dict[str, float],
    ) -> list[Order]:
        """Diff target weights against current holdings into a list of orders.

        Semantics per symbol:

        * ``targets[sym] is None`` -> **hold** (never trade this symbol).
        * ``sym`` present with a number -> rebalance toward that weight.
        * a held symbol *absent* from ``targets`` -> treat as 0 (flatten the stray).

        Trades smaller than ``max(min_trade_notional, rebalance_band * equity)`` are
        skipped, so steady positions don't churn on daily price drift.
        """
        equity = portfolio.equity(prices)
        if not math.isfinite(equity) or equity <= 0:
            return []

        c = self.config
        slip = c.slippage_bps / 10_000.0
        threshold = max(c.min_trade_notional, c.rebalance_band * equity)

        held = {s for s, p in portfolio.positions.items() if not p.is_flat}
        symbols = set(targets) | held
        deltas: dict[str, float] = {}
        for sym in symbols:
            if sym in targets and targets[sym] is None:
                continue  # explicit hold
            price = prices.get(sym)
            if price is None or not math.isfinite(price) or price <= 0:
                continue
            target_w = targets.get(sym)
            if target_w is None:  # absent entirely -> flatten the stray holding
                target_w = 0.0
            desired_qty = self._round_shares(target_w * equity / price)
            delta = desired_qty - portfolio.quantity(sym)
            # Exits (target ~0 on a held position) bypass the band so we always close.
            # Use a tolerance (matching Position.is_flat's 1e-12) so a strategy emitting
            # a tiny FP residual like 1e-16 instead of exactly 0.0 still exits.
            is_exit = abs(target_w) < 1e-9 and not portfolio.position(sym).is_flat
            floor = c.min_trade_notional if is_exit else threshold
            if abs(delta) * price < floor:
                continue
            deltas[sym] = delta

        # Budget check: buys may not exceed cash freed by sells (+ existing cash),
        # so a long-only account never borrows. Commission is charged on TOP of the
        # slipped notional, so it must be budgeted too — otherwise a ~100%-invested
        # target plus commission pushes cash negative. Scale buys down if needed.
        if not c.allow_short:
            # Budget uses the current close as the price reference; the broker fills at
            # the next bar's open, so this is an estimate (overnight gaps can move the
            # actual fill) — bounded and tested in test_invariants.
            sell_proceeds = sum(
                -d * prices[s] * (1 - slip) - self._est_commission(-d, prices[s] * (1 - slip))
                for s, d in deltas.items()
                if d < 0
            )
            buy_cost = sum(
                d * prices[s] * (1 + slip) + self._est_commission(d, prices[s] * (1 + slip))
                for s, d in deltas.items()
                if d > 0
            )
            available = portfolio.cash + sell_proceeds
            if buy_cost > available > 0:
                scale = available / buy_cost
                for s in list(deltas):
                    if deltas[s] > 0:
                        deltas[s] = self._round_shares(deltas[s] * scale)
            elif buy_cost > 0 and available <= 0:
                for s in list(deltas):
                    if deltas[s] > 0:
                        deltas[s] = 0.0

        orders: list[Order] = []
        # Sells first (free up cash), then buys — mirrors the budgeting above.
        for sym in sorted(deltas, key=lambda s: deltas[s]):
            delta = deltas[sym]
            if abs(delta) < 1e-12 or abs(delta) * prices[sym] < c.min_trade_notional:
                continue
            side = Side.BUY if delta > 0 else Side.SELL
            orders.append(Order(symbol=sym, side=side, quantity=abs(delta)))
        return orders
