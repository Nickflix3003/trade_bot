"""Core value types: bars, orders, fills, positions, signals, trades.

These are deliberately small, mostly-immutable dataclasses. They carry no
behaviour beyond simple, well-tested arithmetic so they are easy to reason about
and assert on in tests.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from datetime import datetime


class Side(enum.Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        """+1 for BUY, -1 for SELL — the sign applied to share quantity."""
        return 1 if self is Side.BUY else -1


class OrderType(enum.Enum):
    MARKET = "market"


@dataclass(frozen=True)
class Bar:
    """One OHLCV bar for a single symbol at a single timestamp."""

    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        # Reject non-finite prices first: NaN compares False to everything, so an
        # unguarded NaN bar would silently pass every check below and then corrupt
        # the whole run (NaN equity -> wrong/0.0 metrics, or an int(NaN) crash).
        if not all(math.isfinite(v) for v in (self.open, self.high, self.low, self.close)):
            raise ValueError(
                f"Non-finite price in bar for {self.symbol} @ {self.timestamp}: "
                f"O={self.open} H={self.high} L={self.low} C={self.close}"
            )
        hi = max(self.open, self.close, self.high)
        lo = min(self.open, self.close, self.low)
        # OHLC sanity: high must be the top, low the bottom.
        if self.high < hi - 1e-9 or self.low > lo + 1e-9:
            raise ValueError(
                f"Inconsistent OHLC for {self.symbol} @ {self.timestamp}: "
                f"O={self.open} H={self.high} L={self.low} C={self.close}"
            )
        if min(self.open, self.high, self.low, self.close) < 0:
            raise ValueError(f"Negative price in bar for {self.symbol} @ {self.timestamp}")


# A synchronized snapshot of the market at one timestamp: symbol -> Bar.
MarketSlice = dict[str, Bar]


@dataclass
class Order:
    """An instruction to trade, created on bar *t*, executed on bar *t+1*'s open."""

    symbol: str
    side: Side
    quantity: float  # always positive; direction is in ``side``
    type: OrderType = OrderType.MARKET
    created_ts: datetime | None = None
    id: int = 0

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"Order quantity must be positive, got {self.quantity}")


@dataclass(frozen=True)
class Fill:
    """The realised execution of an order."""

    order_id: int
    symbol: str
    side: Side
    quantity: float
    price: float  # execution price *including* slippage
    commission: float
    timestamp: datetime

    @property
    def notional(self) -> float:
        """Gross traded value (always positive)."""
        return self.price * self.quantity

    @property
    def signed_quantity(self) -> float:
        return self.side.sign * self.quantity

    @property
    def cash_delta(self) -> float:
        """Change in cash from this fill (negative for buys)."""
        return -self.side.sign * self.notional - self.commission


@dataclass
class Position:
    """A holding in one symbol, using average-cost accounting.

    ``quantity`` is signed: positive = long, negative = short, zero = flat.
    ``avg_price`` is the average entry price of the *current* open quantity.
    """

    symbol: str
    quantity: float = 0.0
    avg_price: float = 0.0

    @property
    def is_flat(self) -> bool:
        return abs(self.quantity) < 1e-12

    @property
    def is_long(self) -> bool:
        return self.quantity > 1e-12

    @property
    def is_short(self) -> bool:
        return self.quantity < -1e-12

    def market_value(self, price: float) -> float:
        return self.quantity * price

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.avg_price) * self.quantity


@dataclass(frozen=True)
class Signal:
    """A strategy's *desired* target weight for a symbol.

    ``target_weight`` is the fraction of equity to hold in this symbol: 1.0 means
    "put 100% of equity here", 0.0 means flat, negative means short (only honoured
    when ``Config.allow_short`` is set). The special value ``None`` means **hold**:
    "leave the current position alone, do not rebalance" — this is what makes a
    true buy-and-hold possible. The engine diffs targets against current holdings
    and the sizer turns the diff into orders, so strategies never compute share
    counts or touch cash directly.
    """

    symbol: str
    target_weight: float | None
    reason: str = ""  # optional human-readable note for logs


@dataclass
class Trade:
    """A realised round-trip (or partial close), recorded when a position is reduced."""

    symbol: str
    quantity: float  # shares closed (positive)
    entry_price: float
    exit_price: float
    direction: int  # +1 if the closed position was long, -1 if short
    pnl: float
    entry_ts: datetime | None = None
    exit_ts: datetime | None = None
    commission: float = 0.0

    @property
    def return_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        return self.direction * (self.exit_price - self.entry_price) / self.entry_price

    @property
    def is_win(self) -> bool:
        return self.pnl > 0
