"""Configuration and the PAPER-ONLY safety guarantees.

This module centralises every tunable knob for the simulator. It also encodes a
hard, code-level guarantee that the bot is **paper-only**: there is no live-order
path anywhere in this package, and the guard below exists to make any future
attempt to add one loud and deliberate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# PAPER-ONLY safety constants.
#
# These are module-level constants, not config fields, so they cannot be flipped
# by passing a different Config object around. The package contains NO function
# that submits an order to a real broker. ``assert_paper_only`` is called at the
# entry points purely as a tripwire/documentation: if someone later wires up a
# live broker, they must consciously remove this guard.
# --------------------------------------------------------------------------- #
PAPER_ONLY: bool = True
LIVE_TRADING_ENABLED: bool = False  # there is no code that reads this as True


class LiveTradingForbidden(RuntimeError):
    """Raised if any code path attempts real-money trading."""


def assert_paper_only() -> None:
    """Tripwire guarding the paper-only guarantee.

    Called by the CLI/runners. If the module constants are ever edited to enable
    live trading, this raises instead of silently letting real orders through.
    """
    if LIVE_TRADING_ENABLED or not PAPER_ONLY:
        raise LiveTradingForbidden(
            "trade_bot is paper-only. There is no live broker integration in this "
            "package. Re-enabling live trading is a deliberate act that requires "
            "removing this guard and building a real, credentialed, risk-reviewed "
            "execution layer. Backtest/paper profit is NOT real profit."
        )


@dataclass(frozen=True)
class Config:
    """All simulator parameters.

    Money is in account currency units (call it dollars). Everything here has a
    sensible default so ``Config()`` is a valid, realistic paper account.
    """

    # --- Account -----------------------------------------------------------
    starting_cash: float = 100_000.0
    allow_fractional: bool = False  # whole shares unless True
    allow_short: bool = False  # long-only by default

    # --- Execution / costs (PaperBroker) -----------------------------------
    # Fills happen at the NEXT bar's open (no look-ahead), then adjusted by
    # slippage. Costs are deliberately conservative so backtests don't lie.
    slippage_bps: float = 5.0  # 5 bps = 0.05% adverse price move per fill
    commission_per_share: float = 0.0  # most retail US equity is $0/share
    commission_bps: float = 0.0  # alternative %-of-notional commission
    commission_min: float = 0.0  # per-order floor
    min_trade_notional: float = 1.0  # ignore dust rebalances below this

    # --- Risk management ---------------------------------------------------
    max_gross_exposure: float = 1.0  # 1.0 = fully invested, no leverage
    max_position_weight: float = 1.0  # cap per symbol (fraction of equity)
    max_drawdown_stop: float | None = None  # e.g. 0.25 -> flatten at -25% DD
    # Tiered governor: when set (with max_drawdown_stop), exposure tapers linearly
    # from full at this drawdown to flat at max_drawdown_stop — a soft de-risking
    # before the hard kill switch, instead of trading full size right up to the halt.
    drawdown_taper_start: float | None = None  # e.g. 0.10
    target_leverage: float = 1.0  # scales strategy target weights
    # No-trade band: only rebalance an existing position when its weight drifts
    # from target by more than this fraction of equity. Prevents micro-churn from
    # daily mark-to-market drift (a documented overtrading pitfall). Entries/exits
    # always cross the band, so they are never suppressed. Set 0.0 for exact daily
    # rebalancing (used by some unit tests).
    rebalance_band: float = 0.05

    # --- Metrics / reporting ----------------------------------------------
    periods_per_year: int = 252  # daily bars
    risk_free_rate: float = 0.0  # annualised, for Sharpe/Sortino

    # Reproducibility is owned by the data sources (each takes its own ``seed``);
    # the engine itself is deterministic, so Config carries no seed.

    # free-form extras for strategies/data sources
    extra: dict = field(default_factory=dict)

    def with_costs(self, *, slippage_bps: float, commission_per_share: float = 0.0) -> "Config":
        """Return a copy with different cost assumptions (for sensitivity runs)."""
        from dataclasses import replace

        return replace(
            self,
            slippage_bps=slippage_bps,
            commission_per_share=commission_per_share,
        )
