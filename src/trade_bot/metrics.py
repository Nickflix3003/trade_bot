"""Performance and risk metrics computed from an equity curve and trade log.

The formulas here are the ones most commonly gotten *wrong*:

* **Sharpe / Sortino** are annualised by multiplying the per-period ratio by
  ``sqrt(periods_per_year)`` (NOT by scaling mean and stdev separately), and they
  subtract the per-period risk-free rate from the mean return first. The Sharpe /
  volatility denominator uses the **sample** standard deviation (N-1); using the
  population stdev (N) would systematically inflate Sharpe and deflate volatility,
  especially on short series. (Sortino's downside deviation keeps the standard
  population convention — it divides squared downside by N including non-downside
  periods.)
* **CAGR** uses the actual *calendar* elapsed time from the timestamps when
  available (not a naive ``periods / periods_per_year``). Note this is a mild mixed
  basis: CAGR is calendar-time while Sharpe/volatility annualise on the
  trading-period basis (``periods_per_year``). For daily bars the difference is
  small; it is called out here so the two are not misread as the same clock.
* **Max drawdown** is computed on the running peak of the equity curve, and we
  also report how long the longest drawdown lasted.

Everything degrades gracefully (returns 0.0 rather than dividing by zero) for
short or flat curves so it never raises on edge-case inputs.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime

from .types import Trade


@dataclass(frozen=True)
class Metrics:
    start_equity: float
    end_equity: float
    total_return: float
    cagr: float
    ann_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_duration: int  # in periods/bars
    calmar: float
    num_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    best_trade: float
    worst_trade: float

    def as_dict(self) -> dict:
        return asdict(self)


def _per_period_returns(equity: list[float]) -> list[float]:
    out: list[float] = []
    for prev, cur in zip(equity, equity[1:]):
        if prev != 0:
            out.append(cur / prev - 1.0)
        else:
            out.append(0.0)
    return out


def _years_elapsed(dates: list[datetime], n_returns: int, periods_per_year: int) -> float:
    if len(dates) >= 2:
        span_days = (dates[-1] - dates[0]).total_seconds() / 86400.0
        if span_days > 0:
            return span_days / 365.25
    return n_returns / periods_per_year if periods_per_year else 0.0


def _max_drawdown(equity: list[float]) -> tuple[float, int]:
    """Return (max drawdown fraction in [0,1], longest drawdown duration in bars)."""
    peak = equity[0] if equity else 0.0
    max_dd = 0.0
    cur_len = 0
    max_len = 0
    for value in equity:
        if value >= peak:
            peak = value
            cur_len = 0
        else:
            cur_len += 1
            max_len = max(max_len, cur_len)
            if peak > 0:
                max_dd = max(max_dd, 1.0 - value / peak)
    return max_dd, max_len


def compute_metrics(
    equity_curve: list[tuple[datetime, float]],
    trades: list[Trade] | None = None,
    *,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> Metrics:
    trades = trades or []
    dates = [d for d, _ in equity_curve]
    equity = [e for _, e in equity_curve]
    if any(not math.isfinite(e) for e in equity):
        raise ValueError("equity curve contains non-finite values (NaN/inf)")

    start_eq = equity[0] if equity else 0.0
    end_eq = equity[-1] if equity else 0.0
    total_return = (end_eq / start_eq - 1.0) if start_eq > 0 else 0.0

    returns = _per_period_returns(equity)
    years = _years_elapsed(dates, len(returns), periods_per_year)

    # CAGR
    if start_eq > 0 and end_eq > 0 and years > 0:
        cagr = (end_eq / start_eq) ** (1.0 / years) - 1.0
    elif start_eq > 0 and end_eq <= 0:
        cagr = -1.0
    else:
        cagr = 0.0

    # Volatility / Sharpe / Sortino
    rf_per_period = risk_free_rate / periods_per_year if periods_per_year else 0.0
    ann_vol = 0.0
    sharpe = 0.0
    sortino = 0.0
    if len(returns) >= 2:
        sd = statistics.stdev(returns)  # sample stdev (N-1)
        mean_r = statistics.fmean(returns)
        ann_vol = sd * math.sqrt(periods_per_year)
        if sd > 0:
            sharpe = (mean_r - rf_per_period) / sd * math.sqrt(periods_per_year)
        downside = [min(0.0, r - rf_per_period) for r in returns]
        dd_dev = math.sqrt(statistics.fmean([d * d for d in downside]))
        if dd_dev > 0:
            sortino = (mean_r - rf_per_period) / dd_dev * math.sqrt(periods_per_year)

    max_dd, max_dd_dur = _max_drawdown(equity) if equity else (0.0, 0)
    calmar = (cagr / max_dd) if max_dd > 0 else 0.0

    # Trade statistics
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    num_trades = len(pnls)
    win_rate = (len(wins) / num_trades) if num_trades else 0.0
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (
        math.inf if gross_profit > 0 else 0.0
    )
    avg_win = statistics.fmean(wins) if wins else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    best_trade = max(pnls) if pnls else 0.0
    worst_trade = min(pnls) if pnls else 0.0

    return Metrics(
        start_equity=start_eq,
        end_equity=end_eq,
        total_return=total_return,
        cagr=cagr,
        ann_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        max_drawdown_duration=max_dd_dur,
        calmar=calmar,
        num_trades=num_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        best_trade=best_trade,
        worst_trade=worst_trade,
    )
