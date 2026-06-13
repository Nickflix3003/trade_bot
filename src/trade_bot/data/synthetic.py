"""Deterministic synthetic market data (geometric Brownian motion + regimes).

This is the backbone of hermetic tests and the offline demo: given a seed it
produces byte-for-byte identical OHLCV bars with no network. It supports:

* per-symbol drift / volatility / starting price,
* a shared **market factor** so symbols are correlated (``market_beta``),
* **regimes** (bull / bear / chop) spliced along the timeline so strategies have
  trends and reversals to actually trade.

It is a model, not reality. Profit on synthetic data proves the plumbing works,
not that a strategy makes money — see ``SAFETY.md``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..types import Bar, MarketSlice
from .base import DataSource, slices_from_bars


@dataclass(frozen=True)
class Regime:
    """A market regime applied to all symbols over ``bars`` consecutive bars."""

    bars: int
    drift_mult: float = 1.0  # multiplies each symbol's base annual drift
    vol_mult: float = 1.0  # multiplies each symbol's base annual vol
    label: str = ""


def _business_days(start: datetime, n: int) -> list[datetime]:
    days: list[datetime] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:  # Mon-Fri
            days.append(d)
        d += timedelta(days=1)
    return days


class SyntheticDataSource(DataSource):
    def __init__(
        self,
        symbols: Sequence[str],
        n_bars: int = 504,
        *,
        start_date: datetime | None = None,
        seed: int = 42,
        start_price: float | dict[str, float] = 100.0,
        annual_drift: float | dict[str, float] = 0.08,
        annual_vol: float | dict[str, float] = 0.20,
        market_beta: float = 0.5,
        regimes: Sequence[Regime] | None = None,
        periods_per_year: int = 252,
        name: str = "synthetic",
    ) -> None:
        if not symbols:
            raise ValueError("need at least one symbol")
        if len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be unique (a duplicate would be silently dropped)")
        if n_bars < 2:
            raise ValueError("need at least 2 bars")
        self._symbols = list(symbols)
        self.n_bars = n_bars
        self.start_date = start_date or datetime(2018, 1, 2)
        self.seed = seed
        self.market_beta = max(0.0, min(1.0, market_beta))
        self.regimes = list(regimes) if regimes else None
        self.ppy = periods_per_year
        self.name = name
        self._start_price = self._per_symbol(start_price)
        self._drift = self._per_symbol(annual_drift)
        self._vol = self._per_symbol(annual_vol)
        self._slices: list[MarketSlice] | None = None

    def _per_symbol(self, value) -> dict[str, float]:
        if isinstance(value, dict):
            if not value:
                raise ValueError("per-symbol parameter dict cannot be empty")
            default = next(iter(value.values()))
            return {s: float(value.get(s, default)) for s in self._symbols}
        return {s: float(value) for s in self._symbols}

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def _regime_for_bar(self, i: int) -> Regime:
        if not self.regimes:
            return Regime(bars=self.n_bars)
        acc = 0
        for r in self.regimes:
            acc += r.bars
            if i < acc:
                return r
        return self.regimes[-1]

    def _generate(self) -> list[MarketSlice]:
        dates = _business_days(self.start_date, self.n_bars)
        # Shared market shocks (one RNG) + per-symbol idiosyncratic shocks.
        market_rng = random.Random(self.seed)
        market_shocks = [market_rng.gauss(0.0, 1.0) for _ in range(self.n_bars)]

        bars_by_symbol: dict[str, list[Bar]] = {}
        beta = self.market_beta
        idio_scale = math.sqrt(max(0.0, 1.0 - beta * beta))
        for idx, sym in enumerate(self._symbols):
            rng = random.Random(self.seed * 100_003 + idx * 7 + 1)
            price = self._start_price[sym]
            base_drift = self._drift[sym]
            base_vol = self._vol[sym]
            bars: list[Bar] = []
            for i, ts in enumerate(dates):
                reg = self._regime_for_bar(i)
                mu = base_drift * reg.drift_mult
                sigma = base_vol * reg.vol_mult
                dt = 1.0 / self.ppy
                z = beta * market_shocks[i] + idio_scale * rng.gauss(0.0, 1.0)
                ret = (mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z
                prev_close = price
                close = prev_close * math.exp(ret)
                # Opening gap, then an intrabar range around open/close.
                gap = rng.gauss(0.0, sigma * math.sqrt(dt) * 0.3)
                open_ = (prev_close if i == 0 else prev_close * (1.0 + gap))
                hi_wick = abs(rng.gauss(0.0, sigma * math.sqrt(dt) * 0.5))
                lo_wick = abs(rng.gauss(0.0, sigma * math.sqrt(dt) * 0.5))
                top = max(open_, close)
                bot = min(open_, close)
                high = top * (1.0 + hi_wick)
                low = bot * (1.0 - lo_wick)
                volume = max(1.0, rng.gauss(1_000_000, 200_000))
                bars.append(
                    Bar(
                        timestamp=ts,
                        symbol=sym,
                        open=round(open_, 4),
                        high=round(high, 4),
                        low=round(low, 4),
                        close=round(close, 4),
                        volume=round(volume, 0),
                    )
                )
                price = close
            bars_by_symbol[sym] = bars
        return slices_from_bars(bars_by_symbol)

    def stream(self) -> Iterator[MarketSlice]:
        if self._slices is None:
            self._slices = self._generate()
        yield from self._slices

    # ------------------------------------------------------------------ #
    # Convenience presets
    # ------------------------------------------------------------------ #
    @classmethod
    def demo(cls, seed: int = 42) -> "SyntheticDataSource":
        """A multi-asset, multi-regime preset that makes for a lively demo."""
        symbols = ["ALFA", "BRVO", "CHRL", "DLTA"]
        regimes = [
            Regime(bars=180, drift_mult=1.6, vol_mult=0.9, label="bull"),
            Regime(bars=80, drift_mult=-3.0, vol_mult=2.0, label="bear"),
            Regime(bars=120, drift_mult=0.3, vol_mult=1.3, label="chop"),
            Regime(bars=124, drift_mult=1.4, vol_mult=1.0, label="recovery"),
        ]
        return cls(
            symbols,
            n_bars=504,
            seed=seed,
            start_price={"ALFA": 120.0, "BRVO": 64.0, "CHRL": 210.0, "DLTA": 38.0},
            annual_drift={"ALFA": 0.12, "BRVO": 0.06, "CHRL": 0.10, "DLTA": 0.04},
            annual_vol={"ALFA": 0.22, "BRVO": 0.30, "CHRL": 0.18, "DLTA": 0.40},
            market_beta=0.55,
            regimes=regimes,
            name="synthetic-demo",
        )

    @classmethod
    def single(
        cls,
        symbol: str = "TEST",
        n_bars: int = 252,
        *,
        seed: int = 7,
        annual_drift: float = 0.10,
        annual_vol: float = 0.20,
    ) -> "SyntheticDataSource":
        return cls(
            [symbol],
            n_bars=n_bars,
            seed=seed,
            annual_drift=annual_drift,
            annual_vol=annual_vol,
            market_beta=0.0,
            name=f"synthetic-{symbol}",
        )
