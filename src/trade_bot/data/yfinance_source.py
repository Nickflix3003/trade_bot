"""OPTIONAL real-data adapter backed by yfinance (read-only).

This is the *only* module that touches the network, and it only ever **reads**
public historical prices — it never authenticates and never trades. It is
excluded from the default test run (no network in CI) and lazily imports
yfinance so the core package works without it installed.

Typical use: fetch once, cache to CSV, then backtest reproducibly offline.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime

from ..types import Bar, MarketSlice
from .base import DataSource, slices_from_bars
from .csv_source import save_bars_csv


class YFinanceDataSource(DataSource):
    def __init__(
        self,
        symbols: Sequence[str],
        *,
        start: str = "2018-01-01",
        end: str | None = None,
        interval: str = "1d",
        name: str = "yfinance",
    ) -> None:
        try:
            import yfinance  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "yfinance is not installed. Install the optional extra: "
                "`pip install 'trade-bot[data]'` (real data is read-only and never trades)."
            ) from exc
        self._symbols = list(symbols)
        self.start = start
        self.end = end
        self.interval = interval
        self.name = name
        self._slices: list[MarketSlice] | None = None

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def _download(self) -> dict[str, list[Bar]]:  # pragma: no cover - network
        import yfinance as yf

        bars_by_symbol: dict[str, list[Bar]] = {}
        for sym in self._symbols:
            df = yf.download(
                sym,
                start=self.start,
                end=self.end,
                interval=self.interval,
                auto_adjust=True,
                progress=False,
            )
            bars: list[Bar] = []
            for ts, row in df.iterrows():
                def cell(col):
                    val = row[col]
                    return float(val.iloc[0] if hasattr(val, "iloc") else val)

                py_ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
                if not isinstance(py_ts, datetime):
                    py_ts = datetime.fromisoformat(str(ts))
                o, h, lo, c = cell("Open"), cell("High"), cell("Low"), cell("Close")
                # Guard against occasional bad rows from the feed.
                h = max(h, o, c)
                lo = min(lo, o, c)
                bars.append(
                    Bar(
                        timestamp=py_ts,
                        symbol=sym,
                        open=o,
                        high=h,
                        low=lo,
                        close=c,
                        volume=cell("Volume") if "Volume" in row else 0.0,
                    )
                )
            bars_by_symbol[sym] = bars
        return bars_by_symbol

    def stream(self) -> Iterator[MarketSlice]:  # pragma: no cover - network
        if self._slices is None:
            self._slices = slices_from_bars(self._download())
        yield from self._slices

    def cache_to_dir(self, directory: str) -> None:  # pragma: no cover - network
        """Download and write one CSV per symbol for reproducible offline backtests."""
        for sym, bars in self._download().items():
            save_bars_csv(bars, f"{directory}/{sym}.csv")
