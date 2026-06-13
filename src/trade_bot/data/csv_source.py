"""CSV-backed data source (stdlib ``csv`` only) and a small writer helper.

Accepts the common OHLCV layout with a date column. This is how live data gets
cached to disk so that a "real data" backtest becomes reproducible and offline.
"""

from __future__ import annotations

import csv
import os
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime

from ..types import Bar, MarketSlice
from .base import DataSource, slices_from_bars

_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y")


def _parse_date(value: str) -> datetime:
    value = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    # last resort: ISO 8601
    return datetime.fromisoformat(value)


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_bars_csv(path: str, symbol: str) -> list[Bar]:
    """Load one symbol's OHLCV bars from a CSV file."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        cols = {_norm(c): c for c in reader.fieldnames}
        date_key = next((cols[k] for k in ("date", "timestamp", "datetime", "time") if k in cols), None)
        if date_key is None:
            raise ValueError(f"{path}: no date/timestamp column found")

        def col(*names: str) -> str | None:
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        o, h, low_c, c, v = (
            col("open"),
            col("high"),
            col("low"),
            col("close", "adj_close", "adjclose"),
            col("volume", "vol"),
        )
        if not all([o, h, low_c, c]):
            raise ValueError(f"{path}: missing one of open/high/low/close columns")

        bars: list[Bar] = []
        for row in reader:
            try:
                bars.append(
                    Bar(
                        timestamp=_parse_date(row[date_key]),
                        symbol=symbol,
                        open=float(row[o]),
                        high=float(row[h]),
                        low=float(row[low_c]),
                        close=float(row[c]),
                        volume=float(row[v]) if v and row.get(v) not in (None, "") else 0.0,
                    )
                )
            except (ValueError, KeyError):
                # skip malformed rows (e.g. blank trailing line)
                continue
    bars.sort(key=lambda b: b.timestamp)
    return bars


def save_bars_csv(bars: Sequence[Bar], path: str) -> None:
    """Write bars to a CSV with a stable header (round-trips with ``load_bars_csv``)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "open", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow(
                [b.timestamp.strftime("%Y-%m-%d"), b.open, b.high, b.low, b.close, b.volume]
            )


class CsvDataSource(DataSource):
    def __init__(self, paths: Mapping[str, str], name: str = "csv") -> None:
        """``paths`` maps each symbol to its CSV file path."""
        if not paths:
            raise ValueError("need at least one symbol -> path mapping")
        self._paths = dict(paths)
        self.name = name
        bars_by_symbol = {sym: load_bars_csv(p, sym) for sym, p in self._paths.items()}
        self._slices = slices_from_bars(bars_by_symbol)

    @classmethod
    def from_dir(cls, directory: str, name: str = "csv") -> "CsvDataSource":
        """Load every ``*.csv`` in a directory, using the filename stem as symbol."""
        paths = {}
        for fn in sorted(os.listdir(directory)):
            if fn.lower().endswith(".csv"):
                paths[os.path.splitext(fn)[0].upper()] = os.path.join(directory, fn)
        return cls(paths, name=name)

    @property
    def symbols(self) -> list[str]:
        return list(self._paths)

    def stream(self) -> Iterator[MarketSlice]:
        yield from self._slices
