"""The data-source interface and a helper to align bars into market slices."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence

from ..types import Bar, MarketSlice


class DataSource(ABC):
    """Yields time-ordered market slices for one or more symbols."""

    #: human-readable name, used in reports
    name: str = "data"

    @property
    @abstractmethod
    def symbols(self) -> list[str]:
        """The symbols this source can supply."""

    @abstractmethod
    def stream(self) -> Iterator[MarketSlice]:
        """Yield ``{symbol: Bar}`` snapshots in strictly increasing time order.

        Each slice contains exactly the symbols that have a bar at that timestamp.
        Implementations must not look ahead: a slice for time *t* must be yielded
        before the slice for any *t' > t*.
        """


def slices_from_bars(bars_by_symbol: Mapping[str, Sequence[Bar]]) -> list[MarketSlice]:
    """Align per-symbol bar series into time-ordered slices.

    The union of all timestamps is used; a slice only includes symbols that have a
    bar at that timestamp (no synthetic forward-filling). Raises on out-of-order
    or duplicate timestamps within a single symbol's series.
    """
    timestamps: set = set()
    indexed: dict[str, dict] = {}
    for sym, bars in bars_by_symbol.items():
        by_ts: dict = {}
        last = None
        for bar in bars:
            if last is not None and bar.timestamp <= last:
                raise ValueError(
                    f"Bars for {sym!r} are not strictly increasing in time "
                    f"({bar.timestamp} after {last})"
                )
            last = bar.timestamp
            by_ts[bar.timestamp] = bar
            timestamps.add(bar.timestamp)
        indexed[sym] = by_ts

    slices: list[MarketSlice] = []
    for ts in sorted(timestamps):
        slc: MarketSlice = {}
        for sym, by_ts in indexed.items():
            bar = by_ts.get(ts)
            if bar is not None:
                slc[sym] = bar
        if slc:
            slices.append(slc)
    return slices


class _MaterializedSource(DataSource):
    """A simple DataSource backed by a pre-computed list of slices."""

    def __init__(self, slices: list[MarketSlice], symbols: list[str], name: str) -> None:
        self._slices = slices
        self._symbols = symbols
        self.name = name

    @property
    def symbols(self) -> list[str]:
        return list(self._symbols)

    def __len__(self) -> int:
        return len(self._slices)

    def stream(self) -> Iterator[MarketSlice]:
        yield from self._slices


def source_len(source: DataSource) -> int:
    """Bar count for a source — O(1) when the source knows its length, else streams."""
    n = getattr(source, "__len__", None)
    if n is not None:
        return len(source)  # type: ignore[arg-type]
    return sum(1 for _ in source.stream())
