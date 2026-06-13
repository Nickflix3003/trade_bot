"""Train / validation / test splitting and walk-forward windows.

The cardinal rule of "make a better bot": never judge a strategy on the data you
tuned or trained it on. These helpers carve a market's timeline into chronological
(never shuffled) windows so optimisation happens on *train*, selection on
*validation*, and the headline number is always *test* — data the bot has never
seen. ``walk_forward_splits`` rolls that scheme across the whole history.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..data.base import DataSource, _MaterializedSource
from ..types import MarketSlice


def materialize(source: DataSource) -> list[MarketSlice]:
    """Eagerly collect a source's slices into a time-ordered list."""
    return list(source.stream())


def _sub(slices: list[MarketSlice], symbols: list[str], name: str) -> DataSource:
    return _MaterializedSource(slices, symbols, name)


@dataclass
class Split:
    name: str
    train: DataSource
    test: DataSource
    validation: DataSource | None = None

    def sizes(self) -> dict[str, int]:
        out = {"train": sum(1 for _ in self.train.stream()),
               "test": sum(1 for _ in self.test.stream())}
        if self.validation is not None:
            out["validation"] = sum(1 for _ in self.validation.stream())
        return out


def train_test_split(source: DataSource, *, train_frac: float = 0.7,
                     validation_frac: float = 0.0) -> Split:
    """A single chronological train / (validation) / test split."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    slices = materialize(source)
    n = len(slices)
    if n < 4:
        raise ValueError("need at least 4 bars to split")
    n_train = max(1, int(n * train_frac))
    n_val = int(n * validation_frac)
    syms = source.symbols
    train = _sub(slices[:n_train], syms, f"{source.name}#train")
    val = None
    if n_val > 0:
        val = _sub(slices[n_train:n_train + n_val], syms, f"{source.name}#val")
    test = _sub(slices[n_train + n_val:], syms, f"{source.name}#test")
    return Split(f"{source.name}#split", train, test, val)


def walk_forward_splits(source: DataSource, *, n_splits: int = 4,
                        train_frac: float = 0.5, anchored: bool = False) -> list[Split]:
    """Roll a train/test window forward across the history.

    With ``anchored=False`` (rolling), the train window slides; with
    ``anchored=True``, train always starts at bar 0 and grows. Each split's *test*
    window is the chunk immediately following its train window — so concatenating
    the test windows covers the back half of the series with no overlap and no
    look-ahead.
    """
    slices = materialize(source)
    n = len(slices)
    syms = source.symbols
    if n < n_splits * 4:
        raise ValueError(f"need >= {n_splits * 4} bars for {n_splits} splits, got {n}")

    train_len = int(n * train_frac)
    remaining = n - train_len
    test_len = remaining // n_splits
    splits: list[Split] = []
    for i in range(n_splits):
        test_start = train_len + i * test_len
        test_end = test_start + test_len if i < n_splits - 1 else n
        train_start = 0 if anchored else max(0, test_start - train_len)
        train = _sub(slices[train_start:test_start], syms, f"{source.name}#wf{i}train")
        test = _sub(slices[test_start:test_end], syms, f"{source.name}#wf{i}test")
        splits.append(Split(f"{source.name}#wf{i}", train, test))
    return splits


def concat_results_equity(equity_curves: Iterable[list]) -> list:
    """Stitch successive walk-forward test equity curves into one continuous curve
    (each segment rebased to continue from the prior segment's final equity)."""
    out: list = []
    carry = None
    for curve in equity_curves:
        if not curve:
            continue
        base = curve[0][1]
        for ts, eq in curve:
            scaled = eq if carry is None else carry * (eq / base)
            out.append((ts, scaled))
        carry = out[-1][1]
    return out
