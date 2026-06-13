"""Targeted tests for trade_bot.lab.walkforward and data.base.slices_from_bars.

Test IDs:
  TG-01  concat_results_equity  — rebasing each segment to continue from prior
  TG-02  train_test_split with validation_frac > 0  — three-way split
  TG-03  error paths  — train_frac out of (0,1); n < 4; walk_forward_splits too-few-bars
  TG-20  slices_from_bars raises on out-of-order / duplicate timestamps per symbol
  BUG-08 rolling walk-forward train of split i+1 may overlap test of split i (expected)
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from tests.conftest import bars_from_closes, make_bar
from trade_bot.data.base import _MaterializedSource, slices_from_bars
from trade_bot.lab.walkforward import (
    Split,
    concat_results_equity,
    train_test_split,
    walk_forward_splits,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _simple_source(n: int, symbol: str = "TEST") -> _MaterializedSource:
    """Build a deterministic _MaterializedSource with *n* bars for one symbol."""
    bars = bars_from_closes([float(i + 1) for i in range(n)], symbol=symbol)
    slices = slices_from_bars({symbol: bars})
    return _MaterializedSource(slices, [symbol], "test_src")


def _ts(i: int) -> datetime:
    """Deterministic datetime at day offset *i* from a fixed epoch."""
    return datetime(2020, 1, 1) + timedelta(days=i)


# ──────────────────────────────────────────────────────────────────────────────
# TG-01  concat_results_equity — stitching / rebasing
# ──────────────────────────────────────────────────────────────────────────────

class TestConcatResultsEquity:
    def test_empty_input_returns_empty(self):
        assert concat_results_equity([]) == []

    def test_single_curve_returned_unchanged(self):
        curve = [(_ts(0), 1.0), (_ts(1), 1.1), (_ts(2), 1.2)]
        result = concat_results_equity([curve])
        assert result == curve

    def test_two_segments_rebased_correctly(self):
        # Segment A: 1.0 → 2.0 (doubles)
        # Segment B starts at base 1.0, goes to 1.5 (50% gain)
        # After rebasing: segment B should continue from 2.0 and end at 3.0
        seg_a = [(_ts(0), 1.0), (_ts(1), 2.0)]
        seg_b = [(_ts(2), 1.0), (_ts(3), 1.5)]

        result = concat_results_equity([seg_a, seg_b])

        assert len(result) == 4
        # First segment is untouched (carry is None for the very first segment)
        assert result[0] == (_ts(0), 1.0)
        assert result[1] == (_ts(1), 2.0)
        # Second segment is rebased from carry=2.0 with ratio eq/base
        # At _ts(2): carry * (1.0 / 1.0) = 2.0
        assert result[2][1] == pytest.approx(2.0)
        # At _ts(3): carry * (1.5 / 1.0) = 3.0
        assert result[3][1] == pytest.approx(3.0)

    def test_three_segments_chain_rebase(self):
        # Segment A: 1.0 → 2.0
        # Segment B: 1.0 → 0.5 (halves from base 1.0)  → ends at 2.0 * 0.5 = 1.0
        # Segment C: 1.0 → 4.0 (quadruples) → ends at 1.0 * 4.0 = 4.0
        seg_a = [(_ts(0), 1.0), (_ts(1), 2.0)]
        seg_b = [(_ts(2), 1.0), (_ts(3), 0.5)]
        seg_c = [(_ts(4), 1.0), (_ts(5), 4.0)]

        result = concat_results_equity([seg_a, seg_b, seg_c])

        assert len(result) == 6
        assert result[1][1] == pytest.approx(2.0)   # end of A
        assert result[2][1] == pytest.approx(2.0)   # start of B rebased
        assert result[3][1] == pytest.approx(1.0)   # end of B rebased (2 * 0.5/1.0)
        assert result[4][1] == pytest.approx(1.0)   # start of C rebased (1.0 * 1.0/1.0)
        assert result[5][1] == pytest.approx(4.0)   # end of C (1.0 * 4.0/1.0)

    def test_empty_segments_skipped(self):
        seg_a = [(_ts(0), 1.0), (_ts(1), 2.0)]
        seg_c = [(_ts(2), 1.0), (_ts(3), 1.1)]
        result = concat_results_equity([seg_a, [], seg_c])
        # Empty middle segment is skipped; result has 4 entries
        assert len(result) == 4
        assert result[1][1] == pytest.approx(2.0)   # end of seg_a
        assert result[2][1] == pytest.approx(2.0)   # seg_c start rebased to 2.0
        assert result[3][1] == pytest.approx(2.2)   # 2.0 * (1.1 / 1.0)

    def test_timestamps_preserved_after_rebase(self):
        seg_a = [(_ts(0), 1.0), (_ts(1), 2.0)]
        seg_b = [(_ts(10), 5.0), (_ts(11), 6.0)]
        result = concat_results_equity([seg_a, seg_b])
        assert [ts for ts, _ in result] == [_ts(0), _ts(1), _ts(10), _ts(11)]


# ──────────────────────────────────────────────────────────────────────────────
# TG-02  train_test_split with validation_frac > 0  — three-way split
# ──────────────────────────────────────────────────────────────────────────────

class TestTrainTestSplitValidation:
    def test_three_way_split_sizes_add_up(self):
        n = 20
        src = _simple_source(n)
        split = train_test_split(src, train_frac=0.6, validation_frac=0.2)

        sizes = split.sizes()
        assert "validation" in sizes
        assert sizes["train"] + sizes["validation"] + sizes["test"] == n

    def test_validation_none_when_frac_is_zero(self):
        src = _simple_source(20)
        split = train_test_split(src, train_frac=0.7, validation_frac=0.0)
        assert split.validation is None
        assert "validation" not in split.sizes()

    def test_chronological_order_train_val_test(self):
        n = 30
        src = _simple_source(n)
        split = train_test_split(src, train_frac=0.5, validation_frac=0.2)

        train_slices = list(split.train.stream())
        val_slices = list(split.validation.stream())
        test_slices = list(split.test.stream())

        def last_ts(slices):
            return next(iter(slices[-1].values())).timestamp

        def first_ts(slices):
            return next(iter(slices[0].values())).timestamp

        assert last_ts(train_slices) < first_ts(val_slices)
        assert last_ts(val_slices) < first_ts(test_slices)

    def test_val_slice_count_matches_frac(self):
        # With n=40, train_frac=0.5, validation_frac=0.25
        # n_train = int(40*0.5)=20, n_val = int(40*0.25)=10, test=10
        n = 40
        src = _simple_source(n)
        split = train_test_split(src, train_frac=0.5, validation_frac=0.25)
        sizes = split.sizes()
        assert sizes["train"] == 20
        assert sizes["validation"] == 10
        assert sizes["test"] == 10

    def test_split_name_tagged_correctly(self):
        src = _simple_source(20)
        split = train_test_split(src, train_frac=0.6, validation_frac=0.2)
        assert "val" in split.validation.name
        assert "train" in split.train.name
        assert "test" in split.test.name


# ──────────────────────────────────────────────────────────────────────────────
# TG-03  error paths
# ──────────────────────────────────────────────────────────────────────────────

class TestErrorPaths:
    # --- train_frac out of (0, 1) ---

    def test_train_frac_zero_raises(self):
        src = _simple_source(20)
        with pytest.raises(ValueError, match="train_frac"):
            train_test_split(src, train_frac=0.0)

    def test_train_frac_one_raises(self):
        src = _simple_source(20)
        with pytest.raises(ValueError, match="train_frac"):
            train_test_split(src, train_frac=1.0)

    def test_train_frac_negative_raises(self):
        src = _simple_source(20)
        with pytest.raises(ValueError, match="train_frac"):
            train_test_split(src, train_frac=-0.5)

    def test_train_frac_gt_one_raises(self):
        src = _simple_source(20)
        with pytest.raises(ValueError, match="train_frac"):
            train_test_split(src, train_frac=1.5)

    # --- n < 4 ---

    def test_too_few_bars_for_split_raises(self):
        # 3 bars is below the n < 4 threshold
        src = _simple_source(3)
        with pytest.raises(ValueError, match="4"):
            train_test_split(src, train_frac=0.7)

    def test_exactly_four_bars_does_not_raise(self):
        src = _simple_source(4)
        # Should not raise; the split may be degenerate but is allowed
        split = train_test_split(src, train_frac=0.7)
        assert split is not None

    # --- walk_forward_splits too-few-bars ---

    def test_walk_forward_too_few_bars_raises(self):
        # Need >= n_splits * 4 bars; with n_splits=4 that's 16 bars minimum
        src = _simple_source(15)
        with pytest.raises(ValueError, match="bars"):
            walk_forward_splits(src, n_splits=4, train_frac=0.5)

    def test_walk_forward_exactly_enough_bars_does_not_raise(self):
        # Exactly n_splits * 4 = 4 * 4 = 16 bars should be fine
        src = _simple_source(16)
        splits = walk_forward_splits(src, n_splits=4, train_frac=0.5)
        assert len(splits) == 4


# ──────────────────────────────────────────────────────────────────────────────
# TG-20  slices_from_bars raises on out-of-order / duplicate timestamps
# ──────────────────────────────────────────────────────────────────────────────

class TestSlicesFromBarsValidation:
    def test_raises_on_out_of_order_timestamps(self):
        t0, t1, t2 = _ts(0), _ts(1), _ts(2)
        bars = [
            make_bar(t0, "SYM"),
            make_bar(t2, "SYM"),   # skips ahead...
            make_bar(t1, "SYM"),   # ...then goes back: out of order
        ]
        with pytest.raises(ValueError, match="strictly increasing"):
            slices_from_bars({"SYM": bars})

    def test_raises_on_duplicate_timestamps(self):
        t0 = _ts(0)
        bars = [
            make_bar(t0, "SYM"),
            make_bar(t0, "SYM"),   # exact duplicate timestamp
        ]
        with pytest.raises(ValueError, match="strictly increasing"):
            slices_from_bars({"SYM": bars})

    def test_raises_error_names_the_offending_symbol(self):
        t0, t1 = _ts(0), _ts(1)
        bad_bars = [make_bar(t1, "BAD"), make_bar(t0, "BAD")]
        good_bars = [make_bar(t0, "GOOD"), make_bar(t1, "GOOD")]
        with pytest.raises(ValueError, match="BAD"):
            slices_from_bars({"BAD": bad_bars, "GOOD": good_bars})

    def test_valid_monotone_bars_do_not_raise(self):
        bars = [make_bar(_ts(i), "OK") for i in range(5)]
        slices = slices_from_bars({"OK": bars})
        assert len(slices) == 5

    def test_multi_symbol_with_misaligned_timestamps_ok(self):
        # Different symbols don't have to share timestamps — that's fine
        bars_a = [make_bar(_ts(0), "A"), make_bar(_ts(2), "A")]
        bars_b = [make_bar(_ts(1), "B"), make_bar(_ts(3), "B")]
        slices = slices_from_bars({"A": bars_a, "B": bars_b})
        # Union of timestamps: 4 distinct timestamps → 4 slices
        assert len(slices) == 4


# ──────────────────────────────────────────────────────────────────────────────
# BUG-08  Rolling walk-forward: train of split i+1 may overlap test of split i
#
# This is EXPECTED behaviour for the rolling (anchored=False) variant.
# In rolling mode train_start = max(0, test_start - train_len), so consecutive
# train windows slide forward; the trailing portion of split i's train window
# is the same data as the leading portion of split i's test window once the
# window advances by less than train_len bars.
#
# Concretely with n=40, n_splits=4, train_frac=0.5:
#   train_len = 20, remaining = 20, test_len = 5
#   Split 0: train=[0..19], test=[20..24]
#   Split 1: train=[5..24], test=[25..29]  ← train[1] includes test[0] bars
#   Split 2: train=[10..29], test=[30..34] ← train[2] includes test[0..1]
#   ...
# ──────────────────────────────────────────────────────────────────────────────

class TestBUG08RollingOverlap:
    def test_rolling_train_i_plus_1_overlaps_test_i(self):
        """
        For rolling walk-forward, the train window of split i+1 extends back
        into data that was used as the *test* window of split i.  This is by
        design — the rolling window slides the full train history forward — so
        asserting this overlap documents and pins the known behaviour rather
        than treating it as a bug to fix.
        """
        n = 40
        src = _simple_source(n)
        # Rolling (anchored=False) with enough splits to expose the overlap
        splits = walk_forward_splits(src, n_splits=4, train_frac=0.5, anchored=False)

        def timestamps(source) -> list[datetime]:
            return [next(iter(slc.values())).timestamp for slc in source.stream()]

        for i in range(len(splits) - 1):
            test_i_ts = set(timestamps(splits[i].test))
            train_next_ts = set(timestamps(splits[i + 1].train))

            # The rolling train of split i+1 must include SOME bars that were in
            # the test of split i.  That is the design of a rolling window.
            overlap = test_i_ts & train_next_ts
            assert len(overlap) > 0, (
                f"Expected train[{i+1}] to overlap test[{i}] in rolling mode "
                f"but found no common timestamps (test={sorted(test_i_ts)[:3]}..., "
                f"train_next={sorted(train_next_ts)[:3]}...)"
            )

    def test_anchored_train_does_not_shrink(self):
        """
        Contrast: with anchored=True every train window starts at bar 0 and only
        grows, so consecutive test windows still advance without shrinking training.
        The assertion above (overlap) need not hold for anchored=True, but the test
        of each split must still be strictly after the train.
        """
        src = _simple_source(40)
        splits = walk_forward_splits(src, n_splits=4, train_frac=0.5, anchored=True)

        def timestamps(source) -> list[datetime]:
            return [next(iter(slc.values())).timestamp for slc in source.stream()]

        first_train_ts = timestamps(splits[0].train)[0]
        for s in splits:
            train_ts = timestamps(s.train)
            test_ts = timestamps(s.test)
            # Always starts at the very first bar
            assert train_ts[0] == first_train_ts
            # Train ends strictly before test begins
            assert train_ts[-1] < test_ts[0]

    def test_rolling_test_windows_do_not_overlap_each_other(self):
        """
        Although rolling train windows do overlap adjacent test windows, the test
        windows themselves must remain disjoint and advance monotonically.
        """
        src = _simple_source(40)
        splits = walk_forward_splits(src, n_splits=4, train_frac=0.5, anchored=False)

        def timestamps(source) -> list[datetime]:
            return [next(iter(slc.values())).timestamp for slc in source.stream()]

        all_test_ts = []
        for s in splits:
            all_test_ts.extend(timestamps(s.test))

        # No duplicate timestamps across test windows
        assert len(all_test_ts) == len(set(all_test_ts))
        # All test windows are in strictly increasing chronological order
        assert all_test_ts == sorted(all_test_ts)
