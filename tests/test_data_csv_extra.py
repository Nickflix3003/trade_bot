"""TG-11: Additional CSV parsing branch tests.

Covers:
- ISO-8601 date fallback (datetime.fromisoformat path)
- Missing date column raises ValueError
- Missing OHLC column raises ValueError
- adj_close used as close when close column absent
- Volume optional (defaults to 0.0 when absent)
"""

from __future__ import annotations

import pytest

from trade_bot.data.csv_source import load_bars_csv


class TestIso8601DateFallback:
    """_parse_date should fall back to datetime.fromisoformat for strings that
    don't match any of the four explicit _DATE_FORMATS."""

    def test_iso8601_with_timezone_offset(self, tmp_path):
        # The four explicit formats are: %Y-%m-%d, %Y-%m-%dT%H:%M:%S,
        # %Y-%m-%d %H:%M:%S, %m/%d/%Y.
        # A value like "2023-03-15T09:30:00+00:00" has a timezone offset that
        # doesn't match %Y-%m-%dT%H:%M:%S, so it falls through to fromisoformat.
        path = tmp_path / "iso.csv"
        path.write_text(
            "date,open,high,low,close,volume\n"
            "2023-03-15T09:30:00+00:00,100,105,99,104,500\n"
        )
        bars = load_bars_csv(str(path), "ISO")
        assert len(bars) == 1
        assert bars[0].close == 104.0

    def test_iso8601_with_microseconds(self, tmp_path):
        # "2023-03-15T09:30:00.123456" also doesn't match the explicit formats.
        path = tmp_path / "micro.csv"
        path.write_text(
            "date,open,high,low,close,volume\n"
            "2023-03-15T09:30:00.123456,50,55,49,54,200\n"
        )
        bars = load_bars_csv(str(path), "MIC")
        assert len(bars) == 1
        assert bars[0].open == 50.0

    def test_standard_date_formats_still_work(self, tmp_path):
        """Explicit formats are tried first; ISO fallback is only used when needed."""
        path = tmp_path / "std.csv"
        path.write_text(
            "date,open,high,low,close,volume\n"
            "01/15/2023,10,11,9,10.5,100\n"  # %m/%d/%Y format
        )
        bars = load_bars_csv(str(path), "STD")
        assert len(bars) == 1
        assert bars[0].close == 10.5


class TestMissingDateColumnRaises:
    """load_bars_csv must raise ValueError when no recognised date column exists."""

    def test_no_date_column_raises(self, tmp_path):
        path = tmp_path / "nodate.csv"
        path.write_text(
            "ticker,open,high,low,close,volume\n"
            "FOO,100,105,99,104,1000\n"
        )
        with pytest.raises(ValueError, match="no date/timestamp column found"):
            load_bars_csv(str(path), "X")

    def test_timestamp_column_accepted(self, tmp_path):
        """'timestamp' is a recognised alias; no error should be raised."""
        path = tmp_path / "ts.csv"
        path.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2023-01-02,10,11,9,10,500\n"
        )
        bars = load_bars_csv(str(path), "X")
        assert len(bars) == 1

    def test_datetime_column_accepted(self, tmp_path):
        """'datetime' is also a recognised alias."""
        path = tmp_path / "dt.csv"
        path.write_text(
            "datetime,open,high,low,close,volume\n"
            "2023-01-03,20,22,19,21,300\n"
        )
        bars = load_bars_csv(str(path), "X")
        assert len(bars) == 1

    def test_time_column_accepted(self, tmp_path):
        """'time' is also a recognised alias."""
        path = tmp_path / "t.csv"
        path.write_text(
            "time,open,high,low,close,volume\n"
            "2023-01-04,30,33,29,32,400\n"
        )
        bars = load_bars_csv(str(path), "X")
        assert len(bars) == 1


class TestMissingOHLCColumnRaises:
    """load_bars_csv must raise ValueError when any of open/high/low/close is absent."""

    def _write_and_expect_raise(self, tmp_path, header, row):
        path = tmp_path / "bad.csv"
        path.write_text(f"{header}\n{row}\n")
        with pytest.raises(ValueError, match="missing one of open/high/low/close"):
            load_bars_csv(str(path), "X")

    def test_missing_open(self, tmp_path):
        self._write_and_expect_raise(
            tmp_path, "date,high,low,close,volume", "2023-01-01,105,99,104,1000"
        )

    def test_missing_high(self, tmp_path):
        self._write_and_expect_raise(
            tmp_path, "date,open,low,close,volume", "2023-01-01,100,99,104,1000"
        )

    def test_missing_low(self, tmp_path):
        self._write_and_expect_raise(
            tmp_path, "date,open,high,close,volume", "2023-01-01,100,105,104,1000"
        )

    def test_missing_close_and_no_adj_close(self, tmp_path):
        """When neither 'close' nor 'adj_close'/'adjclose' exists, raise."""
        self._write_and_expect_raise(
            tmp_path, "date,open,high,low,volume", "2023-01-01,100,105,99,1000"
        )


class TestAdjCloseUsedAsClose:
    """When 'close' is absent but 'adj_close' or 'adjclose' exists, use that."""

    def test_adj_close_column(self, tmp_path):
        path = tmp_path / "adj.csv"
        path.write_text(
            "date,open,high,low,adj_close,volume\n"
            "2023-01-05,100,110,95,108,750\n"
        )
        bars = load_bars_csv(str(path), "ADJ")
        assert len(bars) == 1
        assert bars[0].close == 108.0

    def test_adjclose_column_no_underscore(self, tmp_path):
        """'adjclose' (no underscore) is also a recognised alias for close."""
        path = tmp_path / "adjclose.csv"
        path.write_text(
            "date,open,high,low,adjclose,volume\n"
            "2023-01-06,50,55,48,53,300\n"
        )
        bars = load_bars_csv(str(path), "ADJC")
        assert len(bars) == 1
        assert bars[0].close == 53.0

    def test_close_takes_priority_over_adj_close(self, tmp_path):
        """When both 'close' and 'adj_close' exist, 'close' wins (it's listed first)."""
        path = tmp_path / "both.csv"
        path.write_text(
            "date,open,high,low,close,adj_close,volume\n"
            "2023-01-07,100,110,95,104,108,1000\n"
        )
        bars = load_bars_csv(str(path), "BOTH")
        assert len(bars) == 1
        # 'close' column value is 104, not adj_close value 108
        assert bars[0].close == 104.0


class TestVolumeOptional:
    """Volume column is optional; when absent or blank the bar's volume should be 0.0."""

    def test_no_volume_column_defaults_to_zero(self, tmp_path):
        path = tmp_path / "novol.csv"
        path.write_text(
            "date,open,high,low,close\n"
            "2023-02-01,100,105,99,104\n"
            "2023-02-02,104,106,103,105\n"
        )
        bars = load_bars_csv(str(path), "NOVOL")
        assert len(bars) == 2
        assert bars[0].volume == 0.0
        assert bars[1].volume == 0.0

    def test_vol_alias_accepted(self, tmp_path):
        """'vol' is a recognised alias for 'volume'."""
        path = tmp_path / "vol.csv"
        path.write_text(
            "date,open,high,low,close,vol\n"
            "2023-02-03,10,11,9,10,250\n"
        )
        bars = load_bars_csv(str(path), "VOL")
        assert len(bars) == 1
        assert bars[0].volume == 250.0

    def test_blank_volume_cell_defaults_to_zero(self, tmp_path):
        """An empty volume cell should be treated as 0.0, not raise."""
        path = tmp_path / "blankvol.csv"
        path.write_text(
            "date,open,high,low,close,volume\n"
            "2023-02-04,100,105,99,104,\n"
        )
        bars = load_bars_csv(str(path), "BV")
        assert len(bars) == 1
        assert bars[0].volume == 0.0

    def test_present_volume_is_loaded(self, tmp_path):
        """Sanity check: a present numeric volume value is preserved."""
        path = tmp_path / "hasvol.csv"
        path.write_text(
            "date,open,high,low,close,volume\n"
            "2023-02-05,200,210,190,205,9999\n"
        )
        bars = load_bars_csv(str(path), "HV")
        assert len(bars) == 1
        assert bars[0].volume == 9999.0
