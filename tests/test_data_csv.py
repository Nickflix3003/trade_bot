"""Tests for the CSV data source and round-tripping."""

from __future__ import annotations

from trade_bot.data.csv_source import CsvDataSource, load_bars_csv, save_bars_csv
from trade_bot.data.synthetic import SyntheticDataSource


def _all_bars(source, symbol):
    return [slc[symbol] for slc in source.stream() if symbol in slc]


class TestRoundTrip:
    def test_save_load_preserves_prices(self, tmp_path):
        src = SyntheticDataSource(["AAA"], n_bars=40, seed=4)
        bars = _all_bars(src, "AAA")
        path = tmp_path / "AAA.csv"
        save_bars_csv(bars, str(path))
        loaded = load_bars_csv(str(path), "AAA")
        assert len(loaded) == len(bars)
        for a, b in zip(bars, loaded):
            assert a.timestamp.date() == b.timestamp.date()
            assert a.close == b.close
            assert a.open == b.open

    def test_csv_source_streams(self, tmp_path):
        src = SyntheticDataSource(["AAA", "BBB"], n_bars=30, seed=4)
        for sym in ("AAA", "BBB"):
            save_bars_csv(_all_bars(src, sym), str(tmp_path / f"{sym}.csv"))
        csv_src = CsvDataSource.from_dir(str(tmp_path))
        assert set(csv_src.symbols) == {"AAA", "BBB"}
        slices = list(csv_src.stream())
        assert len(slices) == 30
        assert all("AAA" in s and "BBB" in s for s in slices)


class TestParsing:
    def test_flexible_columns(self, tmp_path):
        path = tmp_path / "x.csv"
        path.write_text(
            "Date,Open,High,Low,Close,Volume\n"
            "2021-01-04,100,105,99,104,1000\n"
            "2021-01-05,104,106,103,105,1200\n"
        )
        bars = load_bars_csv(str(path), "X")
        assert len(bars) == 2
        assert bars[0].close == 104
        assert bars[1].volume == 1200

    def test_skips_blank_rows(self, tmp_path):
        path = tmp_path / "x.csv"
        path.write_text("date,open,high,low,close\n2021-01-04,100,105,99,104\n\n")
        bars = load_bars_csv(str(path), "X")
        assert len(bars) == 1
