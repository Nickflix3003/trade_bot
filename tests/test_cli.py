"""Tests for the command-line interface."""

from __future__ import annotations

import pytest

from trade_bot.cli import main


class TestCommands:
    def test_list_strategies(self, capsys):
        assert main(["list-strategies"]) == 0
        out = capsys.readouterr().out
        assert "buy_and_hold" in out
        assert "mean_reversion" in out

    def test_demo(self, capsys):
        assert main(["demo", "--seed", "7"]) == 0
        out = capsys.readouterr().out
        assert "LEADERBOARD" in out
        assert "PAPER TRADING" in out

    def test_backtest(self, capsys):
        assert main(["backtest", "--strategy", "sma", "--bars", "120", "--symbols", "AAA"]) == 0
        out = capsys.readouterr().out
        assert "Backtest report" in out or "Metrics" in out

    def test_backtest_writes_report(self, capsys, tmp_path):
        path = tmp_path / "r.md"
        assert main(["backtest", "--strategy", "momentum", "--bars", "120",
                     "--report", str(path)]) == 0
        assert path.exists()
        assert "PAPER TRADING" in path.read_text()

    def test_paper(self, capsys):
        assert main(["paper", "--strategy", "mean_reversion", "--bars", "80", "--symbols", "AAA"]) == 0
        out = capsys.readouterr().out
        assert "PAPER TRADING" in out
        assert "Done" in out

    def test_lab(self, capsys):
        # synthetic-only, no RL/evolve, one seed -> fast end-to-end bake-off
        assert main(["lab", "--synthetic-only", "--no-rl", "--no-evolve", "--seeds", "1"]) == 0
        out = capsys.readouterr().out
        assert "Running lab over" in out
        assert "Robust" in out  # tournament rendered

    def test_watch(self, capsys):
        rc = main(["watch", "--strategy", "sma", "--source", "synthetic",
                   "--symbols", "AAA", "--bars", "60", "--delay", "0"])
        assert rc == 0
        assert "FAKE MONEY" in capsys.readouterr().out

    @pytest.mark.filterwarnings("default")
    def test_dashboard(self, tmp_path):
        pytest.importorskip("matplotlib")
        out = tmp_path / "d.png"
        assert main(["dashboard", "--out", str(out), "--seed", "1"]) == 0
        assert out.exists() and out.stat().st_size > 0


class TestParsing:
    def test_no_command_errors(self):
        with pytest.raises(SystemExit):
            main([])

    def test_unknown_strategy_rejected(self):
        with pytest.raises(SystemExit):
            main(["backtest", "--strategy", "does_not_exist"])

    def test_max_dd_stop_flows_through(self, capsys):
        # a tight stop on a single volatile symbol should be accepted and run
        assert main(["backtest", "--strategy", "sma", "--bars", "200",
                     "--symbols", "AAA", "--max-dd-stop", "0.1"]) == 0
