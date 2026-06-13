"""Tests for report rendering and the ASCII chart helpers."""

from __future__ import annotations

import pytest

from trade_bot.backtest import run_backtest, run_with_benchmark
from trade_bot.config import Config
from trade_bot.data.synthetic import SyntheticDataSource
from trade_bot.reporting import (
    ascii_equity_curve,
    format_metrics_table,
    render_leaderboard,
    render_report,
    sparkline,
)
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.strategies.sma_crossover import SmaCrossover


@pytest.fixture
def result():
    src = SyntheticDataSource(["AAA", "BBB"], n_bars=120, seed=1)
    return run_backtest(src, SmaCrossover(), Config())


class TestCharts:
    def test_sparkline_length(self):
        assert len(sparkline([1, 2, 3, 4, 5], width=5)) == 5
        assert len(sparkline(list(range(100)), width=20)) == 20

    def test_sparkline_empty(self):
        assert sparkline([]) == ""

    def test_ascii_curve_dimensions(self):
        chart = ascii_equity_curve([1, 2, 3, 4, 5], width=10, height=6)
        lines = chart.splitlines()
        assert len(lines) == 6

    def test_ascii_curve_empty(self):
        assert ascii_equity_curve([]) == "(no data)"


class TestReport:
    def test_contains_key_sections(self, result):
        text = render_report(result)
        assert "PAPER TRADING" in text
        assert "FAKE MONEY" in text
        assert "## Metrics" in text
        assert "## Equity curve" in text
        assert result.strategy_name in text

    def test_benchmark_comparison(self):
        src = SyntheticDataSource(["AAA"], n_bars=120, seed=1)
        strat, bench = run_with_benchmark(src, SmaCrossover(), Config(), BuyAndHold())
        text = render_report(strat, benchmark=bench)
        assert "Benchmark" in text
        assert "vs benchmark" in text

    def test_metrics_table_shapes(self, result):
        single = format_metrics_table(result.metrics)
        assert "| Metric | Value |" in single
        dual = format_metrics_table(result.metrics, result.metrics)
        assert "| Metric | Strategy | Benchmark |" in dual

    def test_halt_note_present_when_halted(self):
        from trade_bot.data.synthetic import Regime

        regimes = [Regime(10, 2.0, 0.5), Regime(50, -12.0, 2.5)]
        src = SyntheticDataSource(["AAA"], n_bars=60, seed=3, regimes=regimes)
        res = run_backtest(src, BuyAndHold(), Config(max_drawdown_stop=0.15))
        if res.halted:
            assert "Risk halt" in render_report(res)


class TestLeaderboard:
    def test_ranks_by_total_return(self):
        src = SyntheticDataSource.demo(seed=42)
        cfg = Config()
        runs = [run_backtest(src, s, cfg) for s in (BuyAndHold(), SmaCrossover())]
        table = render_leaderboard(runs)
        lines = [l for l in table.splitlines() if l.startswith("| 1 ")]
        assert lines  # a rank-1 row exists
        # rank 1 should have the highest total return of the set
        best = max(runs, key=lambda r: r.metrics.total_return)
        assert best.strategy_name in lines[0]


@pytest.mark.filterwarnings("default")
def test_save_equity_plot(result, tmp_path):
    plt = pytest.importorskip("matplotlib")
    from trade_bot.reporting import save_equity_plot

    path = tmp_path / "equity.png"
    save_equity_plot(result, str(path))
    assert path.exists() and path.stat().st_size > 0
