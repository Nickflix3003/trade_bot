"""Extra targeted tests for trade_bot.lab.evaluation and trade_bot.config.

TG-17  EvalResult.as_row() keys
       evaluate_on_markets returns one result per market
       aggregate({}) returns {}
DC-009 Config.with_costs() returns a copy with the new slippage/commission
       benchmark_metrics reused gives the same excess as a fresh evaluate
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest

from trade_bot.config import Config
from trade_bot.data.base import DataSource, slices_from_bars
from trade_bot.lab.evaluation import (
    EvalResult,
    aggregate,
    benchmark_metrics,
    evaluate,
    evaluate_on_markets,
)
from trade_bot.strategies.base import Strategy, StrategyContext
from trade_bot.strategies.buy_and_hold import BuyAndHold
from trade_bot.types import Bar, Signal

# Reuse conftest helpers
from conftest import bars_from_closes


# ------------------------------------------------------------------ helpers ----

class _FlatStrategy(Strategy):
    """Strategy that never trades — stays in cash the whole time."""
    name = "flat"

    def on_bar(self, ctx: StrategyContext) -> list[Signal]:
        return []


def _flat_factory() -> Strategy:
    return _FlatStrategy()


def _simple_source(symbol: str = "SYM", n: int = 60) -> DataSource:
    """Return a minimal DataSource from a gentle uptrend."""
    closes = [100.0 * (1.005 ** i) for i in range(n)]
    bars = bars_from_closes(closes, symbol=symbol)
    slices = slices_from_bars({symbol: bars})

    class _Src(DataSource):
        name = f"src-{symbol}"
        @property
        def symbols(self): return [symbol]
        def stream(self): yield from slices

    return _Src()


@dataclass
class _FakeMarket:
    """Minimal object satisfying the .source / .name contract for evaluate_on_markets."""
    name: str
    source: DataSource


# ======================================================== TG-17: as_row() keys

EXPECTED_ROW_KEYS = {
    "strategy",
    "market",
    "total_return",
    "sharpe",
    "max_dd",
    "excess_return",
    "excess_sharpe",
    "beat",
    "beat_sharpe",
    "benchmark_return",
    "trades",
}


def test_eval_result_as_row_has_correct_keys():
    """as_row() must contain exactly the documented keys."""
    src = _simple_source()
    result = evaluate(_flat_factory, src, Config())
    row = result.as_row()
    assert set(row.keys()) == EXPECTED_ROW_KEYS


def test_eval_result_as_row_values_match_fields():
    """as_row() values must round-trip consistently with the EvalResult fields."""
    src = _simple_source()
    result = evaluate(_flat_factory, src, Config())
    row = result.as_row()

    assert row["strategy"] == result.strategy_name
    assert row["market"] == result.market_name
    assert row["total_return"] == result.total_return
    assert row["sharpe"] == result.sharpe
    assert row["max_dd"] == result.max_drawdown
    assert row["excess_return"] == result.excess_return
    assert row["excess_sharpe"] == result.excess_sharpe
    assert row["beat"] == result.beat_benchmark
    assert row["beat_sharpe"] == result.beat_sharpe
    assert row["benchmark_return"] == result.benchmark_return
    assert row["trades"] == result.num_trades


# =============================== TG-17: evaluate_on_markets — one result / market

def test_evaluate_on_markets_one_result_per_market():
    """evaluate_on_markets must return exactly one EvalResult per market."""
    markets = [
        _FakeMarket(name=f"mkt{i}", source=_simple_source(symbol=f"S{i}"))
        for i in range(3)
    ]
    results = evaluate_on_markets(_flat_factory, markets, Config())
    assert len(results) == 3


def test_evaluate_on_markets_names_match_markets():
    """Each result's market_name must equal the corresponding market's name."""
    markets = [
        _FakeMarket(name=f"market-{i}", source=_simple_source(symbol=f"X{i}"))
        for i in range(3)
    ]
    results = evaluate_on_markets(_flat_factory, markets, Config())
    for mkt, res in zip(markets, results):
        assert res.market_name == mkt.name


def test_evaluate_on_markets_empty_list():
    """evaluate_on_markets on zero markets returns an empty list."""
    results = evaluate_on_markets(_flat_factory, [], Config())
    assert results == []


# ======================================== TG-17: aggregate({}) returns {}

def test_aggregate_empty_returns_empty_dict():
    """aggregate([]) must return {} (not raise, not return None)."""
    result = aggregate([])
    assert result == {}


def test_aggregate_nonempty_has_expected_keys():
    """aggregate on at least one result produces the expected summary keys."""
    src = _simple_source()
    res = evaluate(_flat_factory, src, Config())
    agg = aggregate([res])
    expected = {
        "n_markets",
        "mean_excess_return",
        "median_excess_return",
        "mean_sharpe",
        "mean_excess_sharpe",
        "win_rate_vs_benchmark",
        "worst_excess_return",
        "worst_max_dd",
    }
    assert set(agg.keys()) == expected
    assert agg["n_markets"] == 1


# ============================ DC-009: Config.with_costs() returns a copy

def test_with_costs_returns_different_object():
    """with_costs() must return a new Config instance, not the original."""
    cfg = Config()
    new_cfg = cfg.with_costs(slippage_bps=10.0, commission_per_share=0.01)
    assert new_cfg is not cfg


def test_with_costs_slippage_updated():
    """with_costs() must reflect the supplied slippage_bps."""
    cfg = Config()
    new_cfg = cfg.with_costs(slippage_bps=20.0)
    assert new_cfg.slippage_bps == pytest.approx(20.0)


def test_with_costs_commission_updated():
    """with_costs() must reflect the supplied commission_per_share."""
    cfg = Config()
    new_cfg = cfg.with_costs(slippage_bps=5.0, commission_per_share=0.05)
    assert new_cfg.commission_per_share == pytest.approx(0.05)


def test_with_costs_does_not_mutate_original():
    """with_costs() must not change the original Config (it is frozen)."""
    cfg = Config(slippage_bps=5.0, commission_per_share=0.0)
    cfg.with_costs(slippage_bps=50.0, commission_per_share=1.0)
    assert cfg.slippage_bps == pytest.approx(5.0)
    assert cfg.commission_per_share == pytest.approx(0.0)


def test_with_costs_other_fields_unchanged():
    """with_costs() must not silently change unrelated Config fields."""
    cfg = Config(starting_cash=99_999.0, allow_short=True, rebalance_band=0.03)
    new_cfg = cfg.with_costs(slippage_bps=1.0)
    assert new_cfg.starting_cash == pytest.approx(99_999.0)
    assert new_cfg.allow_short is True
    assert new_cfg.rebalance_band == pytest.approx(0.03)


def test_with_costs_default_commission_is_zero():
    """with_costs() commission_per_share defaults to 0.0 when omitted."""
    cfg = Config(commission_per_share=0.99)
    new_cfg = cfg.with_costs(slippage_bps=3.0)
    assert new_cfg.commission_per_share == pytest.approx(0.0)


# ================= benchmark_metrics reused gives same excess as fresh evaluate

def test_benchmark_metrics_reuse_matches_fresh_evaluate():
    """Precomputing benchmark_metrics and passing it to evaluate must produce the
    same excess_return as letting evaluate run the benchmark fresh."""
    src = _simple_source()
    cfg = Config()

    # fresh — benchmark is computed internally
    fresh = evaluate(_flat_factory, src, cfg)

    # reused — caller precomputes and passes bench_metrics
    bm = benchmark_metrics(src, cfg)
    reused = evaluate(_flat_factory, src, cfg, bench_metrics=bm)

    assert reused.excess_return == pytest.approx(fresh.excess_return, abs=1e-9)
    assert reused.excess_sharpe == pytest.approx(fresh.excess_sharpe, abs=1e-9)
    assert reused.benchmark_return == pytest.approx(fresh.benchmark_return, abs=1e-9)
    assert reused.benchmark_sharpe == pytest.approx(fresh.benchmark_sharpe, abs=1e-9)
