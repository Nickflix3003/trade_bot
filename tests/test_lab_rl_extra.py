"""Extra tests for train_rl_strategy error paths (TG-05).

TG-05a: raises ValueError when all supplied markets are multi-symbol
        (envs_from_markets skips them, leaving an empty list).
TG-05b: raises ValueError for an unknown method name when valid markets exist.
"""

from __future__ import annotations

import pytest

from trade_bot.lab import markets as M
from trade_bot.lab.rl_strategy import train_rl_strategy


class TestTrainRLStrategyErrors:
    def test_no_single_symbol_markets_raises(self):
        """Passing only multi-symbol markets yields an empty env list and raises."""
        multi_symbol_markets = M.portfolio_markets(seeds=(1,))
        # sanity-check: all markets here have more than one symbol
        for mkt in multi_symbol_markets:
            assert len(mkt.symbols) > 1, f"{mkt.name} unexpectedly has one symbol"

        with pytest.raises(ValueError, match="no single-symbol training markets available for RL"):
            train_rl_strategy("dqn", multi_symbol_markets)

    def test_unknown_method_raises(self):
        """A valid set of single-symbol markets but an unrecognised method name raises."""
        single_symbol_markets = M.synthetic_markets(seeds=(1,))[:1]
        # sanity-check: these are single-symbol
        for mkt in single_symbol_markets:
            assert len(mkt.symbols) == 1, f"{mkt.name} unexpectedly has multiple symbols"

        with pytest.raises(ValueError, match="unknown RL method"):
            train_rl_strategy("gradient_boosting", single_symbol_markets)
