"""TG-19 — EvolutionResult.build() and evolve() error path.

Covers:
- EvolutionResult.build() returns a Strategy whose type matches the registered
  strategy name (i.e. the best genome is wired in correctly).
- evolve() raises ValueError when the supplied parameter space produces no valid
  genome (e.g. every SMA combo has fast >= slow, which SmaCrossover rejects).
"""

from __future__ import annotations

import pytest

from trade_bot.lab.evolution import EvolutionResult, evolve
from trade_bot.strategies.base import Strategy
from trade_bot.strategies.sma_crossover import SmaCrossover


# ---------------------------------------------------------------------------
# TG-19a  EvolutionResult.build() returns a Strategy with the best genome
# ---------------------------------------------------------------------------

class TestEvolutionResultBuild:
    """EvolutionResult.build() must instantiate the correct Strategy subclass
    using the stored best_genome values."""

    def test_build_returns_strategy(self):
        """build() returns an object that is a Strategy instance."""
        result = EvolutionResult(
            strategy="sma",
            best_genome={"fast": 10, "slow": 50},
            best_fitness=0.05,
        )
        strat = result.build()
        assert isinstance(strat, Strategy)

    def test_build_returns_correct_subtype(self):
        """build() for 'sma' returns a SmaCrossover instance."""
        result = EvolutionResult(
            strategy="sma",
            best_genome={"fast": 10, "slow": 50},
            best_fitness=0.05,
        )
        strat = result.build()
        assert isinstance(strat, SmaCrossover)

    def test_build_applies_best_genome(self):
        """The returned Strategy reflects the best_genome parameters exactly."""
        result = EvolutionResult(
            strategy="sma",
            best_genome={"fast": 5, "slow": 200},
            best_fitness=0.12,
        )
        strat = result.build()
        assert isinstance(strat, SmaCrossover)
        assert strat.fast == 5
        assert strat.slow == 200

    def test_build_called_twice_returns_fresh_instances(self):
        """Each call to build() returns an independent Strategy object."""
        result = EvolutionResult(
            strategy="sma",
            best_genome={"fast": 10, "slow": 100},
            best_fitness=0.08,
        )
        s1 = result.build()
        s2 = result.build()
        assert s1 is not s2


# ---------------------------------------------------------------------------
# TG-19b  evolve() raises ValueError when no valid genome can be built
# ---------------------------------------------------------------------------

class TestEvolveRaisesOnAllInvalidSpace:
    """evolve() must raise ValueError when the parameter space yields no valid
    genomes — here by providing an SMA space where every fast >= slow."""

    # A space where every (fast, slow) combination satisfies fast >= slow,
    # which SmaCrossover.__init__ rejects with ValueError.
    ALL_INVALID_SMA_SPACE = {
        "fast": [100, 150, 200],
        "slow": [10, 20, 50],   # every combo: fast > slow → invalid
    }

    def test_raises_value_error(self):
        """evolve() must raise ValueError when no valid genome exists."""
        with pytest.raises(ValueError):
            evolve(
                "sma",
                fitness_fn=lambda g: 0.0,
                space=self.ALL_INVALID_SMA_SPACE,
                population=10,
                generations=5,
                seed=42,
            )

    def test_error_message_mentions_strategy(self):
        """The ValueError message should reference the strategy name."""
        with pytest.raises(ValueError, match="sma"):
            evolve(
                "sma",
                fitness_fn=lambda g: 0.0,
                space=self.ALL_INVALID_SMA_SPACE,
                population=10,
                generations=5,
                seed=0,
            )
