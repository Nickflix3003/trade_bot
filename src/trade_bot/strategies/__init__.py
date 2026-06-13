"""Pluggable trading strategies.

Every strategy implements :meth:`Strategy.on_bar`, returning the *complete*
desired portfolio as a list of :class:`~trade_bot.types.Signal` (target weights).
Symbols omitted from the return value are treated as a 0% target (flat). The
engine diffs these targets against current holdings; the risk manager and sizer
turn the diff into orders. Strategies therefore contain only *decision* logic and
are trivially unit-testable.
"""

from __future__ import annotations

from .base import Strategy, StrategyContext
from .buy_and_hold import BuyAndHold
from .sma_crossover import SmaCrossover
from .momentum import Momentum
from .mean_reversion import MeanReversion
from .bollinger import BollingerBands
from .pairs import PairsTrading
from .regime_switch import RegimeSwitch
from .team import TeamOfBots

#: name -> factory, used by the CLI and tests
STRATEGIES: dict[str, type[Strategy]] = {
    "buy_and_hold": BuyAndHold,
    "sma": SmaCrossover,
    "momentum": Momentum,
    "mean_reversion": MeanReversion,
    "bollinger": BollingerBands,
    "pairs": PairsTrading,
    "regime_switch": RegimeSwitch,
    "team": TeamOfBots,
}


def build_strategy(name: str, **kwargs) -> Strategy:
    """Instantiate a strategy by registry name."""
    try:
        cls = STRATEGIES[name]
    except KeyError:
        raise KeyError(
            f"Unknown strategy {name!r}. Available: {', '.join(sorted(STRATEGIES))}"
        ) from None
    return cls(**kwargs)


__all__ = [
    "Strategy",
    "StrategyContext",
    "BuyAndHold",
    "SmaCrossover",
    "Momentum",
    "MeanReversion",
    "BollingerBands",
    "PairsTrading",
    "RegimeSwitch",
    "TeamOfBots",
    "STRATEGIES",
    "build_strategy",
]
