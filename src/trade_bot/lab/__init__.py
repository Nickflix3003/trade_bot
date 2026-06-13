"""trade_bot.lab — a research lab on top of the paper-trading engine.

Everything here is still PAPER-ONLY. The lab adds:

* **markets** — a factory of genuinely different market "moods" (synthetic
  regimes: bull / bear-crash / sideways-mean-reverting / high-vol panic / etc.)
  plus cached real data (US equities, crypto). The discriminating test set.
* **features** — leak-free (expanding/rolling) feature engineering for agents.
* **walkforward** — train/validation/test splitting so a "better bot" is judged
  on data it never trained on (the single most important anti-self-deception tool).
* **evaluation / tournament** — run any strategy through the *real* engine on a
  market and rank everything fairly, scored by *excess over buy-and-hold*.
* **search / evolution** — many versions of the bot: grid/random search + a
  genetic algorithm over strategy parameters.
* **env / agents** — a gym-style trading environment and deep-RL agents (DQN, PPO)
  whose learned policy is wrapped as a normal Strategy and evaluated through the
  same engine as everyone else.

The RL pieces import torch lazily, so importing ``trade_bot.lab`` stays light.
"""

from __future__ import annotations

from .markets import Market, all_markets, synthetic_markets
from .walkforward import Split, walk_forward_splits, train_test_split
from .evaluation import EvalResult, evaluate, evaluate_excess
from .tournament import Tournament, TournamentRow

__all__ = [
    "Market",
    "all_markets",
    "synthetic_markets",
    "Split",
    "walk_forward_splits",
    "train_test_split",
    "EvalResult",
    "evaluate",
    "evaluate_excess",
    "Tournament",
    "TournamentRow",
]
