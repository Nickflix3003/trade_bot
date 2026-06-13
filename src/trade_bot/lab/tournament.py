"""Rank many methods across many markets — rewarding consistency, not luck.

A strategy that wins one market spectacularly and loses everywhere else is not a
good bot. The tournament therefore ranks by *robustness*: how reliably a method
beats buy-and-hold across the whole market set (mean excess Sharpe, win-rate vs
benchmark, and worst-case behaviour), not by a single headline number.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .evaluation import EvalResult


@dataclass
class TournamentRow:
    strategy: str
    n_markets: int
    mean_excess_return: float
    median_excess_return: float
    mean_sharpe: float
    mean_excess_sharpe: float
    win_rate_vs_benchmark: float
    worst_excess_return: float
    worst_max_dd: float
    robust_score: float


class Tournament:
    def __init__(self, results: list[EvalResult]) -> None:
        self.results = results

    def _by_strategy(self) -> dict[str, list[EvalResult]]:
        groups: dict[str, list[EvalResult]] = {}
        for r in self.results:
            groups.setdefault(r.strategy_name, []).append(r)
        return groups

    @staticmethod
    def _robust_score(rs: list[EvalResult]) -> float:
        """Consistency-weighted skill: mean excess Sharpe, penalised by its spread
        and by the win-rate (so a method must beat the baseline *reliably*)."""
        ex = [r.excess_sharpe for r in rs]
        mean_ex = statistics.fmean(ex)
        spread = statistics.pstdev(ex) if len(ex) > 1 else 0.0
        win_rate = sum(r.beat_benchmark for r in rs) / len(rs)
        return mean_ex - 0.5 * spread + 0.5 * (win_rate - 0.5)

    def rows(self) -> list[TournamentRow]:
        out: list[TournamentRow] = []
        for name, rs in self._by_strategy().items():
            n = len(rs)
            ex_ret = [r.excess_return for r in rs]
            out.append(TournamentRow(
                strategy=name,
                n_markets=n,
                mean_excess_return=statistics.fmean(ex_ret),
                median_excess_return=statistics.median(ex_ret),
                mean_sharpe=statistics.fmean(r.sharpe for r in rs),
                mean_excess_sharpe=statistics.fmean(r.excess_sharpe for r in rs),
                win_rate_vs_benchmark=sum(r.beat_benchmark for r in rs) / n,
                worst_excess_return=min(ex_ret),
                worst_max_dd=max(r.max_drawdown for r in rs),
                robust_score=self._robust_score(rs),
            ))
        out.sort(key=lambda r: r.robust_score, reverse=True)
        return out

    def render(self, title: str = "Tournament — robustness leaderboard") -> str:
        rows = self.rows()
        lines = [
            f"## {title}",
            "",
            "Ranked by **robust score** = mean excess Sharpe − ½·spread + ½·(win-rate − 50%). "
            "Higher = beats buy-and-hold more *reliably* across markets.",
            "",
            "| Rank | Method | Markets | Robust | Mean exc. ret | Median exc. ret | "
            "Mean Sharpe | Beat-rate | Worst exc. | Worst DD |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for i, r in enumerate(rows, 1):
            lines.append(
                f"| {i} | `{r.strategy}` | {r.n_markets} | {r.robust_score:+.2f} | "
                f"{r.mean_excess_return*100:+.1f}% | {r.median_excess_return*100:+.1f}% | "
                f"{r.mean_sharpe:.2f} | {r.win_rate_vs_benchmark*100:.0f}% | "
                f"{r.worst_excess_return*100:+.1f}% | {r.worst_max_dd*100:.1f}% |"
            )
        return "\n".join(lines)

    def regime_split(self) -> dict:
        """Group markets by their buy-and-hold return (up / flat / down) and report
        how often *some* active method beat buy-and-hold in each regime.

        This is the headline insight: active management earns its keep in bad and
        choppy markets, while in strong up-markets buy-and-hold is hard to beat.
        """
        # benchmark return for a market = total_return - excess_return (same for all rows)
        bench: dict[str, float] = {}
        active_by_market: dict[str, list[EvalResult]] = {}
        for r in self.results:
            bench[r.market_name] = r.total_return - r.excess_return
            if r.strategy_name != "buy_and_hold":
                active_by_market.setdefault(r.market_name, []).append(r)

        def regime(b: float) -> str:
            if b >= 0.10:
                return "up (≥ +10%)"
            if b <= -0.10:
                return "down (≤ −10%)"
            return "flat (−10%..+10%)"

        out: dict[str, dict] = {}
        for market, b in bench.items():
            reg = regime(b)
            actives = active_by_market.get(market, [])
            beat = any(a.excess_return > 0 for a in actives)
            best = max(actives, key=lambda a: a.excess_return).excess_return if actives else 0.0
            d = out.setdefault(reg, {"n": 0, "active_beat": 0, "best_excess_sum": 0.0})
            d["n"] += 1
            d["active_beat"] += int(beat)
            d["best_excess_sum"] += best
        return out

    def render_regime_split(self, title: str = "Where does an active bot earn its keep?") -> str:
        split = self.regime_split()
        order = ["up (≥ +10%)", "flat (−10%..+10%)", "down (≤ −10%)"]
        lines = [f"## {title}", "",
                 "Markets grouped by how buy-and-hold itself did. "
                 "“Active beat-rate” = share of markets where *some* active method beat buy-and-hold.",
                 "",
                 "| Market regime | Markets | Active beat-rate | Avg best active excess |",
                 "| --- | ---: | ---: | ---: |"]
        for reg in order:
            if reg not in split:
                continue
            d = split[reg]
            lines.append(
                f"| {reg} | {d['n']} | {d['active_beat']}/{d['n']} "
                f"({d['active_beat']/d['n']*100:.0f}%) | {d['best_excess_sum']/d['n']*100:+.1f}% |"
            )
        return "\n".join(lines)

    def render_by_market(self, title: str = "Who wins each market mood?") -> str:
        """For each market, the strategy with the highest excess return."""
        by_market: dict[str, list[EvalResult]] = {}
        for r in self.results:
            by_market.setdefault(r.market_name, []).append(r)
        lines = [f"## {title}", "",
                 "| Market | Winner | Excess return | Sharpe | Trades |",
                 "| --- | --- | ---: | ---: | ---: |"]
        for market in sorted(by_market):
            best = max(by_market[market], key=lambda r: r.excess_return)
            lines.append(
                f"| `{market}` | `{best.strategy_name}` | {best.excess_return*100:+.1f}% | "
                f"{best.sharpe:.2f} | {best.num_trades} |"
            )
        return "\n".join(lines)
