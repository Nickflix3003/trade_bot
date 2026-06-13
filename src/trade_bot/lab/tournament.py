"""Rank many methods across many markets — rewarding consistency, not luck.

A strategy that wins one market spectacularly and loses everywhere else is not a
good bot. The tournament therefore ranks by *robustness*: how reliably a method
beats buy-and-hold across the whole market set (mean excess Sharpe, win-rate vs
benchmark, and worst-case behaviour), not by a single headline number.
"""

from __future__ import annotations

import math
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
    beat_pvalue: float  # one-sided binomial p that the beat-rate exceeds a coin flip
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
        """Consistency-weighted skill: a risk-adjusted core (mean excess Sharpe minus
        its spread) plus a reliability term using the SAME beat-rate the leaderboard
        displays and tests for significance (excess *return* > 0), so the score, the
        'Beat-rate' column, and the p-value all agree on what 'beat' means."""
        ex = [r.excess_sharpe for r in rs]
        mean_ex = statistics.fmean(ex)
        spread = statistics.pstdev(ex) if len(ex) > 1 else 0.0
        win_rate = sum(r.beat_benchmark for r in rs) / len(rs)
        return mean_ex - 0.5 * spread + 0.5 * (win_rate - 0.5)

    def rows(self) -> list[TournamentRow]:
        from .significance import beat_rate_pvalue

        out: list[TournamentRow] = []
        for name, rs in self._by_strategy().items():
            n = len(rs)
            ex_ret = [r.excess_return for r in rs]
            wins = sum(r.beat_benchmark for r in rs)
            out.append(TournamentRow(
                strategy=name,
                n_markets=n,
                mean_excess_return=statistics.fmean(ex_ret),
                median_excess_return=statistics.median(ex_ret),
                mean_sharpe=statistics.fmean(r.sharpe for r in rs),
                mean_excess_sharpe=statistics.fmean(r.excess_sharpe for r in rs),
                win_rate_vs_benchmark=wins / n,
                beat_pvalue=beat_rate_pvalue(wins, n, 0.5),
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
            "Mean Sharpe | Beat-rate | p(>50%) | Worst exc. | Worst DD |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for i, r in enumerate(rows, 1):
            sig = "*" if r.beat_pvalue < 0.05 else ""
            lines.append(
                f"| {i} | `{r.strategy}` | {r.n_markets} | {r.robust_score:+.2f} | "
                f"{r.mean_excess_return*100:+.1f}% | {r.median_excess_return*100:+.1f}% | "
                f"{r.mean_sharpe:.2f} | {r.win_rate_vs_benchmark*100:.0f}% | "
                f"{r.beat_pvalue:.2f}{sig} | "
                f"{r.worst_excess_return*100:+.1f}% | {r.worst_max_dd*100:.1f}% |"
            )
        lines.append("")
        lines.append("_`p(>50%)` = one-sided binomial that the method beats buy-and-hold more "
                     "than half the time (\\* p<0.05). Tuned/evolved rows are the **best of many** "
                     "configs picked on training data, so their edge is inflated by selection — a "
                     "high beat-rate here is necessary but not sufficient evidence of real skill._")
        return "\n".join(lines)

    def regime_split(self, method: str = "sma") -> dict:
        """Group markets by their buy-and-hold return (up / flat / down) and report a
        SINGLE pre-registered method's beat-rate in each regime, with a binomial
        p-value vs a coin flip.

        Using one a-priori method (default the default-parameter trend follower) — not
        "did ANY of N methods win" — is what keeps this honest: under the null, the
        "any of N" rate is ~1-0.5^N ≈ 100% and proves nothing.
        """
        from .significance import beat_rate_pvalue

        rows = [r for r in self.results if r.strategy_name == method]
        if not rows:
            return {}

        def regime(b: float) -> str:
            if b >= 0.10:
                return "up (≥ +10%)"
            if b <= -0.10:
                return "down (≤ −10%)"
            return "flat (−10%..+10%)"

        buckets: dict[str, list[EvalResult]] = {}
        for r in rows:
            buckets.setdefault(regime(r.benchmark_return), []).append(r)

        out: dict[str, dict] = {}
        for reg, rs in buckets.items():
            n = len(rs)
            wins = sum(r.beat_benchmark for r in rs)
            out[reg] = {
                "method": method,
                "n": n,
                "wins": wins,
                "beat_rate": wins / n,
                "mean_excess": statistics.fmean(r.excess_return for r in rs),
                "pvalue": beat_rate_pvalue(wins, n, 0.5),
            }
        return out

    def render_regime_split(self, method: str = "sma",
                            title: str = "Does one pre-registered bot earn its keep by regime?") -> str:
        split = self.regime_split(method)
        if not split:
            return f"## {title}\n\n_(no results for method `{method}` in this run)_"
        order = ["up (≥ +10%)", "flat (−10%..+10%)", "down (≤ −10%)"]
        lines = [f"## {title}", "",
                 f"A single, a-priori-chosen method (`{method}`, default parameters — **not** "
                 "cherry-picked) vs buy-and-hold, by how buy-and-hold itself did. "
                 "p = one-sided binomial vs a coin flip; under the null the beat-rate is 50%.",
                 "",
                 "| Market regime | Markets | Beat-rate | Mean excess | p (vs 50%) |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for reg in order:
            if reg not in split:
                continue
            d = split[reg]
            sig = " *" if d["pvalue"] < 0.05 else ""
            lines.append(
                f"| {reg} | {d['n']} | {d['wins']}/{d['n']} ({d['beat_rate']*100:.0f}%) | "
                f"{d['mean_excess']*100:+.1f}% | {d['pvalue']:.2f}{sig} |"
            )
        lines.append("")
        lines.append("_\\* significant at p<0.05. With only a handful of markets per regime, "
                     "treat these as suggestive, not proven._")
        return "\n".join(lines)

    def render_overfitting_check(self, trials_by_method: dict | None = None,
                                 periods_per_year: int = 252,
                                 title: str = "Overfitting check — deflated Sharpe") -> str:
        """Per-method Probabilistic and Deflated Sharpe. DSR deflates the Sharpe for the
        number of configs that were searched (``trials_by_method``); DSR < 0.5 means the
        edge is indistinguishable from the best-of-N you'd expect from noise."""
        from .significance import deflated_sharpe_ratio, probabilistic_sharpe_ratio

        trials_by_method = trials_by_method or {}
        sqrt_ppy = math.sqrt(periods_per_year)
        lines = [f"## {title}", "",
                 "Sharpe deflated for the number of configurations searched "
                 "(Bailey & López de Prado). PSR = P(true Sharpe > 0); DSR = P(Sharpe > "
                 "the best-of-N-trials you'd expect by luck). **DSR < 0.50 ⇒ likely overfit.**",
                 "",
                 "| Method | Trials | Mean Sharpe | PSR | DSR | Verdict |",
                 "| --- | ---: | ---: | ---: | ---: | --- |"]
        for name, rs in self._by_strategy().items():
            if name == "buy_and_hold":
                continue
            ann = [r.sharpe for r in rs]
            pp = [s / sqrt_ppy for s in ann]  # per-period Sharpe for the formula
            mean_pp = statistics.fmean(pp)
            std_pp = statistics.pstdev(pp) if len(pp) > 1 else 0.5 / sqrt_ppy
            n_obs = int(statistics.median(r.n_periods for r in rs)) or 2
            n_trials = trials_by_method.get(name, 1)
            psr = probabilistic_sharpe_ratio(mean_pp, n_obs)
            dsr = deflated_sharpe_ratio(mean_pp, n_obs, max(1, n_trials), std_pp) if n_trials > 1 else psr
            verdict = "likely overfit" if dsr < 0.5 else "survives"
            lines.append(f"| `{name}` | {n_trials} | {statistics.fmean(ann):.2f} | "
                         f"{psr:.2f} | {dsr:.2f} | {verdict} |")
        return "\n".join(lines)

    def render_by_mood(self, method: str = "sma",
                       title: str = "Per-mood consistency (mean ± std across seeds)") -> str:
        """For a pre-registered method, the mean ± std of excess return per synthetic
        mood across its seeds — with enough seeds this is a confidence interval, and a
        small std means the per-mood result is real rather than one lucky seed."""
        by_mood: dict[str, list[float]] = {}
        for r in self.results:
            if r.strategy_name == method and r.market_name.startswith("synth:"):
                by_mood.setdefault(r.market_name.split(":")[1], []).append(r.excess_return)
        if not by_mood:
            return f"## {title}\n\n_(no synthetic results for `{method}`)_"
        lines = [f"## {title}", "",
                 f"Method `{method}` (default params). ± is the standard deviation across seeds.",
                 "",
                 "| Mood | Seeds | Mean excess | Std | Min..Max |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for mood in sorted(by_mood):
            xs = by_mood[mood]
            mean = statistics.fmean(xs)
            std = statistics.pstdev(xs) if len(xs) > 1 else 0.0
            lines.append(f"| {mood} | {len(xs)} | {mean*100:+.1f}% | {std*100:.1f}% | "
                         f"{min(xs)*100:+.1f}%..{max(xs)*100:+.1f}% |")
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
