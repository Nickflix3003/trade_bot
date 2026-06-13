"""Human-facing reporting: a markdown summary with an ASCII equity curve.

Pure-stdlib so a report renders anywhere. An optional matplotlib helper saves a
PNG when the ``plot`` extra is installed, but it is never required.
"""

from __future__ import annotations

import math

from .engine import RunResult
from .metrics import Metrics

_BLOCKS = "▁▂▃▄▅▆▇█"


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _ratio(x: float) -> str:
    if math.isinf(x):
        return "∞"
    return f"{x:.2f}"


def _downsample(values: list[float], width: int) -> list[float]:
    n = len(values)
    if n <= width:
        return list(values)
    return [values[int(i * (n - 1) / (width - 1))] for i in range(width)]


def sparkline(values: list[float], width: int = 60) -> str:
    """A one-line block-character sparkline of the series."""
    if not values:
        return ""
    pts = _downsample(values, width)
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1.0
    return "".join(_BLOCKS[min(7, int((v - lo) / span * 7))] for v in pts)


def ascii_equity_curve(values: list[float], width: int = 70, height: int = 14) -> str:
    """A multi-line ASCII chart of an equity (or any) series."""
    if not values:
        return "(no data)"
    cols = _downsample(values, width)
    lo, hi = min(cols), max(cols)
    span = (hi - lo) or 1.0
    grid = [[" "] * len(cols) for _ in range(height)]
    for x, v in enumerate(cols):
        level = (v - lo) / span
        y = height - 1 - int(round(level * (height - 1)))
        grid[y][x] = "●"
    lines = []
    for r, row in enumerate(grid):
        if r == 0:
            label = f"{hi:>13,.0f} "
        elif r == height - 1:
            label = f"{lo:>13,.0f} "
        else:
            label = " " * 14
        lines.append(label + "".join(row))
    return "\n".join(lines)


def format_metrics_table(metrics: Metrics, benchmark: Metrics | None = None) -> str:
    """A markdown table of metrics, optionally side-by-side with a benchmark."""
    rows: list[tuple[str, str, str]] = [
        ("Total return", _pct(metrics.total_return),
         _pct(benchmark.total_return) if benchmark else ""),
        ("CAGR", _pct(metrics.cagr), _pct(benchmark.cagr) if benchmark else ""),
        ("Ann. volatility", _pct(metrics.ann_volatility),
         _pct(benchmark.ann_volatility) if benchmark else ""),
        ("Sharpe", _ratio(metrics.sharpe), _ratio(benchmark.sharpe) if benchmark else ""),
        ("Sortino", _ratio(metrics.sortino), _ratio(benchmark.sortino) if benchmark else ""),
        ("Max drawdown", _pct(metrics.max_drawdown),
         _pct(benchmark.max_drawdown) if benchmark else ""),
        ("Max DD duration (bars)", str(metrics.max_drawdown_duration),
         str(benchmark.max_drawdown_duration) if benchmark else ""),
        ("Calmar", _ratio(metrics.calmar), _ratio(benchmark.calmar) if benchmark else ""),
        ("Trades", str(metrics.num_trades), str(benchmark.num_trades) if benchmark else ""),
        ("Win rate", _pct(metrics.win_rate), _pct(benchmark.win_rate) if benchmark else ""),
        ("Profit factor", _ratio(metrics.profit_factor),
         _ratio(benchmark.profit_factor) if benchmark else ""),
        ("Avg win / loss", f"{_money(metrics.avg_win)} / {_money(metrics.avg_loss)}",
         f"{_money(benchmark.avg_win)} / {_money(benchmark.avg_loss)}" if benchmark else ""),
    ]
    if benchmark:
        out = ["| Metric | Strategy | Benchmark |", "| --- | ---: | ---: |"]
        out += [f"| {name} | {a} | {b} |" for name, a, b in rows]
    else:
        out = ["| Metric | Value |", "| --- | ---: |"]
        out += [f"| {name} | {a} |" for name, a, _ in rows]
    return "\n".join(out)


def render_report(
    result: RunResult,
    benchmark: RunResult | None = None,
    *,
    title: str | None = None,
) -> str:
    m = result.metrics
    dates = result.dates()
    period = ""
    if dates:
        period = f"{dates[0].date()} → {dates[-1].date()}  ({len(dates)} bars)"

    title = title or f"Backtest report — {result.strategy_name}"
    parts: list[str] = [
        f"# {title}",
        "",
        "> ⚠️  **PAPER TRADING — FAKE MONEY.** These results are a simulation. "
        "Backtest/paper profit is *not* real profit. See `SAFETY.md`.",
        "",
        f"- **Strategy:** `{result.strategy_name}`",
        f"- **Data source:** `{result.data_source_name}`",
        f"- **Period:** {period}",
        f"- **Starting equity:** {_money(result.starting_equity)}",
        f"- **Final equity:** {_money(result.final_equity)}",
        f"- **Net P&L:** {_money(result.final_equity - result.starting_equity)} "
        f"({_pct(m.total_return)})",
    ]
    if result.halted:
        parts.append(f"- **🛑 Risk halt triggered:** {result.halt_reason}")
    parts += ["", "## Metrics", "", format_metrics_table(m, benchmark and benchmark.metrics), ""]

    parts += ["## Equity curve", "", "```", ascii_equity_curve(result.equity_values()), "```", ""]
    parts += [f"Sparkline: `{sparkline(result.equity_values())}`", ""]

    if benchmark is not None:
        delta = result.metrics.total_return - benchmark.metrics.total_return
        verdict = "beat" if delta > 0 else "trailed"
        parts += [
            f"**vs benchmark (`{benchmark.strategy_name}`):** strategy {verdict} the "
            f"benchmark by {_pct(abs(delta))} total return.",
            "",
        ]

    parts += [
        "## Notes",
        "",
        f"- Costs modelled: slippage {result.config.slippage_bps:.1f} bps, "
        f"commission {_money(result.config.commission_per_share)}/share.",
        f"- {len(result.fills)} fills, {m.num_trades} closed round-trip trades.",
        "- Open positions at the end are marked-to-market in final equity.",
        "",
    ]
    return "\n".join(parts)


def render_leaderboard(results: list[RunResult]) -> str:
    """A markdown table ranking several runs by total return."""
    ranked = sorted(results, key=lambda r: r.metrics.total_return, reverse=True)
    out = [
        "| Rank | Strategy | Total return | CAGR | Sharpe | Max DD | Trades |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, r in enumerate(ranked, start=1):
        m = r.metrics
        out.append(
            f"| {i} | `{r.strategy_name}` | {_pct(m.total_return)} | {_pct(m.cagr)} | "
            f"{_ratio(m.sharpe)} | {_pct(m.max_drawdown)} | {m.num_trades} |"
        )
    return "\n".join(out)


def save_equity_plot(result: RunResult, path: str, benchmark: RunResult | None = None) -> str:
    """Save a PNG of the equity curve (requires the optional ``plot`` extra)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib not installed; `pip install 'trade-bot[plot]'`") from exc

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result.dates(), result.equity_values(), label=result.strategy_name)
    if benchmark is not None:
        ax.plot(benchmark.dates(), benchmark.equity_values(), label=benchmark.strategy_name,
                linestyle="--", alpha=0.8)
    ax.set_title("Equity curve (PAPER — fake money)")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
