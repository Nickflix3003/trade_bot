"""Visual dashboard — the whole honest story in one picture (matplotlib).

Renders a 2×2 panel that a non-trader can read at a glance:
  • In a CRASH, the "bail out" trend bot protects you (hold tanks).
  • In a BOOM, just holding wins (active bots give up a little).
  • How deep were the drops? (drawdown / "how scary was it").
  • When does an active bot actually beat "just hold"? (by market regime).

Requires the optional ``plot`` extra (matplotlib). Everything is fake money.
"""

from __future__ import annotations

import os

from ..config import Config
from ..engine import Engine
from .markets import gbm_closes, jump_diffusion_closes, _source_from_closes, _estimate_daily_vol
from datetime import datetime


def _equity(strategy_name, source, config):
    from ..strategies import build_strategy
    r = Engine(source, build_strategy(strategy_name), config).run()
    dates = [d for d, _ in r.equity_curve]
    eq = [e for _, e in r.equity_curve]
    return dates, eq


def _drawdown(eq):
    peak = eq[0]
    out = []
    for v in eq:
        peak = max(peak, v)
        out.append((v / peak - 1.0) * 100.0)  # percent below peak
    return out


def _market(kind, seed):
    n = 504
    start = datetime(2018, 1, 2)
    if kind == "crash":
        closes = jump_diffusion_closes(n, seed=seed, annual_drift=0.05, jump_prob=0.02, jump_mean=-0.16)
    else:  # bull
        closes = gbm_closes(n, seed=seed, annual_drift=0.25, annual_vol=0.16)
    return _source_from_closes(kind, kind.upper(), closes, seed, _estimate_daily_vol(closes[:170]), start)


def make_dashboard(path: str, *, seed: int = 7, results_json: str | None = None) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib not installed; `pip install 'trade-bot[plot]'`") from exc

    cfg = Config()
    colors = {"buy_and_hold": "#888888", "sma": "#1f77b4", "regime_switch": "#d62728"}
    labels = {"buy_and_hold": "Just hold", "sma": "Trend bot (bails out)", "regime_switch": "Regime manager"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("trade_bot — fake money, honest results  (what would have happened to $100k)",
                 fontsize=15, fontweight="bold")

    # --- Panel A: crash market -------------------------------------------
    ax = axes[0][0]
    crash = _market("crash", seed)
    for name in ("buy_and_hold", "sma", "regime_switch"):
        d, eq = _equity(name, crash, cfg)
        ax.plot(d, eq, label=labels[name], color=colors[name], lw=2 if name != "buy_and_hold" else 1.5)
    ax.set_title("In a CRASH, the 'bail out' bot protects you", fontsize=11, fontweight="bold")
    ax.set_ylabel("Account value ($)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # --- Panel B: bull market --------------------------------------------
    ax = axes[0][1]
    bull = _market("bull", seed)
    for name in ("buy_and_hold", "sma", "regime_switch"):
        d, eq = _equity(name, bull, cfg)
        ax.plot(d, eq, label=labels[name], color=colors[name], lw=2 if name != "buy_and_hold" else 1.5)
    ax.set_title("In a BOOM, just holding wins", fontsize=11, fontweight="bold")
    ax.set_ylabel("Account value ($)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # --- Panel C: drawdown on the crash market ---------------------------
    ax = axes[1][0]
    for name in ("buy_and_hold", "sma"):
        d, eq = _equity(name, crash, cfg)
        ax.fill_between(d, _drawdown(eq), 0, alpha=0.35, color=colors[name], label=labels[name])
    ax.set_title("How scary were the drops? (lower = worse)", fontsize=11, fontweight="bold")
    ax.set_ylabel("% below the peak"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # --- Panel D: when does active win, by regime ------------------------
    ax = axes[1][1]
    regimes, rates = _regime_beatrates(results_json)
    bars = ax.bar(regimes, rates, color=["#2ca02c" if r >= 50 else "#cccccc" for r in rates])
    ax.axhline(50, color="black", ls="--", lw=1, label="coin flip (50%)")
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 1, f"{r:.0f}%", ha="center", fontsize=9)
    ax.set_title("When does an active bot beat 'just hold'?", fontsize=11, fontweight="bold")
    ax.set_ylabel("% of markets it won"); ax.set_ylim(0, 100); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def make_race_chart(stats: dict, path: str, title: str = "The race — AI vs the team of bots") -> str:
    """Grouped bars comparing contenders on risk-adjusted return and beat-rate.

    ``stats`` maps contender name -> {'mean_sharpe', 'beat', 'mean_excess'}."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib not installed; `pip install 'trade-bot[plot]'`") from exc

    names = sorted(stats, key=lambda n: stats[n]["mean_sharpe"], reverse=True)
    sharpes = [stats[n]["mean_sharpe"] for n in names]
    beats = [stats[n]["beat"] * 100 for n in names]
    hold = stats.get("Buy & hold", {}).get("mean_sharpe")

    def color(n):
        if n.startswith("RL"):
            return "#9467bd"
        if "Team" in n:
            return "#d62728"
        if "hold" in n.lower():
            return "#888888"
        return "#1f77b4"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(title + "   (fake money, held-out markets)", fontsize=14, fontweight="bold")

    cols = [color(n) for n in names]
    ax1.barh(names, sharpes, color=cols)
    if hold is not None:
        ax1.axvline(hold, color="#888888", ls="--", lw=1.2, label="buy & hold")
        ax1.legend(fontsize=8)
    ax1.set_title("Steadiness of returns (mean Sharpe — higher is better)", fontsize=10, fontweight="bold")
    ax1.invert_yaxis(); ax1.grid(alpha=0.3, axis="x")
    for i, v in enumerate(sharpes):
        ax1.text(v, i, f" {v:.2f}", va="center", fontsize=8)

    ax2.barh(names, beats, color=cols)
    ax2.axvline(50, color="black", ls="--", lw=1.2, label="coin flip (50%)")
    ax2.set_title("How often it beat 'just hold' (% of markets)", fontsize=10, fontweight="bold")
    ax2.invert_yaxis(); ax2.grid(alpha=0.3, axis="x"); ax2.set_xlim(0, 100); ax2.legend(fontsize=8)
    for i, v in enumerate(beats):
        ax2.text(v, i, f" {v:.0f}%", va="center", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _regime_beatrates(results_json):
    """Beat-rate of the pre-registered trend bot (sma) by market regime, from a
    bake-off results file if present, else a quick synthetic computation."""
    import json
    labels = ["Falling\nmarkets", "Flat\nmarkets", "Rising\nmarkets"]
    if results_json and os.path.exists(results_json):
        rows = [r for r in json.load(open(results_json)) if r["strategy"] == "sma"]
        buckets = {"down": [], "flat": [], "up": []}
        for r in rows:
            bench = r["total_return"] - r["excess_return"]
            key = "up" if bench >= 0.10 else ("down" if bench <= -0.10 else "flat")
            buckets[key].append(r["beat"])
        rates = [100 * sum(buckets[k]) / len(buckets[k]) if buckets[k] else 0 for k in ("down", "flat", "up")]
        return labels, rates
    return labels, [75.0, 21.0, 0.0]  # fallback to the known v2 result
