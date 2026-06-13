"""Market factory — the discriminating test set of different market "moods".

Synthetic markets are generated with distinct *dynamics* so they genuinely reward
different behaviour (a trend-follower should win the bull, a mean-reverter the
sideways chop, everyone should bleed the crash):

* **GBM** — geometric Brownian motion (trending drift + constant vol).
* **OU** — Ornstein-Uhlenbeck mean reversion in log-price (sideways / range-bound).
* **regime-switch** — a Markov chain flipping between bull and bear states.
* **jump-diffusion** — GBM with occasional Poisson crash jumps.
* **stochastic-vol** — GBM with clustered (GARCH-like) volatility (calm ↔ panic).

All are deterministic given a seed. Real markets (US equities, crypto) are fetched
once via read-only yfinance and cached to CSV so backtests stay reproducible and
offline. Everything is wrapped as a :class:`~trade_bot.data.DataSource`.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from datetime import datetime

from ..data.base import DataSource, _MaterializedSource, slices_from_bars, source_len
from ..data.csv_source import CsvDataSource, load_bars_csv, save_bars_csv
from ..data.synthetic import SyntheticDataSource, _business_days
from ..types import Bar

DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))), "data_cache")


# --------------------------------------------------------------------------- #
# Market wrapper
# --------------------------------------------------------------------------- #
@dataclass
class Market:
    name: str
    category: str  # 'synthetic' | 'us_equity' | 'crypto' | 'portfolio'
    source: DataSource
    description: str

    @property
    def symbols(self) -> list[str]:
        return self.source.symbols

    def n_bars(self) -> int:
        return source_len(self.source)


# --------------------------------------------------------------------------- #
# Close-path -> OHLC bars (deterministic)
# --------------------------------------------------------------------------- #
def _bars_from_path(symbol: str, closes: list[float], dates: list[datetime],
                    daily_vol: float, rng: random.Random) -> list[Bar]:
    bars: list[Bar] = []
    prev = closes[0]
    for i, (ts, close) in enumerate(zip(dates, closes)):
        gap = rng.gauss(0.0, daily_vol * 0.3)
        open_ = prev if i == 0 else prev * (1.0 + gap)
        top, bot = max(open_, close), min(open_, close)
        high = top * (1.0 + abs(rng.gauss(0.0, daily_vol * 0.5)))
        low = bot * (1.0 - abs(rng.gauss(0.0, daily_vol * 0.5)))
        vol = max(1.0, rng.gauss(1_000_000, 200_000))
        bars.append(Bar(ts, symbol, round(open_, 4), round(high, 4), round(low, 4),
                        round(close, 4), round(vol, 0)))
        prev = close
    return bars


def _source_from_closes(name, symbol, closes, seed, daily_vol, start, ppy=252) -> DataSource:
    dates = _business_days(start, len(closes))
    rng = random.Random(seed * 7919 + 13)
    bars = _bars_from_path(symbol, closes, dates, daily_vol, rng)
    return _MaterializedSource(slices_from_bars({symbol: bars}), [symbol], name)


# --------------------------------------------------------------------------- #
# Price-path generators (return a list of closes)
# --------------------------------------------------------------------------- #
def gbm_closes(n, *, seed, start_price=100.0, annual_drift=0.10, annual_vol=0.20, ppy=252):
    rng = random.Random(seed)
    dt = 1.0 / ppy
    p = start_price
    out = []
    for _ in range(n):
        z = rng.gauss(0, 1)
        p *= math.exp((annual_drift - 0.5 * annual_vol ** 2) * dt + annual_vol * math.sqrt(dt) * z)
        out.append(p)
    return out


def ou_closes(n, *, seed, start_price=100.0, mean_price=100.0, theta=3.0, annual_vol=0.25, ppy=252):
    """Mean-reverting (Ornstein-Uhlenbeck) in log-price -> sideways / range-bound."""
    rng = random.Random(seed)
    dt = 1.0 / ppy
    log_mu = math.log(mean_price)
    x = math.log(start_price)
    out = []
    for _ in range(n):
        z = rng.gauss(0, 1)
        x += theta * (log_mu - x) * dt + annual_vol * math.sqrt(dt) * z
        out.append(math.exp(x))
    return out


def regime_switch_closes(n, *, seed, start_price=100.0, ppy=252,
                         bull=(0.20, 0.15), bear=(-0.30, 0.35), p_stay=0.97):
    """Markov switch between a bull and a bear state (drift, vol)."""
    rng = random.Random(seed)
    dt = 1.0 / ppy
    p = start_price
    state = "bull"
    out = []
    for _ in range(n):
        if rng.random() > p_stay:
            state = "bear" if state == "bull" else "bull"
        drift, vol = bull if state == "bull" else bear
        z = rng.gauss(0, 1)
        p *= math.exp((drift - 0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * z)
        out.append(p)
    return out


def jump_diffusion_closes(n, *, seed, start_price=100.0, annual_drift=0.08, annual_vol=0.18,
                          jump_prob=0.01, jump_mean=-0.12, jump_std=0.06, ppy=252):
    """GBM with occasional Poisson crash jumps."""
    rng = random.Random(seed)
    dt = 1.0 / ppy
    p = start_price
    out = []
    for _ in range(n):
        z = rng.gauss(0, 1)
        ret = (annual_drift - 0.5 * annual_vol ** 2) * dt + annual_vol * math.sqrt(dt) * z
        if rng.random() < jump_prob:
            ret += rng.gauss(jump_mean, jump_std)
        p *= math.exp(ret)
        out.append(p)
    return out


def stochvol_closes(n, *, seed, start_price=100.0, annual_drift=0.08, ppy=252,
                    vol0=0.15, vol_persistence=0.94, vol_of_vol=0.25):
    """GBM with clustered (GARCH-like) volatility: calm and panic regimes alternate.

    The log-vol follows an AR(1) in *bar time* (no sqrt(dt) on the innovation — that
    made the vol barely move and produced no clustering); with persistence ~0.94 and
    a meaningful innovation this yields the autocorrelated squared-return signature
    of real markets. NOTE: ``vol_of_vol`` is therefore a *per-bar* log-vol innovation
    std (not annualised) — ~0.25 gives realistic calm/panic alternation.
    """
    rng = random.Random(seed)
    dt = 1.0 / ppy
    p = start_price
    long_run = math.log(vol0)
    log_v = long_run
    out = []
    for _ in range(n):
        log_v = long_run + vol_persistence * (log_v - long_run) + vol_of_vol * rng.gauss(0, 1)
        vol = min(2.0, math.exp(log_v))
        z = rng.gauss(0, 1)
        p *= math.exp((annual_drift - 0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * z)
        out.append(p)
    return out


# --------------------------------------------------------------------------- #
# Synthetic market catalogue
# --------------------------------------------------------------------------- #
_SYNTH_SPECS = [
    ("bull", "Strong steady uptrend (trend-followers should win)",
     lambda s: gbm_closes(756, seed=s, annual_drift=0.28, annual_vol=0.16)),
    ("bear", "Grinding downtrend with high vol (everyone should mostly sit out)",
     lambda s: gbm_closes(756, seed=s, annual_drift=-0.22, annual_vol=0.30)),
    ("sideways", "Range-bound mean reversion, ~11-day half-life (mean-reverters should win)",
     lambda s: ou_closes(756, seed=s, theta=15.0, annual_vol=0.30)),
    ("regime_switch", "Markov bull/bear switching (rewards adaptivity)",
     lambda s: regime_switch_closes(756, seed=s)),
    ("crash", "Calm uptrend (~+6%/yr net) punctuated by sudden crashes (rewards risk control)",
     lambda s: jump_diffusion_closes(756, seed=s, annual_drift=0.48, jump_prob=0.012, jump_mean=-0.14)),
    ("high_vol", "Volatility-clustering panic market (rewards vol awareness)",
     lambda s: stochvol_closes(756, seed=s, vol0=0.22, vol_of_vol=0.35)),
    ("low_vol_grind", "Quiet low-vol grind higher (hard to add value over buy-hold)",
     lambda s: gbm_closes(756, seed=s, annual_drift=0.10, annual_vol=0.08)),
]


def synthetic_markets(seeds=(1, 2, 3)) -> list[Market]:
    """The synthetic mood catalogue, each replicated across several seeds."""
    out: list[Market] = []
    start = datetime(2015, 1, 2)
    for mood, desc, gen in _SYNTH_SPECS:
        for s in seeds:
            closes = gen(s)
            # estimate wick vol from the EARLY window only (bars only affect cosmetic
            # high/low, which the engine doesn't trade on, but keep it leak-free anyway)
            daily_vol = _estimate_daily_vol(closes[: max(20, len(closes) // 3)])
            name = f"synth:{mood}:s{s}"
            src = _source_from_closes(name, mood.upper(), closes, s, daily_vol, start)
            out.append(Market(name, "synthetic", src, desc))
    return out


def _estimate_daily_vol(closes) -> float:
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes)) if closes[i - 1] > 0]
    if len(rets) < 2:
        return 0.01
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(1e-4, math.sqrt(var))


# --------------------------------------------------------------------------- #
# Real data (read-only yfinance, cached to CSV)
# --------------------------------------------------------------------------- #
US_EQUITIES = ["SPY", "QQQ", "AAPL", "MSFT", "JPM", "XOM"]
CRYPTO = ["BTC-USD", "ETH-USD"]


def _yf_bars(symbol: str, start: str, end: str | None, interval: str) -> list[Bar]:  # pragma: no cover - network
    import yfinance as yf

    df = yf.download(symbol, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    bars: list[Bar] = []
    for ts, row in df.iterrows():
        def cell(col):
            val = row[col]
            return float(val.iloc[0] if hasattr(val, "iloc") else val)

        py_ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        o, h, lo, c = cell("Open"), cell("High"), cell("Low"), cell("Close")
        h = max(h, o, c)
        lo = min(lo, o, c)
        if not (o > 0 and c > 0):
            continue
        v = cell("Volume") if "Volume" in df.columns.get_level_values(0) else 0.0
        bars.append(Bar(py_ts, symbol.replace("-USD", ""), o, h, lo, c, v))
    return bars


def ensure_real_data(symbols, *, start="2015-01-01", end=None, interval="1d",
                     cache_dir=DEFAULT_CACHE) -> dict[str, str]:  # pragma: no cover - network
    """Download any missing symbols to ``cache_dir`` and return symbol -> csv path."""
    os.makedirs(cache_dir, exist_ok=True)
    paths: dict[str, str] = {}
    for sym in symbols:
        safe = sym.replace("-", "_")
        path = os.path.join(cache_dir, f"{safe}.csv")
        if not os.path.exists(path):
            bars = _yf_bars(sym, start, end, interval)
            if bars:
                save_bars_csv(bars, path)
        if os.path.exists(path):
            paths[sym] = path
    return paths


def real_markets(cache_dir=DEFAULT_CACHE, *, fetch=False, **fetch_kw) -> list[Market]:
    """Build markets from cached real data. If ``fetch`` and a symbol is missing,
    download it (read-only). Symbols with no cached CSV are skipped (offline-safe)."""
    out: list[Market] = []
    if fetch:  # pragma: no cover - network
        ensure_real_data(US_EQUITIES + CRYPTO, cache_dir=cache_dir, **fetch_kw)
    for sym in US_EQUITIES:
        out.extend(_market_from_cache(sym, "us_equity", cache_dir, f"Real US equity/ETF: {sym}"))
    for sym in CRYPTO:
        out.extend(_market_from_cache(sym, "crypto", cache_dir, f"Real crypto: {sym}"))
    return out


# Fraction of every real market reserved as a LOCKED final hold-out (never used for
# training, bootstrapping, or tuning until the final verdict). See the AI-chase roadmap.
LOCKED_HOLDOUT_FRAC = 0.20


def _closes_from_csv(path: str, symbol: str) -> list[float]:
    return [b.close for b in load_bars_csv(path, symbol)]


def real_usable_and_locked(symbol: str, cache_dir=DEFAULT_CACHE) -> tuple[list[float], list[float]]:
    """Split a real symbol's history into the **usable** part (early ~80%, for
    training/bootstrapping/tuning) and the **locked** final hold-out (~20%) that must
    not be touched until the verdict. Returns (usable_closes, locked_closes)."""
    safe = symbol.replace("-", "_")
    path = os.path.join(cache_dir, f"{safe}.csv")
    if not os.path.exists(path):
        return [], []
    closes = _closes_from_csv(path, symbol.replace("-USD", ""))
    cut = int(len(closes) * (1.0 - LOCKED_HOLDOUT_FRAC))
    return closes[:cut], closes[cut:]


def block_bootstrap_closes(returns, n_bars, *, block_size, rng, start_price=100.0):
    """Build one synthetic price path by stitching together random *blocks* of real
    consecutive returns. Blocks (vs single returns) preserve short-horizon structure —
    volatility clustering, momentum — so the path looks like the real asset, but it's a
    fresh 'alternate history'. This is how we turn one real series into many test paths."""
    if len(returns) <= block_size:
        raise ValueError("need more returns than the block size")
    out: list[float] = []
    while len(out) < n_bars:
        start = rng.randrange(0, len(returns) - block_size)
        out.extend(returns[start:start + block_size])
    out = out[:n_bars]
    p = start_price
    closes = []
    for r in out:
        p *= (1.0 + r)
        closes.append(p)
    return closes


def bootstrap_markets(symbols=None, *, n_paths=20, block_size=20, n_bars=504,
                      cache_dir=DEFAULT_CACHE, seed=0) -> list[Market]:
    """Many block-bootstrapped 'alternate history' markets per real symbol, built ONLY
    from each symbol's usable (non-locked) returns — so the locked hold-out never leaks
    into training/evaluation. Big lever for sample size from limited real history."""
    symbols = symbols or (US_EQUITIES + CRYPTO)
    start = datetime(2015, 1, 2)
    out: list[Market] = []
    for sym in symbols:
        usable, _locked = real_usable_and_locked(sym, cache_dir)
        if len(usable) < block_size + 50:
            continue
        rets = [usable[i] / usable[i - 1] - 1.0 for i in range(1, len(usable)) if usable[i - 1] > 0]
        tag = sym.replace("-USD", "")
        for k in range(n_paths):
            rng = random.Random(seed * 1_000_003 + hash(sym) % 9973 + k)
            closes = block_bootstrap_closes(rets, n_bars, block_size=block_size, rng=rng)
            dvol = _estimate_daily_vol(closes[: max(20, len(closes) // 3)])
            name = f"boot:{tag}:p{k}"
            src = _source_from_closes(name, tag, closes, seed + k, dvol, start)
            out.append(Market(name, "bootstrap", src, f"Block-bootstrap of real {sym}"))
    return out


def portfolio_markets(seeds=(1, 2)) -> list[Market]:
    """Multi-symbol synthetic markets — a correlated pair (for pairs trading) and a
    basket (for cross-sectional momentum). Built on the correlated-multi-symbol
    SyntheticDataSource (shared market factor via ``market_beta``)."""
    out: list[Market] = []
    for s in seeds:
        pair = SyntheticDataSource(["PAIRA", "PAIRB"], n_bars=756, seed=s, market_beta=0.9,
                                   annual_vol=0.22, name=f"synth:pair:s{s}")
        out.append(Market(f"synth:pair:s{s}", "portfolio", pair,
                          "Two highly-correlated symbols (for pairs trading)"))
        basket = SyntheticDataSource(["BKA", "BKB", "BKC", "BKD"], n_bars=756, seed=s + 100,
                                     market_beta=0.5, name=f"synth:basket:s{s}")
        out.append(Market(f"synth:basket:s{s}", "portfolio", basket,
                          "4-symbol correlated basket (for cross-sectional momentum)"))
    return out


def real_portfolio_markets(cache_dir=DEFAULT_CACHE) -> list[Market]:
    """A real multi-asset market (SPY + QQQ) from cache, if both are present."""
    paths = {}
    for sym in ("SPY", "QQQ"):
        p = os.path.join(cache_dir, f"{sym}.csv")
        if os.path.exists(p):
            paths[sym] = p
    if len(paths) < 2:
        return []
    return [Market("real:SPY_QQQ", "portfolio", CsvDataSource(paths, name="real:SPY_QQQ"),
                   "Real SPY + QQQ (highly correlated index ETFs)")]


def _market_from_cache(sym, category, cache_dir, desc) -> list[Market]:
    safe = sym.replace("-", "_")
    path = os.path.join(cache_dir, f"{safe}.csv")
    if not os.path.exists(path):
        return []
    tag = sym.replace("-USD", "")
    src = CsvDataSource({tag: path}, name=f"{category}:{sym}")
    return [Market(f"{category}:{sym}", category, src, desc)]


# --------------------------------------------------------------------------- #
# The full library
# --------------------------------------------------------------------------- #
def all_markets(*, seeds=(1, 2, 3), include_real=True, include_portfolio=False,
                cache_dir=DEFAULT_CACHE, fetch=False, **fetch_kw) -> list[Market]:
    markets = synthetic_markets(seeds=seeds)
    if include_real:
        markets += real_markets(cache_dir=cache_dir, fetch=fetch, **fetch_kw)
    if include_portfolio:
        markets += portfolio_markets(seeds=seeds[:2])
        markets += real_portfolio_markets(cache_dir=cache_dir)
    return markets


def market_by_name(name: str, **kwargs) -> Market:
    for m in all_markets(**kwargs):
        if m.name == name:
            return m
    raise KeyError(f"no market named {name!r}")
