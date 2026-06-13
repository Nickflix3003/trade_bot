"""Statistical-significance helpers — the antidote to fooling yourself.

When you try many strategies and report the best, the best looks good *by
selection alone*. These exact binomial tests let the lab ask the only honest
question: is a beat-rate distinguishable from a coin flip, given how many things
we tried?
"""

from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()
_EULER = 0.5772156649015329


def binom_tail_ge(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Binomial(n, p) — exact."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def binom_tail_le(k: int, n: int, p: float = 0.5) -> float:
    """P(X <= k) for X ~ Binomial(n, p) — exact."""
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def beat_rate_pvalue(wins: int, n: int, p_null: float = 0.5) -> float:
    """One-sided p-value that ``wins``/``n`` beats the null rate ``p_null``."""
    if n == 0:
        return 1.0
    return binom_tail_ge(wins, n, p_null)


def prob_at_least_one(num_methods: int, p_single: float = 0.5) -> float:
    """Under the null, P(at least one of ``num_methods`` independent coin-flip
    methods beats the benchmark) = 1 - (1 - p_single)**num_methods.

    This is why an "did ANY of N strategies beat the market?" headline is almost
    always ~100% and proves nothing.
    """
    return 1.0 - (1.0 - p_single) ** num_methods


# --------------------------------------------------------------------------- #
# Sharpe-ratio deflation (Bailey & López de Prado) — the antidote to picking the
# best of many backtests. All Sharpe inputs here are PER-PERIOD (not annualised).
# --------------------------------------------------------------------------- #
def probabilistic_sharpe_ratio(sharpe: float, n_obs: int, *, sharpe_benchmark: float = 0.0,
                               skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """P(true Sharpe > ``sharpe_benchmark``) given an estimate from ``n_obs`` returns.

    Accounts for non-normal returns via ``skew`` and ``kurtosis`` (3 = normal).
    """
    if n_obs < 2:
        return 0.0
    denom = math.sqrt(max(1e-12, 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe * sharpe))
    stat = (sharpe - sharpe_benchmark) * math.sqrt(n_obs - 1) / denom
    return _N.cdf(stat)


def expected_max_sharpe(n_trials: int, sharpe_std: float) -> float:
    """Expected maximum of ``n_trials`` independent Sharpe estimates each ~ N(0, σ).

    This is the ``SR*`` benchmark a strategy must clear: trying more configs raises
    the bar, because the best of many noisy estimates is large by luck alone.
    """
    if n_trials < 2 or sharpe_std <= 0:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sharpe_std * ((1.0 - _EULER) * a + _EULER * b)


def deflated_sharpe_ratio(sharpe: float, n_obs: int, n_trials: int, sharpe_std: float, *,
                          skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Probabilistic Sharpe vs the expected-max-of-N-trials benchmark (the DSR).

    DSR < 0.5 means the strategy's Sharpe is *not* distinguishable from the best you'd
    expect to find by searching ``n_trials`` configs over pure noise — i.e. likely
    overfit. ``sharpe_std`` is the spread of Sharpe across the trials.
    """
    sr_star = expected_max_sharpe(n_trials, sharpe_std)
    return probabilistic_sharpe_ratio(sharpe, n_obs, sharpe_benchmark=sr_star,
                                      skew=skew, kurtosis=kurtosis)
