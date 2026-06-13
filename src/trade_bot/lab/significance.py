"""Statistical-significance helpers — the antidote to fooling yourself.

When you try many strategies and report the best, the best looks good *by
selection alone*. These exact binomial tests let the lab ask the only honest
question: is a beat-rate distinguishable from a coin flip, given how many things
we tried?
"""

from __future__ import annotations

import math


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
