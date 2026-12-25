"""Exact tails of discrete distributions, in log10."""
from __future__ import annotations

import math


def log10_binom_sf(k: int, n: int, p: float) -> float:
    """log10 P(Bin(n, p) >= k), exact (log-space sum of the upper terms)."""
    if k <= 0:
        return 0.0
    if k > n:
        return -math.inf
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k, n + 1)]
    mx = max(terms)
    return min(0.0, (mx + math.log(sum(math.exp(t - mx) for t in terms))) / math.log(10))
