"""Evidence of sync words that come back at a fixed distance (System Fusion's frames, D-STAR's superframes)."""
from __future__ import annotations

import math


def on_grid(pos: list[float], period: float, tol: float) -> list[int]:
    """Indices of the largest set of positions on one grid of `period` (+- tol)."""
    best: list[int] = []
    for a in pos:
        g = [i for i, b in enumerate(pos) if abs(b - a - period * round((b - a) / period)) <= tol]
        if len(g) > len(best):
            best = g
    return best


def grid_bound(pos: list[float], log10_ps: list[float], period: float, tol: float, places: float, length: float) -> float | None:
    """log10 P that random words lie like these: the best set on one grid, its least likely member anywhere among `places`, every other one at one of the grid's
    length / period points within +- tol positions; the k - 1 others in any order, and the choice of how many are counted paid."""
    g = on_grid(pos, period, tol)
    if not g:
        return None
    ps = sorted(log10_ps[i] for i in g)
    slot = math.log10(max(length / period, 1.0) * (2 * tol + 1))
    best = v = math.log10(max(places, 1.0)) + ps[0]
    for k in range(1, len(ps)):
        v += slot + ps[k] - math.log10(k)
        best = min(best, v)
    return min(0.0, best + math.log10(len(ps)))
