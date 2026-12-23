"""Batched peak finding with `scipy.signal.find_peaks` semantics, and greedy top-k selection.

`find_peaks(x, height, distance, prominence, n_valid)` returns a `(B, N)` boolean mask of the peaks of every row
that `scipy.signal.find_peaks(row[:n_valid], height=..., distance=..., prominence=...)` returns:

* local maxima with scipy's plateau rule (a flat top is one peak at its midpoint; first and last samples never are);
* `height`: peak value >= height (scalar or per row);
* `distance`: scipy's greedy suppression (highest first, neighbours closer than `distance` samples removed),
  computed exactly by rounds of "undecided peaks that out-rank every undecided neighbour win, their neighbours
  lose" over a sparse-table range maximum; usually two or three rounds;
* `prominence`: scipy's definition without `wlen` (bases at the nearest strictly higher sample on each side),
  computed by binary lifting over sparse tables of row maxima and minima.

Ties in height under `distance` are broken like a stable sort (the later sample wins), which is what NumPy's
introsort does on short arrays; on long arrays with exactly equal peak heights NumPy's order is unspecified.

`select_greedy(values, coord, sep, k)` is the "strongest first, skip anything within `sep` of an accepted one,
stop after k" loop of the legacy line and histogram pickers, run as k rounds of argmax over the whole batch.
"""
from __future__ import annotations

import numpy as np

from ..backend import xp_of
from ._util import per_row


def _valid_cols(B: int, N: int, n_valid, xp):
    """(B,) int64 valid length per row."""
    if n_valid is None:
        return xp.full((B,), N, dtype=xp.int64)
    return xp.minimum(per_row(n_valid, B, xp, xp.int64), N)


def local_maxima(x, n_valid=None):
    """Mask of scipy-style local maxima of every row of `(B, N)` x, considering only `x[b, :n_valid[b]]`."""
    xp = xp_of(x)
    B, N = x.shape
    out = xp.zeros((B, N), dtype=bool)
    if N < 3:
        return out
    nv = _valid_cols(B, N, n_valid, xp)
    col = xp.arange(N, dtype=xp.int64)[None, :]
    inner = (col >= 1) & (col <= nv[:, None] - 2)
    mid = x[:, 1:-1]
    out[:, 1:-1] = (x[:, :-2] < mid) & (mid > x[:, 2:])
    out &= inner
    eq = x[:, 1:] == x[:, :-1]
    eq &= (col[:, 1:] <= nv[:, None] - 1)           # comparisons that involve only valid samples
    if bool(eq.any()):
        from .segments import runs
        r = runs(eq)                                  # eq run [a, b) <=> x[a..b] all equal: plateau [a, b]
        lft, rgt, row = r.start, r.end, r.row
        okp = (lft >= 1) & (rgt <= nv[row] - 2)
        lc = xp.clip(lft - 1, 0, N - 1)
        rc = xp.clip(rgt + 1, 0, N - 1)
        okp &= (x[row, lc] < x[row, lft]) & (x[row, rc] < x[row, lft])
        m = (lft + rgt) // 2
        out[row[okp], m[okp]] = True
    return out


def _sparse_table(a, op, fill):
    """Levels T[k][..., i] = op(a[..., i : i + 2^k]) stacked as (K, ..., P); entries that run past the end hold
    `fill` (never read by valid queries)."""
    xp = xp_of(a)
    P = a.shape[-1]
    levels = [a]
    k = 1
    while (1 << k) <= P:
        prev = levels[-1]
        h = 1 << (k - 1)
        nxt = xp.full_like(prev, fill)
        nxt[..., : P - h] = op(prev[..., : P - h], prev[..., h:])
        levels.append(nxt)
        k += 1
    return xp.stack(levels)


def _floor_log2(n, xp):
    _, e = xp.frexp(n.astype(xp.float64))
    return (e - 1).astype(xp.int64)


def _range_query_flat(T, lo, hi, op, empty):
    """op over a[lo..hi] (inclusive) for 1-D tables T (K, P); `empty` where lo > hi."""
    xp = xp_of(T)
    ok = hi >= lo
    ln = xp.where(ok, hi - lo + 1, 1)
    k = _floor_log2(ln, xp)
    lo_c = xp.where(ok, lo, 0)
    hi_c = xp.where(ok, hi - (1 << k) + 1, 0)
    v = op(T[k, lo_c], T[k, hi_c])
    return xp.where(ok, v, empty)


def _distance_select(x, mask, distance, nv):
    """scipy's _select_by_peak_distance on every row, exactly (for a strict priority order)."""
    xp = xp_of(x)
    B, N = x.shape
    rows, pos = xp.nonzero(mask)
    P = int(rows.shape[0])
    if P <= 1:
        return mask
    rows = rows.astype(xp.int64)
    pos = pos.astype(xp.int64)
    d = xp.ceil(per_row(distance, B, xp, xp.float64)).astype(xp.int64)
    h = x[rows, pos]
    order = xp.argsort(h, kind="stable")
    rank = xp.empty(P, dtype=xp.int64)
    rank[order] = xp.arange(P, dtype=xp.int64)
    big = N + int(d.max()) + 2
    key = rows * big + pos
    dr = d[rows]
    lo = xp.searchsorted(key, key - dr + 1, side="left").astype(xp.int64)
    hi = xp.searchsorted(key, key + dr - 1, side="right").astype(xp.int64) - 1
    idx = xp.arange(P, dtype=xp.int64)
    und = xp.ones(P, dtype=bool)
    keep = xp.zeros(P, dtype=bool)
    for _ in range(P + 1):
        prio = xp.where(und, rank, -1)
        T = _sparse_table(prio, xp.maximum, -1)
        lm = _range_query_flat(T, lo, idx - 1, xp.maximum, -1)
        rm = _range_query_flat(T, idx + 1, hi, xp.maximum, -1)
        win = und & (rank > xp.maximum(lm, rm))
        cw = xp.concatenate([xp.zeros(1, dtype=xp.int64), xp.cumsum(win.astype(xp.int64))])
        nwin = cw[hi + 1] - cw[lo]
        lose = und & ~win & (nwin > 0)
        keep |= win
        und &= ~(win | lose)
        if not bool(und.any()):
            break
    out = xp.zeros_like(mask)
    out[rows[keep], pos[keep]] = True
    return out


def prominences(x, mask, n_valid=None):
    """scipy.signal.peak_prominences (wlen=None) of the peaks in `mask`, as a dense `(B, N)` float array (NaN
    where there is no peak)."""
    xp = xp_of(x)
    B, N = x.shape
    nv = _valid_cols(B, N, n_valid, xp)
    rows, pos = xp.nonzero(mask)
    out = xp.full((B, N), np.nan, dtype=xp.float64)
    if rows.shape[0] == 0:
        return out
    rows = rows.astype(xp.int64)
    pos = pos.astype(xp.int64)
    xf = x.astype(xp.float64)
    col = xp.arange(N, dtype=xp.int64)[None, :]
    xmax = xp.where(col < nv[:, None], xf, np.inf)
    Tmax = _sparse_table(xmax, xp.maximum, np.inf)            # (K, B, N)
    Tmin = _sparse_table(xf, xp.minimum, np.inf)
    K = Tmax.shape[0]
    h = xf[rows, pos]
    # left: smallest L with max(x[L..pos-1]) <= h
    cur = pos.copy()
    for k in range(K - 1, -1, -1):
        cand = cur - (1 << k)
        okc = cand >= 0
        v = Tmax[k, rows, xp.where(okc, cand, 0)]
        take = okc & (v <= h)
        cur = xp.where(take, cand, cur)
    L = cur
    # right: largest R with max(x[pos+1..R]) <= h, R <= nv - 1
    cur = pos.copy()
    lim = nv[rows] - 1
    for k in range(K - 1, -1, -1):
        cand = cur + (1 << k)
        okc = cand <= lim
        v = Tmax[k, rows, xp.where(okc, cur + 1, 0)]
        take = okc & (v <= h)
        cur = xp.where(take, cand, cur)
    R = cur

    def rmin(lo, hi):
        ln = hi - lo + 1
        k = _floor_log2(ln, xp)
        return xp.minimum(Tmin[k, rows, lo], Tmin[k, rows, hi - (1 << k) + 1])

    prom = h - xp.maximum(rmin(L, pos), rmin(pos, R))
    out[rows, pos] = prom
    return out


def find_peaks(x, height=None, distance=None, prominence=None, n_valid=None, return_prominence: bool = False):
    """Peaks of every row of `(..., N)` x with scipy.signal.find_peaks semantics (see the module docstring).
    Returns a boolean mask of x's shape (and the dense prominence array when asked)."""
    xp = xp_of(x)
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    B, N = x2.shape
    nv = None if n_valid is None else per_row(n_valid, B, xp, xp.int64)
    gpu = xp is not np
    if gpu and x2.dtype in (xp.float32, xp.float64) and N >= 3:       # one kernel (peaks_gpu), same rule
        from . import peaks_gpu
        mask = peaks_gpu.local_maxima(x2, None if nv is None else xp.minimum(nv, N), None if height is None else per_row(height, B, xp, x2.dtype))
    else:
        mask = local_maxima(x2, nv)
        if height is not None:
            mask &= x2 >= per_row(height, B, xp, x2.dtype)[:, None]
    if distance is not None:
        if gpu:                                        # one thread per row (peaks_gpu), same rule and ties
            from . import peaks_gpu
            mask = peaks_gpu.distance_select(x2, mask, distance)
        else:
            mask = _distance_select(x2, mask, distance, nv)
    prom = None
    if prominence is not None or return_prominence:
        if gpu:                                        # one thread per peak (peaks_gpu)
            from . import peaks_gpu
            prom = peaks_gpu.prominences(x2, mask, nv)
        else:
            prom = prominences(x2, mask, nv)
        if prominence is not None:
            mask &= prom >= per_row(prominence, B, xp, xp.float64)[:, None]
    mask = mask.reshape(shape)
    if return_prominence:
        return mask, prom.reshape(shape)
    return mask


def select_greedy(values, valid, k: int, coord=None, sep=0.0, tie: str = "first"):
    """Strongest-first selection with exclusion: up to `k` indices per row of `(B, M)` `values` among `valid`,
    each at least `sep` (in `coord` units, coord defaulting to the index) from every one picked before it.
    Returns `(idx (B, k) int64 padded with -1, count (B,))`. `tie="last"` prefers the higher index among equal
    values (a reversed stable sort), `"first"` the lower."""
    xp = xp_of(values)
    B, M = values.shape
    if xp is not np:                                   # one thread per row (peaks_gpu), same rule and ties
        from . import peaks_gpu
        return peaks_gpu.select_greedy(values, valid, k, coord=coord, sep=sep, tie=tie)
    idx = xp.full((B, max(k, 0)), -1, dtype=xp.int64)
    if M == 0 or k <= 0:
        return idx, xp.zeros(B, dtype=xp.int64)
    if coord is None:
        coord = xp.arange(M, dtype=xp.float64)
    coord = xp.broadcast_to(xp.asarray(coord, dtype=xp.float64), (B, M))
    sepr = per_row(sep, B, xp, xp.float64)[:, None]
    avail = valid.copy()
    neg = -np.inf
    vals = values.astype(xp.float64)
    rows = xp.arange(B)
    for j in range(k):
        v = xp.where(avail, vals, neg)
        if tie == "last":
            i = M - 1 - xp.argmax(v[:, ::-1], axis=1)
        else:
            i = xp.argmax(v, axis=1)
        ok = avail[rows, i]
        idx[:, j] = xp.where(ok, i, -1)
        c = coord[rows, i]
        avail &= ~(ok[:, None] & (xp.abs(coord - c[:, None]) < sepr))
        avail[rows, i] = False
    return idx, (idx >= 0).sum(axis=1).astype(xp.int64)
