"""Time-interval gates on a batch: masks from interval lists, and bursts that overlap a row's intervals.

The stage-1 measurement keeps a narrow bursty emission's own detector regions only (other emitters share its band
at other times): every row has a list of merged time intervals, its on-mask is cut to them, and its bursts are kept
when they overlap one of them. Intervals are flat and grouped by row: `(row, lo, hi)` in seconds, sorted and
disjoint within a row (merged), as the legacy `_region_intervals` returns them.

    m = interval_mask(row, i0, i1, (B, N))                       # sample ranges [i0, i1) set per row
    keep = bursts_in(b.start_s, b.dur_s, b.count, iv_row, iv_lo, iv_hi, B)
    b2 = select_bursts(b, keep)                                  # the kept bursts, compacted per row

`bursts_in` is the legacy `_bursts_in` (a burst [s, s + d] is kept when s + d > lo and s < hi for an interval
of its row) evaluated with two per-row binary searches, exactly, in float64.
"""
from __future__ import annotations

import numpy as np

from ..backend import xp_of
from .bursts import Bursts
from .ragged import segmented_searchsorted
from .segments import compact, runs_to_mask


def interval_mask(row, i0, i1, shape, xp=None):
    """`(B, N)` mask with `[i0, i1)` of every interval set on its row (empty intervals ignored)."""
    xp = xp or xp_of(row)
    return runs_to_mask(row, i0, i1, shape, xp)


def bursts_in(start_s, dur_s, count, iv_row, iv_lo, iv_hi, n_rows: int):
    """`(B, K)` bool: burst k of row b overlaps one of row b's intervals (`start + dur > lo and start < hi`).
    Intervals must be sorted, disjoint and grouped by row. Padding columns (k >= count) are False."""
    xp = xp_of(start_s)
    B, K = start_s.shape
    j = xp.arange(K, dtype=xp.int64)[None, :]
    valid = j < count[:, None]
    cnt = xp.bincount(iv_row, minlength=n_rows).astype(xp.int64) if iv_row.shape[0] else xp.zeros(n_rows, dtype=xp.int64)
    off = xp.cumsum(cnt) - cnt
    qrow = xp.broadcast_to(xp.arange(B, dtype=xp.int64)[:, None], (B, K))[valid]
    s = start_s[valid].astype(xp.float64)
    e = s + dur_s[valid].astype(xp.float64)
    n_lo = segmented_searchsorted(iv_lo.astype(xp.float64), off, cnt, e, qrow, side="left")      # #(lo < s + d)
    n_hi = segmented_searchsorted(iv_hi.astype(xp.float64), off, cnt, s, qrow, side="right")     # #(hi <= s)
    out = xp.zeros((B, K), dtype=bool)
    out[valid] = n_lo > n_hi
    return out


def select_bursts(b: Bursts, keep) -> Bursts:
    """The bursts where `keep` (B, K), moved to the front of their row (order kept), with new counts. The mask,
    duty and threshold are carried over unchanged (the legacy code keeps the ungated duty of these scales)."""
    xp = xp_of(b.start_s)
    keep = keep & (xp.arange(b.start_s.shape[1])[None, :] < b.count[:, None])
    K = int(keep.sum(axis=1).max()) if keep.shape[0] and keep.shape[1] else 0
    c = lambda a, fill: compact(a, keep, k=K, fill=fill)[0]  # noqa: E731
    cnt = keep.sum(axis=1).astype(xp.int64)
    return Bursts(c(b.a, -1), c(b.b, -1), c(b.start_s, np.nan), c(b.dur_s, np.nan), c(b.mean_db, np.nan),
                  c(b.peak_db, np.nan), cnt, b.duty, b.thr_db, b.on, b.fs)


def bursts_in_flat(row, start_s, dur_s, iv_row, iv_lo, iv_hi, n_rows: int):
    """`bursts_in` for a flat burst list (row-grouped, any order inside a row): one bool per burst."""
    xp = xp_of(start_s)
    cnt = xp.bincount(iv_row, minlength=n_rows).astype(xp.int64) if iv_row.shape[0] else xp.zeros(n_rows, dtype=xp.int64)
    off = xp.cumsum(cnt) - cnt
    s = start_s.astype(xp.float64)
    e = s + dur_s.astype(xp.float64)
    n_lo = segmented_searchsorted(iv_lo.astype(xp.float64), off, cnt, e, row, side="left")
    n_hi = segmented_searchsorted(iv_hi.astype(xp.float64), off, cnt, s, row, side="right")
    return n_lo > n_hi


_RESAMPLE = None


def resample_mask(mask, n: int, step: float):
    """`(B, n)` mask: column j holds the `(B, M)` mask's column min(int(j * step), M - 1), the nearest earlier sample at another rate."""
    xp = xp_of(mask)
    B, M = mask.shape
    if xp is np:
        return mask[:, np.minimum((np.arange(n, dtype=np.float64) * step).astype(np.int64), M - 1)]
    global _RESAMPLE
    if _RESAMPLE is None:
        import cupy as cp
        _RESAMPLE = cp.ElementwiseKernel("raw bool m, int64 n, int64 M, float64 step", "bool y", """
            const long long b = i / n;
            long long k = (long long)((double)(i - b * n) * step);
            y = m[b * M + (k < M - 1 ? k : M - 1)];""", "nacw_resample_mask")
    return _RESAMPLE(xp.ascontiguousarray(mask), np.int64(n), np.int64(M), np.float64(step), size=B * n).reshape(B, n)
