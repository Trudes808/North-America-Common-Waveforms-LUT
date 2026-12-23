"""Run-length encoding and per-segment reductions on a batch, without Python loops over rows or segments.

A boolean mask `(B, N)` becomes a flat list of runs (`row`, `start`, `end`; `end` exclusive) in row-major order,
which is the order `xp.nonzero` returns. Per-run statistics come from cumulative sums (sum, mean), scatter
reductions (max, min) and one global sort (median), so a batch of emissions with thousands of bursts costs a
handful of array operations. Ragged per-row results are returned padded with `pad_ragged`.

    r = runs(on)                                   # on: (B, N) bool
    pk = segment_max(p, r.row, r.start, r.end)     # (R,)
    med = segment_median(p, r.row, r.start, r.end)
    start_pad, count = pad_ragged(r.start, r.row, r.count)     # (B, K), (B,)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import on_gpu, xp_of
from ._util import float_order_key, key_to_float


@dataclass
class Runs:
    """The True runs of a `(B, N)` mask, flat in row-major order."""

    row: object        # (R,) int64
    start: object      # (R,) int64, first column of the run
    end: object        # (R,) int64, one past the last column
    count: object      # (B,) int64, runs per row
    n_rows: int
    n_cols: int

    @property
    def n(self) -> int:
        return int(self.row.shape[0])

    @property
    def length(self):
        return self.end - self.start


def runs(mask) -> Runs:
    """Run-length encode every row of a `(B, N)` boolean mask. On CuPy: one read-back (the size of one `nonzero` of
    the run edges, which alternate start, end in row-major order), runs per row by a search of the sorted rows."""
    xp = xp_of(mask)
    B, N = mask.shape
    if xp is not np:
        at = xp.flatnonzero(_edge_kernel()(xp.ascontiguousarray(mask), np.int64(N), size=B * (N + 1)))      # start, end, start, end, ... row by row
        rs = at[0::2] // (N + 1)
        lo = rs * (N + 1)
        count = xp.diff(xp.searchsorted(rs, xp.arange(B + 1, dtype=xp.int64))).astype(xp.int64)
        return Runs(rs, at[0::2] - lo, at[1::2] - lo, count, B, N)
    m = mask.astype(xp.int8)
    z = xp.zeros((B, 1), dtype=xp.int8)
    d = xp.diff(xp.concatenate([z, m, z], axis=1), axis=1)          # (B, N + 1)
    rs, cs = xp.nonzero(d == 1)
    _, ce = xp.nonzero(d == -1)
    rs = rs.astype(xp.int64)
    count = xp.bincount(rs, minlength=B).astype(xp.int64) if rs.size else xp.zeros(B, dtype=xp.int64)
    return Runs(rs, cs.astype(xp.int64), ce.astype(xp.int64), count, B, N)


@lru_cache(maxsize=1)
def _edge_kernel():
    """1 at column j of a (B, N + 1) array where a row of the (B, N) mask changes between columns j - 1 and j (False outside)."""
    import cupy as cp
    return cp.ElementwiseKernel("raw bool m, int64 n", "bool y", """
        const long long b = i / (n + 1), j = i - b * (n + 1), k = b * n + j;
        y = (j > 0 && m[k - 1]) != (j < n && m[k]);""", "nacw_mask_edges")


def runs_to_mask(row, start, end, shape, xp=None):
    """The `(B, N)` mask covering `[start, end)` of every run (runs may touch or overlap)."""
    xp = xp or xp_of(row)
    B, N = shape
    acc = xp.zeros(B * (N + 1), dtype=xp.int32)
    if row.size:
        ok = end > start
        base = row * (N + 1)
        if xp is np:
            xp.add.at(acc, (base + start)[ok], 1)
            xp.add.at(acc, (base + end)[ok], -1)
        else:                                  # no boolean indexing (its size would be read back): add 0 instead
            one = ok.astype(xp.int32)
            xp.add.at(acc, base + xp.where(ok, start, 0), one)
            xp.add.at(acc, base + xp.where(ok, end, 0), -one)
    return (xp.cumsum(acc.reshape(B, N + 1), axis=1, dtype=xp.int32)[:, :N] > 0)


def run_labels(row, start, end, shape, xp=None):
    """Flat `(B * N,)` int32 array (int64 past 2^31 - 1 runs): the index of the run each sample belongs to, -1
    outside runs. Runs must be disjoint and in row-major order (as `runs()` returns them)."""
    xp = xp or xp_of(row)
    B, N = shape
    R = row.shape[0]
    dt = xp.int32 if R < (1 << 31) - 1 else xp.int64
    acc = xp.zeros(B * N + 1, dtype=dt)
    if R:
        ids = xp.arange(1, R + 1, dtype=dt)
        ok = end > start
        base = row * N
        if xp is np:
            xp.add.at(acc, (base + start)[ok], ids[ok])
            xp.add.at(acc, (base + end)[ok], -ids[ok])
        else:                                  # no boolean indexing (its size would be read back): add 0 instead
            idv = xp.where(ok, ids, 0).astype(dt)
            xp.add.at(acc, base + xp.where(ok, start, 0), idv)
            xp.add.at(acc, base + xp.where(ok, end, 0), -idv)
    return xp.cumsum(acc[:-1], dtype=dt) - 1


def cumsum0(x, dtype=None):
    """Cumulative sum along the last axis with a leading zero: `c[..., j] = sum(x[..., :j])` (float64 by
    default, so differences of long float32 sums do not cancel)."""
    xp = xp_of(x)
    dt = dtype or (xp.complex128 if xp.iscomplexobj(x) else xp.float64)
    c = xp.cumsum(x, axis=-1, dtype=dt)
    return xp.concatenate([xp.zeros(x.shape[:-1] + (1,), dtype=dt), c], axis=-1)


def segment_sum(x, row, start, end, dtype=None):
    """Sum of `x[row, start:end]` for every segment (float64 accumulation: a cumulative sum on NumPy, one warp
    per 65,536 samples of a segment on CuPy, so the last bits differ between backends)."""
    xp = xp_of(x)
    if row.size == 0:
        return xp.zeros(0, dtype=dtype or xp.float64)
    if on_gpu(x) and dtype is None and x.dtype in (xp.float32, xp.float64):
        from .seg_gpu import segment_sums_of
        return segment_sums_of("", ("(double)x[i]",), {"x": x}, row * x.shape[1] + start, end - start)[0]
    c = cumsum0(x, dtype)
    return c[row, end] - c[row, start]


def segment_mean(x, row, start, end):
    xp = xp_of(x)
    n = xp.maximum(end - start, 1)
    return segment_sum(x, row, start, end) / n


def _segment_extreme(x, row, start, end, op: str):
    xp = xp_of(x)
    R = row.shape[0]
    fill = -np.inf if op == "max" else np.inf
    if R == 0:
        return xp.zeros(0, dtype=x.dtype)
    B, N = x.shape
    ok = end > start
    if on_gpu(x) and x.dtype in (xp.float32, xp.float64):
        from .seg_gpu import segment_sums_of
        out, = segment_sums_of("", ("(double)x[i]",), {"x": x}, row * N + start, end - start, op, within=x.size)
        return xp.where(ok, out, fill).astype(x.dtype)
    if not on_gpu(x):
        # NumPy: one reduceat over interleaved [start, end) boundaries of the flat array
        flatx = np.concatenate([x.reshape(-1), x.reshape(-1)[:1]])
        fs = row * N + start
        fe = row * N + end
        idx = np.empty(2 * R, dtype=np.int64)
        idx[0::2] = np.where(ok, fs, 0)
        idx[1::2] = np.where(ok, fe, 1)
        ufunc = np.maximum if op == "max" else np.minimum
        out = ufunc.reduceat(flatx, idx)[0::2]
        return np.where(ok, out, fill).astype(x.dtype)
    lab = run_labels(row, start, end, (B, N), xp)
    sel = lab >= 0
    out = xp.full(R, fill, dtype=x.dtype)
    ufunc = xp.maximum if op == "max" else xp.minimum
    ufunc.at(out, lab[sel], x.reshape(-1)[sel])
    return out


def segment_max(x, row, start, end):
    """Maximum of `x[row, start:end]` per segment (-inf for empty segments). Segments must be disjoint."""
    return _segment_extreme(x, row, start, end, "max")


def segment_min(x, row, start, end):
    return _segment_extreme(x, row, start, end, "min")


def segment_median(x, row, start, end):
    """`np.median(x[row, start:end])` per segment, by one global sort of the in-segment samples (keys pack the
    segment index above the order-preserving bits of the float32 value). Segments must be disjoint and in
    row-major order. Empty segments give NaN. float32 in, float32 out (the mean of the two middle values for even
    lengths is taken in float32, as np.median does)."""
    xp = xp_of(x)
    R = row.shape[0]
    if R == 0:
        return xp.zeros(0, dtype=xp.float32)
    B, N = x.shape
    L = xp.maximum(end - start, 0)
    if on_gpu(x):
        from .seg_gpu import segment_keys
        keys = segment_keys(x.astype(xp.float32, copy=False), row * N + start, L)[0]
    else:
        lab = run_labels(row, start, end, (B, N), xp)
        sel = xp.nonzero(lab >= 0)[0]
        v = x.reshape(-1)[sel].astype(xp.float32)
        keys = (lab[sel].astype(xp.uint64) << xp.uint64(32)) | float_order_key(v, xp).astype(xp.uint64)
    keys = xp.sort(keys)
    vs = key_to_float(keys & xp.uint64(0xFFFFFFFF), xp)
    off = xp.cumsum(L) - L
    lo = vs[xp.clip(off + (L - 1) // 2, 0, max(vs.shape[0] - 1, 0))] if vs.shape[0] else xp.zeros(R, xp.float32)
    hi = vs[xp.clip(off + L // 2, 0, max(vs.shape[0] - 1, 0))] if vs.shape[0] else xp.zeros(R, xp.float32)
    med = ((lo + hi) * xp.float32(0.5)).astype(xp.float32)
    return xp.where(L > 0, med, xp.float32(np.nan))


def pad_ragged(values, row, count, k: int | None = None, fill=0):
    """Scatter a flat, row-sorted list into a padded `(B, K)` array. `k=None` sizes K from the data (one scalar
    sync); a given `k` truncates longer rows. Returns `(padded, count)` with count clipped to K."""
    xp = xp_of(values)
    B = count.shape[0]
    if k is None:
        k = int(count.max()) if B else 0
    out = xp.full((B, max(k, 0)), fill, dtype=values.dtype)
    if values.shape[0] == 0 or k == 0:
        return out, xp.minimum(count, k)
    first = xp.cumsum(count) - count
    pos = xp.arange(values.shape[0], dtype=xp.int64) - first[row]
    ok = pos < k
    if xp is np:
        out[row[ok], pos[ok]] = values[ok]
        return out, xp.minimum(count, k)
    # CuPy: entries past k go to a spare column (no boolean indexing, whose size would be read back)
    out2 = xp.full((B, k + 1), fill, dtype=values.dtype)
    out2[row, xp.where(ok, pos, k)] = values
    return out2[:, :k], xp.minimum(count, k)


def row_counts(mask):
    """`mask.sum(axis=1)` of a (B, N) mask."""
    if on_gpu(mask):
        from .seg_gpu import count_rows
        return count_rows(mask)
    return mask.sum(axis=1)


def compact(x, mask, k: int | None = None, fill=0):
    """Stable per-row compaction: the selected samples of every row moved to the front, padded with `fill`.
    Returns `(y (B, K), count (B,))`; `k=None` sizes K from the data (one scalar sync)."""
    xp = xp_of(x)
    B, N = x.shape
    if xp is not np and x.dtype.itemsize in (4, 8) and N >= 4096:
        from .seg_gpu import compact_rows
        return compact_rows(x, mask, k, fill)
    count = mask.sum(axis=1).astype(xp.int64)
    if k is None:
        k = int(count.max()) if B else 0
    pos = xp.cumsum(mask, axis=1) - 1
    if xp is not np:          # one scatter of every sample, unselected ones to a spare column: no nonzero, no read-back
        y = xp.full((B, k + 1), fill, dtype=x.dtype)
        tgt = xp.where(mask & (pos < k), pos, k)
        y[xp.arange(B, dtype=xp.int64)[:, None], tgt] = x
        return y[:, :k], xp.minimum(count, k)
    rows, cols = xp.nonzero(mask)
    y = xp.full((B, k), fill, dtype=x.dtype)
    p = pos[rows, cols]
    ok = p < k
    y[rows[ok], p[ok]] = x[rows[ok], cols[ok]]
    return y, xp.minimum(count, k)


def row_percentiles(x, qs):
    """`[np.percentile(row, q) for q in qs]` (method "linear", each q a Python scalar) for every row of a `(B, N)`
    array, with NumPy's arithmetic: index (N - 1) * (q / 100), weight = its fractional part as a Python float, so
    float32 rows are interpolated in float32 exactly as the legacy calls did. Returns a list of `(B,)` arrays. On
    CuPy the samples at the ranks of long float32 rows are found by counting (order_stats.select_ranks); short rows are sorted once, by one global
    sort of packed (row, value) keys (several times faster than CuPy's row-wise sort)."""
    xp = xp_of(x)
    B, N = x.shape
    if not on_gpu(x):
        return [np.percentile(x, q, axis=1) for q in qs]
    if x.dtype == xp.float32 and N >= 4096 and B:                          # the samples at the ranks alone, by counting key bits
        from .order_stats import select_ranks
        at = [(N - 1) * float(np.true_divide(q, 100)) for q in qs]
        v, _ = select_ranks(x, None, lambda n: np.array([[r for a in at for r in (int(a), min(int(a) + 1, N - 1))]] * B, dtype=np.int64))
        out = []
        for k, vi in enumerate(at):
            g, a, b = float(vi - int(vi)), v[:, 2 * k], v[:, 2 * k + 1]
            d = b - a
            out.append(a.copy() if vi >= N - 1 else (b - d * np.float32(1.0 - g)) if g >= 0.5 else (a + d * np.float32(g)))
        return out
    if x.dtype == xp.float32:
        keys = (xp.arange(B, dtype=xp.uint64)[:, None] << xp.uint64(32)) | float_order_key(x, xp).astype(xp.uint64)
        xs = key_to_float(xp.sort(keys.reshape(-1)) & xp.uint64(0xFFFFFFFF), xp).reshape(B, N)
    else:
        xs = xp.sort(x, axis=1)
    out = []
    for q in qs:
        vi = (N - 1) * float(np.true_divide(q, 100))
        if vi >= N - 1:
            out.append(xs[:, -1].copy())
            continue
        prev = int(np.floor(vi))
        g = float(vi - prev)
        a, b = xs[:, prev], xs[:, prev + 1]
        d = b - a
        out.append((b - d * xs.dtype.type(1.0 - g)) if g >= 0.5 else (a + d * xs.dtype.type(g)))
    return out


def row_percentile(x, q: float):
    """`np.percentile(row, q)` of every row (see `row_percentiles`)."""
    return row_percentiles(x, [q])[0]
