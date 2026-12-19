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
    """Run-length encode every row of a `(B, N)` boolean mask."""
    xp = xp_of(mask)
    B, N = mask.shape
    m = mask.astype(xp.int8)
    z = xp.zeros((B, 1), dtype=xp.int8)
    d = xp.diff(xp.concatenate([z, m, z], axis=1), axis=1)          # (B, N + 1)
    rs, cs = xp.nonzero(d == 1)
    _, ce = xp.nonzero(d == -1)
    rs = rs.astype(xp.int64)
    count = xp.bincount(rs, minlength=B).astype(xp.int64) if rs.size else xp.zeros(B, dtype=xp.int64)
    return Runs(rs, cs.astype(xp.int64), ce.astype(xp.int64), count, B, N)


def runs_to_mask(row, start, end, shape, xp=None):
    """The `(B, N)` mask covering `[start, end)` of every run (runs may touch or overlap)."""
    xp = xp or xp_of(row)
    B, N = shape
    acc = xp.zeros(B * (N + 1), dtype=xp.int32)
    if row.size:
        ok = end > start
        base = row * (N + 1)
        xp.add.at(acc, (base + start)[ok], 1)
        xp.add.at(acc, (base + end)[ok], -1)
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
        xp.add.at(acc, (base + start)[ok], ids[ok])
        xp.add.at(acc, (base + end)[ok], -ids[ok])
    return xp.cumsum(acc[:-1], dtype=dt) - 1


def cumsum0(x, dtype=None):
    """Cumulative sum along the last axis with a leading zero: `c[..., j] = sum(x[..., :j])` (float64 by
    default, so differences of long float32 sums do not cancel)."""
    xp = xp_of(x)
    dt = dtype or (xp.complex128 if xp.iscomplexobj(x) else xp.float64)
    c = xp.cumsum(x, axis=-1, dtype=dt)
    return xp.concatenate([xp.zeros(x.shape[:-1] + (1,), dtype=dt), c], axis=-1)


def segment_sum(x, row, start, end, dtype=None):
    """Sum of `x[row, start:end]` for every segment (float64 accumulation)."""
    xp = xp_of(x)
    if row.size == 0:
        return xp.zeros(0, dtype=dtype or xp.float64)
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
    lab = run_labels(row, start, end, (B, N), xp)
    sel = xp.nonzero(lab >= 0)[0]
    v = x.reshape(-1)[sel].astype(xp.float32)
    keys = (lab[sel].astype(xp.uint64) << xp.uint64(32)) | float_order_key(v, xp).astype(xp.uint64)
    keys = xp.sort(keys)
    vs = key_to_float(keys & xp.uint64(0xFFFFFFFF), xp)
    L = xp.maximum(end - start, 0)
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
    out[row[ok], pos[ok]] = values[ok]
    return out, xp.minimum(count, k)


def compact(x, mask, k: int | None = None, fill=0):
    """Stable per-row compaction: the selected samples of every row moved to the front, padded with `fill`.
    Returns `(y (B, K), count (B,))`; `k=None` sizes K from the data (one scalar sync)."""
    xp = xp_of(x)
    B, N = x.shape
    count = mask.sum(axis=1).astype(xp.int64)
    if k is None:
        k = int(count.max()) if B else 0
    pos = xp.cumsum(mask, axis=1) - 1
    rows, cols = xp.nonzero(mask)
    y = xp.full((B, k), fill, dtype=x.dtype)
    p = pos[rows, cols]
    ok = p < k
    y[rows[ok], p[ok]] = x[rows[ok], cols[ok]]
    return y, xp.minimum(count, k)
