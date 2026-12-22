"""Order statistics, histograms and searches over ragged data: per segment, per masked row, per padded row.

The stage-1 measurement takes medians and percentiles of variable-length pieces of a row (the samples of one burst,
of one gap, the on-samples of a row) and histograms with NumPy's exact bin rule. These helpers do that for a whole
batch at once, with NumPy's arithmetic, so the results equal the legacy per-piece `np.percentile` / `np.median` /
`np.histogram` calls:

    v = segment_percentile(x, row, start, end, 10)       # np.percentile(x[row, start:end], 10) per segment
    s, n = sort_masked(x, mask)                          # every row's selected values sorted to the front (+inf after)
    p = ragged_percentile(s, n, 99)                      # np.percentile of the first n[b] values of every row
    m = ragged_median(s, n)                              # np.median of the same
    i = segmented_searchsorted(vals, off, cnt, q, qseg)  # np.searchsorted(vals[off[k]:off[k] + cnt[k]], q) per query
    idx = histogram_bins(x, first, last, edges, nbins)   # np.histogram's bin of every value (-1: not counted)

float32 values are sorted on CuPy by one global sort of packed (segment or row, value) keys (CuPy's row-wise sorts
of 2-D arrays are several times slower). Percentiles of float32 data are interpolated in float32, as NumPy does for
float32 input (`row_percentiles` in segments.py); float64 data in float64.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import on_gpu, xp_of
from ._util import float_order_key, key_to_float
from .segments import run_labels


# ------------------------------------------------------------------------------------------------ interpolation
def _lerp_np(a, b, g, dtype, xp):
    """NumPy's `_lerp(a, b, g)` with the weight g (float64) cast to the data dtype, as `np.percentile` does."""
    gd = g.astype(dtype)
    one_minus = (1.0 - g).astype(dtype)
    d = b - a
    return xp.where(g >= 0.5, b - d * one_minus, a + d * gd).astype(dtype)


def _pick(vs, off, L, q, dtype, xp):
    """np.percentile(..., q) of the sorted pieces vs[off:off + L] (L > 0); NaN where L == 0."""
    n = xp.maximum(L, 1)
    vi = (n - 1).astype(xp.float64) * float(np.true_divide(q, 100))
    prev = xp.floor(vi)
    top = vi >= (n - 1).astype(xp.float64)
    lo = xp.where(top, n - 1, prev.astype(xp.int64))
    hi = xp.where(top, n - 1, prev.astype(xp.int64) + 1)
    M = max(int(vs.shape[0]) - 1, 0)
    a = vs[xp.clip(off + lo, 0, M)] if vs.shape[0] else xp.zeros(L.shape[0], dtype=dtype)
    b = vs[xp.clip(off + hi, 0, M)] if vs.shape[0] else xp.zeros(L.shape[0], dtype=dtype)
    g = xp.where(top, 0.0, vi - prev)
    with np.errstate(invalid="ignore"):                    # +inf padding of empty rows (masked out below)
        out = _lerp_np(a, b, g, dtype, xp)
    return xp.where(L > 0, out, dtype(np.nan) if callable(dtype) else np.nan)


# ------------------------------------------------------------------------------------------------ segments
def sorted_segments(x, row, start, end):
    """The values of every disjoint, row-major segment `x[row, start:end]` of a `(B, N)` float32 array, sorted
    within the segment and laid out segment after segment. Returns `(values (S,), offset (R,), length (R,))`."""
    xp = xp_of(x)
    B, N = x.shape
    R = row.shape[0]
    L = xp.maximum(end - start, 0).astype(xp.int64)
    off = xp.cumsum(L) - L
    if R == 0:
        return xp.zeros(0, dtype=xp.float32), off, L
    lab = run_labels(row, start, end, (B, N), xp)
    sel = xp.nonzero(lab >= 0)[0]
    v = x.reshape(-1)[sel].astype(xp.float32)
    keys = (lab[sel].astype(xp.uint64) << xp.uint64(32)) | float_order_key(v, xp).astype(xp.uint64)
    keys = xp.sort(keys)
    return key_to_float(keys & xp.uint64(0xFFFFFFFF), xp), off, L


def segment_percentile(x, row, start, end, q, sorted_=None):
    """`np.percentile(x[row, start:end], q)` (method "linear") for every disjoint, row-major segment of a `(B, N)`
    float32 array, in float32 like NumPy; NaN for empty segments. `q` may be a list (one array per q). Pass the
    result of `sorted_segments` as `sorted_` to reuse one sort for several percentiles."""
    xp = xp_of(x)
    vs, off, L = sorted_ if sorted_ is not None else sorted_segments(x, row, start, end)
    qs = q if isinstance(q, (list, tuple)) else [q]
    out = [_pick(vs, off, L, qq, np.float32, xp) for qq in qs]
    return out if isinstance(q, (list, tuple)) else out[0]


def sorted_flat_segments(values, seg, n_seg: int):
    """Flat float32 `values` labelled by `seg` (non-decreasing, 0 .. n_seg - 1): the values sorted within every
    segment, plus offsets and lengths (as `sorted_segments` returns them)."""
    xp = xp_of(values)
    L = xp.bincount(seg, minlength=n_seg).astype(xp.int64) if seg.shape[0] else xp.zeros(n_seg, dtype=xp.int64)
    off = xp.cumsum(L) - L
    if seg.shape[0] == 0:
        return xp.zeros(0, dtype=xp.float32), off, L
    keys = (seg.astype(xp.uint64) << xp.uint64(32)) | float_order_key(values.astype(xp.float32), xp).astype(xp.uint64)
    keys = xp.sort(keys)
    return key_to_float(keys & xp.uint64(0xFFFFFFFF), xp), off, L


def segment_median_fast(x, row, start, end, min_len: int = 4096, step: int = 16, band: float = 0.04):
    """`segments.segment_median` (np.median per disjoint, row-major segment of a float32 `(B, N)` array, NaN when
    empty), exact, without sorting the long segments whole: for segments of at least `min_len` samples the 50 +- `band`
    / 2 % quantiles of a strided subsample bracket the median, the samples below the bracket are only counted and
    the samples inside it are sorted; a segment whose bracket misses the middle ranks falls back to the full sort, as
    do the short segments. On NumPy this is `segment_median`."""
    from .segments import segment_median
    xp = xp_of(x)
    R = int(row.shape[0])
    if not on_gpu(x) or R == 0:
        return segment_median(x, row, start, end)
    B, N = x.shape
    L = xp.maximum(end - start, 0).astype(xp.int64)
    long_ = L >= min_len
    if not bool(long_.any()):
        return segment_median(x, row, start, end)
    out = xp.full(R, np.nan, dtype=xp.float32)
    short = xp.nonzero(~long_)[0]
    if short.shape[0]:
        out[short] = segment_median(x, row[short], start[short], end[short])
    li = xp.nonzero(long_)[0]
    if li.shape[0] == 0:
        return out
    r, s, e, Ll = row[li], start[li], end[li], L[li]
    # subsample of every long segment (every step-th sample), its 48 / 52 % quantiles as the bracket
    ns = (Ll + step - 1) // step
    sub_lab = xp.repeat(xp.arange(li.shape[0], dtype=xp.int64), ns)
    sub_pos = s[sub_lab] + (xp.arange(sub_lab.shape[0], dtype=xp.int64) - (xp.cumsum(ns) - ns)[sub_lab]) * step
    sv = x[r[sub_lab], sub_pos]
    vs, off, ln = sorted_flat_segments(sv, sub_lab, int(li.shape[0]))
    lo_q, hi_q = _pick(vs, off, ln, 50.0 - 100.0 * band / 2, np.float32, xp), _pick(vs, off, ln, 50.0 + 100.0 * band / 2, np.float32, xp)
    del vs, sv
    lab = run_labels(r, s, e, (B, N), xp)
    sel = xp.nonzero(lab >= 0)[0]
    sl = lab[sel]
    v = x.reshape(-1)[sel]
    below = v < lo_q[sl]
    inband = ~below & (v <= hi_q[sl])
    n_below = xp.bincount(sl[below], minlength=li.shape[0]).astype(xp.int64)
    n_band = xp.bincount(sl[inband], minlength=li.shape[0]).astype(xp.int64)
    k1, k2 = (Ll - 1) // 2, Ll // 2                                   # the middle ranks (ascending)
    ok = (n_below <= k1) & (n_below + n_band > k2)
    keep = inband & ok[sl]
    bv, boff, blen = sorted_flat_segments(v[keep], sl[keep], int(li.shape[0]))
    M = max(int(bv.shape[0]) - 1, 0)
    if bv.shape[0]:
        a = bv[xp.clip(boff + k1 - n_below, 0, M)]
        b = bv[xp.clip(boff + k2 - n_below, 0, M)]
        med = ((a + b) * xp.float32(0.5)).astype(xp.float32)
    else:
        med = xp.full(li.shape[0], np.nan, dtype=xp.float32)
    out[li] = xp.where(ok, med, xp.float32(np.nan))
    bad = xp.nonzero(~ok)[0]
    if bad.shape[0]:
        out[li[bad]] = segment_median(x, r[bad], s[bad], e[bad])
    return out


def segment_median_sorted(vs, off, L):
    """np.median of every sorted segment `vs[off:off + L]` (float32: (a + b) / 2 in float32); NaN when empty."""
    xp = xp_of(vs)
    M = max(int(vs.shape[0]) - 1, 0)
    if vs.shape[0] == 0:
        return xp.full(L.shape[0], np.nan, dtype=xp.float32)
    a = vs[xp.clip(off + (L - 1) // 2, 0, M)]
    b = vs[xp.clip(off + L // 2, 0, M)]
    med = ((a + b) * vs.dtype.type(0.5)).astype(vs.dtype)
    return xp.where(L > 0, med, vs.dtype.type(np.nan))


# ------------------------------------------------------------------------------------------------ masked rows
def sort_masked(x, mask):
    """Every row's selected values (`mask`) sorted ascending to the front of the row, +inf after them. Returns
    `(sorted (B, N), count (B,))`. float32 rows on CuPy go through one global sort of packed (row, value) keys."""
    xp = xp_of(x)
    B, N = x.shape
    cnt = mask.sum(axis=1).astype(xp.int64)
    if x.dtype == xp.float32 and on_gpu(x) and B > 1:
        k = float_order_key(xp.where(mask, x, xp.float32(np.inf)), xp).astype(xp.uint64)
        keys = (xp.arange(B, dtype=xp.uint64)[:, None] << xp.uint64(32)) | k
        s = key_to_float(xp.sort(keys.reshape(-1)) & xp.uint64(0xFFFFFFFF), xp).reshape(B, N)
        return s, cnt
    fill = np.inf
    return xp.sort(xp.where(mask, x, x.dtype.type(fill)), axis=1), cnt


def top_percentiles(x, mask, qs, step: int = 16, spare: float = 4.0):
    """Exact high percentiles (`np.percentile(row[mask], q)`, float32 interpolation) of every row of a `(B, N)`
    float32 array without sorting whole rows: a per-row threshold is taken from a strided subsample (every `step`-th
    selected value, at `spare` times the needed tail fraction), only the values at or above it are sorted, and the
    order statistics are read from that tail (the values below the threshold are only counted). A row whose tail
    turns out too short is sorted in full. On NumPy this is `sort_masked` + `ragged_percentile` (np.partition is
    already linear there). `mask=None` selects everything. Returns a list of (B,) float32 arrays, one per q."""
    xp = xp_of(x)
    B, N = x.shape
    if mask is None:
        mask = xp.ones((B, N), dtype=bool)
    if not on_gpu(x) or N < 64 * step or B == 0:
        s, n = sort_masked(x, mask)
        return [ragged_percentile(s, n, q) for q in qs]
    x = x.astype(xp.float32, copy=False)
    n = mask.sum(axis=1).astype(xp.int64)
    qmin = float(min(qs))
    frac = min(1.0, spare * (100.0 - qmin) / 100.0)
    xs, ms = x[:, ::step], mask[:, ::step]
    ss, ns = sort_masked(xs, ms)
    thr = ragged_percentile(ss, ns, max(0.0, 100.0 * (1.0 - frac)))
    del ss
    cand = mask & (x >= thr[:, None])
    c = cand.sum(axis=1).astype(xp.int64)
    k_lo = xp.floor((n - 1).astype(xp.float64) * (qmin / 100.0)).astype(xp.int64)
    ok = (c >= n - k_lo) & (n > 0) & xp.isfinite(thr)
    rows, cols = xp.nonzero(cand & ok[:, None])
    v = x[rows, cols]
    keys = xp.sort((rows.astype(xp.uint64) << xp.uint64(32)) | float_order_key(v, xp).astype(xp.uint64))
    vs = key_to_float(keys & xp.uint64(0xFFFFFFFF), xp)
    cc = xp.where(ok, c, 0)
    off = xp.cumsum(cc) - cc
    out = []
    for q in qs:
        nn = xp.maximum(n, 1)
        vi = (nn - 1).astype(xp.float64) * float(np.true_divide(q, 100))
        prev = xp.floor(vi)
        top = vi >= (nn - 1).astype(xp.float64)
        lo = xp.where(top, nn - 1, prev.astype(xp.int64))
        hi = xp.where(top, nn - 1, prev.astype(xp.int64) + 1)
        base = off - (n - cc)                        # ascending rank r of the row <-> vs[off + r - (n - c)]
        M = max(int(vs.shape[0]) - 1, 0)
        a = vs[xp.clip(base + lo, 0, M)] if vs.shape[0] else xp.zeros(B, xp.float32)
        b = vs[xp.clip(base + hi, 0, M)] if vs.shape[0] else xp.zeros(B, xp.float32)
        g = xp.where(top, 0.0, vi - prev)
        res = _lerp_np(a, b, g, np.float32, xp)
        out.append(xp.where(n > 0, res, xp.float32(np.nan)))
    bad = xp.nonzero(~ok & (n > 0))[0]
    if bad.shape[0]:                                   # threshold too high for these rows: sort them in full
        s, nb = sort_masked(x[bad], mask[bad])
        for i, q in enumerate(qs):
            out[i][bad] = ragged_percentile(s, nb, q)
    return out


def ragged_percentile(s, n, q):
    """`np.percentile` (method "linear") of the first `n[b]` entries of every sorted row of `s` (`sort_masked`),
    in the dtype of `s`; NaN where n == 0."""
    xp = xp_of(s)
    B, M = s.shape
    off = xp.arange(B, dtype=xp.int64) * M
    return _pick(s.reshape(-1), off, n.astype(xp.int64), q, s.dtype.type, xp)


def ragged_median(s, n):
    """`np.median` of the first `n[b]` entries of every sorted row: the middle value, or the mean of the two middle
    values `(a + b) / 2` in the dtype of `s`; NaN where n == 0."""
    xp = xp_of(s)
    B, M = s.shape
    if M == 0:
        return xp.full(B, np.nan, dtype=s.dtype)
    n = n.astype(xp.int64)
    i1 = xp.clip((n - 1) // 2, 0, M - 1)
    i2 = xp.clip(n // 2, 0, M - 1)
    a = xp.take_along_axis(s, i1[:, None], axis=1)[:, 0]
    b = xp.take_along_axis(s, i2[:, None], axis=1)[:, 0]
    two = s.dtype.type(2)
    med = xp.where(i1 == i2, a, (a + b) / two).astype(s.dtype)
    return xp.where(n > 0, med, s.dtype.type(np.nan))


def masked_moments(x, mask, count=None):
    """Mean and population standard deviation of the selected entries of every row (two passes, float64)."""
    xp = xp_of(x)
    n = mask.sum(axis=1) if count is None else count
    nn = xp.maximum(n, 1).astype(xp.float64)
    xf = x.astype(xp.float64)
    mean = xp.where(mask, xf, 0.0).sum(axis=1) / nn
    var = xp.where(mask, (xf - mean[:, None]) ** 2, 0.0).sum(axis=1) / nn
    return mean, xp.sqrt(var)


# ------------------------------------------------------------------------------------------------ searches
def segmented_searchsorted(vals, off, cnt, q, qseg, side: str = "left"):
    """For every query `q[k]` in segment `qseg[k]`: `np.searchsorted(vals[off[s]:off[s] + cnt[s]], q[k], side)`
    (vals ascending within every segment). A vectorised binary search, exact for any dtype."""
    xp = xp_of(vals)
    lo = xp.zeros(q.shape[0], dtype=xp.int64)
    hi = cnt[qseg].astype(xp.int64)
    base = off[qseg].astype(xp.int64)
    if q.shape[0] == 0 or vals.shape[0] == 0:
        return lo
    steps = int(np.ceil(np.log2(max(int(cnt.max()) if cnt.shape[0] else 1, 1) + 1))) + 1
    last = vals.shape[0] - 1
    for _ in range(steps):
        mid = (lo + hi) // 2
        v = vals[xp.clip(base + mid, 0, last)]
        go = (v < q) if side == "left" else (v <= q)
        go &= mid < hi
        lo = xp.where(go, mid + 1, lo)
        hi = xp.where(go, hi, mid)
    return lo


# ------------------------------------------------------------------------------------------------ histograms
def histogram_bins(x, first, last, edges, nbins: int, denom=None, f32_index: bool = False):
    """`np.histogram(values, bins=nbins, range=...)`'s bin of every value of `(B, M)` x for per-row uniform bins:
    `first`, `last` (B,) outer edges in x's dtype, `edges` (B, nbins + 1) the bin edges NumPy computes
    (`np.linspace`), `denom` (B,) the scale NumPy divides by (last - first, float64 for a Python-float range,
    the data dtype for an autodetected range: pass `f32_index=True` there). Returns int64 bins, -1 for values
    outside [first, last]. The index arithmetic and the one-step corrections are NumPy's."""
    xp = xp_of(x)
    keep = (x >= first[:, None]) & (x <= last[:, None])
    d = (x - first[:, None]).astype(x.dtype)
    if f32_index:
        f = (d / denom[:, None].astype(x.dtype)) * x.dtype.type(nbins)
    else:
        f = (d.astype(xp.float64) / denom[:, None].astype(xp.float64)) * float(nbins)
    f = xp.where(keep, f, 0)
    idx = f.astype(xp.int64)
    idx = xp.where(idx == nbins, nbins - 1, idx)
    idx = xp.clip(idx, 0, nbins - 1)
    e_lo = xp.take_along_axis(edges, idx, axis=1)
    idx = xp.where(x < e_lo, idx - 1, idx)
    idx = xp.clip(idx, 0, nbins - 1)
    e_hi = xp.take_along_axis(edges, xp.minimum(idx + 1, nbins), axis=1)
    idx = xp.where((x >= e_hi) & (idx != nbins - 1), idx + 1, idx)
    return xp.where(keep, idx, -1)


def bincount_rows(idx, nbins: int):
    """Counts `(B, nbins)` of the bin indices `(B, M)` (entries < 0 ignored)."""
    xp = xp_of(idx)
    B = idx.shape[0]
    ok = idx >= 0
    flat = (xp.arange(B, dtype=xp.int64)[:, None] * nbins + idx)[ok]
    if flat.shape[0] == 0:
        return xp.zeros((B, nbins), dtype=xp.int64)
    return xp.bincount(flat, minlength=B * nbins).reshape(B, nbins).astype(xp.int64)


_ROW_SUM_SRC = r"""
#include <cupy/complex.cuh>
template<typename T>
__device__ void row_sum_real(const T* a, const long long* n, long long N, double* out) {
    __shared__ double sh[256];
    const long long r = blockIdx.x;
    const int t = threadIdx.x;
    const long long nr = n[r];
    const T* row = a + r * N;
    double acc = 0.0;
    for (long long j = t; j < nr; j += 256) acc += (double)row[j];
    sh[t] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; __syncthreads(); }
    if (t == 0) out[r] = sh[0];
}
template<typename T>
__device__ void row_sum_cplx(const complex<T>* a, const long long* n, long long N, double* out) {
    __shared__ double sr[256];
    __shared__ double si[256];
    const long long r = blockIdx.x;
    const int t = threadIdx.x;
    const long long nr = n[r];
    const complex<T>* row = a + r * N;
    double ar = 0.0, ai = 0.0;
    for (long long j = t; j < nr; j += 256) { ar += (double)row[j].real(); ai += (double)row[j].imag(); }
    sr[t] = ar; si[t] = ai;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) { sr[t] += sr[t + s]; si[t] += si[t + s]; } __syncthreads(); }
    if (t == 0) { out[2 * r] = sr[0]; out[2 * r + 1] = si[0]; }
}
extern "C" __global__ void nacw_row_sum_f32(const float* a, const long long* n, long long N, double* out) { row_sum_real<float>(a, n, N, out); }
extern "C" __global__ void nacw_row_sum_f64(const double* a, const long long* n, long long N, double* out) { row_sum_real<double>(a, n, N, out); }
extern "C" __global__ void nacw_row_sum_c64(const complex<float>* a, const long long* n, long long N, double* out) { row_sum_cplx<float>(a, n, N, out); }
extern "C" __global__ void nacw_row_sum_c128(const complex<double>* a, const long long* n, long long N, double* out) { row_sum_cplx<double>(a, n, N, out); }
"""


@lru_cache(maxsize=1)
def _row_sum_module():
    import cupy as cp
    return cp.RawModule(code=_ROW_SUM_SRC, options=("--std=c++17",))


def row_sums(a, n=None):
    """Sum of the first n[r] entries of every row of a `(R, N)` real or complex array, independent of the entries past
    n[r] and of N (n None: all N). The result has a's dtype (float32 for float32, as `a.sum(axis=1)`).
    NumPy: the rows are grouped by n and each group summed as `a[rows, :n].sum(axis=1)`, which equals the sum of a row of
    width n exactly (NumPy's pairwise summation depends on the row width, so zero padding changes the last bits).
    CuPy: one block of 256 threads per row in a fixed order (float64 accumulation): the result depends on the row's own
    entries only (CuPy's own sums also change with the padded width, measured), so a row gives the same sum alone and in
    any batch."""
    xp = xp_of(a)
    R, N = a.shape
    if xp is np:
        if n is None:
            return a.sum(axis=1)
        nh = np.minimum(np.asarray(n, dtype=np.int64).reshape(R), N)
        out = np.zeros(R, dtype=a[:0].sum(axis=1).dtype)
        for m in np.unique(nh):
            rows = np.flatnonzero(nh == m)
            out[rows] = a[rows, : int(m)].sum(axis=1) if m > 0 else 0
        return out
    nd = xp.full(R, N, dtype=xp.int64) if n is None else xp.minimum(xp.asarray(n, dtype=xp.int64).reshape(R), N)
    ac = xp.ascontiguousarray(a)
    kind = {np.dtype(np.float32): "f32", np.dtype(np.float64): "f64", np.dtype(np.complex64): "c64",
            np.dtype(np.complex128): "c128"}.get(np.dtype(ac.dtype))
    if kind is None:                                   # integers and booleans: exact in any order
        return xp.where(xp.arange(N, dtype=xp.int64)[None, :] < nd[:, None], ac, 0).sum(axis=1)
    cplx = kind.startswith("c")
    out = xp.zeros(2 * R if cplx else R, dtype=xp.float64)
    if R:
        _row_sum_module().get_function("nacw_row_sum_" + kind)((R,), (256,), (ac, nd, np.int64(N), out))
    if cplx:
        out = out[0::2] + 1j * out[1::2]
        return out.astype(xp.complex64 if kind == "c64" else xp.complex128)
    return out.astype(xp.float32 if kind == "f32" else xp.float64)


@lru_cache(maxsize=1)
def _seq_sum_kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw float64 w, raw int64 start", "float64 out",
        """
        double acc = 0.0;
        const long long e = start[i + 1];
        for (long long j = start[i]; j < e; ++j) acc += w[j];
        out = acc;
        """, "nacw_bincount_sum_seq")


def bincount_sum(idx, weights, n_bins: int):
    """`np.bincount(idx, weights, minlength=n_bins)` (float64 sums of the weights per bin; every idx in [0, n_bins)),
    deterministic on both backends. NumPy's own call on the host. On CuPy the weights are put in bin order by a stable
    sort and every bin is summed in float64, in increasing index, by one thread: NumPy's order of addition, so equal
    inputs give bit-equal sums. CuPy's `bincount(weights=)` adds by float atomics (`atomicAdd`, installed
    cupy/_statistics/histogram.py), so its sums depend on thread scheduling and change from call to call."""
    xp = xp_of(idx)
    n_bins = int(n_bins)
    if xp is np:
        return np.bincount(idx, weights=weights, minlength=n_bins)
    k = idx.reshape(-1).astype(xp.int64, copy=False)
    w = xp.asarray(weights).reshape(-1).astype(xp.float64, copy=False)
    out = xp.empty(n_bins, dtype=xp.float64)
    if n_bins == 0:
        return out
    kd = xp.int32 if n_bins < (1 << 31) - 1 else xp.int64   # 32-bit keys sort about twice as fast
    k = k.astype(kd)
    order = xp.argsort(k)                                  # CuPy's argsort is stable (radix sort)
    start = xp.searchsorted(k[order], xp.arange(n_bins + 1, dtype=kd)).astype(xp.int64, copy=False)
    _seq_sum_kernel()(xp.ascontiguousarray(w[order]), start, out)
    return out


def uniform_reflect(h, size: int):
    """`scipy.ndimage.uniform_filter1d(h.astype(float32), size)` (mode "reflect") of every row of small integer
    counts: the window sums are exact integers, so the result is float32(sum / size) like ndimage's running mean."""
    xp = xp_of(h)
    B, M = h.shape
    lp, rp = size // 2, (size - 1) // 2
    hf = h.astype(xp.float64)
    left = hf[:, :lp][:, ::-1] if lp else hf[:, :0]
    right = hf[:, M - rp:][:, ::-1] if rp else hf[:, :0]
    if lp > M or rp > M:                               # only for rows shorter than the window (not used here)
        raise ValueError("uniform_reflect: rows shorter than half the window")
    pad = xp.concatenate([left, hf, right], axis=1)
    c = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(pad, axis=1)], axis=1)
    s = c[:, size: size + M] - c[:, :M]
    return (s / float(size)).astype(xp.float32)
