"""CUDA paths of the peak and baseline primitives (internal): the same results as the array formulations in
peaks.py and spectral.py, with far fewer kernel launches.

The array formulations run scipy's sequential rules as rounds of whole-array operations, which is what NumPy
needs, but on the GPU each round is a dozen kernel launches over the whole batch, and a spectrum line search or an
envelope-period search paid 25-35 ms for a batch whose data moves in 1 ms. Here:

* `distance_select`: scipy's `_select_by_peak_distance` literally, one thread per row walking its peaks from the
  highest priority down (priorities from one stable sort; equal heights: the later sample wins, as in peaks.py);
* `prominences`: scipy's `_peak_prominences` (wlen=None) literally, one thread per peak scanning out to the
  nearest higher sample on each side;
* `interp_blocks`: the block-median baseline's linear interpolation (spectral._interp_blocks) as one kernel, with
  explicitly rounded double operations (no fused multiply-add) so the values are bit-identical;
* `select_greedy_sparse`: peaks.select_greedy on the compacted candidates instead of the whole rows.

Callers fall back to the array formulations on NumPy.
"""
from __future__ import annotations

import numpy as np

_SRC = r"""
extern "C" __global__ void distance_select(const double* h, const long long* pos, const long long* order,
                                           const long long* off, const long long* cnt, const long long* dist,
                                           unsigned char* keep, long long n_rows) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    long long o = off[r], n = cnt[r], d = dist[r];
    for (long long t = n - 1; t >= 0; t--) {
        long long j = order[o + t];          // index within the row's peak list (position order)
        if (!keep[o + j]) continue;
        long long k = j - 1;
        while (k >= 0 && pos[o + j] - pos[o + k] < d) { keep[o + k] = 0; k--; }
        k = j + 1;
        while (k < n && pos[o + k] - pos[o + j] < d) { keep[o + k] = 0; k++; }
    }
}

extern "C" __global__ void prominence(const double* x, const long long* row, const long long* pos,
                                      const long long* nvalid, long long N, double* prom, long long n_peaks) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_peaks) return;
    long long b = row[t], p = pos[t];
    const double* xr = x + b * N;
    double h = xr[p];
    long long i = p;
    double lmin = h;
    while (i >= 0 && xr[i] <= h) { if (xr[i] < lmin) lmin = xr[i]; i--; }
    long long imax = nvalid[b] - 1;
    i = p;
    double rmin = h;
    while (i <= imax && xr[i] <= h) { if (xr[i] < rmin) rmin = xr[i]; i++; }
    prom[t] = __dsub_rn(h, lmin > rmin ? lmin : rmin);
}

extern "C" __global__ void greedy_select(const double* v, unsigned char* avail, const double* coord, const double* sep,
                                         long long B, long long M, int k, int tie_last, long long* out_idx,
                                         long long* out_n) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B) return;
    const double* vr = v + r * M;
    const double* cr = coord + r * M;
    unsigned char* ar = avail + r * M;
    double s = sep[r];
    long long n = 0;
    for (int j = 0; j < k; j++) {
        long long best = -1;
        double bv = 0.0;
        for (long long i = 0; i < M; i++) {
            if (!ar[i]) continue;
            double x = vr[i];
            if (best < 0 || x > bv || (tie_last && x == bv)) { best = i; bv = x; }
        }
        if (best < 0) { out_idx[r * k + j] = -1; continue; }
        out_idx[r * k + j] = best;
        n++;
        double c = cr[best];
        for (long long i = 0; i < M; i++) {
            if (ar[i] && fabs(cr[i] - c) < s) ar[i] = 0;
        }
        ar[best] = 0;
    }
    out_n[r] = n;
}

// scipy's local maxima: a rise, then a flat top (one sample or more) that ends in a fall before the last valid sample; its middle sample is the peak.
// The thread at the left edge of a top walks it.
template <typename T> __device__ void maxima(const T* x, const long long* nvalid, const T* height, long long N, unsigned char* out, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long b = t / N, i = t - b * N, last = (nvalid ? nvalid[b] : N) - 1;
    if (i < 1 || i >= last) return;
    const T* xr = x + b * N;
    const T v = xr[i];
    if (!(xr[i - 1] < v) || (height && !(v >= height[b]))) return;
    long long j = i;
    while (j < last && xr[j + 1] == v) j++;
    if (j < last && xr[j + 1] < v) out[b * N + (i + j) / 2] = 1;
}
extern "C" __global__ void maxima_f32(const float* x, const long long* nv, const float* h, long long N, unsigned char* out, long long total) { maxima<float>(x, nv, h, N, out, total); }
extern "C" __global__ void maxima_f64(const double* x, const long long* nv, const double* h, long long N, unsigned char* out, long long total) { maxima<double>(x, nv, h, N, out, total); }

extern "C" __global__ void interp_blocks(const double* med, const double* w, const long long* nb, long long nbmax,
                                         long long M, double* out, long long B) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * M) return;
    long long b = t / M, jj = t - b * M;
    double wf = w[b];
    long long n = nb[b];
    const double* m = med + b * nbmax;
    double j = (double)jj;
    long long u = (long long)floor(__dsub_rn(__ddiv_rn(j, wf), 0.5));
    long long hiK = n - 2 > 0 ? n - 2 : 0;
    long long k = u < 0 ? 0 : (u > hiK ? hiK : u);
    long long k1 = k + 1 < nbmax - 1 ? k + 1 : nbmax - 1;
    double d0 = m[k], d1 = m[k1];
    double x0 = __dmul_rn(__dadd_rn((double)k, 0.5), wf);
    double slope = __ddiv_rn(__dsub_rn(d1, d0), wf);
    double v = __dadd_rn(__dmul_rn(slope, __dsub_rn(j, x0)), d0);
    if (j <= __dmul_rn(0.5, wf)) v = m[0];
    long long nl = n - 1 > 0 ? n - 1 : 0;
    if (j >= __dmul_rn(__dsub_rn((double)n, 0.5), wf)) v = m[nl];
    out[t] = v;
}
"""
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC, options=("--std=c++14",))
    return _MOD


def _launch(name, n, args):
    if n <= 0:
        return
    _mod().get_function(name)(((int(n) + 127) // 128,), (128,), args)


def local_maxima(x, n_valid=None, height=None):
    """peaks.local_maxima of `(B, N)` float32 or float64 x, those of at least `height` (B,) when given, in one kernel."""
    import cupy as cp
    B, N = x.shape
    x = cp.ascontiguousarray(x)
    out = cp.zeros((B, N), dtype=cp.uint8)
    null = np.uint64(0)
    _launch("maxima_f32" if x.dtype == cp.float32 else "maxima_f64", B * N,
            (x, null if n_valid is None else n_valid, null if height is None else cp.ascontiguousarray(height), cp.int64(N), out, cp.int64(B * N)))
    return out.view(bool)


def distance_select(x, mask, distance):
    """scipy's peak-distance rule on every row of `(B, N)` x for the peaks in `mask` (CuPy)."""
    import cupy as cp
    B, N = x.shape
    rows, pos = cp.nonzero(mask)
    P = int(rows.shape[0])
    if P <= 1:
        return mask
    rows = rows.astype(cp.int64)
    pos = pos.astype(cp.int64)
    h = x[rows, pos].astype(cp.float64)
    cnt = cp.bincount(rows, minlength=B).astype(cp.int64)
    off = cp.cumsum(cnt) - cnt
    # priority order inside every row: stable ascending by height (equal heights: position order)
    o1 = cp.argsort(h, kind="stable")
    o2 = cp.argsort(rows[o1], kind="stable")
    order_flat = o1[o2]                                   # flat peak ids, grouped by row, ascending height
    order = (order_flat - off[rows[order_flat]]).astype(cp.int64)
    from ._util import per_row
    d = cp.ceil(per_row(distance, B, cp, cp.float64)).astype(cp.int64)
    keep = cp.ones(P, dtype=cp.uint8)
    _launch("distance_select", B, (h, pos, order, off, cnt, d, keep, cp.int64(B)))
    out = cp.zeros_like(mask)
    k = keep.astype(bool)
    out[rows[k], pos[k]] = True
    return out


def prominences(x, mask, n_valid=None):
    """scipy.signal.peak_prominences (wlen=None) of the peaks in `mask`, dense `(B, N)` float64, NaN elsewhere."""
    import cupy as cp
    B, N = x.shape
    rows, pos = cp.nonzero(mask)
    out = cp.full((B, N), np.nan, dtype=cp.float64)
    P = int(rows.shape[0])
    if P == 0:
        return out
    xf = cp.ascontiguousarray(x.astype(cp.float64))
    nv = cp.full(B, N, dtype=cp.int64) if n_valid is None else cp.minimum(cp.asarray(n_valid, dtype=cp.int64).reshape(-1), N)
    if nv.shape[0] == 1 and B > 1:
        nv = cp.broadcast_to(nv, (B,)).copy()
    prom = cp.empty(P, dtype=cp.float64)
    _launch("prominence", P, (xf, rows.astype(cp.int64), pos.astype(cp.int64), nv, cp.int64(N), prom, cp.int64(P)))
    out[rows, pos] = prom
    return out


def interp_blocks(med, w, M: int):
    """spectral._interp_blocks(med, w, M) as one kernel (bit-identical)."""
    import cupy as cp
    B, nbmax = med.shape
    valid = ~cp.isnan(med)
    nb = valid.sum(axis=1).astype(cp.int64)
    medf = cp.ascontiguousarray(cp.where(valid, med, 0).astype(cp.float64))
    wf = cp.ascontiguousarray(w.astype(cp.float64))
    out = cp.empty((B, M), dtype=cp.float64)
    _launch("interp_blocks", B * M, (medf, wf, nb, cp.int64(nbmax), cp.int64(M), out, cp.int64(B)))
    return out


def select_greedy_sparse(values, valid, k: int, coord=None, sep=0.0, tie: str = "first"):
    """peaks.select_greedy(values, valid, k, coord, sep, tie) computed on the compacted candidates (the valid
    entries moved to the front of every row, order kept), returning indices into the original rows."""
    import cupy as cp
    from .peaks import select_greedy
    B, M = values.shape
    rows, cols = cp.nonzero(valid)                        # row-major: grouped by row, column order kept
    cnt = cp.bincount(rows, minlength=B).astype(cp.int64) if rows.shape[0] else cp.zeros(B, dtype=cp.int64)
    K = int(cnt.max()) if (B and rows.shape[0]) else 0
    if K == 0:
        return cp.full((B, max(k, 0)), -1, dtype=cp.int64), cp.zeros(B, dtype=cp.int64)
    slot = cp.arange(rows.shape[0], dtype=cp.int64) - (cp.cumsum(cnt) - cnt)[rows]
    vc = cp.full((B, K), -np.inf, dtype=cp.float64)
    cc = cp.full((B, K), -1, dtype=cp.int64)
    vc[rows, slot] = values[rows, cols]
    cc[rows, slot] = cols
    if coord is None:
        crd = cc.astype(cp.float64)
    else:
        crd = cp.full((B, K), np.nan, dtype=cp.float64)
        cb = cp.broadcast_to(cp.asarray(coord, dtype=cp.float64), (B, M))
        crd[rows, slot] = cb[rows, cols]
    ok = cp.arange(K)[None, :] < cnt[:, None]
    idx, n = select_greedy(vc, ok, k, coord=crd, sep=sep, tie=tie)
    good = idx >= 0
    orig = cp.where(good, cp.take_along_axis(cc, cp.maximum(idx, 0), axis=1), -1)
    return orig, n


def select_greedy(values, valid, k: int, coord=None, sep=0.0, tie: str = "first"):
    """peaks.select_greedy on CuPy: one thread per row runs the k greedy rounds (strongest available first, ties
    to the first or last index, exclusion within `sep` of `coord`). Long, sparse rows are compacted first."""
    import cupy as cp
    from ._util import per_row
    B, M = values.shape
    k = int(k)
    if M == 0 or k <= 0 or B == 0:
        return cp.full((B, max(k, 0)), -1, dtype=cp.int64), cp.zeros(B, dtype=cp.int64)
    cols = None
    if M > 1024:                                         # compact: the candidates of every row to the front
        rows, cc = cp.nonzero(valid)
        cnt = cp.bincount(rows, minlength=B).astype(cp.int64) if rows.shape[0] else cp.zeros(B, dtype=cp.int64)
        K = int(cnt.max()) if rows.shape[0] else 0
        if K == 0:
            return cp.full((B, k), -1, dtype=cp.int64), cp.zeros(B, dtype=cp.int64)
        slot = cp.arange(rows.shape[0], dtype=cp.int64) - (cp.cumsum(cnt) - cnt)[rows]
        vals = cp.full((B, K), -np.inf, dtype=cp.float64)
        vals[rows, slot] = values[rows, cc]
        cols = cp.full((B, K), -1, dtype=cp.int64)
        cols[rows, slot] = cc
        av = cp.zeros((B, K), dtype=cp.uint8)
        av[rows, slot] = 1
        if coord is None:
            crd = cols.astype(cp.float64)
        else:
            crd = cp.full((B, K), np.nan, dtype=cp.float64)
            crd[rows, slot] = cp.broadcast_to(cp.asarray(coord, dtype=cp.float64), (B, M))[rows, cc]
        Mc = K
    else:
        vals = cp.ascontiguousarray(values.astype(cp.float64))
        av = cp.ascontiguousarray(valid.astype(cp.uint8))
        if coord is None:
            crd = cp.ascontiguousarray(cp.broadcast_to(cp.arange(M, dtype=cp.float64)[None, :], (B, M)))
        else:
            crd = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(coord, dtype=cp.float64), (B, M)))
        Mc = M
    sepr = cp.ascontiguousarray(per_row(sep, B, cp, cp.float64))
    idx = cp.empty((B, k), dtype=cp.int64)
    n = cp.empty(B, dtype=cp.int64)
    _launch("greedy_select", B, (vals, av, crd, sepr, cp.int64(B), cp.int64(Mc), np.int32(k),
                                 np.int32(1 if tie == "last" else 0), idx, n))
    if cols is not None:
        idx = cp.where(idx >= 0, cp.take_along_axis(cols, cp.maximum(idx, 0), axis=1), -1)
    return idx, n
