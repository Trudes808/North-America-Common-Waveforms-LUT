"""Sums over long rows on the device, several at once in one read of the row (phase 13S; internal).

    n, sa = row_sums_of("double v = on[i] ? (double)a[i] : 0.0;", ("on[i] ? 1.0 : 0.0", "v"), {"a": a, "on": on}, N, B)
    cut = first_columns(on, 1 << 21)             # per row, the column by which the mask has had 2^21 samples (N: it never has)

`arr.sum(axis=1)` needs its operand as an array: the moments of a band's envelope built ten float64 temporaries of the band's size. Here the expressions
are evaluated sample by sample inside one kernel. Every row is cut into pieces of PIECE samples from its start; one block sums one piece (256
threads, a fixed tree), one thread adds the pieces of a row in order. The order of the additions follows from the row's length alone, so a row gives the same bits in
every batch.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

PIECE = 1 << 16

_SRC = r"""
#include <cupy/complex.cuh>
#include <cupy/math_constants.h>
extern "C" __global__ void piece_sums(%(params)s, long long N, long long stride, long long P_, double* out) {
    __shared__ double sh[%(K)d][256];
    const long long b = blockIdx.x / P_, p_ = blockIdx.x - b * P_, c0 = p_ * %(piece)dLL;
    const long long c1 = c0 + %(piece)dLL < N ? c0 + %(piece)dLL : N;
    const int t_ = threadIdx.x;
    double acc[%(K)d];
    for (int k = 0; k < %(K)d; k++) acc[k] = 0.0;
    for (long long j = c0 + t_; j < c1; j += 256) {
        const long long i = b * stride + j;
        %(body)s
    }
    for (int k = 0; k < %(K)d; k++) sh[k][t_] = acc[k];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t_ < s) for (int k = 0; k < %(K)d; k++) sh[k][t_] += sh[k][t_ + s];
        __syncthreads();
    }
    if (t_ == 0) for (int k = 0; k < %(K)d; k++) out[(b * P_ + p_) * %(K)d + k] = sh[k][0];
}
extern "C" __global__ void add_pieces(const double* in, long long P, long long B, double* out) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= B * %(K)d) return;
    const long long b = q / %(K)d, k = q - b * %(K)d;
    double a = 0.0;
    for (long long p = 0; p < P; p++) a += in[(b * P + p) * %(K)d + k];
    out[q] = a;
}
"""
_CTYPE = {"f": "float", "d": "double", "F": "complex<float>", "D": "complex<double>", "?": "bool", "B": "unsigned char", "i": "int", "l": "long long", "q": "long long"}


@lru_cache(maxsize=64)
def _module(params: str, body: str, K: int):
    import cupy as cp
    return cp.RawModule(code=_SRC % {"params": params, "K": K, "piece": PIECE, "body": body}, options=("--std=c++17",))


def row_sums_of(pre: str, terms: tuple, arrays: dict, N: int, B: int, stride: int | None = None):
    """For every row b: the sum over j < N of each expression of `terms`, a tuple of (B,) float64 arrays. `pre` is code that runs before them; both may use the
    names of `arrays` ({name: device array}): `i` is the flat index of the sample in a (B, stride) array (stride None: N), `b` the row, `j` the column."""
    import cupy as cp
    K = len(terms)
    names = sorted(arrays)
    arr = [cp.ascontiguousarray(arrays[k]) for k in names]
    params = ", ".join(f"const {_CTYPE[a.dtype.char]}* {k}" for k, a in zip(names, arr))
    body = pre + " " + " ".join(f"acc[{k}] += ({e});" for k, e in enumerate(terms))
    m = _module(params, body, K)
    P = max(1, (N + PIECE - 1) // PIECE)
    part = cp.empty((B * P, K), dtype=cp.float64)
    out = cp.empty((B, K), dtype=cp.float64)
    if B:
        m.get_function("piece_sums")((B * P,), (256,), (*arr, np.int64(N), np.int64(N if stride is None else stride), np.int64(P), part))
        m.get_function("add_pieces")(((B * K + 127) // 128,), (128,), (part, np.int64(P), np.int64(B), out))
    return tuple(out[:, k] for k in range(K))


def first_columns(on, limit: int) -> np.ndarray:
    """(B,) int64, host: the length of the shortest head of every row of the mask `on` (B, N) that holds `limit` True samples, N where the row has no more
    than that. The samples `on & (cumsum(on) <= limit)` are those of `on` in that head."""
    import cupy as cp
    B, N = on.shape
    cut = np.full(B, N, dtype=np.int64)
    if N <= limit or B == 0:
        return cut
    P = N // PIECE
    full = on[:, : P * PIECE].reshape(B, P, PIECE).sum(axis=2, dtype=cp.int32)
    total = np.concatenate([np.zeros((B, 1), dtype=np.int64), np.cumsum(cp.asnumpy(full).astype(np.int64), axis=1)], axis=1)
    for b in range(B):
        p = int(np.searchsorted(total[b], limit, side="left")) - 1                 # the piece in which the count reaches the limit
        if p >= P:                                                                 # in the tail, if at all
            p = P
        piece = cp.asnumpy(on[b, p * PIECE: min((p + 1) * PIECE, N)])
        at = np.flatnonzero(piece)
        need = limit - int(total[b, p])
        if len(at) >= need:
            cut[b] = p * PIECE + int(at[need - 1]) + 1
    return cut


_PREFIX_SRC = r"""
#include <cupy/complex.cuh>
// a row's running sum in pieces of 256 x 256 samples: each thread adds 256 neighbours, the 256 threads' sums are added one after another
__device__ __forceinline__ complex<double> term(const complex<float>* y, long long n, long long lag, long long j) {
    if (j + lag >= n) return complex<double>(0.0, 0.0);
    const float a = y[j].real(), b = y[j].imag(), c = y[j + lag].real(), d = -y[j + lag].imag();       // y[j] conj(y[j + lag]), rounded as cupy.multiply rounds it
    return complex<double>((double)__fmaf_rn(a, c, -__fmul_rn(b, d)), (double)__fmaf_rn(b, c, __fmul_rn(a, d)));
}
extern "C" __global__ void lag_pieces(const complex<float>* y, const long long* row, const long long* lag, long long n, long long P, complex<double>* part) {
    __shared__ double re[256], im[256];
    const long long q = blockIdx.x / P, p = blockIdx.x - q * P, a = p * 65536 + threadIdx.x * 256;
    const complex<float>* x = y + row[q] * n;
    complex<double> s(0.0, 0.0);
    for (long long j = a; j < a + 256 && j < n; j++) s += term(x, n, lag[q], j);
    re[threadIdx.x] = s.real(); im[threadIdx.x] = s.imag();
    __syncthreads();
    if (threadIdx.x == 0) { complex<double> t(0.0, 0.0); for (int i = 0; i < 256; i++) t += complex<double>(re[i], im[i]); part[blockIdx.x] = t; }
}
extern "C" __global__ void lag_scan(complex<double>* part, long long P, long long R) {                 // exclusive, one thread a row
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= R) return;
    complex<double> t(0.0, 0.0);
    for (long long p = 0; p < P; p++) { const complex<double> v = part[q * P + p]; part[q * P + p] = t; t += v; }
}
extern "C" __global__ void lag_prefix(const complex<float>* y, const long long* row, const long long* lag, const complex<double>* part, long long n, long long P,
                                      complex<double>* out) {
    __shared__ double re[256], im[256];
    const long long q = blockIdx.x / P, p = blockIdx.x - q * P, a = p * 65536 + threadIdx.x * 256;
    const complex<float>* x = y + row[q] * n;
    complex<double> s(0.0, 0.0);
    for (long long j = a; j < a + 256 && j < n; j++) s += term(x, n, lag[q], j);
    re[threadIdx.x] = s.real(); im[threadIdx.x] = s.imag();
    __syncthreads();
    if (threadIdx.x == 0) {
        complex<double> t = part[blockIdx.x];
        for (int i = 0; i < 256; i++) { const complex<double> v(re[i], im[i]); re[i] = t.real(); im[i] = t.imag(); t += v; }
    }
    __syncthreads();
    s = complex<double>(re[threadIdx.x], im[threadIdx.x]);
    complex<double>* o = out + q * (n + 1);
    if (a == 0) o[0] = complex<double>(0.0, 0.0);
    for (long long j = a; j < a + 256 && j < n; j++) { s += term(x, n, lag[q], j); o[j + 1] = s; }
}
extern "C" __global__ void lag_metric(const complex<double>* c, const long long* w, const long long* nv, long long n, long long M, long long R, float* out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= R * M) return;
    const long long q = t / M, j = t - q * M;
    const complex<double>* x = c + q * (n + 1) + j;
    out[t] = j < nv[q] ? (float)abs(x[w[q]] - x[0]) : 0.0f;
}
"""


@lru_cache(maxsize=1)
def _prefix_module():
    import cupy as cp
    return cp.RawModule(code=_PREFIX_SRC, options=("--std=c++17",))


def lag_metric(y, rows, lag, width):
    """The cyclic-prefix metric of rows `rows` of y (B, n) complex64: |sum over k < width of y[j + k] conj(y[j + k + lag])| for every start j whose window
    fits (0 after them), without its mean over those: (R, M) float32 and the number of starts per row; `rows`, `lag`, `width` are host integers per row.
    The products are added in float64, in an order that follows from the row's length alone (CuPy's own cumulative sum promises none)."""
    import cupy as cp
    y = cp.ascontiguousarray(y)
    n, R = int(y.shape[1]), len(rows)
    nv = np.maximum(n - np.asarray(lag) - np.asarray(width) + 1, 0)
    M, P = max(1, int(nv.max())), (n + 65535) // 65536
    d_row, d_lag, d_w, d_nv = (cp.asarray(np.asarray(v, dtype=np.int64)) for v in (rows, lag, width, nv))
    m = _prefix_module()
    part, c = cp.empty(R * P, dtype=cp.complex128), cp.empty(R * (n + 1), dtype=cp.complex128)
    m.get_function("lag_pieces")((R * P,), (256,), (y, d_row, d_lag, np.int64(n), np.int64(P), part))
    m.get_function("lag_scan")((R,), (1,), (part, np.int64(P), np.int64(R)))
    m.get_function("lag_prefix")((R * P,), (256,), (y, d_row, d_lag, part, np.int64(n), np.int64(P), c))
    out = cp.empty((R, M), dtype=cp.float32)
    m.get_function("lag_metric")(((R * M + 255) // 256,), (256,), (c, d_w, d_nv, np.int64(n), np.int64(M), np.int64(R), out))
    total, = row_sums_of("", ("(double)c[i]",), {"c": out}, M, R)
    mean = (total / cp.maximum(d_nv, 1)).astype(cp.float32)
    return _unmean_head()(out, mean, d_nv, np.int64(M), size=R * M).reshape(R, M), nv


@lru_cache(maxsize=1)
def _unmean_head():
    import cupy as cp
    return cp.ElementwiseKernel("raw float32 c, raw float32 mean, raw int64 n, int64 M", "float32 y",
                                "const long long r = i / M; y = i - r * M < n[r] ? c[i] - mean[r] : 0.0f;", "nacw_unmean_head")
