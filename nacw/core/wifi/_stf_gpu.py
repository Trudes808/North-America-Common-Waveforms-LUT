"""ppdu.stf_candidates' statistics on the device (phase 13S; internal).

The array formulation makes seven moving sums of a whole block from float64 cumulative sums, two of them complex, to read three of the results at a few hundred places.
Here the lag-16 statistic is one kernel over the block (each thread sums its first window in float64 and slides it over 64 outputs), its running
mean a second, and the lag-64 pre-test and the plateau's phase are formed at the plateaus only. Each value is the array formulation's up to the last bits of its
float64 sums, before the same rounding to float32; it depends on the samples of its own block alone.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SLIDE = 64

_SRC = r"""
#include <cupy/complex.cuh>
struct Block {                                                               // samples [start, start + ...) of one row, zeros past its end
    const complex<float>* x; long long left;
    __device__ __forceinline__ complex<float> operator[](long long i) const { return i < left ? x[i] : complex<float>(0.0f, 0.0f); }
};
__device__ __forceinline__ Block block_of(const complex<float>* x, long long N, long long row, long long start) {
    Block b; b.x = x + row * N + start; b.left = N - start; return b;
}
struct Lag {                                                                 // sums over a window: b[k + lag] conj(b[k]), |b[k]|^2, |b[k + lag]|^2
    double re, im, e0, e1;
    int n0, n1;                                                              // samples that are not zero: none left, and what rounding left of the sums goes too
    __device__ __forceinline__ void add(const Block& b, long long k, int lag, double sign) {
        const complex<float> u = b[k + lag], v = b[k];
        const float a = u.real(), c = u.imag(), p = v.real(), q = -v.imag();
        re += sign * (double)__fmaf_rn(a, p, -__fmul_rn(c, q));                                 // rounded as cupy.multiply rounds the product
        im += sign * (double)__fmaf_rn(c, p, __fmul_rn(a, q));
        e0 += sign * (double)__fadd_rn(__fmul_rn(p, p), __fmul_rn(q, q));
        e1 += sign * (double)__fadd_rn(__fmul_rn(a, a), __fmul_rn(c, c));
        const int s = sign > 0.0 ? 1 : -1;
        if (p != 0.0f || q != 0.0f) n0 += s;
        if (a != 0.0f || c != 0.0f) n1 += s;
        if (n0 == 0) e0 = 0.0;
        if (n1 == 0) e1 = 0.0;
        if (n0 == 0 || n1 == 0) re = im = 0.0;
    }
    __device__ __forceinline__ float rho2() const {
        const double d = e0 * e1;
        return d > 0.0 ? (float)(__dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im)) / d) : 0.0f;
    }
};
extern "C" __global__ void lag_statistic(const complex<float>* x, long long N, const long long* row, const long long* start, long long D, int lag, int win, float* m, long long n) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x, per = (D + 63) / 64;
    if (t >= n * per) return;
    const long long b = t / per, a = (t - b * per) * 64, e = a + 64 < D ? a + 64 : D;
    const Block s = block_of(x, N, row[b], start[b]);
    Lag w = {0.0, 0.0, 0.0, 0.0, 0, 0};
    for (int k = 0; k < win; k++) w.add(s, a + k, lag, 1.0);
    for (long long i = a; i < e; i++) {
        m[b * D + i] = w.rho2();
        w.add(s, i, lag, -1.0);
        w.add(s, i + win, lag, 1.0);
    }
}
extern "C" __global__ void running_mean(const float* m, long long D, int win, float* y, long long Dy, long long n) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x, per = (Dy + 63) / 64;
    if (t >= n * per) return;
    const long long b = t / per, a = (t - b * per) * 64, e = a + 64 < Dy ? a + 64 : Dy;
    const float* v = m + b * D;
    double s = 0.0;
    for (int k = 0; k < win; k++) s += (double)v[a + k];
    for (long long i = a; i < e; i++) {
        y[b * Dy + i] = (float)s / (float)win;
        if (i + 1 < e) s += (double)v[i + win] - (double)v[i];
    }
}
// at every plateau [s0, s1) of a block: the largest lag-64 statistic at the places the long symbols may begin
extern "C" __global__ void lag64_near(const complex<float>* x, long long N, const long long* row, const long long* start, const long long* s0, long long D, int first, int count,
                                      int step, int lag, int win, float* best, long long n) {
    __shared__ float sh[128];
    const Block s = block_of(x, N, row[blockIdx.x], start[blockIdx.x]);
    const int t = threadIdx.x;
    float v = 0.0f;
    if (t < count) {
        long long p = s0[blockIdx.x] + first + t * step;
        p = p < 0 ? 0 : (p > D - 1 ? D - 1 : p);
        Lag w = {0.0, 0.0, 0.0, 0.0, 0, 0};
        for (int k = 0; k < win; k++) w.add(s, p + k, lag, 1.0);
        v = w.rho2();
    }
    sh[t] = v;
    __syncthreads();
    for (int h = 64; h > 0; h >>= 1) { if (t < h) sh[t] = fmaxf(sh[t], sh[t + h]); __syncthreads(); }
    if (t == 0) best[blockIdx.x] = sh[0];
}
// ... and the lag-16 sums added up over the plateau (its phase is the coarse frequency offset)
extern "C" __global__ void plateau_sum(const complex<float>* x, long long N, const long long* row, const long long* start, const long long* s0, const long long* s1, long long D,
                                       int lag, int win, complex<double>* sum, long long n) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const Block s = block_of(x, N, row[t], start[t]);
    const long long e = s1[t] < D ? s1[t] : D;
    Lag w = {0.0, 0.0, 0.0, 0.0, 0, 0};
    for (int k = 0; k < win; k++) w.add(s, s0[t] + k, lag, 1.0);
    double re = 0.0, im = 0.0;
    for (long long i = s0[t]; i < e; i++) { re += w.re; im += w.im; w.add(s, i, lag, -1.0); w.add(s, i + win, lag, 1.0); }
    sum[t] = complex<double>(re, im);
}
"""


@lru_cache(maxsize=1)
def _module():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=("--std=c++17",))


def lag_statistic(x2, row, start, D: int, lag: int, win: int, smooth: int):
    """(|rho|^2 at `lag` over windows of `win` samples (n, D), its running mean over `smooth` (n, D - smooth + 1)) of the n blocks (row, start), float32."""
    import cupy as cp
    n, N = int(row.shape[0]), x2.shape[1]
    m, y = cp.empty((n, D), dtype=cp.float32), cp.empty((n, D - smooth + 1), dtype=cp.float32)
    _module().get_function("lag_statistic")(((n * ((D + 63) // 64) + 127) // 128,), (128,),
                                            (x2, np.int64(N), row, start, np.int64(D), np.int32(lag), np.int32(win), m, np.int64(n)))
    Dy = y.shape[1]
    _module().get_function("running_mean")(((n * ((Dy + 63) // 64) + 127) // 128,), (128,), (m, np.int64(D), np.int32(smooth), y, np.int64(Dy), np.int64(n)))
    return m, y


def lag64_near(x2, row, start, s0, D: int, offsets: range, win: int = 64):
    """(P,) float32: the largest lag-64 statistic at s0 + offsets (at most 128 places, kept inside [0, D)) of every plateau."""
    import cupy as cp
    P = int(s0.shape[0])
    out = cp.zeros(P, dtype=cp.float32)
    if P:
        _module().get_function("lag64_near")((P,), (128,), (x2, np.int64(x2.shape[1]), row, start, s0, np.int64(D), np.int32(offsets.start), np.int32(len(offsets)),
                                                           np.int32(offsets.step), np.int32(64), np.int32(win), out, np.int64(P)))
    return out


def plateau_sum(x2, row, start, s0, s1, D: int, lag: int, win: int):
    """(P,) complex128: the window sums of x[k + lag] conj(x[k]) added over the starts s0 .. s1 - 1 of every plateau."""
    import cupy as cp
    P = int(s0.shape[0])
    out = cp.zeros(P, dtype=cp.complex128)
    if P:
        _module().get_function("plateau_sum")(((P + 31) // 32,), (32,), (x2, np.int64(x2.shape[1]), row, start, s0, s1, np.int64(D), np.int32(lag), np.int32(win), out, np.int64(P)))
    return out
