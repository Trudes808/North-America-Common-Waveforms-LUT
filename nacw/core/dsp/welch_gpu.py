"""Welch power spectra on the device in three kernels a piece (phase 13S; internal, spectral.psd_welch's CuPy path).

The array formulation costs, per piece of segments: the windowed copy, an FFT into a second array, four elementwise passes for |X|^2, a finite test read
back by the host, a sum; and before it one or two whole-row passes for every signal derived from the band (|y|^2 without its mean, y^2, y^4). Here:

* `load`: one kernel cuts the segments out of the row, forms the derived signal sample by sample (SOURCES) and applies the window;
* cuFFT in place (the piece belongs to this module alone);
* `add_power`: one thread per (row, bin) adds |X|^2 of the piece's segments to the running sum in float64, in the order of the segments.

|X|^2 is the float32 value of the array formulation (each product and the sum rounded separately); a bin whose float32 power overflows is added in float64,
bin by bin instead of a whole piece at a time, which needs no read-back and does not depend on the other rows.
A row's spectrum depends on its own samples only: cuFFT gives a row the same values in every batch (tests), and the order of the additions follows
from the length of the row alone (one after another; more than GROUPED segments: sums of 64 segments at a time, then those one after another).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SOURCES = {"x": 0, "abs2": 1, "sq": 2, "quad": 3, "abs": 4}      # x itself; |x|^2 - mean; x^2; x^4; |x| - mean
REAL = ("abs2", "abs")
GROUPED = 512
GROUP = 64

_SRC = r"""
#include <cupy/complex.cuh>
template <int KIND> __device__ __forceinline__ float real_source(const complex<float>& v, float mean) {
    const float a = abs(v);
    return __fsub_rn(KIND == 1 ? __fmul_rn(a, a) : a, mean);              // rounded step by step, no fused multiply-add
}
template <int KIND> __device__ __forceinline__ complex<float> cplx_source(const complex<float>& v) {
    if (KIND == 0) return v;
    const complex<float> z2 = v * v;
    return KIND == 2 ? z2 : z2 * z2;
}
// block x holds samples [x % bps * 256, + 256) of segment x / bps; segments are numbered row by row
#define PLACE \
    const unsigned int bps = (unsigned int)((nper + 255) >> 8), q = blockIdx.x / bps; \
    const long long j = (long long)(blockIdx.x - q * bps) * 256 + threadIdx.x; \
    if (j >= nper) return; \
    const unsigned int b = q / (unsigned int)ns, s = q - b * (unsigned int)ns; \
    const long long c = (s0 + s) * step + j, i = (long long)b * N + c; \
    const bool in = c < N;

template <int KIND> __device__ void load_c(const complex<float>* x, const unsigned char* on, const float* win, long long N, long long s0, int ns,
                                           long long step, long long nper, complex<float>* out) {
    PLACE
    complex<float> v = (!in || (on && !on[i])) ? complex<float>(0.0f, 0.0f) : cplx_source<KIND>(x[i]);
    const float w = win[j];
    out[(long long)q * nper + j] = complex<float>(v.real() * w, v.imag() * w);
}
template <int KIND> __device__ void load_r(const complex<float>* x, const unsigned char* on, const float* mean, const float* win, long long N, long long s0,
                                           int ns, long long step, long long nper, float* out) {
    PLACE
    out[(long long)q * nper + j] = real_source<KIND>((!in || (on && !on[i])) ? complex<float>(0.0f, 0.0f) : x[i], mean[b]) * win[j];
}
extern "C" __global__ void nacw_load_c(const complex<float>* x, const unsigned char* on, const float* win, long long N, long long s0, int ns, long long step,
                                       long long nper, complex<float>* out, int kind) {
    if (kind == 0) load_c<0>(x, on, win, N, s0, ns, step, nper, out);
    else if (kind == 2) load_c<2>(x, on, win, N, s0, ns, step, nper, out);
    else load_c<3>(x, on, win, N, s0, ns, step, nper, out);
}
extern "C" __global__ void nacw_load_r(const complex<float>* x, const unsigned char* on, const float* mean, const float* win, long long N, long long s0, int ns,
                                       long long step, long long nper, float* out, int kind) {
    if (kind == 1) load_r<1>(x, on, mean, win, N, s0, ns, step, nper, out);
    else load_r<4>(x, on, mean, win, N, s0, ns, step, nper, out);
}
extern "C" __global__ void nacw_load_f(const float* x, const float* win, long long N, long long s0, int ns, long long step, long long nper, float* out) {
    PLACE
    out[(long long)q * nper + j] = in ? x[i] * win[j] : 0.0f;
}

__device__ __forceinline__ double power_of(const complex<float>& v) {
    const float p = __fadd_rn(__fmul_rn(v.real(), v.real()), __fmul_rn(v.imag(), v.imag()));
    if (isfinite(p)) return (double)p;
    const double re = (double)v.real(), im = (double)v.imag();
    return re * re + im * im;
}
// acc[b, f] += the powers of segments s0 .. s0 + ns - 1 of row b that lie inside its valid ones (cnt, or all)
extern "C" __global__ void nacw_add_power(const complex<float>* X, long long nf, long long nx, int ns, long long s0, const long long* cnt, double* acc, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long b = t / nf, f = t - b * nf;
    long long n = cnt ? cnt[b] - s0 : ns;
    n = n < ns ? n : ns;
    const complex<float>* v = X + b * ns * nx + f;
    double a = acc[t];
    for (long long k = 0; k < n; k++) a += power_of(v[k * nx]);
    acc[t] = a;
}
// the same in groups of `group` segments: g[b, k, f] = the sum of group k; then acc[b, f] += g[b, 0, f], g[b, 1, f], ...
extern "C" __global__ void nacw_group_power(const complex<float>* X, long long nf, long long nx, int ns, long long s0, const long long* cnt, int group, int G,
                                            double* g, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long bk = t / nf, f = t - bk * nf, b = bk / G, k = bk - b * G;
    long long n = cnt ? cnt[b] - s0 : ns;
    n = n < ns ? n : ns;
    const long long e = (k + 1) * group < n ? (k + 1) * group : n;
    const complex<float>* v = X + b * ns * nx + f;
    double a = 0.0;
    for (long long s = k * group; s < e; s++) a += power_of(v[s * nx]);
    g[t] = a;
}
extern "C" __global__ void nacw_add_groups(const double* g, long long nf, int G, double* acc, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long b = t / nf, f = t - b * nf;
    double a = acc[t];
    for (long long k = 0; k < G; k++) a += g[(b * G + k) * nf + f];
    acc[t] = a;
}
// mean over the segments, scale, one-sided doubling, fftshift, float32, dB: rounded step by step as the array formulation rounds
extern "C" __global__ void nacw_finish_psd(const double* acc, const double* denom, double scale, int onesided, int odd, int db, long long nf, float* P, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long b = t / nf, f = t - b * nf;
    double p = __dmul_rn(__ddiv_rn(acc[t], denom[b]), scale);
    if (onesided && f > 0 && (odd || f < nf - 1)) p *= 2.0;
    float v = (float)p;
    if (db) v = 10.0f * log10f(v > 1e-30f ? v : 1e-30f);
    P[b * nf + (onesided ? f : (f + nf / 2) % nf)] = v;
}
"""


@lru_cache(maxsize=1)
def _module():
    import cupy as cp
    return cp.RawModule(code=_SRC, options=("--std=c++17",))


def _run(name, n, args):
    if n > 0:
        _module().get_function(name)(((int(n) + 255) // 256,), (256,), args)


NULL = np.uint64(0)                      # a pointer argument that is not there


def segment_power(x, nperseg: int, step: int, nseg: int, win, onesided: bool, cnt=None, source: str = "x", on=None, mean=None,
                  max_bytes: int = 1 << 28, last: int | None = None):
    """Sum over the segments of |FFT(segment x window)|^2 of every row: (B, nf) float64. `x` (B, N) complex64 or float32, C-contiguous; `source`
    (SOURCES) and the mask `on` derive the signal from a complex x, `mean` (B,) float32 is taken off the real ones. Samples past the
    array's end count as zeros. `cnt` (B,) int64: segments counted per row; `last`: no row has anything but zeros in the segments from here on (they add nothing
    and are left out)."""
    import cupy as cp
    import cupyx.scipy.fft as cfft
    B, N = x.shape
    real = x.dtype == cp.float32 or source in REAL
    nf = nperseg // 2 + 1 if onesided else nperseg
    acc = cp.zeros((B, nf), dtype=cp.float64)
    grouped = nseg > GROUPED
    chunk = max(1, int(max_bytes // max(B * nperseg * 8, 1)))
    if grouped:
        chunk = max(GROUP, chunk // GROUP * GROUP)
    end = nseg if last is None else min(nseg, int(last))
    on_ = NULL if on is None else cp.ascontiguousarray(on)
    cnt_ = NULL if cnt is None else cnt
    for s0 in range(0, end, chunk):
        ns = min(chunk, end - s0)
        seg = cp.empty((B * ns, nperseg), dtype=cp.float32 if real else cp.complex64)
        geo = (np.int64(N), np.int64(s0), np.int32(ns), np.int64(step), np.int64(nperseg), seg)
        n = B * ns * ((nperseg + 255) // 256) * 256
        if x.dtype == cp.float32:
            _run("nacw_load_f", n, (x, win, *geo))
        elif real:
            _run("nacw_load_r", n, (x, on_, mean, win, *geo, np.int32(SOURCES[source])))
        else:
            _run("nacw_load_c", n, (x, on_, win, *geo, np.int32(SOURCES[source])))
        X = cfft.rfft(seg, axis=-1) if onesided else cfft.fft(seg.astype(cp.complex64, copy=False), axis=-1, overwrite_x=True)
        del seg
        head = (X, np.int64(nf), np.int64(X.shape[1]), np.int32(ns), np.int64(s0), cnt_)
        if grouped:
            G = (ns + GROUP - 1) // GROUP
            g = cp.empty((B * G, nf), dtype=cp.float64)
            _run("nacw_group_power", g.size, (*head, np.int32(GROUP), np.int32(G), g, np.int64(g.size)))
            _run("nacw_add_groups", acc.size, (g, np.int64(nf), np.int32(G), acc, np.int64(acc.size)))
        else:
            _run("nacw_add_power", acc.size, (*head, acc, np.int64(acc.size)))
        del X
    return acc


def finish(acc, denom, scale: float, onesided: bool, odd: bool, db: bool):
    """The density of the summed powers: acc / denom[row] x scale, doubled where one side stands for both, fftshifted when two-sided, float32, in dB if asked."""
    import cupy as cp
    P = cp.empty(acc.shape, dtype=cp.float32)
    _run("nacw_finish_psd", acc.size, (acc, denom, np.float64(scale), np.int32(onesided), np.int32(odd), np.int32(db), np.int64(acc.shape[1]), P, np.int64(acc.size)))
    return P
