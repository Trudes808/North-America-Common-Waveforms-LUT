"""Fused CuPy elementwise kernels for the hottest elementwise primitives (internal).

The NumPy expressions in `resample.mix` and `fm.inst_freq` build several full-size temporaries (a float64 phase,
cos, sin, the conjugate product); on the GPU that is memory traffic, not arithmetic. These kernels do the same
arithmetic in one pass. They are used only for C-contiguous CuPy arrays; results equal the NumPy path to float32
round-off (CUDA may contract a multiply-add into an FMA and its sincosf / atan2f differ from NumPy's in the last
ulp), which the GPU tests check.
"""
from __future__ import annotations

_MIX = None
_IFREQ = None


def _mix_kernel():
    global _MIX
    if _MIX is None:
        import cupy as cp
        _MIX = cp.ElementwiseKernel(
            "raw complex64 x, raw float64 f, raw float64 p0, int64 N, int64 n0",
            "complex64 y",
            """
            long long b = i / N;
            long long j = i - b * N;
            double c = f[b] * (double)(n0 + j) + p0[b];
            c -= floor(c);
            float ph = (float)(6.283185307179586 * c);
            float s, co;
            sincosf(ph, &s, &co);
            complex<float> v = x[i];
            y = complex<float>(v.real() * co - v.imag() * s, v.real() * s + v.imag() * co);
            """,
            "nacw_mix")
    return _MIX


def mix_gpu(x2, f_cyc, p0_cyc, n0: int):
    """x2 (B, N) complex64 C-contiguous; f_cyc, p0_cyc (B,) float64 in cycles per sample / cycles."""
    import cupy as cp
    B, N = x2.shape
    y = cp.empty((B, N), dtype=cp.complex64)
    if B * N:
        _mix_kernel()(x2, f_cyc, p0_cyc, cp.int64(N), cp.int64(n0), y)
    return y


def _ifreq_kernel():
    global _IFREQ
    if _IFREQ is None:
        import cupy as cp
        _IFREQ = cp.ElementwiseKernel(
            "raw complex64 x, int64 N, int64 M, float32 a, float32 b, int32 decode",
            "float32 d",
            """
            long long r = i / M;
            long long j = i - r * M;
            if (M == N) j = j > 0 ? j - 1 : 0;      // same-length form: the first value repeated
            complex<float> u = x[r * N + j];
            complex<float> v = x[r * N + j + 1];
            float re = v.real() * u.real() + v.imag() * u.imag();
            float im = v.imag() * u.real() - v.real() * u.imag();
            float ang = atan2f(im, re);
            d = decode ? (ang * a) / b : ang * a;
            """,
            "nacw_inst_freq")
    return _IFREQ


def inst_freq_gpu(x2, fs: float, decode: bool):
    """Discriminator of x2 (B, N) complex64 C-contiguous: (B, N - 1) angle * (fs / 2 pi) (measurement form), or
    (B, N) (angle * fs) / (2 pi) with the first value repeated (decoder form)."""
    import cupy as cp
    import numpy as np
    B, N = x2.shape
    M = N if decode else N - 1
    d = cp.empty((B, max(M, 0)), dtype=cp.float32)
    if B * M > 0 and N >= 2:
        if decode:
            a, b = np.float32(fs), np.float32(2 * np.pi)
        else:
            a, b = np.float32(fs / (2 * np.pi)), np.float32(1.0)
        _ifreq_kernel()(x2, cp.int64(N), cp.int64(M), a, b, cp.int32(1 if decode else 0), d)
    return d
