"""Frequency shifting and sample-rate conversion of a batch.

    y = mix(x, -f_off, fs)                       # remove a carrier offset (per-row offsets allowed)
    y, fs_new = resample_to(x, fs, 48e3)         # Fourier resampling to (nearly) 48 kHz, exact rate returned
    y, fs_new = resample_to(x, fs, 48e3, method="poly")   # the legacy rational polyphase path
    y = decimate_fir(x, 4, lowpass_taps(65, 0.2, 1.0))     # filter + keep every 4th sample

`mix` keeps the phase in float64 cycles (reduced modulo one before the float32 complex exponential), so a long
row does not drift. `fft_resample` is `scipy.signal.resample` (no window) on every row: exact for a band-limited,
periodic row; `resample_to(..., method="fft")` picks the integer output length nearest to N * fs_out / fs_in and
returns the rate that length really is. `method="poly"` reproduces the legacy `decode_waveforms.resample`
(`resample_poly` with the ratio from `Fraction.limit_denominator(4000)`) on either backend.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..backend import on_gpu, signal_of, xp_of
from ._util import fft_of, flat, per_row, unflat


def mix(x, f_shift, fs: float, phase0=0.0, n0: int = 0):
    """`x * exp(1j * (2 pi f_shift (n + n0) / fs + phase0))` on every row; `f_shift` and `phase0` may be
    per-row arrays of the batch shape. Use a negative shift to bring a carrier at +f down to 0 Hz."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    f = per_row(f_shift, B, xp) / float(fs)
    p0 = per_row(phase0, B, xp) / (2 * np.pi)
    if on_gpu(x2):                                   # one fused pass (same arithmetic, see _kernels.py)
        from ._kernels import mix_gpu
        xc = xp.ascontiguousarray(x2.astype(xp.complex64, copy=False))
        return unflat(mix_gpu(xc, f.astype(xp.float64), p0.astype(xp.float64), int(n0)), bshape)
    n = xp.arange(n0, n0 + N, dtype=xp.float64)[None, :]
    cyc = f[:, None] * n + p0[:, None]
    cyc -= xp.floor(cyc)
    ph = (2 * np.pi * cyc).astype(xp.float32)
    lo = (xp.cos(ph) + 1j * xp.sin(ph)).astype(xp.complex64)
    return unflat((x2 * lo).astype(xp.complex64), bshape)


def fft_resample(x, n_out: int):
    """`scipy.signal.resample(row, n_out)` for every row of `(..., N)` x (Fourier method, no window)."""
    xp = xp_of(x)
    F = fft_of(x)
    x2, bshape = flat(x)
    B, n_x = x2.shape
    n_out = int(n_out)
    s_fac = n_x / n_out
    m = min(n_out, n_x)
    m2 = m // 2 + 1
    if not xp.iscomplexobj(x2):
        X = F.rfft(x2.astype(xp.float32), axis=-1)[:, :m2].copy()
        if m % 2 == 0 and n_out != n_x:
            X[:, m // 2] *= 2 if n_out < n_x else 0.5
        y = F.irfft(X / s_fac, n=n_out, axis=-1)
        return unflat(y.astype(xp.float32), bshape)
    X = F.fft(x2.astype(xp.complex64), axis=-1)
    Y = xp.zeros((B, n_out), dtype=X.dtype)
    Y[:, :m2] = X[:, :m2]
    if m2 < m:
        Y[:, m2 - m:] = X[:, m2 - m:]
    if m % 2 == 0:
        if n_out < n_x:
            Y[:, -m // 2] += X[:, -m // 2]
        elif n_x < n_out:
            Y[:, m // 2] /= 2
            Y[:, n_out - m // 2] = Y[:, m // 2]
    y = F.ifft(Y / s_fac, n=n_out, axis=-1)
    return unflat(y.astype(xp.complex64), bshape)


def rational(fs_in: float, fs_out: float, max_den: int = 4000) -> tuple[int, int]:
    """`(up, down)` of the legacy rational resampler."""
    fr = Fraction(fs_out / fs_in).limit_denominator(max_den)
    return fr.numerator, fr.denominator


def resample_to(x, fs_in: float, fs_out: float, method: str = "fft", max_den: int = 4000, n_out: int | None = None):
    """Resample every row of `(..., N)` x from `fs_in` to about `fs_out`; returns `(y, fs_actual)`.

    method="fft":  Fourier resampling to `n_out = round(N * fs_out / fs_in)` samples (or the given n_out);
                   fs_actual = fs_in * n_out / N exactly.
    method="poly": `scipy.signal.resample_poly` / `cupyx.scipy.signal.resample_poly` with the legacy ratio
                   `Fraction(fs_out / fs_in).limit_denominator(max_den)`; fs_actual = fs_in * up / down.
    Rates within 1e-9 relative return x itself, like the legacy helper."""
    xp = xp_of(x)
    if abs(fs_in - fs_out) <= 1e-9 * fs_out and n_out is None:
        return x, fs_in
    N = x.shape[-1]
    if method == "fft":
        n = int(n_out) if n_out is not None else max(1, int(round(N * fs_out / fs_in)))
        return fft_resample(x, n), fs_in * n / N
    if method != "poly":
        raise ValueError(method)
    up, down = rational(fs_in, fs_out, max_den)
    sig = signal_of(x)
    y = sig.resample_poly(x, up, down, axis=-1, window=poly_taps(up, down, x.dtype, xp))
    dt = xp.complex64 if xp.iscomplexobj(x) else xp.float32
    return y.astype(dt), fs_in * up / down


@lru_cache(maxsize=64)
def _poly_taps_host(up: int, down: int, dtype: str) -> np.ndarray:
    import scipy.signal as sps
    max_rate = max(up, down)
    h = sps.firwin(2 * 10 * max_rate + 1, 1.0 / max_rate, window=("kaiser", 5.0))
    if np.dtype(dtype).kind in "fc":
        h = np.asarray(h, dtype=np.dtype(dtype))
    h.setflags(write=False)
    return h


_POLY_TAPS_DEV: dict = {}


def poly_taps(up: int, down: int, dtype, xp=np):
    """The prototype low-pass `resample_poly(x, up, down)` designs by default (`firwin(20 max + 1, 1 / max,
    ("kaiser", 5.0))`, max = max(up, down) / gcd, in x's dtype as SciPy casts it), designed once on the host with
    SciPy and kept (on the device too, per device): passed as `window`, both backends filter with the same taps and
    nothing is redesigned per call. On the host the result is bit-equal to `resample_poly`'s own design (tested);
    cupyx's own design ran firwin on the device on every call with 4 reads back (installed
    cupyx/scipy/signal/_resample.py:411-540)."""
    g = math.gcd(int(up), int(down))
    key = (int(up) // g, int(down) // g, np.dtype(dtype).str)
    h = _poly_taps_host(*key)
    if xp is np:
        return h
    import cupy as cp
    dkey = key + (cp.cuda.runtime.getDevice(),)
    d = _POLY_TAPS_DEV.get(dkey)
    if d is None:
        d = _POLY_TAPS_DEV[dkey] = cp.asarray(h)
    return d


def decimate_fir(x, q: int, taps):
    """`fir_filter(x, taps, "same")[..., ::q]` computed by polyphase filtering (`upfirdn`), so only the kept
    samples are computed. Output length ceil(N / q)."""
    xp = xp_of(x)
    q = int(q)
    h = xp.asarray(taps)
    L = h.shape[-1]
    x2, bshape = flat(x)
    B, N = x2.shape
    D = (L - 1) // 2
    P = (-D) % q
    if P:
        x2 = xp.concatenate([xp.zeros((B, P), dtype=x2.dtype), x2], axis=1)
    sig = signal_of(x2)
    y = sig.upfirdn(h, x2, up=1, down=q, axis=-1)
    k0 = (D + P) // q
    n_out = -(-N // q)
    dt = xp.complex64 if (xp.iscomplexobj(x2) or xp.iscomplexobj(h)) else xp.float32
    return unflat(y[:, k0: k0 + n_out].astype(dt), bshape)
