"""Frequency and amplitude demodulation of a batch.

    f = inst_freq(x, fs)                    # discriminator, Hz, N - 1 samples (the measurement form)
    f = inst_freq(x, fs, same_length=True)  # N samples, first repeated (the decoders' form)
    a = fm_demod(x, fs, deviation=5e3, deemph_s=75e-6)
    e = am_envelope(x)

The discriminator is `angle(x[n + 1] * conj(x[n])) * fs / 2 pi` in float32, exactly the legacy expression.
"""
from __future__ import annotations

import numpy as np

from ..backend import on_gpu, signal_of, xp_of


def inst_freq(x, fs: float, same_length: bool = False):
    """Instantaneous frequency (Hz) of every row: `(..., N - 1)`, or `(..., N)` with the first value repeated."""
    xp = xp_of(x)
    if on_gpu(x) and x.ndim >= 1 and x.shape[-1] >= 2:          # one fused pass (see _kernels.py)
        from ._kernels import inst_freq_gpu
        x2 = xp.ascontiguousarray(x.reshape(-1, x.shape[-1]).astype(xp.complex64, copy=False))
        d = inst_freq_gpu(x2, fs, decode=same_length)
        return d.reshape(x.shape[:-1] + (d.shape[-1],))
    a = xp.angle(x[..., 1:] * xp.conj(x[..., :-1])).astype(xp.float32)
    if same_length:
        # the decoders' expression, rounding for rounding: (angle * fs) / (2 pi) in float32
        d = (a * xp.float32(fs)) / xp.float32(2 * np.pi)
        d = xp.concatenate([d[..., :1], d], axis=-1)
    else:
        # the measurement code's expression: angle * (fs / (2 pi))
        d = a * xp.float32(fs / (2 * np.pi))
    return d.astype(xp.float32)


def deemphasis(a, fs: float, tau_s: float):
    """Single-pole de-emphasis (75 us in the US for broadcast FM) along the last axis: y[n] = (1 - k) a[n] +
    k y[n - 1] with k = exp(-1 / (fs tau)), unit DC gain."""
    xp = xp_of(a)
    k = float(np.exp(-1.0 / (fs * tau_s)))
    sig = signal_of(a)
    b = xp.asarray([1.0 - k], dtype=xp.float64)
    den = xp.asarray([1.0, -k], dtype=xp.float64)
    return sig.lfilter(b, den, a, axis=-1).astype(xp.float32)


def fm_demod(x, fs: float, deviation: float | None = None, deemph_s: float | None = None, remove_mean: bool = False):
    """FM demodulation: the discriminator (same length as x), optionally divided by the peak deviation (so
    full deviation is +-1), mean-removed per row and de-emphasised."""
    xp = xp_of(x)
    f = inst_freq(x, fs, same_length=True)
    if remove_mean:
        f = f - f.mean(axis=-1, keepdims=True)
    if deviation:
        f = f * xp.float32(1.0 / deviation)
    if deemph_s:
        f = deemphasis(f, fs, deemph_s)
    return f.astype(xp.float32)


def am_envelope(x):
    """|x| as float32."""
    xp = xp_of(x)
    return xp.abs(x).astype(xp.float32)


def power(x):
    """|x|^2 as float32 (computed as `abs(x) ** 2`, the legacy expression, so results match it bit for bit)."""
    xp = xp_of(x)
    return (xp.abs(x) ** 2).astype(xp.float32)


def fm_demod_lines(yt, fst: float, on=None, max_lines: int = 10):
    """The legacy `fm_demod_lines` on every row: lines (>= 10 dB, above 20 Hz) in the spectrum of the
    discriminator output (19 kHz pilot, CTCSS, subcarriers). Inside a partial `on` mask the discriminator is
    zeroed outside and the mean of its non-zero values removed; otherwise the plain mean is removed.
    Returns `(freq, snr_db, count)` from `spectral.find_lines`."""
    from .spectral import find_lines, psd_welch
    xp = xp_of(yt)
    fi = inst_freq(yt, fst)
    if on is not None:
        onr = on[..., 1:]
        partial = (on.any(axis=-1) & ~on.all(axis=-1))[..., None]
        g = xp.where(onr, fi, xp.float32(0.0))
        nz = g != 0
        m_nz = xp.where(nz, g, 0).sum(axis=-1, keepdims=True, dtype=xp.float64) / xp.maximum(nz.sum(axis=-1, keepdims=True), 1)
        gated = xp.where(nz, g - m_nz.astype(xp.float32), g)
        plain = fi - fi.mean(axis=-1, keepdims=True, dtype=xp.float64).astype(xp.float32)
        fi = xp.where(partial, gated, plain).astype(xp.float32)
    else:
        fi = fi - fi.mean(axis=-1, keepdims=True, dtype=xp.float64).astype(xp.float32)
    f, P = psd_welch(fi, fst, db=True)
    return find_lines(f, P, 20.0, fst / 2, min_snr_db=10.0, max_lines=max_lines)


def am_env_lines(y, fs: float, max_lines: int = 10):
    """The legacy `am_env_lines`: lines (>= 10 dB, above 20 Hz) in the spectrum of the mean-removed envelope."""
    from .spectral import find_lines, psd_welch
    xp = xp_of(y)
    a = am_envelope(y)
    a = a - a.mean(axis=-1, keepdims=True, dtype=xp.float64).astype(xp.float32)
    f, P = psd_welch(a, fs, db=True)
    return find_lines(f, P, 20.0, fs / 2, min_snr_db=10.0, max_lines=max_lines)
