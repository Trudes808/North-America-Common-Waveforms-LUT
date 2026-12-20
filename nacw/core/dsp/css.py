"""Chirp spread spectrum (LoRa CSS) front end: dechirp a channel at two samples per chip, fold the pre- and post-wrap
halves of every symbol, and score each symbol window, batched on NumPy or CuPy.

    z = to_chip_rate(iq, fs, f_off, bw)              # mix the carrier to 0 Hz, resample to 2 x bw (os = 2)
    P = folded_spectra(z, sf, starts)                # (n, 2^sf) power: |X(k)|^2 + |X(k + 2^sf)|^2
    am, lp = window_scores(P)                        # argmax and log10 p of each window under noise

A LoRa symbol of value s is the base up-chirp (from -bw/2, slope bw^2 / 2^sf) cyclically shifted by s chips. Multiplied
by the conjugate base chirp and sampled at fs = 2 bw, the part before the wrap becomes a tone at s bw / 2^sf and the part
after it a tone at s bw / 2^sf - bw: FFT bins s and s + 2^sf of a 2^(sf+1)-point FFT. Adding their powers (`fold`) puts the
whole symbol in one of 2^sf bins whatever the fractional timing (at one sample per chip the two halves alias onto one bin
with a phase step that a fractional timing error turns into a partial cancellation; seen on air, 0.29-0.72 of the
energy in the peak instead of ~0.7).

Under white Gaussian noise the 2^(sf+1) FFT bins are i.i.d. exponential, so each folded bin is Gamma(2) and the window
statistic x = P_max / mean(other folded bins) has, for one bin, P(X > x) = (1 + u)^(-2(M-1)) (1 + 2x / (1 + u)),
u = x / (M - 1), M = 2^sf (the ratio of a Gamma(2) to the mean of M - 1 independent Gamma(2)); `log10_p_window` takes
the union over the M bins.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import xp_of
from ._util import fft_of
from .resample import fft_resample, mix

OS = 2                                  # samples per chip of the dechirp


def to_chip_rate(iq, fs: float, f_off: float, bw: float):
    """`iq` (complex, at fs >= 2 bw) with the carrier at f_off moved to 0 Hz and resampled to exactly OS x bw (Fourier
    resampling: flat to the band edge). Returns (z, fs_out)."""
    x = mix(iq, -float(f_off), fs) if f_off else iq
    n_out = int(round(x.shape[-1] * OS * bw / fs))
    return fft_resample(x, n_out), OS * bw


def base_downchirp(sf: int, xp, frac: float = 0.0):
    """Conjugate of the base up-chirp at OS samples per chip (frequency -1/2 .. +1/2 of bw over the symbol), with an
    optional carrier correction of `frac` bins."""
    M = 1 << sf
    t = np.arange(OS * M) / OS                                     # chips
    ph = 2 * np.pi * (-0.5 * t + t * t / (2 * M) + frac * t / M)
    return xp.asarray(np.exp(-1j * ph).astype(np.complex64))


def base_upchirp_ref(sf: int, xp):
    """The reference that dechirps a DOWN-chirp (the SFD): the base up-chirp itself."""
    return xp.conj(base_downchirp(sf, xp))


def folded_spectra(z, sf: int, starts, ref=None):
    """(n, 2^sf) folded power of the windows of OS * 2^sf samples starting at `starts` (device or host ints); windows
    reaching past the end are zero-padded."""
    xp = xp_of(z)
    M = 1 << sf
    N = OS * M
    st = xp.asarray(starts, dtype=xp.int64).reshape(-1)
    idx = st[:, None] + xp.arange(N, dtype=xp.int64)[None, :]
    ok = idx < z.shape[-1]
    seg = xp.where(ok, z[xp.minimum(idx, z.shape[-1] - 1)], 0)
    d = base_downchirp(sf, xp) if ref is None else ref
    X = fft_of(z).fft(seg * d[None, :], axis=-1)
    P = (X.real ** 2 + X.imag ** 2).astype(xp.float32)
    return P[:, :M] + P[:, M:]


def window_scores(P):
    """argmax (n,) and log10 p (n,) of folded windows: p bounds the chance that noise puts so much power in one bin."""
    xp = xp_of(P)
    M = P.shape[-1]
    am = xp.argmax(P, axis=-1)
    pk = xp.max(P, axis=-1)
    rest = (xp.sum(P, axis=-1) - pk) / (M - 1)
    x = pk / xp.maximum(rest, 1e-30)
    return am, log10_p_window(x, M)


def log10_p_window(x, M: int):
    """log10 of M (1 + u)^(-2(M-1)) (1 + 2x / (1 + u)), u = x / (M - 1), capped at 0 (module docstring)."""
    xp = xp_of(x)
    u = x / (M - 1)
    lp = math.log10(M) - 2 * (M - 1) * xp.log10(1 + u) + xp.log10(1 + 2 * x / (1 + u))
    return xp.minimum(lp, 0.0)



def noise_variance(z, nfft: int = 256):
    """Per-sample noise power of a channel: the 30th percentile over frequency of its time-averaged periodogram (a
    signal that holds fewer than 70 % of the bins does not move it; one that holds more raises it, which only makes
    `window_purity` stricter)."""
    xp = xp_of(z)
    n = (z.shape[-1] // nfft) * nfft
    if n < nfft:
        return float(to_host_scalar(xp.mean(xp.abs(z) ** 2))) if z.shape[-1] else 0.0
    X = fft_of(z).fft(z[:n].reshape(-1, nfft), axis=-1)
    P = xp.mean(X.real ** 2 + X.imag ** 2, axis=0) / nfft
    return float(to_host_scalar(xp.percentile(P, 30)))


def to_host_scalar(a) -> float:
    return float(a.get()) if hasattr(a, "get") else float(a)


def window_purity(P, am, var: float):
    """Share of a window's signal power (its power over the noise of its 2^sf folded bins, each 2 x OS x 2^sf x var) that
    lies in the peak bin and its two neighbours: about 0.5-0.9 for a LoRa symbol whatever the SNR (one tone, split by the
    wrap into two partial tones), well under that for a signal whose dechirped power spreads over many bins (a strong FSK,
    FM or pulsed signal that only partly follows the chirp). 0 when the window holds no power over the noise."""
    xp = xp_of(P)
    M = P.shape[-1]
    nf = 2.0 * OS * M * var
    r = xp.arange(P.shape[0])
    am = xp.asarray(am)
    pk = P[r, am] + P[r, (am - 1) % M] + P[r, (am + 1) % M] - 3.0 * nf
    ex = xp.sum(P, axis=-1) - M * nf
    return xp.where(ex > 0, pk / xp.where(ex > 0, ex, 1.0), 0.0)
