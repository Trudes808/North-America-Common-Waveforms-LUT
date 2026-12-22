"""Chirp spread spectrum (LoRa CSS) front end: dechirp channels at two samples per chip, fold the pre- and post-wrap
halves of every symbol, score each symbol window, find runs of scored windows; batched over rows (emissions) on NumPy or
CuPy, nothing leaving the device but what the caller transfers at the end.

    z, fz = to_chip_rate(x, fs, f_off, bw)           # (R, N) rows, per-row carrier offsets -> (R, Nz) at 2 x bw
    P = folded_spectra(z, sf, starts, rows)          # (n, 2^sf) power of the windows at z[rows, starts:]
    am, lp = window_scores(P)                        # argmax and log10 p of each window under noise
    pur = window_purity(P, am, var[rows])            # share of the window's signal power in the peak bin +-1
    r, a, b, s = runs(mask, val, min_len)            # runs of True along the last axis, with sums of val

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


def _rows(x):
    return x if x.ndim == 2 else x[None, :]


def to_chip_rate(x, fs: float, f_off, bw: float):
    """Rows of `x` (complex, (R, N) or (N,), at fs >= 2 bw) with the carrier at f_off (scalar or (R,)) moved to 0 Hz and
    resampled to exactly OS x bw (Fourier resampling: flat to the band edge). Returns (z (R, Nz), fs_out)."""
    x = _rows(x)
    xp = xp_of(x)
    y = mix(x, -xp.asarray(f_off, dtype=xp.float64) if not np.isscalar(f_off) else -float(f_off), fs)
    from fractions import Fraction
    ratio = Fraction(OS * bw / fs).limit_denominator(1 << 20)
    N = x.shape[-1]
    if abs(float(ratio) - OS * bw / fs) < 1e-12 * OS * bw / fs:
        # the exact rate: zero-pad the rows to a multiple of the ratio's denominator (a rounded output length would
        # leave the chip rate off by up to 1 / (2 N); over a long packet that drifts the symbol timing by a fraction of
        # a sample and decodes differently by row length)
        Np = -(-N // ratio.denominator) * ratio.denominator
        if Np > N:
            y = xp.concatenate([y, xp.zeros((y.shape[0], Np - N), dtype=y.dtype)], axis=1)
        return fft_resample(y, Np * ratio.numerator // ratio.denominator), OS * bw
    n_out = int(round(N * OS * bw / fs))
    return fft_resample(y, n_out), OS * bw


def chirp_phase(sf: int, frac=0.0):
    """Phase (radians) of the base up-chirp at OS samples per chip with a carrier of `frac` bins (scalar -> (N,);
    (n,) -> (n, N)), host float64."""
    M = 1 << sf
    t = np.arange(OS * M) / OS
    f = np.asarray(frac, dtype=np.float64)
    return 2 * np.pi * (-0.5 * t + t * t / (2 * M) + f[..., None] * t / M) if f.ndim else \
        2 * np.pi * (-0.5 * t + t * t / (2 * M) + float(f) * t / M)


def base_downchirp(sf: int, xp, frac=0.0):
    """Conjugate of the base up-chirp at OS samples per chip (frequency -1/2 .. +1/2 of bw over the symbol), with a
    carrier correction of `frac` bins: (N,) for a scalar, (n, N) for per-window values (device arrays allowed)."""
    M = 1 << sf
    if hasattr(frac, "shape") and getattr(frac, "ndim", 0):
        t = xp.arange(OS * M, dtype=xp.float64) / OS
        fr = xp.asarray(frac, dtype=xp.float64)
        ph = 2 * np.pi * (-0.5 * t[None, :] + t[None, :] ** 2 / (2 * M) + fr[:, None] * t[None, :] / M)
        return xp.exp(-1j * ph).astype(xp.complex64)
    return xp.asarray(np.exp(-1j * chirp_phase(sf, float(frac))).astype(np.complex64))


def base_upchirp_ref(sf: int, xp):
    """The reference that dechirps a DOWN-chirp (the SFD): the base up-chirp itself."""
    return xp.conj(base_downchirp(sf, xp))


def folded_spectra(z, sf: int, starts, rows=None, ref=None):
    """(n, 2^sf) folded power of the windows of OS * 2^sf samples starting at `starts` (n,) of rows `rows` (n,) of z
    ((R, Nz), or (Nz,) with rows None); windows reaching past the end are zero-padded. `ref`: (N,) or (n, N) reference
    (default the base down-chirp)."""
    z2 = _rows(z)
    xp = xp_of(z2)
    M = 1 << sf
    N = OS * M
    st = xp.asarray(starts, dtype=xp.int64).reshape(-1)
    rw = xp.zeros_like(st) if rows is None else xp.asarray(rows, dtype=xp.int64).reshape(-1)
    idx = st[:, None] + xp.arange(N, dtype=xp.int64)[None, :]
    ok = (idx >= 0) & (idx < z2.shape[-1])
    seg = xp.where(ok, z2[rw[:, None], xp.clip(idx, 0, z2.shape[-1] - 1)], 0)
    d = base_downchirp(sf, xp) if ref is None else ref
    X = fft_of(z2).fft(seg * (d[None, :] if d.ndim == 1 else d), axis=-1)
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


def noise_variance(z, nfft: int = 256, n_valid=None):
    """Per-sample noise power of each row: the 30th percentile over frequency of its time-averaged periodogram (a signal
    that holds fewer than 70 % of the bins does not move it; one that holds more raises it, which only makes
    `window_purity` stricter). (R,) on the device; `n_valid` (R,) limits each row to its valid samples."""
    z2 = _rows(z)
    xp = xp_of(z2)
    R, n = z2.shape[0], (z2.shape[-1] // nfft) * nfft
    if n < nfft:
        return xp.mean(xp.abs(z2) ** 2, axis=-1)
    X = fft_of(z2).fft(z2[:, :n].reshape(R, -1, nfft), axis=-1)
    P = X.real ** 2 + X.imag ** 2                                       # (R, blocks, nfft)
    if n_valid is not None:
        nb = xp.asarray(n_valid, dtype=xp.int64) // nfft
        w = (xp.arange(P.shape[1])[None, :] < nb[:, None]).astype(P.dtype)
        P = P * w[:, :, None]
        Pm = P.sum(axis=1) / xp.maximum(nb, 1)[:, None] / nfft
    else:
        Pm = P.mean(axis=1) / nfft
    return xp.percentile(Pm, 30, axis=-1)


def window_purity(P, am, var):
    """Share of a window's signal power (its power over the noise of its 2^sf folded bins, each 2 x OS x 2^sf x var) that
    lies in the peak bin and its two neighbours: about 0.5-0.9 for a LoRa symbol whatever the SNR (one tone, split by the
    wrap into two partial tones), well under that for a signal whose dechirped power spreads over many bins (a strong FSK,
    FM or pulsed signal that only partly follows the chirp). 0 when the window holds no power over the noise. `var`
    scalar or per window (n,)."""
    xp = xp_of(P)
    M = P.shape[-1]
    nf = 2.0 * OS * M * xp.asarray(var, dtype=xp.float32)
    r = xp.arange(P.shape[0])
    am = xp.asarray(am)
    pk = P[r, am] + P[r, (am - 1) % M] + P[r, (am + 1) % M] - 3.0 * nf
    ex = xp.sum(P, axis=-1) - M * nf
    return xp.where(ex > 0, pk / xp.where(ex > 0, ex, 1.0), 0.0)


def runs(mask, val, min_len: int):
    """Runs of True along the last axis of `mask` (B, W) of at least min_len: (row (k,), start (k,), stop (k,), sum of
    `val` over the run in float64 (k,)), all on the device of `mask`, in row-major order."""
    xp = xp_of(mask)
    B, W = mask.shape
    m = xp.zeros((B, W + 2), dtype=xp.int8)
    m[:, 1:-1] = mask.astype(xp.int8)
    d = xp.diff(m, axis=1)                                             # (B, W + 1): +1 at a start, -1 past an end
    sr, sc = xp.nonzero(d == 1)
    er, ec = xp.nonzero(d == -1)                                       # same count, paired in row-major order
    cs = xp.zeros((B, W + 1), dtype=xp.float64)
    cs[:, 1:] = xp.cumsum(xp.where(mask, val, 0).astype(xp.float64), axis=1)
    keep = (ec - sc) >= min_len
    sr, sc, ec = sr[keep], sc[keep], ec[keep]
    return sr, sc, ec, cs[sr, ec] - cs[sr, sc]


def occupied_offset(x, fs: float, max_bw: float = 500e3, n_valid=None):
    """Per row of x (R, N): the middle of the occupied band around the centre (PSD of the row, ~1 kHz bins, smoothed over
    ~8 kHz; the contiguous region around the strongest point within +-max_bw/2 that stays above half the way from the
    floor to that point; a LoRa spectrum is flat-topped, its half-power edges are its band). 0 where the strongest point is
    less than 3 dB over the floor or the region is narrower than 30 kHz. (R,) float64 on the device."""
    x2 = _rows(x)
    xp = xp_of(x2)
    R = x2.shape[0]
    nfft = 1 << max(8, int(math.ceil(math.log2(fs / 1e3))))
    n = (x2.shape[-1] // nfft) * nfft
    if n < nfft:
        return xp.zeros(R, dtype=xp.float64)
    X = fft_of(x2).fft(x2[:, :n].reshape(R, -1, nfft), axis=-1)
    P = X.real ** 2 + X.imag ** 2
    if n_valid is not None:
        nb = xp.asarray(n_valid, dtype=xp.int64) // nfft
        P = P * (xp.arange(P.shape[1])[None, :] < nb[:, None])[:, :, None]
    P = xp.fft.fftshift(P.sum(axis=1).astype(xp.float64), axes=-1)
    f = xp.asarray(np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs)))
    k_s = max(1, int(round(8e3 / (fs / nfft))))
    cs = xp.cumsum(xp.pad(P, ((0, 0), (k_s // 2 + 1, k_s - k_s // 2)), mode="edge"), axis=1)
    Ps = (cs[:, k_s:k_s + nfft] - cs[:, :nfft]) / k_s
    floor = xp.median(Ps, axis=1)
    band = xp.abs(f) <= 0.5 * max_bw
    k = xp.argmax(xp.where(band[None, :], Ps, -1.0), axis=1)
    pk = Ps[xp.arange(R), k]
    hi = Ps >= (floor + 0.5 * (pk - floor))[:, None]
    lab = xp.cumsum(~hi, axis=1)                                     # contiguous True regions share a label
    region = hi & (lab == lab[xp.arange(R), k][:, None])
    fa = xp.min(xp.where(region, f[None, :], xp.inf), axis=1)
    fb = xp.max(xp.where(region, f[None, :], -xp.inf), axis=1)
    ok = (pk >= 2.0 * floor) & ((fb - fa) >= 30e3)
    return xp.where(ok, 0.5 * (fa + fb), 0.0)


def band_profile(x, fs: float, nfft: int):
    """Cumulative short-time power of each row: (R, T + 1, nfft) float64, frequencies fftshifted, T = N // nfft, so the
    mean PSD of [t0, t1) blocks is (C[:, t1] - C[:, t0]) / (t1 - t0)."""
    x2 = _rows(x)
    xp = xp_of(x2)
    R = x2.shape[0]
    T = x2.shape[-1] // nfft
    X = fft_of(x2).fft(x2[:, :T * nfft].reshape(R, T, nfft), axis=-1)
    P = xp.fft.fftshift((X.real ** 2 + X.imag ** 2).astype(xp.float64), axes=-1)
    C = xp.zeros((R, T + 1, nfft), dtype=xp.float64)
    C[:, 1:] = xp.cumsum(P, axis=1)
    return C
