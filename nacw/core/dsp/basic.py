"""Signal helpers of the protocol decoders (moved unchanged from decode_waveforms.py).

Rational resampling, a channel low-pass, instantaneous frequency, burst segmentation against the quiet floor,
carrier-offset estimation and centring, hard bit slicing and DC removal of a demodulated FSK waveform.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy import signal as sps


def resample(y: np.ndarray, fs_in: float, fs_out: float, max_den: int = 4000) -> tuple[np.ndarray, float]:
    """Rational resampling; returns (y, achieved rate)."""
    if abs(fs_in - fs_out) <= 1e-9 * fs_out:
        return y, fs_in
    fr = Fraction(fs_out / fs_in).limit_denominator(max_den)
    out = sps.resample_poly(y, fr.numerator, fr.denominator)
    return out.astype(np.complex64) if np.iscomplexobj(y) else out.astype(np.float32), fs_in * fr.numerator / fr.denominator


def lowpass(y: np.ndarray, fs: float, cutoff: float, taps: int = 97) -> np.ndarray:
    """Channel filter before a frequency discriminator: the band extraction keeps the whole decimated band, so
    without it the noise bandwidth is 2-4x the signal's."""
    if cutoff >= 0.48 * fs:
        return y
    h = sps.firwin(taps, cutoff, fs=fs).astype(np.float32)
    return np.convolve(y, h, mode="same").astype(y.dtype)


def inst_freq(y: np.ndarray, fs: float) -> np.ndarray:
    """Instantaneous frequency (Hz), same length as y (first sample repeated)."""
    d = np.angle(y[1:] * np.conj(y[:-1])) * fs / (2 * np.pi)
    return np.concatenate([d[:1], d]).astype(np.float32)


def find_bursts(y: np.ndarray, fs: float, smooth_s: float, min_len_s: float, margin_db: float = 8.0, gap_s: float = 0.0) -> list[tuple[int, int]]:
    """On-segments [start, end) of a bursty signal by power envelope against the quiet floor. For a continuous
    signal (floor not separable) the whole record is one segment."""
    p = (np.abs(y) ** 2).astype(np.float32)
    w = max(1, int(round(smooth_s * fs)))
    if w > 1:
        p = np.convolve(p, np.ones(w, dtype=np.float32) / w, mode="same")
    floor = float(np.percentile(p, 10))
    thr = floor * 10 ** (margin_db / 10)
    if float(np.percentile(p, 99.9)) <= thr:      # constant envelope: nothing stands above the quiet level
        return [(0, len(y))]
    on = p > thr
    frac = float(np.mean(on))
    if frac > 0.9:                                # nearly always on
        return [(0, len(y))]
    g = int(round(gap_s * fs))          # gaps shorter than this are bridged
    segs = []
    i = 0
    n = len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and (on[j] or (g and j + g < n and on[j: j + g].any())):
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    min_len = int(min_len_s * fs)
    segs = [(a, b) for a, b in segs if b - a >= min_len]
    if not segs:                                  # fluctuating continuous emission (or bursts below min_len): search the whole record
        return [(0, len(y))]
    return segs


def carrier_offset(y: np.ndarray, fs: float, segs=None, max_frac: float = 0.45) -> float:
    """Centroid of the spectral excess over the noise floor (over the on-segments if given): the carrier offset
    of a symmetric-spectrum emission inside the extracted band (detector boxes are only bin-accurate)."""
    z = np.concatenate([y[a:b] for a, b in segs]) if segs else y
    if len(z) < 256:
        return 0.0
    nseg = min(1024, 1 << int(math.floor(math.log2(len(z) / 4))))
    f, P = sps.welch(z, fs=fs, nperseg=nseg, return_onesided=False, scaling="density")
    f = np.fft.fftshift(f)
    P = np.fft.fftshift(P)
    keep = np.abs(f) <= max_frac * fs
    f, P = f[keep], P[keep]
    ex = P - np.median(P)
    ex[ex < 0.2 * ex.max()] = 0.0
    if ex.sum() <= 0:
        return 0.0
    return float(np.sum(f * ex) / np.sum(ex))


def center(y: np.ndarray, fs: float, segs=None) -> tuple[np.ndarray, float]:
    off = carrier_offset(y, fs, segs)
    if abs(off) < 1e-3 * fs:
        return y, off
    t = np.arange(len(y)) / fs
    return (y * np.exp(-2j * np.pi * off * t)).astype(np.complex64), off


def slice_bits(f: np.ndarray, sps_: int, phase: int, start: int, n_bits: int, invert: bool = False) -> np.ndarray:
    """Hard bits from a demodulated waveform: mean over the middle half of each bit period. bit 1 = positive."""
    idx0 = start + phase
    a, b = idx0 + sps_ // 4, idx0 + sps_ - sps_ // 4
    n = min(n_bits, (len(f) - idx0) // sps_)
    if n <= 0:
        return np.zeros(0, dtype=np.uint8)
    m = f[idx0: idx0 + n * sps_].reshape(n, sps_)[:, sps_ // 4: sps_ - sps_ // 4].mean(axis=1)
    bits = (m > 0).astype(np.uint8)
    return 1 - bits if invert else bits


def remove_dc(f: np.ndarray, levels: int = 2) -> np.ndarray:
    """Centre a demodulated FSK waveform: midpoint of the outer level estimates (robust to unbalanced data)."""
    lo, hi = np.percentile(f, 8), np.percentile(f, 92)
    return f - 0.5 * (lo + hi)
