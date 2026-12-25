"""Fast FSK (MSK at audio rate) with differentially chosen tones, read coherently from the audio of narrowband FM channels, many rows at once on NumPy or CuPy.

A bit equal to the one before is one cycle of the lower tone, a changed bit one and a half of the higher (MDC1200: 1200 and 1800 Hz at 1200 bit/s). The phase about the middle
of the tones then turns by -90 or +90 degrees a bit, and times (+j)^k it is 0 or 180 degrees: the bit itself, up to a sign and one common phase that a sync word gives. No
bit error is carried on, as it would be by comparing the tones bit by bit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of
from .nbfm import NbfmRows

SPB = 8                               # samples a bit, about
RHO_MIN = 0.55                        # correlation of a sync word with the samples there: 1 without noise


@dataclass
class Baseband:
    y: object                         # (S, K) complex64, matched filter output about the middle of the tones
    fs: float
    baud: float


def baseband(a: NbfmRows, centre_hz: float, baud: float) -> Baseband:
    """The audio of every stretch about centre_hz behind the matched filter of MSK (a half cosine over two bits)."""
    xp = xp_of(a.audio)
    S, M = a.audio.shape
    if not S:
        return Baseband(xp.zeros((0, 0), dtype=xp.complex64), SPB * baud, baud)
    F = fft_of(a.audio)
    nf = fft_len(M, real=True)
    X = F.rfft(a.audio, nf, axis=1)
    df = a.fa / nf
    K = fft_len(int(math.ceil(SPB * baud / df)))
    k0 = int(round(centre_hz / df))
    q = np.arange(-int(1.4 * baud / df), int(1.4 * baud / df) + 1)
    q = q[(q + k0 > 0) & (q + k0 < X.shape[1])]
    T, w, w0 = 1 / baud, 2 * np.pi * q * df, 2 * np.pi * baud / 4
    d = w0 ** 2 - w ** 2
    far = np.abs(d) > 1e-3 * w0 ** 2
    H = np.where(far, 2 * w0 * np.cos(w * T) / np.where(far, d, 1.0), T) / T
    Y = xp.zeros((S, K), dtype=xp.complex64)
    Y[:, xp.asarray(q % K)] = X[:, xp.asarray(q + k0)] * xp.asarray(H.astype(np.float32))
    y = F.ifft(Y, axis=1) * np.float32(2 * K / nf)
    fs = K * df
    y = y * xp.exp(-2j * np.pi * (centre_hz - k0 * df) / fs * xp.arange(K))[None, :].astype(xp.complex64)
    return Baseband(y[:, : int(M / nf * K)], fs, baud)


def find_sync(b: Baseband, word: np.ndarray, t0: np.ndarray, t1: np.ndarray, gap_bits: float, limit: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(stretch, sample, phase, places searched per stretch) where the bits `word` correlate with more than RHO_MIN, at every sample of [t0, t1) of every stretch; the
    strongest within gap_bits."""
    xp = xp_of(b.y)
    S = b.y.shape[0]
    spb = b.fs / b.baud
    m = len(word)
    at = np.round(np.arange(m) * spb).astype(np.int64)
    places = np.maximum((np.asarray(t1) - np.asarray(t0)) * b.fs - at[-1], 0.0)
    L = b.y.shape[1] - int(at[-1]) if S else 0
    if L < 1:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), places
    turn = np.exp(0.5j * np.pi * np.arange(m)) * (2.0 * np.asarray(word, dtype=float) - 1)
    c, e = xp.zeros((S, L), dtype=xp.complex64), xp.zeros((S, L), dtype=xp.float32)
    for k, p in enumerate(at):
        v = b.y[:, p: p + L]
        c += v * np.complex64(turn[k])
        e += v.real ** 2 + v.imag ** 2
    e = xp.maximum(e, 1e-6 * e.max() + 1e-30)
    rho = xp.abs(c) / xp.sqrt(m * e)
    s, p = xp.nonzero(rho > RHO_MIN)
    if not int(s.shape[0]):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), places
    r, ph = to_host(rho[s, p]), to_host(xp.angle(c[s, p]))
    s, p = to_host(s).astype(np.int64), to_host(p).astype(np.int64)
    inside = (p >= np.asarray(t0)[s] * b.fs - spb) & (p + at[-1] <= np.asarray(t1)[s] * b.fs + spb)
    s, p, r, ph = s[inside], p[inside], r[inside], ph[inside]
    keep: list[int] = []
    last: dict[int, list[int]] = {}
    for i in np.lexsort((-r, s)):
        if all(abs(p[i] - o) > gap_bits * spb for o in last.setdefault(int(s[i]), [])):
            last[int(s[i])].append(int(p[i]))
            keep.append(int(i))
        if len(keep) >= limit:
            break
    k = np.array(sorted(keep, key=lambda i: (s[i], p[i])), dtype=np.int64)
    return s[k], p[k], ph[k], places


def read_bits(b: Baseband, stretch, sample, phase, first: int, n: int):
    """(H, n) float32 soft bits (> 0 for a 1, in units of the row's mean) from bit `first` relative to the sync's first bit, 0 outside the row."""
    xp = xp_of(b.y)
    spb = b.fs / b.baud
    k = np.arange(first, first + n)
    at = np.asarray(sample)[:, None] + np.round(k * spb).astype(np.int64)[None, :]
    ok = (at >= 0) & (at < b.y.shape[1])
    v = b.y[xp.asarray(np.asarray(stretch))[:, None], xp.asarray(np.clip(at, 0, b.y.shape[1] - 1))]
    v = (v * xp.asarray(np.exp(0.5j * np.pi * k)[None, :] * np.exp(-1j * np.asarray(phase))[:, None]).astype(xp.complex64)).real
    v = xp.where(xp.asarray(ok), v, 0)
    return (v / xp.maximum(xp.abs(v).mean(axis=1, keepdims=True), 1e-20)).astype(xp.float32)
