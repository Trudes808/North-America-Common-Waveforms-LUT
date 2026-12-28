"""Continuous QPSK and offset QPSK of a known symbol rate without a preamble, for many rows on NumPy or CuPy: carrier, instants and phase from the signal's own lines.

    y, sps, f0 = front(X, fs, rate, roll, reach_hz)    # two copies of the rows, each through the root of the raised cosine: at the carrier QPSK would have, and the one offset QPSK would
    I, Q, k = symbols(y, sps, offset)                  # one value a symbol on either axis, Q half a symbol later if `offset`; k: symbols a second per nominal one

QPSK to the fourth power has a line at four times the carrier, and its power one at the symbol rate. Offset QPSK squared has two, at twice the carrier plus and minus the symbol rate:
they give carrier and instants together. The carrier drifts through a pass (tens of Hz a second) and the clocks differ: phase is followed from block to block and the instants lie on
a straight line. What is left open is the phase by quarter turns and, for offset QPSK, which axis comes first: the caller tries them.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

SPS = 8
BLOCK = 360                       # symbols over which phase and instants are taken once
SEG_S = 0.02                      # segments of the search for the lines


def _root(q, df: float, rate: float, roll: float) -> np.ndarray:
    a = np.abs(q * df) / rate
    return np.sqrt(np.where(a <= 0.5 * (1 - roll), 1.0, 0.5 + 0.5 * np.cos(np.pi / roll * np.clip(a - 0.5 * (1 - roll), 0, roll))))


def _cut(F, xp, S, nf: int, K: int, w: np.ndarray, q: np.ndarray, shift):
    """(B, K) samples of the spectra S about bin `shift` of each row, weighted w at the offsets q."""
    Y = xp.zeros((S.shape[0], K), dtype=xp.complex64)
    idx = (xp.asarray(q)[None, :] + xp.asarray(shift)[:, None]) % nf
    Y[:, xp.asarray(q % K)] = xp.take_along_axis(S, idx, axis=1) * xp.asarray(w.astype(np.float32))
    return F.ifft(Y, axis=1) * (K / nf)


def front(X, fs: float, rate: float, roll: float, reach_hz: float) -> tuple:
    """((QPSK copy, offset QPSK copy) of (B, n) filtered rows, samples a symbol, (their carriers in Hz) on the host)."""
    xp = xp_of(X)
    B, N = X.shape
    F = fft_of(X)
    nf = fft_len(N + int(fs / rate * 16))
    df = fs / nf
    S = F.fft(X, nf, axis=1)
    half = 0.5 * rate * (1 + roll)
    q = np.arange(-int(half / df), int(half / df) + 1)
    w = _root(q, df, rate, roll)
    zero = np.zeros(B, np.int64)
    K = fft_len(int(math.ceil(4.4 * half / df)))
    z = _cut(F, xp, S, nf, K, w, q, zero)[:, : int(N / nf * K)]
    fz = K * df
    L = min(int(SEG_S * fz), z.shape[1])
    M = z.shape[1] // L
    z = z[:, : M * L].reshape(B, M, L)
    z = z / xp.maximum(xp.sqrt((z.real ** 2 + z.imag ** 2).mean(axis=(1, 2), keepdims=True)), 1e-30)
    m = fft_len(2 * L)
    b = fz / m
    win = xp.asarray(np.hanning(L).astype(np.float32))
    z2 = z * z
    # the pair of offset QPSK
    P = (xp.abs(F.fft(z2 * win, m, axis=2)) ** 2).sum(axis=1)
    k = np.arange(-int(2 * reach_hz / b), int(2 * reach_hz / b) + 1)
    h = rate / b
    lo, hi = (P[:, xp.asarray(np.round(k + s * h).astype(np.int64) % m)] for s in (-1, 1))
    f_o = xp.asarray(k)[xp.minimum(lo, hi).argmax(axis=1)] * b / 2
    # the fourth power's line
    P = (xp.abs(F.fft(z2 * z2 * win, m, axis=2)) ** 2).sum(axis=1)
    k = np.arange(-int(4 * reach_hz / b), int(4 * reach_hz / b) + 1)
    f_q = xp.asarray(k)[P[:, xp.asarray(k % m)].argmax(axis=1)] * b / 4
    K = fft_len(int(math.ceil(SPS * rate / df)))
    out, f0 = [], []
    for f in (f_q, f_o):
        s = xp.round(f / df).astype(xp.int64)
        out.append(_cut(F, xp, S, nf, K, w, q, s)[:, : int(N / nf * K)])
        f0.append(to_host(s) * df)
    return tuple(out), K * df / rate, tuple(f0)


def elsewhere(y, sps: float, rate: float, offset: bool):
    """(B,) the strongest line of the symbol clock at any other rate from 0.6 to 1.4 times `rate`, over the one at `rate` (powers): well below 1 for a signal of that rate. Rows of another
    rate agree with this one for some symbols at a time, which is enough for a test on short runs of symbols."""
    xp = xp_of(y)
    F = fft_of(y)
    fs = sps * rate
    L = min(int(SEG_S * fs), y.shape[1])
    M = y.shape[1] // L
    z = y[:, : M * L].reshape(y.shape[0], M, L)
    z = z * z if offset else z.real ** 2 + z.imag ** 2
    m = fft_len(2 * L)
    P = (xp.abs(F.fft((z - z.mean(axis=2, keepdims=True)) * xp.asarray(np.hanning(L).astype(np.float32)), m, axis=2)) ** 2).sum(axis=1)
    b = fs / m
    k = np.arange(int(0.6 * rate / b), int(1.4 * rate / b))
    up, down = P[:, xp.asarray(k)], P[:, xp.asarray(m - k)]
    line = xp.minimum(up, down) if offset else up
    own = np.abs(k * b - rate) <= 2.5 * fs / L                          # the window's lobe, and what is left of the carrier
    return line[:, xp.asarray(~own)].max(axis=1) / xp.maximum(line[:, xp.asarray(own)].max(axis=1), 1e-30)


def _at(y, at):
    xp = xp_of(y)
    at = xp.clip(at, 0, y.shape[1] - 2.001)
    i = xp.floor(at).astype(xp.int64)
    r = (at - i).astype(xp.float32)
    return xp.take_along_axis(y, i, axis=1) * (1 - r) + xp.take_along_axis(y, i + 1, axis=1) * r


def _blocks(x, L: int):
    """Sums of x (B, n) over blocks of L (the whole row where it is shorter)."""
    M = max(x.shape[1] // L, 1)
    return x[:, : M * L].reshape(x.shape[0], M, -1).sum(axis=2)


def symbols(y, sps: float, offset: bool) -> tuple:
    """((B, n) in phase, (B, n) in quadrature, (B,) symbol rate over the nominal one) of filtered rows at their carrier."""
    xp = xp_of(y)
    B, N = y.shape
    L = int(round(BLOCK * sps))
    turn = xp.exp(xp.asarray(-2j * np.pi / sps * np.arange(N), dtype=xp.complex64))
    if offset:
        s = y * y
        c = _blocks(s * turn, L) * xp.conj(_blocks(s * xp.conj(turn), L))
        h = 2
    else:
        c, h = _blocks((y.real ** 2 + y.imag ** 2) * turn, L), 1
    M = c.shape[1]
    slope = xp.zeros(B)
    if M > 3:                                                                    # pairs of blocks, two apart; then what is left over the whole row
        g = c[:, :-3] + c[:, 1:-2]
        slope = xp.angle((xp.conj(g) * (c[:, 2:-1] + c[:, 3:])).sum(axis=1)) / 2
    m = xp.asarray(np.arange(M) - 0.5 * (M - 1))[None, :]
    if M > 15:
        t = c * xp.exp(-1j * slope[:, None] * m)
        a = M // 3
        slope = slope + xp.angle(t[:, -a:].sum(axis=1) * xp.conj(t[:, :a].sum(axis=1))) / (M - a)
    ph = xp.angle((c * xp.exp(-1j * slope[:, None] * m)).sum(axis=1))             # at the middle
    n = int(N / sps) - 3
    k = xp.arange(n)[None, :]
    mid = 0.5 * M * L / sps if N >= L else 0.5 * N / sps
    at = (k - (ph[:, None] + slope[:, None] * (k - mid) / BLOCK) / (2 * np.pi * h) + 1) * sps
    a = _at(y, at)
    b = _at(y, at + 0.5 * sps) if offset else a
    if offset:
        v, p = _blocks(a * a - b * b, BLOCK), 2
    else:
        u = a / xp.maximum(xp.abs(a), 1e-30)
        u = u * u
        v, p = _blocks(-(u * u), BLOCK), 4
    th = np.angle(to_host(v))
    if th.shape[1] > 1:                                                          # the phase's steps change little from one to the next
        d = np.unwrap(np.diff(th, axis=1), axis=1)
        d -= 2 * np.pi * np.round(np.median(d, axis=1, keepdims=True) / (2 * np.pi))      # and are small: the carrier was found
        th = th[:, :1] + np.concatenate([np.zeros((B, 1)), np.cumsum(d, axis=1)], axis=1)
    x = (np.arange(n) - 0.5 * (BLOCK - 1)) / BLOCK                               # in blocks, straight lines between their middles, carried on at the ends
    i = np.clip(np.floor(x).astype(np.int64), 0, max(th.shape[1] - 2, 0))
    f = np.clip(x - i, -0.5, 1.5)
    nx = np.minimum(i + 1, th.shape[1] - 1)
    ph = xp.asarray((th[:, i] * (1 - f) + th[:, nx] * f) / p)
    r = xp.exp(-1j * ph).astype(xp.complex64)
    return (a * r).real, (b * r).imag, 1.0 / (1.0 - slope / (2 * np.pi * h * BLOCK))


__all__ = ["BLOCK", "SPS", "elsewhere", "front", "symbols"]
