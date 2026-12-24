"""Bursts of differential 8-PSK that begin with a known word (VDL Mode 2: 10,500 symbols/s, 16-symbol unique word), for many rows on NumPy or CuPy.

    y, fs = symbols_front(X, fs, rate, half_hz)            # rows cut to the channel, SPS samples a symbol
    hits = find_word(y, changes, rate, fs)                 # the word at every sample and carrier offset, its strongest places
    s = burst_phase(y, hits, n)                            # phase changes of n symbols behind the word, in units of 45 degrees (host)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

SPS = 8
FINE = 64                         # carrier offsets are tried 1 / FINE of the symbol rate apart
MAX_HITS = 256                    # per row, the strongest


def symbols_front(X, fs: float, rate: float, half_hz: float, roll_hz: float, root: float | None = None) -> tuple[object, float]:
    """(B, N) rows low-passed (flat to half_hz, a raised-cosine fall over roll_hz) and resampled to about SPS samples a symbol. `root`: the root of the raised cosine
    of that roll-off instead."""
    xp = xp_of(X)
    N = X.shape[1]
    F = fft_of(X)
    nf = fft_len(N + int(fs / rate * 16))
    df = fs / nf
    K = fft_len(int(math.ceil(SPS * rate / df)))
    q = np.arange(-min(int((half_hz + roll_hz) / df), K // 2 - 1, nf // 2 - 1), min(int((half_hz + roll_hz) / df), K // 2 - 1, nf // 2 - 1) + 1)
    w = 0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(q * df) - half_hz) / roll_hz, 0, 1))
    if root:
        a = np.abs(q * df) / rate
        w = np.sqrt(np.where(a < 0.5 * (1 - root), 1.0, np.where(a < 0.5 * (1 + root), 0.5 + 0.5 * np.cos(np.pi / root * (a - 0.5 * (1 - root))), 0.0)))
    S = F.fft(X, nf, axis=1)
    Y = xp.zeros((X.shape[0], K), dtype=xp.complex64)
    Y[:, xp.asarray(q % K)] = S[:, xp.asarray(q % nf)] * xp.asarray(w.astype(np.float32))
    return F.ifft(Y, axis=1)[:, : int(N / nf * K)] * (K / nf), K * df


@dataclass
class Hits:
    row: np.ndarray
    at: np.ndarray                # sample of the word's first symbol
    rho2: np.ndarray              # share of the 16 symbols' energy the word explains
    turn: np.ndarray              # carrier offset, radians a symbol
    windows: np.ndarray           # (B,) samples x offsets searched


def find_word(y, changes: np.ndarray, fs: float, rate: float, reach_hz: float, rho2_min: float) -> Hits:
    xp = xp_of(y)
    B, N = y.shape
    n = len(changes)
    sps = fs / rate
    at = np.round(np.arange(n) * sps).astype(np.int64)
    u = np.exp(-0.25j * np.pi * np.cumsum(changes))
    L = N - int(at[-1]) - 1
    offs = np.arange(-int(math.ceil(reach_hz / rate * FINE)), int(math.ceil(reach_hz / rate * FINE)) + 1) * 2 * np.pi / FINE
    windows = np.full(B, float(max(L, 0)) * len(offs))
    empty = Hits(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0), windows)
    if L < 1:
        return empty
    e = xp.zeros((B, L), dtype=xp.float32)
    for a in at:
        s = y[:, a: a + L]
        e += s.real ** 2 + s.imag ** 2
    e = xp.maximum(e, 1e-9 * xp.maximum(e.max(axis=1, keepdims=True), 1e-30))
    best = xp.zeros((B, L), dtype=xp.float32)
    which = xp.zeros((B, L), dtype=xp.int16)
    for k, w in enumerate(offs):
        c = xp.zeros((B, L), dtype=xp.complex64)
        for i, a in enumerate(at):
            c += y[:, a: a + L] * np.complex64(u[i] * np.exp(-1j * w * i))
        r = (c.real ** 2 + c.imag ** 2) / (n * e)
        m = r > best
        best = xp.where(m, r, best)
        which = xp.where(m, k, which).astype(xp.int16)
    b_i, p_i = xp.nonzero(best > rho2_min)
    if not int(b_i.shape[0]):
        return empty
    b_h, p_h, r_h, w_h, e_h = (to_host(v) for v in (b_i, p_i, best[b_i, p_i], which[b_i, p_i], e[b_i, p_i]))
    keep: list = []
    taken: dict = {}
    for q in np.lexsort((-r_h, b_h)):
        b, s = int(b_h[q]), int(p_h[q])
        got = taken.setdefault(b, [])
        if len(got) < MAX_HITS and all(abs(s - o) > 0.75 * n * sps for o in got):
            got.append(s)
            keep.append((b, s, float(r_h[q]), float(offs[w_h[q]])))
    keep.sort()
    k = np.array(keep)
    return Hits(k[:, 0].astype(np.int64), k[:, 1].astype(np.int64), k[:, 2], k[:, 3], windows)


def fine_turn(y, h: Hits, changes: np.ndarray, sps: float) -> np.ndarray:
    """The carrier offset (radians a symbol) of every hit from the phases of its word: the slope of their straight line."""
    if not len(h.row):
        return np.zeros(0)
    n = len(changes)
    s = samples(y, h.row, h.at, n, sps) * np.exp(-0.25j * np.pi * np.cumsum(changes))[None, :] * np.exp(-1j * h.turn[:, None] * np.arange(n)[None, :])
    ph = np.angle(s * np.conj(s.sum(axis=1))[:, None])
    x = np.arange(n) - (n - 1) / 2
    return h.turn + (ph * x[None, :]).sum(axis=1) / (x ** 2).sum()


def samples(y, row, at, n: int, sps: float) -> np.ndarray:
    """(H, n) samples a symbol apart from `at` on (zero past the end), one transfer."""
    xp = xp_of(y)
    N = y.shape[1]
    pos = at[:, None] + np.round(np.arange(n) * sps).astype(np.int64)[None, :]
    v = y[xp.asarray(np.asarray(row))[:, None], xp.asarray(np.minimum(pos, N - 1))]
    return np.where(pos < N, to_host(v), 0).astype(np.complex128)
