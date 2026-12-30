"""Bursts of QPSK that begin with an unmodulated lead-in and a word of known symbols, at an unknown carrier within a channel's width (Iridium: 16 and 12 symbols at
25,000 symbols/s), for many rows on NumPy or CuPy.

    y, fy = front(X, fs, rate, half_hz, roll_hz)                  # rows low-passed, about SPS samples a symbol
    c = find(y, fy, rate, known, rolloff, reach_hz, apart)        # places where lead-in and word fit, over all carriers within reach
    s = symbols(y, fy, rate, c, known, rolloff, before, after)    # their symbols behind the root filter, carrier and timing settled on the known ones (host arrays)

`known`: the symbols of lead-in and word. The search is coherent over them: at every half symbol the product with the shaped word is taken to a spectrum, whose lines are the carriers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

SPS = 4
NFFT = 256                        # lines of the coherent search: rate x SPS / NFFT apart (391 Hz at 25,000 symbols/s; 28 symbols resolve 893 Hz)
UP = 4                            # timing is settled to 1 / (SPS UP) of a symbol
MAX_HITS = 256                    # per row, the strongest
COARSE = 0.3                      # share of the energy of a window, in the band about the carrier tried, that the shaped word explains
BANDS = 5                         # ... of which there are this many: a stronger burst on the next channel is not in it
CHUNK_BYTES = 64 << 20


def root_pulse(t: np.ndarray, a: float) -> np.ndarray:
    """The root raised-cosine pulse of roll-off a, unit energy, t in symbols."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    z, q = np.abs(t) < 1e-8, np.abs(np.abs(4 * a * t) - 1) < 1e-7
    out[z] = 1 - a + 4 * a / np.pi
    out[q] = a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / 4 / a) + (1 - 2 / np.pi) * np.cos(np.pi / 4 / a))
    r = ~(z | q)
    u = t[r]
    out[r] = (np.sin(np.pi * u * (1 - a)) + 4 * a * u * np.cos(np.pi * u * (1 + a))) / (np.pi * u * (1 - (4 * a * u) ** 2))
    return out


def front(X, fs: float, rate: float, half_hz: float, roll_hz: float) -> tuple[object, float]:
    """(B, N) rows low-passed (flat to half_hz, a raised-cosine fall over roll_hz) at about SPS samples a symbol."""
    xp, F = xp_of(X), fft_of(X)
    N = X.shape[1]
    nf = fft_len(N + int(fs / rate * 16))
    df = fs / nf
    K = fft_len(int(math.ceil(SPS * rate / df)))
    m = min(int((half_hz + roll_hz) / df), K // 2 - 1, nf // 2 - 1)
    q = np.arange(-m, m + 1)
    w = 0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(q * df) - half_hz) / roll_hz, 0, 1))
    S = F.fft(X, nf, axis=1)
    Y = xp.zeros((X.shape[0], K), dtype=xp.complex64)
    Y[:, xp.asarray(q % K)] = S[:, xp.asarray(q % nf)] * xp.asarray(w.astype(np.float32))
    return F.ifft(Y, axis=1)[:, : int(N / nf * K)] * (K / nf), K * df


@dataclass
class Places:
    row: np.ndarray
    at: np.ndarray                # sample of y at the first known symbol
    f_hz: np.ndarray              # carrier, to a line
    windows: np.ndarray           # (B,) samples x carriers searched


def find(y, fy: float, rate: float, known: np.ndarray, rolloff: float, reach_hz: float, apart: int) -> Places:
    """The strongest places, `apart` symbols from one another at least (a longer lead-in fits its first part too, less well)."""
    xp, F = xp_of(y), fft_of(y)
    B, N = y.shape
    sps, n = fy / rate, len(known)
    M = int(round(n * sps))
    t = (np.arange(M) - 0.5 * sps)[:, None] / sps - np.arange(n)[None, :]
    w = (root_pulse(t, rolloff) @ known).astype(np.complex64)
    w /= np.sqrt(np.sum(np.abs(w) ** 2))
    nb = int(math.ceil(reach_hz / (fy / NFFT)))
    lines = np.arange(-nb, nb + 1)
    P = max((N - M) // 2 + 1, 0) if N >= M else 0
    windows = np.full(B, float(2 * P) * len(lines))
    none = Places(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), windows)
    if not P:
        return none
    at = xp.arange(P) * 2
    edges = np.linspace(-reach_hz, reach_hz, BANDS + 1)
    half = 0.5 * (edges[1] - edges[0]) + 0.5 * (1 + rolloff) * rate
    nf = fft_len(N + M)
    fr = np.fft.fftfreq(nf, 1 / fy)
    S = F.fft(y, nf, axis=1)
    e = xp.empty((B, P, BANDS), dtype=xp.float32)
    for g in range(BANDS):
        m = np.clip(1 + (half - np.abs(fr - 0.5 * (edges[g] + edges[g + 1]))) / (0.1 * rate), 0, 1).astype(np.float32)
        v = F.ifft(S * xp.asarray(m), axis=1)[:, :N]
        c = xp.concatenate([xp.zeros((B, 1), dtype=xp.float64), xp.cumsum((v.real ** 2 + v.imag ** 2).astype(xp.float64), axis=1)], axis=1)
        e[..., g] = c[:, at + M] - c[:, at]
    e = 1 / xp.maximum(e, 1e-9 * xp.maximum(e.max(axis=(1, 2), keepdims=True), 1e-30))
    band = xp.asarray(np.clip(np.searchsorted(edges, lines * fy / NFFT, side="right") - 1, 0, BANDS - 1))
    cw, idx, sel = xp.asarray(np.conj(w)), xp.arange(M)[None, :], xp.asarray(lines % NFFT)
    step = max(1, CHUNK_BYTES // (8 * NFFT * B))
    best, which = xp.empty((B, P), dtype=xp.float32), xp.empty((B, P), dtype=xp.int16)
    for p in range(0, P, step):
        z = F.fft(y[:, at[p: p + step, None] + idx] * cw, NFFT, axis=-1)[..., sel]
        z = (z.real ** 2 + z.imag ** 2) * e[:, p: p + step][..., band]
        k = z.argmax(axis=-1)
        which[:, p: p + step] = k
        best[:, p: p + step] = xp.take_along_axis(z, k[..., None], axis=-1)[..., 0]
    b, p = xp.nonzero(best > COARSE)
    if not int(b.shape[0]):
        return none
    b_h, p_h, r_h, w_h = (to_host(v) for v in (b, p, best[b, p], which[b, p]))
    keep, taken, gap = [], {}, apart * sps / 2
    for q in np.lexsort((-r_h, b_h)):
        i, s = int(b_h[q]), int(p_h[q])
        got = taken.setdefault(i, [])
        if len(got) < MAX_HITS and all(abs(s - o) > gap for o in got):
            got.append(s)
            keep.append((i, 2 * s, float(lines[w_h[q]]) * fy / NFFT))
    keep.sort()
    k = np.array(keep)
    return Places(k[:, 0].astype(np.int64), k[:, 1].astype(np.int64) + int(round(0.5 * sps)), k[:, 2], windows)


@dataclass
class Symbols:
    s: np.ndarray                 # (H, before + n + after) symbols, unit root filter; zero outside the row
    inside: np.ndarray            # which of them the row holds
    rho2: np.ndarray              # share of the known symbols' energy the word explains
    f_hz: np.ndarray              # carrier
    t0: np.ndarray                # s of the first known symbol in the row
    fine: object = None           # what clock() reads


def symbols(y, fy: float, rate: float, c: Places, known: np.ndarray, rolloff: float, before: int, after: int) -> Symbols:
    xp, F = xp_of(y), fft_of(y)
    B, N = y.shape
    sps, n, H = fy / rate, len(known), len(c.row)
    pad = int(round(10 * sps))
    lead, total = int(math.ceil(before * sps)) + pad, int(math.ceil((before + n + after) * sps)) + 2 * pad
    L = fft_len(total)
    pos = c.at[:, None] - lead + np.arange(L)[None, :]
    ok = (pos >= 0) & (pos < N)
    x = y[xp.asarray(c.row)[:, None], xp.asarray(np.clip(pos, 0, N - 1))] * xp.asarray(ok)
    x = x * xp.exp(-2j * np.pi * xp.asarray(c.f_hz)[:, None] * xp.arange(L)[None, :] / fy)
    g = np.abs(np.fft.fftfreq(L, 1 / fy)) / rate
    h = np.sqrt(np.where(g < 0.5 * (1 - rolloff), 1.0, np.where(g < 0.5 * (1 + rolloff), 0.5 + 0.5 * np.cos(np.pi / rolloff * (g - 0.5 * (1 - rolloff))), 0.0)))
    S = F.fft(x, axis=1) * xp.asarray(h)
    Z = xp.zeros((H, L * UP), dtype=S.dtype)
    m = L // 2
    Z[:, :m], Z[:, -m:] = S[:, :m], S[:, -m:]
    z = F.ifft(Z, axis=1) * UP                                                       # (H, L UP): sps UP samples a symbol
    q = sps * UP
    tau = np.arange(-int(0.75 * q), int(0.75 * q) + 1)
    at = np.round(lead * UP + np.arange(n) * q).astype(np.int64)
    v = to_host(z[:, xp.asarray(at[:, None] + tau[None, :])]) * np.conj(known)[None, :, None]      # (H, n, T)
    i = np.arange(n) - (n - 1) / 2
    turn = np.zeros(H)
    for _ in range(3):
        r = v * np.exp(-1j * turn[:, None] * i[None, :])[:, :, None]
        rho2 = np.abs(r.sum(axis=1)) ** 2 / (n * np.maximum((np.abs(r) ** 2).sum(axis=1), 1e-30))
        k = rho2.argmax(axis=1)
        w = r[np.arange(H), :, k]
        a, b = w[:, : n // 2].sum(axis=1), w[:, n - n // 2:].sum(axis=1)                          # two halves of the word: their phases differ by the turn left
        turn = turn + np.angle(b * np.conj(a)) / (n - n // 2)
    f = c.f_hz + turn * rate / (2 * np.pi)
    e = np.arange(-before, n + after)
    where = lead * UP + tau[k][:, None] + np.round(e[None, :] * q).astype(np.int64)
    s = to_host(z[xp.arange(H)[:, None], xp.asarray(np.clip(where, 0, L * UP - 1))]) * np.exp(-1j * turn[:, None] * (e - (n - 1) / 2)[None, :])
    t0 = (c.at + tau[k] / UP) / fy
    inside = (t0[:, None] + e[None, :] / rate >= 0) & (t0[:, None] + e[None, :] / rate <= (N - 1) / fy)
    return Symbols(np.where(inside, s, 0), inside, rho2.max(axis=1), f, t0, (z, where, q))


def clock(s: Symbols, first: np.ndarray, count: np.ndarray, rate: float) -> np.ndarray:
    """(H,) symbol rate over `count` symbols from `first` on: the phase of the clock's line in the squared envelope, second half against first."""
    z, where, q = s.fine
    xp = xp_of(z)
    out = np.zeros(len(s.t0))
    for i in range(len(out)):
        half = int(count[i]) // 2
        a = int(where[i, first[i]])
        m = int(half * q)
        e = to_host(xp.abs(z[i, a: a + 2 * m]) ** 2)
        if half < 16 or len(e) < 2 * m:
            out[i] = np.nan
            continue
        line = e * np.exp(-2j * np.pi * np.arange(2 * m) / q)
        d = np.angle(line[m:].sum() * np.conj(line[:m].sum()))
        out[i] = rate * (1 + d / (2 * np.pi * half))
    return out
