"""Frequency-shift keying found by a known word, many rows at once on NumPy or CuPy: AIS (9600 bit/s GMSK), D-STAR (4800 bit/s GMSK), System Fusion (4800 sym/s, four levels).

    b = symbols(X, fs, baud, half_hz)             # X (B, N) -> Symbols: the filtered discriminator at about SPS samples a symbol
    h = find(b, levels, rho_min, gap)             # where the word lies: row, sample, Hz per unit level, carrier offset, correlation
    v = read(b, h.row, h.sample, h.dc, h.unit, first, n)      # (H, n) soft symbols in units of the word's levels

No burst detection: the word is fitted at every sample, level = unit x word + dc by least squares, so that a burst of one slot is found with its own carrier offset and
deviation wherever it lies. Everything a row gives comes from its own samples: transforms have the length of the rows, which the caller groups by length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

SPS = 8


@dataclass
class Symbols:
    f: object                         # (B, K) float32 Hz: the value of the symbol whose middle lies at each sample
    fs: float
    baud: float
    power: object                     # (B, K) float32 |y|^2 in the channel

    @property
    def sps(self) -> float:
        return self.fs / self.baud


@dataclass
class Hits:
    row: np.ndarray
    sample: np.ndarray                # middle of the word's first symbol
    unit: np.ndarray                  # Hz of level +1
    dc: np.ndarray                    # Hz
    rho: np.ndarray
    places: float                     # samples searched per row

    def __len__(self) -> int:
        return len(self.row)


def _response(pulse: str, u: np.ndarray) -> np.ndarray:
    """The symbol filter behind the discriminator; u = frequency over symbol rate."""
    if pulse == "mean":                                               # the mean over one symbol
        return np.sinc(u)
    a = 0.2                                                           # root raised cosine
    return np.where(u <= (1 - a) / 2, 1.0, np.where(u >= (1 + a) / 2, 0.0, np.cos(np.pi / (4 * a) * (2 * u - (1 - a)))))


def symbols(X, fs: float, baud: float, half_hz: float, pulse: str = "mean") -> Symbols:
    xp = xp_of(X)
    B, N = X.shape
    F = fft_of(X)
    Nf = fft_len(N)
    df = fs / Nf
    K = fft_len(int(math.ceil(SPS * baud / df)))
    fy = K * df
    k = np.arange(-(K // 2), K - K // 2)
    k = k[np.abs(k * df) <= 1.1 * half_hz]
    h = np.clip((1.1 * half_hz - np.abs(k * df)) / (0.2 * half_hz), 0, 1).astype(np.float32)
    S = F.fft(X, Nf, axis=1)
    Y = xp.zeros((B, K), dtype=xp.complex64)
    Y[:, xp.asarray(k % K)] = S[:, xp.asarray(k % Nf)] * xp.asarray(h)
    del S
    n = int(N / Nf * K)
    y = F.ifft(Y, axis=1)[:, :n] * np.float32(K / Nf)
    z = y[:, 1:] * xp.conj(y[:, :-1])
    d = xp.arctan2(z.imag, z.real).astype(xp.float32) * np.float32(fy / (2 * np.pi))
    nf = fft_len(n + 8 * SPS, real=True)
    D = F.rfft(d, nf, axis=1)
    f = np.arange(D.shape[1]) * fy / nf
    # d[i] lies between samples i and i + 1: half a sample back
    H = (_response(pulse, f / baud) * np.exp(-1j * np.pi * f / fy)).astype(np.complex64)
    g = F.irfft(D * xp.asarray(H), nf, axis=1)[:, :n].astype(xp.float32)
    return Symbols(g, fy, baud, (y.real ** 2 + y.imag ** 2).astype(xp.float32))


def find(b: Symbols, levels, rho_min: float, gap: float, unit_hz: tuple[float, float], sign: int = 1, limit: int = 4096) -> Hits:
    """Every place where the word (levels, one a symbol) explains more than rho_min^2 of the variance of the samples there, with unit_hz[0] <= unit <= unit_hz[1] (sign 1;
    sign 0: or its negative); the best within `gap` symbols."""
    xp = xp_of(b.f)
    w = np.asarray(levels, dtype=np.float64)
    m = len(w)
    at = np.round(np.arange(m) * b.sps).astype(np.int64)
    B, K = b.f.shape
    L = K - int(at[-1])
    none = Hits(*(np.zeros(0, np.int64) for _ in range(2)), *(np.zeros(0) for _ in range(3)), float(max(L, 0)))
    if L < 1 or not B:
        return none
    w0 = w - w.mean()
    c, s1, s2 = (xp.zeros((B, L), dtype=xp.float32) for _ in range(3))
    for j, p in enumerate(at):
        v = b.f[:, p: p + L]
        c += v * np.float32(w0[j])
        s1 += v
        s2 += v * v
    var = xp.maximum(s2 - s1 * s1 / m, 1e-3)
    ww = float((w0 ** 2).sum())
    unit = c / np.float32(ww)
    ok = (c * c > np.float32(rho_min ** 2 * ww) * var)
    ok &= ((unit >= unit_hz[0]) & (unit <= unit_hz[1])) if sign else ((xp.abs(unit) >= unit_hz[0]) & (xp.abs(unit) <= unit_hz[1]))
    r, p = xp.nonzero(ok)
    if not int(r.shape[0]):
        return none
    u, dc, q = to_host(xp.stack([unit[r, p], s1[r, p] / m, xp.abs(c[r, p]) / xp.sqrt(ww * var[r, p])])).astype(np.float64)
    r, p = to_host(r).astype(np.int64), to_host(p).astype(np.int64)
    dc = dc - u * w.mean()
    keep: list[int] = []
    last: dict[int, list[int]] = {}
    for i in np.lexsort((p, -np.round(q, 5), r)):
        got = last.setdefault(int(r[i]), [])
        if len(got) < limit and all(abs(p[i] - o) > gap * b.sps for o in got):
            got.append(int(p[i]))
            keep.append(int(i))
    k = np.array(sorted(keep, key=lambda i: (r[i], p[i])), dtype=np.int64)
    return Hits(r[k], p[k], u[k], dc[k], q[k], float(L))


def read(b: Symbols, row, sample, dc, unit, first: int, n: int):
    """(H, n) float32: (value - dc) / unit of the symbols first .. first + n - 1 counted from the word's first; NaN outside the row."""
    xp = xp_of(b.f)
    at = np.asarray(sample)[:, None] + np.round(np.arange(first, first + n) * b.sps).astype(np.int64)[None, :]
    ok = (at >= 0) & (at < b.f.shape[1])
    v = b.f[xp.asarray(np.asarray(row))[:, None], xp.asarray(np.clip(at, 0, b.f.shape[1] - 1))]
    v = (v - xp.asarray(np.asarray(dc, dtype=np.float32))[:, None]) / xp.asarray(np.asarray(unit, dtype=np.float32))[:, None]
    return xp.where(xp.asarray(ok), v, np.float32(np.nan))
