"""A strong carrier that the mains switch on and off and pull in frequency (a magnetron), in one wide cut, on NumPy or CuPy.

    T = track_rows(X, fs)          # rows X (B, N) of one length: per 70 us frame the strongest 1.5 MHz of the band: level over the floor, share of the frame's power in it, frequency
    ons = on_periods(T, b)         # the stretches of 2 to 9 ms in which that carrier stands alone
    fit = lattice(ons, T, b)       # the largest set of them that begin and end at one place in each cycle of a supply of 60 Hz +- 0.2 Hz (or in each half cycle)

The transforms run on the backend, one read brings three numbers a frame to the host.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of

FRAME_S, BIN_HZ, LINE_HZ = 70e-6, 120e3, 1.5e6
ON_DB, ALONE = 7.0, 0.55                      # the line over the noise in its own width, and its share of what the frame holds above the noise
ON_S, GAP_S = (2.0e-3, 9.0e-3), 0.35e-3       # published: at most 8 ms of a cycle (transformer), a half cycle less 1 to 2 ms (inverter)
MAINS_HZ, TOL_HZ, STEPS = 60.0, 0.2, 17
EDGE_S = 0.4e-3                               # an edge belongs to the lattice within this
CHUNK = 4096                                  # frames transformed at once


@dataclass
class Track:
    db: np.ndarray                 # (B, F) level of the strongest line over the noise in its width (dB)
    alone: np.ndarray              # (B, F) its share of the frame's power above the noise
    f: np.ndarray                  # (B, F) its frequency (Hz from the centre)
    dt: float


@dataclass
class On:
    t0: float
    t1: float
    f: np.ndarray = field(repr=False)              # frequency on a grid of 24 places from beginning to end


def track_rows(X, fs: float) -> Track:
    xp = xp_of(X)
    B, N = X.shape
    n = max(32, int(2 ** round(math.log2(fs / BIN_HZ))))
    m = max(1, int(round(FRAME_S * fs / n)))
    F = N // (n * m)
    w = xp.asarray(np.hanning(n).astype(np.float32))
    k = max(1, int(round(LINE_HZ / (fs / n)))) | 1
    keep = np.abs(np.fft.fftfreq(n)) <= 0.42                                     # clear of the cut's edges
    order = np.argsort(np.fft.fftfreq(n))
    order = order[keep[order]]
    from ._util import fft_of
    out = []
    for b in range(B):
        P = xp.empty((F, len(order)), dtype=xp.float32)
        for a in range(0, F, CHUNK):
            e = min(a + CHUNK, F)
            y = fft_of(xp).fft(X[b, a * n * m: e * n * m].reshape(-1, n) * w[None, :], axis=-1)
            p = (y.real ** 2 + y.imag ** 2).reshape(e - a, m, n).mean(axis=1)
            P[a:e] = p[:, xp.asarray(order)]
        fl = xp.sort(P[:: max(1, F // 4096)], axis=0)[min(F, 4096) // 5] * (1 + 0.85 / math.sqrt(m))      # the 20th percentile of a mean of m exponentials, to its mean
        q = P / xp.maximum(fl, 1e-30) - 1.0
        c = xp.zeros((F, len(order) + 1), dtype=xp.float32)
        c[:, 1:] = xp.cumsum(q, axis=1)
        s = c[:, k:] - c[:, :-k]
        i = xp.argmax(s, axis=1)
        top = s[xp.arange(F), i]
        out.append(xp.stack([top / k, top / xp.maximum(xp.maximum(q, 0).sum(axis=1), 1e-9), i.astype(xp.float32)]))
    h = to_host(xp.stack(out)).astype(np.float64) if out else np.zeros((0, 3, 0))
    f = np.sort(np.fft.fftfreq(n))[np.abs(np.sort(np.fft.fftfreq(n))) <= 0.42] * fs
    centre = 0.5 * (f[: len(f) - k + 1] + f[k - 1:])
    return Track(10 * np.log10(np.maximum(h[:, 0], 1e-6)), h[:, 1], centre[h[:, 2].astype(int)], n * m / fs)


def on_periods(T: Track, b: int) -> list[On]:
    on = (T.db[b] >= ON_DB) & (T.alone[b] >= ALONE)
    e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    s, t = e[0::2], e[1::2]
    if len(s) == 0:
        return []
    g = int(GAP_S / T.dt)
    j = np.flatnonzero(s[1:] - t[:-1] > g)
    s, t = np.concatenate([s[:1], s[1:][j]]), np.concatenate([t[:-1][j], t[-1:]])
    out = []
    for a, z in zip(s, t):
        d = (z - a) * T.dt
        if not ON_S[0] <= d <= ON_S[1] or on[a:z].mean() < 0.7:
            continue
        k = np.flatnonzero(on[a:z]) + a
        f = np.interp(np.linspace(a, z - 1, 24), k, T.f[b][k])
        out.append(On(a * T.dt, z * T.dt, f))
    return out


@dataclass
class Fit:
    period_s: float = 0.0
    members: list = field(default_factory=list)             # indices of the on-periods
    cycles: int = 0                                         # places of the lattice inside the recording
    log10_p: float = 0.0


def _tail(n: int, k: int, p: float) -> float:
    n = max(n, k)
    if k <= 0:
        return 0.0
    t = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k, n + 1)]
    m = max(t)
    return min(0.0, (m + math.log(sum(math.exp(x - m) for x in t))) / math.log(10))


def lattice(ons: list[On], seconds: float) -> Fit:
    """The bound: for on-periods that begin and end anywhere, one of another begins within EDGE_S of a given place of a cycle with n / cycles x 2 EDGE_S / period and ends there too with 2 EDGE_S over the
    7 ms an on-period's length may take; the binomial tail of the places filled, times every on-period as the first, every period and both kinds."""
    best = Fit()
    if len(ons) < 3:
        return best
    a, z = np.array([o.t0 for o in ons]), np.array([o.t1 for o in ons])
    for kind in (1, 2):
        for hz in np.linspace(MAINS_HZ - TOL_HZ, MAINS_HZ + TOL_HZ, STEPS):
            T = 1.0 / (hz * kind)
            cycles = int(seconds / T) + 1                   # places a member can have in the recording
            p = min(0.9, len(ons) / cycles * 2 * EDGE_S / T) * min(0.9, 2 * EDGE_S / (min(ON_S[1], T) - ON_S[0]))
            for i in range(len(ons)):
                da, dz = (a - a[i]) / T, (z - z[i]) / T
                hit = (np.abs(da - np.round(da)) * T <= EDGE_S) & (np.round(da) == np.round(dz)) & (np.abs(dz - np.round(dz)) * T <= EDGE_S)
                k = len(np.unique(np.round(da[hit])))
                if k < 3:
                    continue
                lp = min(0.0, _tail(cycles - 1, k - 1, p) + math.log10(len(ons) * STEPS * 2))
                if lp < best.log10_p or (lp == best.log10_p and k > len(best.members)):
                    best = Fit(T, np.flatnonzero(hit).tolist(), cycles, lp)
    return best


def wander(ons: list[On]) -> tuple[float, float]:
    """(Hz the carrier covers within an on-period, the median of them; how alike the on-periods' courses are: the median correlation of each with the mean of the others)."""
    F = np.array([o.f for o in ons])
    span = float(np.median(np.percentile(F, 90, axis=1) - np.percentile(F, 10, axis=1)))
    G = F - F.mean(axis=1, keepdims=True)
    r = [float((g * (G.sum(0) - g)).sum() / max(np.linalg.norm(g) * np.linalg.norm(G.sum(0) - g), 1e-9)) for g in G]
    return span, float(np.median(r))
