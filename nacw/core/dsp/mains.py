"""A strong carrier that the mains switch on and off and pull in frequency (a magnetron), in one wide cut, on NumPy or CuPy.

    T = track_rows(X, fs)          # rows X (B, N) of one length: per 70 us frame the strongest 1.5 MHz of the band: level over the floor, its share of the 7.5 MHz around it, frequency
    ons = on_periods(T, b)         # the stretches of 2 to 9 ms in which one such carrier goes on without a jump, packets of others across it left out
    fit = lattice(ons, T, b)       # the largest set of them that begin and end at one place in each cycle of a supply of 60 Hz +- 0.2 Hz (or in each half cycle)

The transforms run on the backend, one read brings three numbers a frame to the host.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of

FRAME_S, BIN_HZ, LINE_HZ = 70e-6, 120e3, 1.5e6
ON_DB, ALONE = 7.0, 0.55                      # the line over the noise in its own width, and its share of what stands above the noise around it
AROUND = 5                                    # ... of so many times its own width around it
ON_S, GAP_S, SLEW_HZ = (2.0e-3, 9.0e-3), 0.8e-3, 0.7e6       # a carrier goes on across a gap, and moves this much from frame to frame at most; published: at most 8 ms of a cycle (transformer), a half cycle less 1 to 2 ms (inverter)
MAINS_HZ, TOL_HZ, STEPS = 60.0, 0.2, 17
EDGE_S = 0.4e-3                               # an edge belongs to the lattice within this
CHUNK = 4096                                  # frames transformed at once


@dataclass
class Track:
    db: np.ndarray                 # (B, F) level of the strongest line over the noise in its width (dB)
    alone: np.ndarray              # (B, F) its share of the power above the noise around it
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
    if F < 8:                                                                    # less than a millisecond
        z = np.zeros((B, 0))
        return Track(z, z, z, n * m / fs)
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
            y = fft_of(X).fft(X[b, a * n * m: e * n * m].reshape(-1, n) * w[None, :], axis=-1)
            p = (y.real ** 2 + y.imag ** 2).reshape(e - a, m, n).mean(axis=1)
            P[a:e] = p[:, xp.asarray(order)]
        fl = xp.sort(P[:: max(1, F // 4096)], axis=0)[min(F, 4096) // 5] * (1 + 0.85 / math.sqrt(m))      # the 20th percentile of a mean of m exponentials, to its mean
        q = P / xp.maximum(fl, 1e-30) - 1.0
        c = xp.zeros((F, len(order) + 1), dtype=xp.float32)
        c[:, 1:] = xp.cumsum(q, axis=1)
        i = xp.argmax(c[:, 3:] - c[:, :-3], axis=1) + 1                          # the strongest 3 bins: the line itself, not any window that holds it
        r, n_ = xp.arange(F), len(order)
        span = lambda h: (xp.maximum(i - h, 0), xp.minimum(i + h + 1, n_))  # noqa: E731
        lo, hi = span(k // 2)
        top = c[r, hi] - c[r, lo]
        c[:, 1:] = xp.cumsum(xp.maximum(q, 0), axis=1)
        lo, hi = span(k * AROUND // 2)
        out.append(xp.stack([top / k, top / xp.maximum(c[r, hi] - c[r, lo], 1e-9), i.astype(xp.float32)]))
    h = to_host(xp.stack(out)).astype(np.float64) if out else np.zeros((0, 3, 0))
    return Track(10 * np.log10(np.maximum(h[:, 0], 1e-6)), h[:, 1], (np.fft.fftfreq(n)[order] * fs)[h[:, 2].astype(int)], n * m / fs)


def on_periods(T: Track, b: int) -> list[On]:
    """Frames that hold a lone carrier, strung together where the carrier goes on from the last one: within GAP_S and SLEW_HZ of it."""
    on = np.flatnonzero((T.db[b] >= ON_DB) & (T.alone[b] >= ALONE))
    gap, open_, done = int(GAP_S / T.dt) + 1, [], []
    for i in on.tolist():
        f = float(T.f[b][i])
        done += [c for c in open_ if i - c[0][-1] > gap]
        open_ = [c for c in open_ if i - c[0][-1] <= gap]
        near = [c for c in open_ if abs(f - c[1][-1]) <= SLEW_HZ * (1 + 0.25 * (i - c[0][-1] - 1))]
        if near:
            c = min(near, key=lambda c: abs(f - c[1][-1]))
            c[0].append(i)
            c[1].append(f)
        else:
            open_.append(([i], [f]))
    out = []
    for k, f in done + open_:
        d = (k[-1] + 1 - k[0]) * T.dt
        if ON_S[0] <= d <= ON_S[1] and len(k) >= 0.5 * (k[-1] + 1 - k[0]):
            out.append(On(k[0] * T.dt, (k[-1] + 1) * T.dt, np.interp(np.linspace(k[0], k[-1], 24), k, f)))
    return sorted(out, key=lambda o: o.t0)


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
    if best.members:                                                     # the period those members have
        m = np.array(best.members)
        c = np.round((a[m] - a[m[0]]) / best.period_s)
        best.period_s = float(np.polyfit(c, 0.5 * (a[m] + z[m]), 1)[0]) if len(set(c)) > 2 else best.period_s
    return best


def wander(ons: list[On]) -> tuple[float, float]:
    """(Hz the carrier covers within an on-period, the median of them; how alike the on-periods' courses are: the median correlation of each with the mean of the others)."""
    F = np.array([o.f for o in ons])
    span = float(np.median(np.percentile(F, 90, axis=1) - np.percentile(F, 10, axis=1)))
    G = F - F.mean(axis=1, keepdims=True)
    r = [float((g * (G.sum(0) - g)).sum() / max(np.linalg.norm(g) * np.linalg.norm(G.sum(0) - g), 1e-9)) for g in G]
    return span, float(np.median(r))


def goes_on(T: Track, b: int, ons: list[On]) -> float:
    """The share of the on-periods before and after which, for 0.6 ms on either side, a line 10 dB below theirs or stronger stands in the band without a break: next to none for a carrier that is switched off,
    whatever packets lie there; all for a sweep that starts again."""
    out = []
    for o in ons:
        i, j, n = int(round(o.t0 / T.dt)), int(round(o.t1 / T.dt)), int(round(0.6e-3 / T.dt))
        lv = float(np.median(T.db[b][i:j]))
        k = np.concatenate([np.arange(i - n - 2, i - 2), np.arange(j + 2, j + 2 + n)])
        k = k[(k >= 0) & (k < T.db.shape[1])]
        if len(k):
            out.append(np.mean((T.db[b][k] >= max(lv - 10.0, 3.0)) & (T.alone[b][k] >= ALONE)) >= 0.9)
    return float(np.mean(out)) if out else 1.0
