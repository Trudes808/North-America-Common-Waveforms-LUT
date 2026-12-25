"""Pulses of 0.3 to 2 us by their edges (secondary radar: Mode A / C replies, interrogations), for many rows at once on NumPy or CuPy.

    P = pulses(X, fs, ...)          # one Pulses per row, on the host: leading edge, width, level, all at half amplitude

A pulse is a local maximum of the power averaged over 0.4 us, a set factor above the row's noise and at most RANGE_DB below the strongest pulse within
NEAR_US; its edges are where the power crosses a quarter of its own peak (half amplitude, as ICAO Annex 10 Vol IV measures widths and spacings).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from .filters import moving_sum

RANGE_DB = 10.0
NEAR_US = 25.0
REACH_US = 2.2                  # an edge is looked for this far from the maximum
MAX_PULSES = 60000              # per row, the strongest


@dataclass
class Pulses:
    t: np.ndarray               # s, leading edge at half amplitude
    width: np.ndarray           # us (REACH_US: longer than can be measured here)
    p: np.ndarray               # power of the pulse over the noise's mean
    seconds: float
    noise: float


def pulses(X, fs: float, floor: float = 6.0, avg_us: float = 0.4) -> list[Pulses]:
    """The pulses of every row of X (B, N). `floor`: their averaged power over the noise's mean."""
    xp = xp_of(X)
    B, N = X.shape
    m = (X.real ** 2 + X.imag ** 2).astype(xp.float32)
    L = max(1, int(round(avg_us * 1e-6 * fs)))
    c = L // 2
    e = xp.zeros_like(m)
    if N < 8 * L:
        return [Pulses(np.zeros(0), np.zeros(0), np.zeros(0), N / fs, 0.0) for _ in range(B)]
    e[:, c: c + N - L + 1] = moving_sum(m, L).astype(xp.float32) / L
    n0 = to_host(xp.median(m[:, :: max(1, N // 400000)], axis=1)).astype(np.float64) / math.log(2.0)
    n0 = np.maximum(n0, 1e-30)
    R = int(math.ceil(REACH_US * 1e-6 * fs))
    hot = e > xp.asarray((floor * n0).astype(np.float32))[:, None]
    hot[:, 1:] &= e[:, 1:] >= e[:, :-1]
    hot[:, :-1] &= e[:, :-1] > e[:, 1:]
    hot[:, : R + 1] = False
    hot[:, N - R - 1:] = False
    ix = to_host(xp.flatnonzero(hot)).astype(np.int64)
    flat, fe = m.reshape(-1), e.reshape(-1)
    v = to_host(fe[xp.asarray(ix)]).astype(np.float64) if len(ix) else np.zeros(0)
    out = []
    for b in range(B):
        a0, a1 = np.searchsorted(ix, [b * N, (b + 1) * N])
        i, q = ix[a0:a1], v[a0:a1]
        if len(i) > 4 * MAX_PULSES:
            k = np.sort(np.argsort(-q)[: 4 * MAX_PULSES])
            i, q = i[k], q[k]
        if len(i):                                    # not a side lobe or an echo far below a strong neighbour
            keep = q >= _near_max(i, q, NEAR_US * 1e-6 * fs) * 10 ** (-RANGE_DB / 10)
            i, q = i[keep], q[keep]
        if not len(i):
            out.append(Pulses(np.zeros(0), np.zeros(0), np.zeros(0), N / fs, float(n0[b])))
            continue
        lead, trail = _edges(flat, xp.asarray(i), xp.asarray((0.25 * q).astype(np.float32)), R, xp)
        lead, trail = to_host(lead).astype(np.float64), to_host(trail).astype(np.float64)
        t0 = i - b * N - lead
        first = np.concatenate([[True], np.diff(t0) > 0.15e-6 * fs])   # the maxima of one long pulse share its edges
        grp = np.cumsum(first) - 1
        top = np.maximum.reduceat(q, np.flatnonzero(first))
        w = np.minimum((lead + trail) / fs * 1e6, 2 * REACH_US)
        k = np.flatnonzero(first)
        out.append(Pulses(t0[k] / fs, np.maximum.reduceat(w, k), top / n0[b], N / fs, float(n0[b])) if len(grp) else None)
    return out


def _near_max(i: np.ndarray, q: np.ndarray, reach: float) -> np.ndarray:
    """The largest q within `reach` of every element (sorted i)."""
    lo, hi = np.searchsorted(i, i - reach), np.searchsorted(i, i + reach, side="right")
    K = int(math.log2(max(int((hi - lo).max()), 1)))
    tab = [q]
    for k in range(1, K + 1):
        s, prev = 1 << (k - 1), tab[-1]
        tab.append(np.maximum(prev, np.concatenate([prev[s:], np.full(min(s, len(prev)), -np.inf)])[: len(prev)]))
    tab = np.array(tab)
    k = np.floor(np.log2(np.maximum(hi - lo, 1))).astype(int)
    return np.maximum(tab[k, lo], tab[k, hi - (1 << k)])


def _edges(flat, i, thr, R: int, xp):
    """Samples from each maximum back to its leading and on to its trailing edge (linear interpolation at `thr`; R: none within reach)."""
    n = int(i.shape[0])
    lead, trail = xp.empty(n, dtype=xp.float32), xp.empty(n, dtype=xp.float32)
    d = xp.arange(R + 1)
    for a in range(0, n, 1 << 18):
        j, h = i[a: a + (1 << 18)], thr[a: a + (1 << 18)][:, None]
        for sgn, dst in ((-1, lead), (1, trail)):
            v = flat[j[:, None] + sgn * d[None, :]]
            below = v < h
            # two samples in a row below, so that noise on the plateau does not end a pulse
            below[:, :-1] &= below[:, 1:]
            k = xp.where(below.any(axis=1), below.argmax(axis=1), R)
            k1 = xp.maximum(k, 1)
            r = xp.arange(int(j.shape[0]))
            hi, lo = v[r, k1 - 1], v[r, k1]
            fr = xp.clip((hi - h[:, 0]) / xp.maximum(hi - lo, 1e-30), 0.0, 1.0)
            dst[a: a + (1 << 18)] = xp.where(k >= R, R, k1 - 1 + fr)
    return lead, trail
