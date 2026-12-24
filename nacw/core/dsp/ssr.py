"""The pulse patterns of civil secondary radar found in a list of pulses (host): Mode A / C replies.

A reply (ICAO Annex 10 Vol IV 3.1.1.6): framing pulses F1 and F2 20.3 us apart, between them up to twelve pulses on a grid of 1.45 us and an empty
position X in the middle, now and then SPI 4.35 us after F2; every pulse 0.45 +- 0.1 us.

What one reply is worth. Nothing in it is a check. Against pulses at random instants it is worth this: some pulse stands 20.3 us after the first one, within
TOL_US, and every other pulse of the stretch falls on one of the grid's twelve places. With j pulses between the frames
    p = (j + 1) x 2 TOL_US / 20.3  x  (12 x 2 TOL_US / 20.3) ^ j,
10^-1.8 for a reply of the code without a pulse (never counted), 10^-3.8 for one with four, 10^-5.0 for one with six, and the search is over every pulse of
the record as a possible F1. Equal replies in a row (one aircraft in one beam) are reported and are worth nothing more here: whatever repeats a pattern repeats
it whole.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .pulse_edges import Pulses

GRID_US, FRAME_US, SPI_US = 1.45, 20.3, 24.65
TOL_US = 0.18                   # a pulse may stand 0.1 us off its place (3.1.1.6.4); the rest is measurement at 10 dB
WIDTH_US = (0.22, 0.75)         # 0.45 +- 0.1 us, measured through the receiver's filter
EQUAL_DB = 5.0                  # the pulses of a reply within 1 dB of each other (3.1.1.6.5), measured at 10 dB
INFO = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13)          # C1 A1 C2 A2 C4 A4 (X) B1 D1 B2 D2 B4 D4


@dataclass
class Reply:
    t: float                    # s, leading edge of F1
    code: int                   # the twelve pulses as bits, in process only
    n: int                      # how many of them
    spi: bool
    p_db: float                 # level over the noise
    log10_p: float


def log10_reply(j: int) -> float:
    a = 2 * TOL_US / FRAME_US
    return math.log10((j + 1) * a) + j * math.log10(len(INFO) * a)


def replies(p: Pulses) -> list[Reply]:
    """Mode A / C replies that stand alone: every pulse from 3 us before F1 to 3 us after F2 is part of the reply. Overlapping replies (garble) are
    not taken apart."""
    t, w = p.t * 1e6, p.width
    good = (w >= WIDTH_US[0]) & (w <= WIDTH_US[1])
    lv = 10 * np.log10(np.maximum(p.p, 1e-30))
    n = len(t)
    out: list[Reply] = []
    j0 = np.searchsorted(t, t + FRAME_US - TOL_US)
    j1 = np.searchsorted(t, t + FRAME_US + TOL_US, side="right")
    a = np.searchsorted(t, t - 3.0)
    b = np.searchsorted(t, t + FRAME_US + 3.0, side="right")
    s0, s1 = np.searchsorted(t, t + SPI_US - TOL_US), np.searchsorted(t, t + SPI_US + TOL_US, side="right")
    for i in np.flatnonzero(good & (j1 > j0) & (a == np.arange(n))):
        k = np.arange(i, b[i])
        if len(k) > len(INFO) + 2 or not good[k].all() or np.ptp(lv[k]) > EQUAL_DB + 2 or abs(lv[j0[i]] - lv[i]) > EQUAL_DB or k[-1] != j0[i]:
            continue
        d = (t[k[1:-1]] - t[i]) / GRID_US
        g = np.round(d).astype(int)
        if len(g) and (np.abs(d - g).max() * GRID_US > TOL_US or not np.isin(g, INFO).all() or len(set(g.tolist())) != len(g)):
            continue
        code = 0
        for x in g:
            code |= 1 << INFO.index(int(x))
        spi = any(good[q] and abs(lv[q] - lv[i]) <= EQUAL_DB for q in range(s0[i], s1[i]))
        out.append(Reply(float(p.t[i]), code, len(g), spi, float(np.median(lv[k])), log10_reply(len(g))))
    return out


def equal_runs(r: list[Reply], within_s: float = 0.05) -> tuple[int, int]:
    """(replies that repeat the code of one at most within_s before them, longest run of one code)."""
    last: dict = {}
    n = best = 0
    for x in r:
        q = last.get(x.code)
        run = q[1] + 1 if q and x.t - q[0] <= within_s else 1
        n += run > 1
        best = max(best, run)
        last[x.code] = (x.t, run)
    return n, best


def altitude_like(code: int) -> bool:
    """Is the pattern one a Mode C reply can have: D1 never set, C1 C2 C4 one of the five legal groups (ICAO Annex 10 Vol IV 2.1.4, appendix to
    chapter 3)? 5 / 16 of all codes are."""
    bit = lambda g: code >> INFO.index(g) & 1  # noqa: E731
    c1, c2, c4, d1 = bit(1), bit(3), bit(5), bit(9)
    return not d1 and (c1, c2, c4) in ((0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0))
