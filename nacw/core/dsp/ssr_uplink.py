"""Civil secondary-radar interrogations at 1030 MHz among the pulses of a band (host logic over nacw/core/dsp/pulse_edges.py): the formats of ICAO Annex 10 Vol IV and no others.

    Mode A, Mode C        P1 - P3 8 or 21 us apart, P2 2 us after P1 (it may be too weak to be seen), all of 0.8 us
    with P4               2 us after P3: 0.8 us long the Mode A/C-only all-call, 1.6 us the Mode A/C/S all-call
    Mode S                P1 - P2 2 us apart, then P6 of 16.25 or 30.25 us, 3.5 us after P1: 56 or 112 bits of differential phase shift keying, 0.25 us each

Spacings that are none of these are not looked at and not reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ..fec.crc import poly_remainder
from .pulse_edges import Pulses

GEN = 0x1FFF409                        # the Mode S parity, downlink and uplink
P_WIDTH_US, P4_LONG_US = (0.55, 1.1), (1.3, 1.95)
P2_US, P3_US = 2.0, {"A": 8.0, "C": 21.0}
TOL_US = 0.22                          # 3.1.1.4.3: 0.2 us for P1 - P3, 0.15 us for P2; read at the edges
SPAN_US = 24.5
EQUAL_DB = 3.0                         # P3 is within 1 dB of P1 (3.1.1.5.2), read at 10 dB
P6_US, P6_LEN_US = 3.5, {56: 16.25, 112: 30.25}
SPR_US, CHIP_US = 4.75, 0.25           # sync phase reversal after P1; the first bit begins 0.5 us later
QUIET = 0.35                           # power in the format's silences, over the pulses' power (0.1 at 10 dB)
CHIP_TOL = 0.5                         # a chip's phase change lies this close (rad) to 0 or pi: 0.318 by chance


@dataclass
class Interrogation:
    t: float                           # s, leading edge of P1
    kind: str                          # "A", "C", "A/C all-call", "A/C/S all-call", "S"
    end_us: float
    log10_p: float
    level_db: float
    bits: np.ndarray | None = None     # Mode S: 56 or 112


def allcall_overlay() -> int:
    """What the uplink parity of a message to everybody (address all ones) carries on top of its remainder: the upper 24 coefficients of G(x) A(x) (3.1.2.3.3.2)."""
    p = 0
    for i in range(24):
        p ^= GEN << i
    return p >> 24


ALL_CALL = allcall_overlay()


def to_everybody(bits: np.ndarray) -> bool:
    """Does the parity fit a message to the address of all ones (Mode S-only all-call, broadcast)?"""
    b = np.asarray(bits, dtype=np.uint8)
    return poly_remainder(b, GEN, 24) == ALL_CALL


def pulse_formats(p: Pulses) -> list[Interrogation]:
    """Mode A / C interrogations and the all-calls with P4: P1 and P3 equal, whatever else lies between 3 us before P1 and SPAN_US after it is P2 or P4 in its place.
    Against pulses at random instants a pattern of n pulses behind P1 has the probability of n places being hit in any order, n! (2 TOL / SPAN)^n x 2 modes."""
    t, w, lv = p.t * 1e6, p.width, 10 * np.log10(np.maximum(p.p, 1e-30))
    out = []
    a, b = np.searchsorted(t, t - 3.0), np.searchsorted(t, t + SPAN_US, side="right")
    good = (w >= P_WIDTH_US[0]) & (w <= P_WIDTH_US[1])
    for i in np.flatnonzero(good & (a == np.arange(len(t))) & (b - np.arange(len(t)) >= 2) & (b - np.arange(len(t)) <= 4)):
        rest = np.arange(i + 1, b[i])
        d = t[rest] - t[i]
        for mode, s in P3_US.items():
            k3 = [k for k, x in zip(rest, d) if abs(x - s) <= TOL_US and good[k] and abs(lv[k] - lv[i]) <= EQUAL_DB]
            if not k3:
                continue
            kind, left, end = mode, [], s + 0.8
            for k, x in zip(rest, d):
                if k == k3[0]:
                    continue
                if abs(x - P2_US) <= TOL_US and good[k]:
                    continue
                if abs(x - s - 2.0) <= TOL_US and good[k]:
                    kind, end = "A/C all-call", s + 2.8
                elif abs(x - s - 2.0) <= TOL_US and P4_LONG_US[0] <= w[k] <= P4_LONG_US[1]:
                    kind, end = "A/C/S all-call", s + 3.6
                else:
                    left.append(k)
            if left:
                continue
            n = len(rest)
            out.append(Interrogation(float(p.t[i]), kind, end, math.log10(math.factorial(n) * 2) + n * math.log10(2 * TOL_US / SPAN_US), float(lv[i])))
            break
    return out


def log10_binom_tail(n: int, k: int, q: float) -> float:
    s = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(q) + (n - j) * math.log1p(-q) for j in range(k, n + 1)]
    m = max(s)
    return min(0.0, (m + math.log(sum(math.exp(x - m) for x in s))) / math.log(10))


def mode_s(y, fs: float, p: Pulses, max_pairs: int = 20000) -> tuple[list[Interrogation], int]:
    """(Mode S interrogations, P1 - P2 pairs looked at) of one row y: behind a pair of equal pulses 2 us apart a pulse of P6's length whose phase changes by 0 or 180 degrees every
    0.25 us, with silence before, between and behind them (QUIET), at least 6 changes (a plain long pulse has none) and a reversal at the sync's place. The term is the binomial tail of the changes near 0 or 180 degrees."""
    xp = xp_of(y)
    t, lv = p.t * 1e6, 10 * np.log10(np.maximum(p.p, 1e-30))
    good = (p.width >= P_WIDTH_US[0]) & (p.width <= P_WIDTH_US[1])
    j0, j1 = np.searchsorted(t, t + P2_US - TOL_US), np.searchsorted(t, t + P2_US + TOL_US, side="right")
    i = np.flatnonzero(good & (j1 > j0))
    i = np.array([k for k in i if good[j0[k]] and abs(lv[j0[k]] - lv[k]) <= EQUAL_DB + 1], dtype=np.int64)[:max_pairs]
    n = int(y.shape[-1])
    last = SPR_US + 0.5 + 112 * CHIP_US + 4.5
    i = i[(p.t[i] * fs + last * 1e-6 * fs < n - 1) & (p.t[i] * fs > 3e-6 * fs + 2)] if len(i) else i
    if not len(i):
        return [], 0
    # mean of the samples in the middle 0.17 us of each quarter microsecond, at seven places of the grid
    u = 1e-6 * fs
    shifts = np.linspace(-0.15, 0.15, 7)
    K = 5 + 2 + 112 + 4                                              # quarters: 1.25 us before the reversal, 0.5 us behind it, the bits, 1 us after the longest
    start = p.t[i][:, None, None] * fs + (SPR_US - 1.25 + shifts[None, :, None] + CHIP_US * np.arange(K)[None, None, :] + 0.5 * CHIP_US) * u
    m = max(1, int(round(0.17 * u)))
    pos = np.round(start - 0.5 * (m - 1)).astype(np.int64)
    c = xp.zeros(pos.shape, dtype=xp.complex64)
    for k in range(m):
        c += y[xp.asarray(pos + k)]
    c = to_host(c).astype(np.complex128) / m
    lev = np.sqrt(p.p[i] * p.noise)
    # silence where the format has it: 2 us before P1, between P1 and P2, between P2 and P6, and 3 us behind either length of P6
    e = xp.concatenate([xp.zeros(1), xp.cumsum((y.real ** 2 + y.imag ** 2).astype(xp.float64))])
    quiet = []
    for a, b in ((-2.5, -0.4), (1.15, 1.7), (3.1, 3.3), (P6_US + P6_LEN_US[56] + 0.5, P6_US + P6_LEN_US[56] + 3.5), (P6_US + P6_LEN_US[112] + 0.5, P6_US + P6_LEN_US[112] + 3.5)):
        k0 = np.round((p.t[i] * 1e6 + a) * u).astype(np.int64)
        k1 = np.maximum(np.round((p.t[i] * 1e6 + b) * u).astype(np.int64), k0 + 1)
        quiet.append(to_host(e[xp.asarray(k1)] - e[xp.asarray(k0)]) / (k1 - k0) < QUIET * lev ** 2)
    out = []
    for r in range(len(i)):
        best = None
        if not (quiet[0][r] and quiet[1][r] and quiet[2][r]):
            continue
        for s in range(len(shifts)):
            q = c[r, s]
            d = q[1:] * np.conj(q[:-1])
            for nb in (112, 56):
                on = np.abs(q[: 7 + nb])
                if np.mean(on > 0.5 * lev[r]) < 0.85 or not quiet[4 if nb == 112 else 3][r]:
                    continue                                          # not on for its whole length, or still on behind it
                e = d[6: 6 + nb]                                      # change into every bit; before them: the reversal at quarter 5
                ph = np.abs(np.angle(e))
                near = (ph < CHIP_TOL) | (ph > np.pi - CHIP_TOL)
                rev = d[4]
                bits = (e.real < 0).astype(np.uint8)
                if rev.real > 0 or not 6 <= bits.sum() <= nb - 6:
                    continue
                v = float(np.abs(e.real).sum() / max(np.abs(e).sum(), 1e-30))
                if best is None or v > best[0]:
                    best = (v, nb, int(near.sum()), bits)
                break
        if best is None:
            continue
        v, nb, k, bits = best
        lp = log10_binom_tail(nb, k, 2 * CHIP_TOL / np.pi) + math.log10(2 * 7)
        if lp < -3:
            out.append(Interrogation(float(p.t[i[r]]), "S", P6_US + P6_LEN_US[nb], min(0.0, lp), float(lv[i[r]]), bits))
    return out, len(i)
