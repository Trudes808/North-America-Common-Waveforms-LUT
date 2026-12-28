"""Bits of two phase-continuous tones in the audio of an FM channel, read once the place of bit 0 is known, on NumPy or CuPy.

    soft = tone_sequence(a, stretch, t0, n, 1300.0, 2100.0, 1200.0)       # (H, n) in -1 .. 1, > 0 for the first tone, 0 outside the stretch

A single bit of tones less than a bit rate apart tells little (800 Hz at 1200 bit/s: the two overlap by 0.41). The phase runs on from bit to bit, so a bit is judged over the five around it:
the 32 ways to send them, each with the phase its own tones would have, against the audio, and the better of the ways with a one in the middle against the better of those with a zero.
The tones are weighted by 1 / f: phase modulation sends each with a deviation proportional to f, and the discriminator's noise grows in the same way.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import xp_of
from .nbfm import NbfmRows

SIDE = 2                              # bits on each side of the one judged
TAIL_S = 5e-3                         # the end of a stretch is known to a step of this length (nbfm.TRACK_S): behind the carrier the audio is noise at full scale


def tone_sequence(a: NbfmRows, stretch, t0, n: int, first_hz: float, second_hz: float, baud: float):
    xp = xp_of(a.audio)
    s, t0 = np.asarray(stretch, dtype=np.int64), np.asarray(t0, dtype=float)
    H, N, T = len(s), a.audio.shape[1], 1.0 / baud
    if not H:
        return xp.zeros((0, n), dtype=xp.float32)
    begin = t0[:, None] + (np.arange(-SIDE, n + SIDE) * T)[None, :]              # (H, K) s
    n0 = np.floor(begin * a.fa).astype(np.int64)
    M = int(math.ceil(a.fa * T)) + 2
    at = n0[:, :, None] + np.arange(M)[None, None, :]
    dt = at / a.fa - begin[:, :, None]                                           # s into the bit
    # a sample stands for the time half a sample around it: the ones at the edges of the bit for a part of it
    w = np.clip(np.minimum(dt + 0.5 / a.fa, T) - np.maximum(dt - 0.5 / a.fa, 0.0), 0.0, None) * a.fa
    x = xp.where(xp.asarray((at >= 0) & (at < N)), a.audio[xp.asarray(s)[:, None, None], xp.asarray(np.clip(at, 0, N - 1))], 0) * xp.asarray(w.astype(np.float32))
    dt = xp.asarray(dt)
    V = [(x * xp.exp(-2j * math.pi * f * dt).astype(xp.complex64)).sum(axis=2) * np.float32(1700.0 / f) for f in (second_hz, first_hz)]
    L = 2 * SIDE + 1
    best = [None, None]
    for p in range(1 << L):
        c, phase = 0, 0.0
        for i in range(L):
            b = p >> i & 1
            c = c + V[b][:, i: i + n] * np.complex64(np.exp(-1j * phase))
            phase += 2 * math.pi * (first_hz if b else second_hz) * T
        m, k = xp.abs(c), p >> SIDE & 1
        best[k] = m if best[k] is None else xp.maximum(best[k], m)
    out = (best[1] - best[0]) / xp.maximum(best[1] + best[0], 1e-20)
    mid = begin[:, SIDE: SIDE + n]
    ok = (mid >= a.t0[s][:, None] - 0.25 * T) & (mid + T <= a.t1[s][:, None] - TAIL_S)
    return xp.where(xp.asarray(ok), out, 0).astype(xp.float32)


__all__ = ["tone_sequence"]
