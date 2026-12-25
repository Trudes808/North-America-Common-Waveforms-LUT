"""1200 baud tones on narrowband FM channels: the bits of every keyed stretch at every bit phase (nbfm.NbfmRows), on NumPy or CuPy.

    b = tone_bits(a, 1200.0, 2200.0)       # Bell 202: one row of soft bits per stretch and phase, > 0 where the first tone is the stronger

The clock is the nominal one: over a packet of 2,000 bits a transmitter 100 ppm off slides by a fifth of a bit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import xp_of
from .afsk import afsk_discriminator
from .nbfm import NbfmRows

PHASES = 10


@dataclass
class ToneBits:
    soft: object                      # (S * PHASES, K) float32 in -1 .. 1
    count: np.ndarray                 # (S * PHASES,) bits that lie inside the stretch
    stretch: np.ndarray               # (S * PHASES,)
    t0: np.ndarray                    # (S * PHASES,) s of bit 0
    baud: float


def tone_bits(a: NbfmRows, first_hz: float, second_hz: float, baud: float = 1200.0) -> ToneBits:
    xp = xp_of(a.audio)
    S = len(a)
    if not S:
        return ToneBits(xp.zeros((0, 0), dtype=xp.float32), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), baud)
    sps, N = a.fa / baud, a.audio.shape[1]
    s0, s1 = a.t0 * a.fa, np.minimum(a.t1 * a.fa, N)
    n0 = np.floor(s0).astype(np.int64)                                # every stretch moved to the start of its row
    W = int(np.ceil((s1 - s0).max())) + 1
    at = xp.asarray(n0)[:, None] + xp.arange(W)[None, :]
    x = xp.where(at < xp.asarray(np.floor(s1).astype(np.int64))[:, None], a.audio[xp.arange(S)[:, None], xp.minimum(at, N - 1)], 0)
    d = afsk_discriminator(x, a.fa, first_hz, second_hz, baud, n_valid=np.maximum(np.floor(s1).astype(np.int64) - n0, 1), balance=True)
    K = max(int(W / sps), 1)
    t = (np.arange(PHASES)[:, None] / PHASES + np.arange(K)[None, :]) * sps
    i = np.minimum(np.floor(t).astype(np.int64), W - 1)
    f = xp.asarray((t - i).astype(np.float32))[None]
    v = d[:, xp.asarray(i)] * (1 - f) + d[:, xp.asarray(np.minimum(i + 1, W - 1))] * f        # (S, PHASES, K)
    cnt = np.floor(((s1 - n0)[:, None] / sps - np.arange(PHASES)[None, :] / PHASES)).astype(np.int64)
    return ToneBits(v.reshape(S * PHASES, K).astype(xp.float32), np.clip(cnt, 0, K).reshape(-1), np.repeat(np.arange(S), PHASES),
                    (n0[:, None] / a.fa + np.arange(PHASES)[None, :] / PHASES / baud).reshape(-1), baud)


def nrzi(soft):
    """(R, K - 1) uint8: 1 where a bit has the tone of the one before it, 0 where the tone changes."""
    return ((soft[:, 1:] > 0) == (soft[:, :-1] > 0)).astype(xp_of(soft).uint8)
