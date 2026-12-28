"""The frame of the Graw DFM radiosondes (DFM-09, DFM-17). The maker publishes GFSK and a bandwidth below 12 kHz; the rest is as two independent readings of received frames give it.

    2500 chips a second, Manchester: a 1 is sent as 01, a 0 as 10; 280 bits a frame (224 ms)
    16 bits      sync 0x45CF
    56 bits      7 codewords
    104 bits     13 codewords, twice
Codewords are Hamming (8, 4): four data bits m0 .. m3, then m1+m2+m3, m0+m2+m3, m0+m1+m3, m0+m1+m2. A part is interleaved: its bit j belongs to codeword j mod 7 (or 13).
There is no other check. What the codewords hold is not described here, and nothing in the library reads it.
"""
from __future__ import annotations

import math

import numpy as np

BAUD = 2500.0
SYNC = 0x45CF
PARTS = (7, 13, 13)
WORDS, BITS = sum(PARTS), 280
_ORDER = np.concatenate([o + np.arange(8 * n).reshape(8, n).T.ravel() for n, o in zip(PARTS, (16, 72, 176))])       # codeword after codeword
_DATA = (np.arange(16)[:, None] >> np.array([3, 2, 1, 0])) & 1
CODE = np.concatenate([_DATA, np.stack([_DATA[:, [1, 2, 3]].sum(1), _DATA[:, [0, 2, 3]].sum(1), _DATA[:, [0, 1, 3]].sum(1), _DATA[:, [0, 1, 2]].sum(1)], axis=1) & 1], axis=1).astype(np.uint8)
MAX_FIXED, MIN_VALUES = 4, 6


def check(bits) -> tuple[int, int, int]:
    """(codewords with one bit wrong, codewords beyond repair, different values among the good ones other than 0 and 15) of one frame of 280 bits."""
    w = np.asarray(bits, dtype=np.uint8)[_ORDER].reshape(WORDS, 8)
    far = (w[:, None, :] != CODE[None]).sum(axis=2)
    best, d = far.argmin(axis=1), far.min(axis=1)
    return int((d == 1).sum()), int((d > 1).sum()), len(set(best[d <= 1].tolist()) - {0, 15})


def values(bits) -> bytes:
    """The nearest codeword's data of every place of a frame of 280 bits: the same for copies of a frame whatever bits were wrong. In memory only."""
    w = np.asarray(bits, dtype=np.uint8)[_ORDER].reshape(WORDS, 8)
    return (w[:, None, :] != CODE[None]).sum(axis=2).argmin(axis=1).astype(np.uint8).tobytes()


def log2_p(fixed: int, failed: int, values: int) -> float:
    """log2 of the chance that random bits do as well, and no better than -4 for every different value: a frame that repeats itself (all zeros, an alternation: both are codewords throughout) says
    little or nothing. A codeword is right in 1 of 16 cases, one bit off in 8 of 16. 0 for a frame beyond the line."""
    if failed or fixed > MAX_FIXED or values < MIN_VALUES:
        return 0.0
    p = sum(math.comb(WORDS, i) * 8.0 ** i for i in range(fixed + 1)) / 16.0 ** WORDS * (MAX_FIXED + 1)
    return max(math.log2(p), math.log2(p) * values / WORDS)
