"""The channel code of the Neptune R900 consumption message: 4-chip words, base-6 digits, a Reed-Solomon code over GF(32).

    chips       168 on-off chips in 42 words; a word is on for exactly two of its four chips, and all six such words are used: 0011 0101 0110 1100 1010 1001 = digits 0 to 5
    symbols     two digits make 6 a + b, a symbol of GF(32); 32 to 35 are not used
    code        21 symbols: 16 of data, 5 of parity; the generator's roots are alpha^29 .. alpha^33 (alpha = 2, x^5 + x^2 + 1), the data stand in the ten highest places of the
                31-symbol word's 26, so ten zeros lie between data and parity

What the check gives: a word of 42 random digits has 21 legal pairs with probability (8/9)^21 (3.6 bits) and is then a codeword with 2^-25: CHECK_BITS = 28.6 together.
All-zero data are a codeword (the code is linear), so a frame whose symbols are all zero passes and is refused (`constant`); no other constant word passes, since alpha^31 = 1 is a
root (the symbols of a codeword add up to zero, 21 equal ones add up to one of themselves).

Sources: alphabet, digit order and pair rule in rtlamr r900/r900.go and in rtl_433 src/devices/neptune_r900.c (two sources); the Reed-Solomon code in rtlamr alone (rtl_433 leaves the last
25 bits unnamed), checked here on public recordings of meters (docs/dev/reports, burst-r900).
"""
from __future__ import annotations

import math

import numpy as np

from .rs import ReedSolomon

DIGITS, DATA, PARITY = 42, 16, 5
WORDS = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.uint8)
PAIR_BITS = 2 * DATA + 2 * PARITY
LEGAL_BITS = (DATA + PARITY) * math.log2(36 / 32)
RS_BITS = 5.0 * PARITY
CHECK_BITS = RS_BITS + LEGAL_BITS
RS = ReedSolomon(5, 0x25, 29, 1, PARITY)
_GAP = [0] * (31 - DATA - PARITY)
_DIGIT = np.full(16, -1, dtype=np.int64)
_DIGIT[WORDS @ np.array([8, 4, 2, 1])] = np.arange(6)


def digits_of(chips) -> np.ndarray:
    """The digits (..., 42) of soft chips (..., 168): in each word the two strongest chips are the ones that are on (the likeliest of the six words)."""
    w = np.asarray(chips).reshape(*np.shape(chips)[:-1], -1, 4)
    on = np.zeros(w.shape, dtype=np.int64)
    np.put_along_axis(on, np.argsort(-w, axis=-1, kind="stable")[..., :2], 1, axis=-1)
    return _DIGIT[on @ np.array([8, 4, 2, 1])]


def symbols_of(digits) -> np.ndarray:
    """The 21 symbols of 42 digits; 32 or more: a pair that is not used."""
    d = np.asarray(digits)
    return 6 * d[..., 0::2] + d[..., 1::2]


def passes(symbols) -> bool:
    """Every pair legal and the word a codeword."""
    s = [int(v) for v in symbols]
    return len(s) == DATA + PARITY and max(s) < 32 and RS.is_codeword(s[:DATA] + _GAP + s[DATA:])


def constant(symbols) -> bool:
    """A word that says nothing: its data, or all of it, one symbol over and over (zeros pass the check)."""
    return len(set(int(v) for v in symbols[:DATA])) < 3


def parity(data) -> list[int]:
    return RS.parity([int(v) for v in data] + _GAP)
