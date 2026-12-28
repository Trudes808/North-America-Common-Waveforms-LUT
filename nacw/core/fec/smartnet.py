"""The outbound signalling word (OSW) of a Motorola Type II trunking control channel: 27 information bits in 84 on the air.

    D0..D26 (16-bit field, 1 bit, 10-bit field)  ->  10 check bits of a cyclic (45, 35) code shortened to (37, 27)  ->  + the 37-bit autosynchronisation sequence  ->  each bit followed by its
    sum with the bit before it (rate 1/2; a zero bit flushes the encoder)  ->  76 bits, interleaved: I even, P even, I odd, P odd  ->  behind the sync preamble 10101100

Sources. US 4,312,070 (the coding, figs. 6 to 13) and US 5,784,388 (figs. 6, 8B, 12: the bit order, the sequence $198703565B, the preamble $AC), each stating the whole chain; US 4,692,945 (27
bits to 84, 3600 bit/s). The generator is NOT printed in either ("a cyclic (45, 35) block code"): x^45 + 1 has three divisors of degree 10 whose code has length 45, (x^6 + x^3 + 1) times one of
the three quartics; the open receivers' check rule (OP25, a cross-check only, nothing copied) agrees with x^4 + x + 1 on every word, its constants being this generator and the last ten bits of
the patents' sequence, and with neither of the others. One source chooses, therefore, among the three that two sources leave.
"""
from __future__ import annotations

import math

import numpy as np

SYNC = tuple(int(c) for c in "10101100")
FRAME = 84
AUTOSYNC = np.array([int(c) for c in format(0x198703565B, "037b")], dtype=np.uint8)
GENERATOR = 0x44B                          # x^10 + x^6 + x^3 + x + 1 = (x^6 + x^3 + 1)(x^4 + x + 1)
MAX_FIXED = 2                              # wrong bits of 76 put right at most
# 2^27 words, each reached from at most 1 + 76 + C(76, 2) received patterns, of 2^76: what a word that passes is worth
WORD_BITS = 76 - 27 - math.log2(sum(math.comb(76, i) for i in range(MAX_FIXED + 1)))
_CODED = np.concatenate([np.arange(0, 76, 4), np.arange(1, 76, 4), np.arange(2, 76, 4), np.arange(3, 76, 4)])      # the coded bit (I0 P0 I1 P1 ..) sent at each place


def _check_rows() -> np.ndarray:
    rows = []
    for i in range(27):
        r = 1 << (36 - i)
        for b in range(36, 9, -1):
            if r >> b & 1:
                r ^= GENERATOR << (b - 10)
        rows.append([r >> (9 - j) & 1 for j in range(10)])
    return np.array(rows, dtype=np.uint8)


CHECK = _check_rows()                      # (27, 10): check bits of each information bit


def encode(d) -> np.ndarray:
    """(H, 27) information bits -> (H, 84) bits on the air."""
    d = np.atleast_2d(np.asarray(d, dtype=np.uint8))
    i = np.concatenate([d, (d.astype(int) @ CHECK % 2).astype(np.uint8)], axis=1) ^ AUTOSYNC
    i = np.concatenate([i, np.zeros((len(i), 1), np.uint8)], axis=1)
    p = i ^ np.concatenate([np.zeros((len(i), 1), np.uint8), i[:, :-1]], axis=1)
    coded = np.stack([i, p], axis=2).reshape(len(i), 76)
    return np.concatenate([np.tile(np.array(SYNC, np.uint8), (len(i), 1)), coded[:, _CODED]], axis=1)


def decode(bits) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, 76) bits after the sync -> (information bits (H, 27), passed (H,), wrong bits put right (H,)). An information bit that is wrong upsets its own parity and the next, a parity bit its
    own only; at most MAX_FIXED are put right and the cyclic check must hold."""
    b = np.atleast_2d(np.asarray(bits, dtype=np.uint8))
    coded = np.zeros_like(b)
    coded[:, _CODED] = b
    i, p = coded[:, ::2].copy(), coded[:, 1::2]
    n = i[:, 37].astype(int)                                   # the flush bit is known: a one there is a wrong bit
    i[:, 37] = 0
    s = i ^ p ^ np.concatenate([np.zeros((len(i), 1), np.uint8), i[:, :-1]], axis=1)
    for j in range(38):
        n += s[:, j]
        if j < 37:
            both = s[:, j] & s[:, j + 1]
            i[:, j] ^= both
            s[:, j + 1] ^= both
    d = i[:, :37] ^ AUTOSYNC
    ok = (n <= MAX_FIXED) & ((d[:, :27].astype(int) @ CHECK % 2) == d[:, 27:]).all(axis=1)
    return d[:, :27], ok, n
