"""The channel coding of CCSDS telemetry links as two senders use it: a satellite downlink (`meteor_m_lrpt`) and the 400 MHz LMS-6 radiosonde (`radiosonde_lms6`; last section). Rate-1/2 convolutional code of constraint length 7, attached sync marker, pseudo-randomiser, and
Reed-Solomon (255,223) in four interleaved words. For many rows on NumPy or CuPy.

    good = parity(c1, c2)                    # (B, n - 6): 1 where the two code streams obey the code (random bits: one in two)
    bits = decode(soft)                      # (B, n) message bits of (B, n, 2) soft values (positive: 0), in overlapping pieces
    data, errs = rs_words(cvcdu)             # (P, 4, 255) words of (P, 1020) bytes, derandomised; symbols corrected per word, -1: no word of the code

Sources, CCSDS 131.0-B-5: 3.3 the code (connection vectors 1111001 and 1011011), 4.3 the Reed-Solomon code (F(x) = x^8 + x^7 + x^2 + x + 1, roots alpha^(11 j) for j = 112 .. 143),
9.3.1 the marker 1ACFFC1D, 10.4.2 the randomiser x^8 + x^7 + x^5 + x^3 + 1 of 255 bits. The standard sends its Reed-Solomon symbols in the dual basis; this module takes the
conventional one, which is what the downlink in question sends (docs/dev/reports/2026-12-27_burst-meteor-lrpt.md: checked on received frames).

The library's batched decoder (rs_batch) has roots at successive powers of the generator x of its field. alpha^11 is a generator too: written in its own powers the field is the same,
so a table of 256 bytes turns every symbol into that writing, and the code is one with first root 112 and spacing 1.

The LMS-6 sends the marker and one Reed-Solomon codeword (interleaving 1), not randomised, an octet of zeros between two blocks, all of it through the convolutional code with the second
output inverted. CCSDS sends octets most significant bit first; the LMS-6 sends them least significant bit first (docs/dev/reports, 2026-12-27: 22 of 22 blocks one way, none the other).
That order is therefore part of what tells the sonde from another sender of such blocks.

    out, n = correct(blocks)                 # (B, 255) bytes: corrected, octets corrected (-1: beyond repair)
    c = coded(bits)                          # the coded bits, second output inverted
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import xp_of
from .convcode import conv_encode
from .rs_batch import RsBatch, _tables
from .viterbi_batch import viterbi_batch

G1, G2 = 0o171, 0o133
TAPS1, TAPS2 = tuple(j for j in range(7) if G1 >> (6 - j) & 1), tuple(j for j in range(7) if G2 >> (6 - j) & 1)       # delays
MARKER = 0x1ACFFC1D
FRAME = 1024                      # bytes from marker to marker
CODED = 1020                      # bytes behind the marker: four words of 255
DEPTH = 4
CHECKS = 32                       # check symbols of a word
PIECE, GUARD = 1024, 96           # steps a piece of the Viterbi decoder keeps, and those it reads on either side


@lru_cache(maxsize=1)
def randomiser() -> np.ndarray:
    """The 1020 bytes added to a frame behind its marker."""
    s = [1] * 8
    out = []
    for _ in range(CODED * 8):
        out.append(s[0])
        s = s[1:] + [s[0] ^ s[3] ^ s[5] ^ s[7]]
    return np.packbits(np.array(out, dtype=np.uint8))


def parity(c1, c2):
    """1 at step k + 6 where c1 through G2 equals c2 through G1, which every code sequence obeys; the checks of random bits are independent fair coins (a linear map of full rank)."""
    n = c1.shape[1] - 6
    v = None
    for c, taps in ((c1, TAPS2), (c2, TAPS1)):
        for j in taps:
            w = c[:, 6 - j: 6 - j + n]
            v = w.copy() if v is None else v ^ w
    return v ^ 1


def decode(soft):
    """Viterbi decoding of rows of soft values (B, n, 2), in pieces side by side: as many trellis steps as one piece has, whatever the length."""
    xp = xp_of(soft)
    B, n, _ = soft.shape
    m = -(-n // PIECE)
    pad = xp.zeros((B, m * PIECE + 2 * GUARD, 2), dtype=xp.float32)
    pad[:, GUARD: GUARD + n] = soft
    i = xp.arange(m)[:, None] * PIECE + xp.arange(PIECE + 2 * GUARD)[None, :]
    bits, _, _ = viterbi_batch(pad[:, i].reshape(B * m, -1), K=7, gens=(G1, G2), start_zero=False)
    return bits[:, GUARD: GUARD + PIECE].reshape(B, -1)[:, :n]


@lru_cache(maxsize=1)
def _writing():
    """(polynomial of beta = alpha^11, byte -> its coefficients in powers of beta, and back)."""
    exp, _ = _tables(0x187)
    p = [int(exp[11 * i % 255]) for i in range(9)]                     # beta^i
    of = np.zeros(256, dtype=np.uint8)                                 # coefficients in powers of beta -> byte
    for v in range(256):
        for i in range(8):
            if v >> i & 1:
                of[v] ^= p[i]
    to = np.zeros(256, dtype=np.uint8)
    to[of] = np.arange(256, dtype=np.uint8)
    return 0x100 | int(to[p[8]]), to, of


@lru_cache(maxsize=1)
def _rs() -> RsBatch:
    return RsBatch(_writing()[0], fcr=112, nroots=CHECKS)


def rs_words(cvcdu):
    """The four words of each frame (P, 1020), randomiser already taken off: (P, 4, 255) corrected bytes and (P, 4) symbols corrected, -1 where a word is none of the code."""
    xp = xp_of(cvcdu)
    P = cvcdu.shape[0]
    _, to, of = _writing()
    w = cvcdu.reshape(P, 255, DEPTH).transpose(0, 2, 1).reshape(P * DEPTH, 255)
    fixed, n = _rs().decode(xp.asarray(to)[w])
    return xp.asarray(of)[fixed].reshape(P, DEPTH, 255), n.reshape(P, DEPTH)


# ------------------------------------------------------------------------------------------------ the LMS-6 radiosonde
GENS, K = (G1, G2), 7
N, DATA = 255, 255 - CHECKS
MARKER_BITS = np.array([MARKER >> (31 - i) & 1 for i in range(32)], dtype=np.uint8)
BLOCK_BITS = 32 + 8 * N                        # before the convolutional code


def correct(blocks) -> tuple[np.ndarray, np.ndarray]:
    """(B, 255) uint8 -> (corrected, octets corrected, -1: beyond repair)."""
    _, to, of = _writing()
    w, n = _rs().decode(to[np.asarray(blocks, dtype=np.uint8)])
    return of[np.asarray(w)], np.asarray(n)


def coded(bits, before=None) -> np.ndarray:
    """The coded bits, second output inverted; `before`: the six bits sent before them (default zeros)."""
    b = np.concatenate([np.zeros(6, np.uint8) if before is None else np.asarray(before, np.uint8), np.asarray(bits, np.uint8)])
    c = np.asarray(conv_encode(b, GENS, K)).reshape(-1, 2)[6:].copy()
    c[:, 1] ^= 1
    return c.ravel().astype(np.uint8)


__all__ = ["BLOCK_BITS", "CHECKS", "CODED", "DATA", "DEPTH", "FRAME", "G1", "G2", "GENS", "K", "MARKER", "MARKER_BITS", "N", "coded", "correct", "decode", "parity", "randomiser", "rs_words"]
