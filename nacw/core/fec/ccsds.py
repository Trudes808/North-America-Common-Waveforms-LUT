"""Concatenated coding of telemetry blocks after CCSDS 131.0-B, as the 400 MHz LMS-6 radiosonde uses it: sync marker 0x1ACFFC1D, a Reed-Solomon codeword (255, 223), all of it through the
convolutional code of rate 1/2.

    convolutional    constraint length 7, generators 171 and 133 (octal), the second output inverted
    Reed-Solomon     field x^8 + x^7 + x^2 + x + 1, roots alpha^(11 j), j = 112 .. 143, conventional basis, interleaving 1
CCSDS sends octets most significant bit first and whitens them; the LMS-6 sends them least significant bit first and does not whiten (docs/dev/reports, 2026-12-27: 22 of 22 blocks one way, none the
other). An octet of zeros stands
between two blocks. That order is therefore part of what tells the sonde from another sender of such blocks.

The batched decoder (rs_batch) takes roots of consecutive powers. alpha^11 is a primitive element as well: written in the powers of it, the same code has the roots x^112 .. x^143.
"""
from __future__ import annotations

import numpy as np

from .convcode import conv_encode
from .rs import gf
from .rs_batch import RsBatch

MARKER = 0x1ACFFC1D
GENS, K = (0o171, 0o133), 7
N, DATA = 255, 223
MARKER_BITS = np.array([MARKER >> (31 - i) & 1 for i in range(32)], dtype=np.uint8)
BLOCK_BITS = 32 + 8 * N                        # before the convolutional code


def _basis() -> tuple[np.ndarray, np.ndarray, int]:
    """(value -> value in powers of alpha^11, the way back, the polynomial of that field)."""
    f = gf(8, 0x187)
    p = next(p for p in range(0x101, 0x200, 2) if not _xor(f.pow_alpha(11 * i) for i in range(9) if p >> i & 1))
    back = np.array([_xor(f.pow_alpha(11 * i) for i in range(8) if v >> i & 1) for v in range(256)], dtype=np.uint8)
    to = np.zeros(256, dtype=np.uint8)
    to[back] = np.arange(256)
    return to, back, p


def _xor(vs) -> int:
    r = 0
    for v in vs:
        r ^= v
    return r


_TO, _BACK, _POLY = _basis()
_RS = RsBatch(_POLY, 112, N - DATA)


def correct(blocks) -> tuple[np.ndarray, np.ndarray]:
    """(B, 255) uint8 -> (corrected, octets corrected, -1: beyond repair)."""
    w, n = _RS.decode(_TO[np.asarray(blocks, dtype=np.uint8)])
    return _BACK[np.asarray(w)], np.asarray(n)


def coded(bits, before=None) -> np.ndarray:
    """The coded bits, second output inverted; `before`: the six bits sent before them (default zeros)."""
    b = np.concatenate([np.zeros(6, np.uint8) if before is None else np.asarray(before, np.uint8), np.asarray(bits, np.uint8)])
    c = np.asarray(conv_encode(b, GENS, K)).reshape(-1, 2)[6:].copy()
    c[:, 1] ^= 1
    return c.ravel().astype(np.uint8)
