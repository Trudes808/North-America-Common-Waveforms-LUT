"""BCH(31,21) + even parity: the 32-bit codeword of POCSAG and of the FLEX frame information word.

Shared by stage3_demod/waveforms/pocsag.py and flex.py and their encoders (moved from decode_waveforms.py, where
the generator was named POCSAG_GEN).
"""
from __future__ import annotations

import numpy as np

from ..bits import int_to_bits
from .crc import poly_remainder

BCH3121_GEN = 0x769                # BCH(31,21) x^10 + x^9 + x^8 + x^6 + x^5 + x^3 + 1


def bch3121_codeword(msg21: int) -> int:
    """21 info bits -> 32-bit codeword: BCH(31,21) check bits + even parity (POCSAG / FLEX)."""
    bits = int_to_bits(msg21, 21)
    rem = poly_remainder(np.concatenate([bits, np.zeros(10, dtype=np.uint8)]), BCH3121_GEN, 10)
    cw31 = (msg21 << 10) | rem
    parity = bin(cw31).count("1") & 1
    return (cw31 << 1) | parity


def bch3121_check(cw32: int) -> bool:
    bits = int_to_bits(cw32 >> 1, 31)
    return poly_remainder(bits, BCH3121_GEN, 10) == 0 and (bin(cw32).count("1") & 1) == 0


def _syndrome_words() -> np.ndarray:
    """(32,) what each bit of a codeword (first bit first) adds to its 10-bit BCH remainder, and bit 10 its parity."""
    w = [poly_remainder([1] + [0] * (30 - i), BCH3121_GEN, 10) | 1 << 10 for i in range(31)]
    return np.array(w + [1 << 10], dtype=np.int64)


_SYND = _syndrome_words()


def bch3121_check_batch(bits) -> np.ndarray:
    """bch3121_check of every row of (n, 32) codeword bits (first bit = MSB): (n,) bool."""
    b = np.asarray(bits)
    return np.bitwise_xor.reduce(np.where(b != 0, _SYND[None, :], 0), axis=1) == 0
