"""Golay codes: the cyclic (23,12,7), the extended (24,12,8) and its shortened forms (DMR slot type (20,8), P25 (18,6)).

Generator g(x) = x^11 + x^10 + x^6 + x^5 + x^4 + x^2 + 1 (0xC75, 6165 octal; ETSI TS 102 361-1 B.3.1, TIA-102.BAAA).
Codewords are integers, data in the high bits, MSB first on air:

    (23,12)   cw23 = data12 << 11 | rem(data12 x^11 mod g)
    (24,12)   cw24 = cw23 << 1 | even parity of cw23
    (n, k) shortened from (24,12):  the 12 - k leading data bits are zero and not sent:
              DMR slot type Golay(20,8): data8 (colour code 4 | data type 4) | 11 parity | 1 overall parity;
              checked against MMDVMHost Golay2087.cpp (ENCODING_TABLE_2087[1] = 0xB08E is this layout, low byte first).

The (23,12) code is perfect: every 11-bit syndrome has one coset leader of weight <= 3, so `decode23` corrects
up to three errors. A shortened word decodes as the full word with zeros in front; a correction that lands in
the zero part means the word is not near a codeword (rejected). The extended parity bit detects a fourth error.

`decode_bits(n, k, e)`: integrity of a word that decoded with e corrections = (n - k) - log2 V_2(n, e).
"""
from __future__ import annotations

import math
from functools import lru_cache

GOLAY_GEN = 0xC75                    # degree 11


def _rem(v: int, nbits: int) -> int:
    """Remainder of the nbits-bit polynomial v (MSB = highest order) modulo GOLAY_GEN."""
    for i in range(nbits - 1, 10, -1):
        if (v >> i) & 1:
            v ^= GOLAY_GEN << (i - 11)
    return v & 0x7FF


def encode23(data12: int) -> int:
    d = int(data12) & 0xFFF
    return (d << 11) | _rem(d << 11, 23)


def encode24(data12: int) -> int:
    c = encode23(data12)
    return (c << 1) | (bin(c).count("1") & 1)


def syndrome23(cw23: int) -> int:
    return _rem(int(cw23) & 0x7FFFFF, 23)


@lru_cache(maxsize=1)
def _table23() -> dict[int, int]:
    """syndrome -> error pattern of weight <= 3 (2048 entries: the code is perfect)."""
    t = {0: 0}
    n = 23
    for i in range(n):
        e1 = 1 << i
        t.setdefault(syndrome23(e1), e1)
    for i in range(n):
        for j in range(i + 1, n):
            e2 = (1 << i) | (1 << j)
            t.setdefault(syndrome23(e2), e2)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                e3 = (1 << i) | (1 << j) | (1 << k)
                t.setdefault(syndrome23(e3), e3)
    assert len(t) == 2048
    return t


def decode23(cw23: int) -> tuple[int, int]:
    """(corrected 23-bit word, number of bit errors corrected 0..3). Never fails (perfect code)."""
    e = _table23()[syndrome23(cw23)]
    return (int(cw23) ^ e) & 0x7FFFFF, bin(e).count("1")


def decode24(cw24: int) -> tuple[int | None, int]:
    """(corrected 24-bit word, errors corrected) or (None, -1) when the overall parity shows a fourth error."""
    c23, e = decode23(int(cw24) >> 1)
    p = int(cw24) & 1
    want = bin(c23).count("1") & 1
    e_tot = e + (p != want)
    if e_tot > 3:
        return None, -1
    return (c23 << 1) | want, e_tot


def encode_short(data: int, k: int) -> int:
    """Shortened extended Golay (24 - (12 - k), k): k data bits | 11 parity | 1 overall parity."""
    c = encode24(int(data) & ((1 << k) - 1))
    return c & ((1 << (12 + k)) - 1)


def decode_short(cw: int, k: int, max_errors: int = 3) -> tuple[int | None, int]:
    """Decode a shortened extended Golay word of 12 + k bits: (data k bits, errors corrected) or (None, -1) when the
    word is more than max_errors from a codeword, or a correction falls in the (zero) shortened part."""
    n = 12 + k
    full = int(cw) & ((1 << n) - 1)                 # leading 12 - k zeros are implicit
    c24, e = decode24(full)
    if c24 is None or e > max_errors or (c24 >> n):
        return None, -1
    return c24 >> 12, e


def encode2087(data8: int) -> int:
    """DMR slot type: Golay(20,8) word (colour code << 4 | data type) -> 20 bits."""
    return encode_short(data8, 8)


def decode2087(cw20: int, max_errors: int = 3) -> tuple[int | None, int]:
    return decode_short(cw20, 8, max_errors)


def decode_bits(n: int, k: int, e: int) -> float:
    """Integrity bits of one (n, k) word that decoded after e corrections: (n - k) - log2 sum_{i<=e} C(n, i), >= 0."""
    return max(0.0, (n - k) - math.log2(sum(math.comb(n, i) for i in range(int(e) + 1))))
