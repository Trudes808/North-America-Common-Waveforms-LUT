"""The short block codes of the Iridium downlink bursts, as far as they say which kind of burst it is (stage 3 of `iridium`).

A burst's data symbols are phase changes, two bits each: 0 is 00, +90 degrees 10, 180 degrees 11, -90 degrees 01. A block is spread over the symbols and read from its last
symbol backwards: of 48 symbols every third is one word (ring alert), of 32 every second (broadcast). A word is BCH(31,21) and an even parity bit.

    ring alert     symbols 0 .. 47: three words. 63 bits: satellite 7, beam 6, a place 36, timing 14. What follows them (pages) is not read here or anywhere in the library.
    broadcast      symbols 0 .. 2: six bits with four of check; symbols 3 .. 34: two words. Kind 0: satellite 7, beam 6, and how the channel is set.
    traffic        symbols 0 .. 22: the link control word, 7 + 13 (one bit of the code word is not sent) + 26 bits with 4, 8 and 5 of check. Checked, never returned.

Sources: the BCH(31,21) generator of the ring alert, its 21-bit blocks and their interleaving by three: arXiv 2402.05042 section II-B; blocks read backwards in steps of a symbol, parity as the
32nd bit: the 31C3 talk "Iridium Pager Hacking" (2014), slides "Interleaving" and "Error correction"; the order of the ring alert's fields, the broadcast's six bits and the whole link
control word: one source, the notes of muccc/iridium-toolkit (used as a description; nothing copied).
"""
from __future__ import annotations

import math

import numpy as np

RING = 0b10010110111             # x^10 + x^7 + x^5 + x^4 + x^2 + x + 1
HEAD = 0b11101                   # (7,3), four check bits; one source
LINK2, LINK3 = 0b111010001, 0b101001      # eight and five check bits; one source
PERIODS = (1, 2, 3, 4)


def remainder(bits, poly: int) -> int:
    r, top = 0, poly.bit_length() - 1
    for b in bits:
        r = r << 1 | int(b)
        if r >> top:
            r ^= poly
    return r


_SYND = np.array([remainder([1] + [0] * (30 - i), RING) | 1 << 10 for i in range(31)] + [1 << 10], dtype=np.int64)
_FIX = {0: ()}
_FIX.update({int(_SYND[i]): (i,) for i in range(32)})
for _i in range(32):
    for _j in range(_i):
        _FIX.setdefault(int(_SYND[_i] ^ _SYND[_j]), (_i, _j))
WORTH = tuple(11.0 - math.log2(math.comb(32, e)) for e in range(3))      # check bits of a word net of the errors looked for: 11, 6, 2


def word(bits) -> tuple:
    """(the word mended or None, errors mended) of 32 bits."""
    b = np.array(bits, dtype=np.uint8)
    at = _FIX.get(int(np.bitwise_xor.reduce(np.where(b, _SYND, 0))))
    if at is None:
        return None, 0
    b[list(at)] ^= 1
    return b, len(at)


def dull(changes) -> bool:
    """Phase changes that repeat every one to four symbols: idle, a carrier, a test pattern. Every code here is linear, so some of these pass (zeros always): none of them counts."""
    c = np.asarray(changes)
    return any(np.array_equal(c[p:], c[:-p]) for p in PERIODS)


def pairs(changes) -> np.ndarray:
    """(n, 2) bits of n phase changes in quarter turns."""
    c = np.asarray(changes) % 4
    return np.stack([(c == 1) | (c == 2), (c == 2) | (c == 3)], axis=-1).astype(np.uint8)


def words(changes, n: int) -> tuple:
    """The n words spread over 16 n symbols: (list of words mended, errors, check bits net of them), or None where one cannot be read."""
    p = pairs(changes)
    out = [word(p[16 * n - 1 - k::-n].reshape(-1)) for k in range(n)]
    if any(w is None for w, _ in out):
        return None
    return [w for w, _ in out], sum(e for _, e in out), sum(WORTH[e] for _, e in out)


def number(bits) -> int:
    return int("".join(str(int(b)) for b in bits), 2)


def says_nothing(words: list) -> bool:
    """Whether every one of the words, as mended, is all zeros or all ones: both are words of the code, and a constant with a wrong bit or two (which `dull` lets through) is mended into one."""
    return all(w.min() == w.max() for w in words)


def ring_alert(changes):
    """{satellite, beam, bits, mended} of a ring alert's first 48 symbols, or None. The places in it are not returned."""
    if len(changes) < 48 or dull(changes[:48]):
        return None
    got = words(changes[:48], 3)
    if got is None or not got[0][0][:21].any() or says_nothing(got[0]):
        return None
    a = got[0][0]
    return {"satellite": number(a[:7]), "beam": number(a[7:13]), "bits": got[2], "mended": got[1]}


def broadcast(changes):
    """{satellite, beam (kind 0), bits, mended} of a broadcast burst's first 35 symbols, or None."""
    if len(changes) < 35 or dull(changes[3:35]):
        return None
    h = pairs(changes[:3])[:, ::-1].reshape(-1)                      # (these six bits are read the second of each symbol first)
    if remainder(h, HEAD):
        return None
    got = words(changes[3:35], 2)
    if got is None or not got[0][0][:21].any() or says_nothing(got[0]):
        return None
    a, out = got[0][0], {"bits": 4.0 + got[2], "mended": got[1]}
    if not h.any():
        out.update(satellite=number(a[:7]), beam=number(a[7:13]))
    return out


LINK_ORDER = [q - i for q in range(40, 3, -4) for i in (0, 1)] + [41] + [q - i for q in range(38, 1, -4) for i in (0, 1)] + [46, 45, 44, 43, 42]


def link_control(changes) -> float:
    """Check bits of the link control word in the first 23 symbols: 16 (four, eight less the bit guessed, five) where all three parts are right, else 0."""
    if len(changes) < 23 or dull(changes[:23]):
        return 0.0
    b = pairs(changes[:23])[:, ::-1].reshape(-1)[np.array(LINK_ORDER) - 1]
    if remainder(b[:7], HEAD) or remainder(b[20:], LINK3) or all(remainder(np.append(b[7:20], x), LINK2) for x in (0, 1)):
        return 0.0
    return 16.0 if b[:7].any() or b[7:20].any() else 0.0
