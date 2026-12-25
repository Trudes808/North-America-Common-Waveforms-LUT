"""The radio header of D-STAR: 39 octets and a CRC-16 (0x1021 reflected from ones, complemented; low octet first), octets least significant bit first, two tail bits, rate-1/2 code of
constraint length 3 (7, 5), written by columns into 24 rows (12 of 28 bits, 12 of 27) and sent row by row, scrambled with x^7 + x^4 + 1 from ones.
The slow data of a voice stream carries the same 41 octets in clear blocks, scrambled with 70 4F 93.
Sources: JARL, D-STAR technical requirements (STD 7.0) 2.1, appendix 2; MMDVM DStarTX.cpp, DStarRX.cpp; MMDVMHost CRC.cpp, DStarDefines.h."""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from ..dsp.hdlc import fcs
from .viterbi_batch import viterbi_batch

CODED = 660
START = np.cumsum([0] + [28] * 12 + [27] * 11)
PLACE = np.array([START[r] + c for c in range(28) for r in range(24) if c < (28 if r < 12 else 27)])      # place on the air of coded bit i
GENS = (0o7, 0o5)
SLOW_XOR = np.unpackbits(np.array([0x70, 0x4F, 0x93], np.uint8), bitorder="little")
NULL_VOICE = np.unpackbits(np.array([0x9E, 0x8D, 0x32, 0x88, 0x26, 0x1A, 0x3F, 0x61, 0xE8], np.uint8), bitorder="little")


def scrambler(n: int) -> np.ndarray:
    s, out = [1] * 7, np.zeros(n, np.uint8)
    for i in range(n):
        b = s[6] ^ s[3]
        out[i] = b
        s = [b] + s[:6]
    return out


SCRAMBLE = scrambler(CODED)


def crc_ok(octets: np.ndarray) -> bool:
    return len(octets) == 41 and fcs(bytes(octets[:39])) == int(octets[39]) | int(octets[40]) << 8


def decode(soft) -> tuple[np.ndarray, np.ndarray]:
    """(octets (H, 41), check passed (H,)) of soft bits (H, 660), > 0 for a 1, NaN where there are none."""
    xp = xp_of(soft)
    if not soft.shape[0]:
        return np.zeros((0, 41), np.uint8), np.zeros(0, bool)
    v = xp.where(xp.isnan(soft), 0, soft) * xp.asarray((2.0 * SCRAMBLE - 1).astype(np.float32))[None, :]      # > 0 for a 0 after descrambling
    bits, _, _ = viterbi_batch(v[:, xp.asarray(PLACE)], 330, end=xp.full(soft.shape[0], 330), K=3, gens=GENS)
    o = np.packbits(to_host(bits)[:, :328].reshape(-1, 41, 8), axis=2, bitorder="little")[:, :, 0]
    return o, np.array([crc_ok(x) for x in o], dtype=bool)


SLOW = {0x3: "position", 0x4: "text", 0x5: "header", 0x8: "fast data", 0x9: "fast data", 0xC: "squelch", 0x6: "filler"}


def slow_blocks(bits: np.ndarray) -> list[np.ndarray]:
    """The six-octet blocks of the 20 data fields (20, 24) between two resynchronisation patterns, descrambled."""
    o = np.packbits((bits ^ SLOW_XOR[None, :]).reshape(20, 3, 8), axis=2, bitorder="little")[:, :, 0]
    return list(o.reshape(10, 6))


def slow_header(blocks: list[np.ndarray]) -> np.ndarray:
    """The octets of the header copy in these blocks (type 5, length in the low four bits)."""
    part = [b[1: 1 + min(int(b[0]) & 0xF, 5)] for b in blocks if int(b[0]) >> 4 == 5]
    return np.concatenate(part)[:41] if part else np.zeros(0, np.uint8)
