"""The coded block of MDC1200: 4 octets (operation, argument, 16-bit unit number), CRC-16, a zero octet; a systematic rate-1/2 convolutional code of constraint length 7 (parity of the
bits 0, 2, 5 and 6 back), all octets least significant bit first; 112 bits written into 16 columns of 7 and sent row by row.
Source: M. Kaufman, mdc-encode-decode (mdc_encode.c _enc_str, mdc_common.c _docrc, mdc_decode.c _procbits)."""
from __future__ import annotations

import numpy as np

from ..backend import to_host, xp_of
from .viterbi_batch import viterbi_batch

BLOCK = 112
K, GENS = 7, (0o100, 0o123)
PLACE = np.array([(i % 7) * 16 + i // 7 for i in range(BLOCK)])      # place on the air of coded bit i: 56 information bits, then 56 parity bits
DOUBLE = (0x35, 0x55)                                                # operations whose packet has a second block


def crc(octets) -> int:
    """Over the octets least significant bit first, from zero, complemented: 0x1021 reflected."""
    r = 0
    for v in octets:
        for j in range(8):
            r = (r >> 1) ^ (0x8408 if (r ^ (int(v) >> j)) & 1 else 0)
    return r ^ 0xFFFF


def decode(soft) -> tuple[np.ndarray, np.ndarray]:
    """(octets (H, 7), CRC passed (H,)) of soft bits (H, 112), > 0 for a 1."""
    xp = xp_of(soft)
    if not soft.shape[0]:
        return np.zeros((0, 7), np.uint8), np.zeros(0, bool)
    c = soft[:, xp.asarray(PLACE)]
    llr = -xp.stack([c[:, :56], c[:, 56:]], axis=2).reshape(c.shape[0], BLOCK)
    bits, _, _ = viterbi_batch(llr, 56, end=xp.full(c.shape[0], 56), K=K, gens=GENS)
    o = np.packbits(to_host(bits).reshape(-1, 7, 8), axis=2, bitorder="little")[:, :, 0]
    ok = np.array([crc(v[:4]) == int(v[4]) | int(v[5]) << 8 and v[6] == 0 for v in o], dtype=bool)
    return o, ok
