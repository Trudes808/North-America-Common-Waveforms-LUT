"""Reference transmitter of FLEX: sync 1, the frame information word and the rest of a 1.875 s frame.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.fec.bch import bch3121_codeword
from ...stage3_demod.waveforms.flex import FLEX_MARKER


def flex_fiw(cycle: int, frame: int) -> int:
    """Frame Information Word: 4-bit checksum (nibble sum = 0xF) | cycle 4 | frame 7 | fix3 6 (21 bits) -> BCH 32."""
    fiw = (cycle << 4) | (frame << 8)          # fix3 = 0
    s = 0
    for sh in (4, 8, 12, 16):
        s += (fiw >> sh) & 0xF
    s += (fiw >> 20) & 1
    chk = (0xF - s) & 0xF
    fiw |= chk
    return bch3121_codeword(fiw & 0x1FFFFF)


def flex_frame_bits(cycle: int, frame: int, rng, mode_word: int = 0x870C) -> np.ndarray:
    """Sync 1 (bit sync + A + marker + ~A) + FIW (dotting + word) + the rest of the 1.875 s frame as random 1600 bps bits."""
    bitsync = np.array([(i % 2) for i in range(32)], dtype=np.uint8)
    A = int_to_bits(mode_word, 16)
    sync = np.concatenate([bitsync, A, int_to_bits(FLEX_MARKER, 32), 1 - A])
    dotting = np.array([(i % 2) for i in range(16)], dtype=np.uint8)
    fiw = int_to_bits(flex_fiw(cycle, frame), 32)
    head = np.concatenate([sync, dotting, fiw])
    n_total = 3000                                 # 1.875 s x 1600
    rest = rng.integers(0, 2, n_total - len(head)).astype(np.uint8)
    return np.concatenate([head, rest])
