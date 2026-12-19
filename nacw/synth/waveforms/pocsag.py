"""Reference transmitter of POCSAG: preamble, batches of sync + address / message codewords.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.fec.bch import bch3121_codeword
from ...stage3_demod.waveforms.pocsag import POCSAG_IDLE, POCSAG_SYNC


def pocsag_address_codeword(ric: int, func: int) -> int:
    return bch3121_codeword(((ric >> 3) << 2) | (func & 3))      # bit 0 of the 21 = 0 (address) is the MSB here


def pocsag_message_codeword(data20: int) -> int:
    return bch3121_codeword((1 << 20) | (data20 & 0xFFFFF))


def pocsag_stream(rng, n_batches: int = 4, preamble_bits: int = 576) -> tuple[np.ndarray, list[int]]:
    """Preamble + n batches (sync + 8 frames x 2 codewords) with a few pages; returns (bits, RICs)."""
    rics = []
    words = []
    for _ in range(n_batches):
        words.append(POCSAG_SYNC)
        frame_words = [POCSAG_IDLE] * 16
        n_pages = int(rng.integers(1, 4))
        for _ in range(n_pages):
            ric = int(rng.integers(1000, 2 ** 21 - 1))
            fr = ric & 7
            if frame_words[2 * fr] != POCSAG_IDLE:
                continue
            frame_words[2 * fr] = pocsag_address_codeword(ric, int(rng.integers(0, 4)))
            rics.append(ric)
            k = 2 * fr + 1
            for _ in range(int(rng.integers(1, 5))):
                if k >= 16:
                    break
                frame_words[k] = pocsag_message_codeword(int(rng.integers(0, 1 << 20)))
                k += 1
        words += frame_words
    bits = [np.array([(i + 1) % 2 for i in range(preamble_bits)], dtype=np.uint8)] + [int_to_bits(w, 32) for w in words]
    return np.concatenate(bits), rics
