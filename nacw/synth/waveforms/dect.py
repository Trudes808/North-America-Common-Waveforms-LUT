"""Reference transmitter of DECT: a P32 packet (S-field, A-field with R-CRC, random B-field).

Encoder for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bytes_to_bits_msb, int_to_bits
from ...stage3_demod.waveforms.dect import DECT_SYNC_PP, DECT_SYNC_RFP, dect_rcrc


def dect_packet_bits(rfp: bool, rfpi: bytes | None, rng) -> np.ndarray:
    """P32 packet: S-field + A-field (header TA=3 identity with RFPI, or TA=0) + R-CRC + random B-field + X-CRC (random)."""
    s = int_to_bits(DECT_SYNC_RFP if rfp else DECT_SYNC_PP, 32)
    if rfpi is not None:
        header = (3 << 5) | (0 << 4) | (0 << 1)        # TA=3 (Nt), Q1=0, BA=000, Q2=0
        tail = bytes_to_bits_msb(rfpi)
    else:
        header = (0 << 5) | (0 << 1)                   # TA=0 Ct
        tail = rng.integers(0, 2, 40).astype(np.uint8)
    a48 = np.concatenate([int_to_bits(header, 8), tail])
    a = np.concatenate([a48, int_to_bits(dect_rcrc(a48), 16)])
    b = rng.integers(0, 2, 320 + 4).astype(np.uint8)
    return np.concatenate([s, a, b])
