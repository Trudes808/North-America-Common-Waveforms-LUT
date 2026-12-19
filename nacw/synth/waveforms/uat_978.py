"""Reference transmitter of UAT: a 36-bit sync word followed by random payload bits.

Encoder for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...stage3_demod.waveforms.uat_978 import UAT_SYNC_ADSB, UAT_SYNC_UPLINK


def uat_frame_bits(uplink: bool, n_bits: int, rng) -> np.ndarray:
    sync = int_to_bits(UAT_SYNC_UPLINK if uplink else UAT_SYNC_ADSB, 36)
    return np.concatenate([sync, rng.integers(0, 2, max(n_bits - 36, 0)).astype(np.uint8)])
