"""Reference transmitter of DMR: one 264-bit burst (payload, 48-bit sync, payload) as 4-level symbols.

Encoder for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.dsp.fsk4 import dibits_to_symbols
from ...stage3_demod.waveforms.dmr import DMR_SYNCS


def dmr_burst_symbols(sync_name: str, rng) -> np.ndarray:
    """One 264-bit burst: 108 payload bits + 48 sync bits + 108 payload bits (132 dibits, 27.5 ms)."""
    sync = dibits_to_symbols(int_to_bits(DMR_SYNCS[sync_name], 48))
    pay = lambda: dibits_to_symbols(rng.integers(0, 2, 108).astype(np.uint8))  # noqa: E731
    return np.concatenate([pay(), sync, pay()])
