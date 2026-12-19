"""Bit slicing of the 2-FSK paging protocols (POCSAG, FLEX) at one common rate.

PAGING_FS is a multiple of every POCSAG / FLEX bit rate; _paging_bits_all_phases slices a demodulated waveform at
several bit phases and both polarities. Shared by stage3_demod/waveforms/pocsag.py and flex.py (moved unchanged
from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from .basic import slice_bits

PAGING_FS = 76800.0                # 64 / 32 / 150 samples per bit at 1200 / 2400 / 512; 48 at 1600 (FLEX)


def _paging_bits_all_phases(f: np.ndarray, sps_: int):
    """Bit streams for every bit phase (step sps_/8) and both polarities."""
    out = []
    for ph in range(0, sps_, max(1, sps_ // 8)):
        b = slice_bits(f, sps_, ph, 0, (len(f) - ph) // sps_)
        out.append((ph, False, b))
        out.append((ph, True, 1 - b))
    return out
