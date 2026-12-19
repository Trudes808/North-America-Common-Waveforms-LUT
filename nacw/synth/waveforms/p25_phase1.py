"""Reference transmitter of P25 phase 1: frame sync + NID codeword + payload, with status symbols.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.dsp.fsk4 import dibits_to_symbols
from ...core.fec.crc import poly_remainder
from ...stage3_demod.waveforms.p25_phase1 import P25_BCH_GEN, P25_FS


def p25_nid_codeword(nac: int, duid: int) -> np.ndarray:
    """64 bits: BCH(63,16) codeword of NAC (12) | DUID (4) plus one parity bit."""
    info = int_to_bits(((nac & 0xFFF) << 4) | (duid & 0xF), 16)
    rem = poly_remainder(np.concatenate([info, np.zeros(47, dtype=np.uint8)]), P25_BCH_GEN, 47)
    cw = np.concatenate([info, int_to_bits(rem, 47)])
    parity = int(cw.sum()) & 1
    return np.concatenate([cw, np.array([parity], dtype=np.uint8)])


def p25_frame_symbols(nac: int, duid: int, n_payload_dibits: int, rng) -> np.ndarray:
    """FS + NID + random payload with status dibits inserted after every 35 dibits (from the frame start)."""
    data = np.concatenate([dibits_to_symbols(int_to_bits(P25_FS, 48)), dibits_to_symbols(p25_nid_codeword(nac, duid)),
                           dibits_to_symbols(rng.integers(0, 2, 2 * n_payload_dibits).astype(np.uint8))])
    out = []
    for i, s in enumerate(data):
        out.append(s)
        if (len(out) + 1) % 36 == 0:                 # position 35, 71, ... (0-based) is a status symbol
            out.append(3.0)                          # status 01 = inbound / idle
    return np.array(out, dtype=np.float64)
