"""Reference transmitter of IEEE 802.15.4 O-QPSK: MAC frames, PPDU symbols, chips and the half-sine waveform.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py);
oqpsk_chips_waveform is the decoder's reference model and is re-exported from the stage-3 module.
"""
from __future__ import annotations

import numpy as np

from ...core.fec.crc import crc16_kermit
from ...stage3_demod.waveforms.ieee802154_oqpsk import ZB_CHIPS, oqpsk_chips_waveform  # noqa: F401  (re-export)


def zigbee_frame_bytes(payload: bytes, seq: int, pan: int, dst: int, src: int, frame_type: int = 1) -> bytes:
    """MAC frame (FCF data frame, short addresses, PAN compression) + FCS, as PSDU bytes."""
    fcf = frame_type | (1 << 6) | (2 << 10) | (2 << 14)        # PAN id compression, dst/src short addresses
    mhr = fcf.to_bytes(2, "little") + bytes([seq & 0xFF]) + pan.to_bytes(2, "little") + dst.to_bytes(2, "little") + src.to_bytes(2, "little")
    body = mhr + payload
    fcs = crc16_kermit(body)
    return body + fcs.to_bytes(2, "little")


def zigbee_ppdu_symbols(psdu: bytes) -> np.ndarray:
    """Preamble (8 x 0) + SFD 0xA7 + PHR (length) + PSDU as 4-bit symbols (low nibble first)."""
    out = [0] * 8 + [7, 10]
    for by in bytes([len(psdu) & 0x7F]) + psdu:
        out += [by & 0xF, by >> 4]
    return np.array(out, dtype=np.int64)


def zigbee_chips(symbols: np.ndarray) -> np.ndarray:
    return ZB_CHIPS[symbols].ravel()
