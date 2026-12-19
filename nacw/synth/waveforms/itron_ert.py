"""Reference transmitter of Itron ERT: SCM and SCM+ packets and their Manchester chips.

Encoders for the synthetic scenes and the decoder round-trip test (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bits_to_int, bytes_to_bits_msb, int_to_bits
from ...core.fec.crc import crc16_ccitt_false, crc16_poly
from ...stage3_demod.waveforms.itron_ert import SCM_PREAMBLE


def scm_packet(ert_id: int, ert_type: int, consumption: int, tamper_phy: int = 0, tamper_enc: int = 0) -> np.ndarray:
    """96 bits: preamble 21 | id[25:24] 2 | reserved 1 | tamper_phy 2 | type 4 | tamper_enc 2 | consumption 24 | id[23:0] 24 | BCH 16."""
    bits = np.concatenate([int_to_bits(SCM_PREAMBLE, 21), int_to_bits((ert_id >> 24) & 3, 2), np.zeros(1, dtype=np.uint8), int_to_bits(tamper_phy, 2),
                           int_to_bits(ert_type, 4), int_to_bits(tamper_enc, 2), int_to_bits(consumption & 0xFFFFFF, 24), int_to_bits(ert_id & 0xFFFFFF, 24)])
    data = bits_to_int(bits).to_bytes(10, "big")                    # 80 bits
    crc = crc16_poly(data[2:10], 0x6F63, 0)
    return np.concatenate([bits, int_to_bits(crc, 16)])


def scmplus_packet(endpoint_id: int, endpoint_type: int, consumption: int, tamper: int = 0, xorout: int = 0x1D0F) -> np.ndarray:
    body = bytes([0x16, 0xA3, 0x1E, endpoint_type & 0xFF]) + endpoint_id.to_bytes(4, "big") + consumption.to_bytes(4, "big") + tamper.to_bytes(2, "big")
    crc = crc16_ccitt_false(body[2:], 0xFFFF) ^ xorout
    return np.concatenate([bytes_to_bits_msb(body), int_to_bits(crc, 16)])


def ert_manchester_chips(bits: np.ndarray) -> np.ndarray:
    """bit 1 -> (1, 0), bit 0 -> (0, 1) chips (the rtlamr matched filter convention)."""
    out = np.zeros(2 * len(bits), dtype=np.float32)
    out[0::2] = bits
    out[1::2] = 1 - bits
    return out
