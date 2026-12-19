"""Reference transmitter of BLE advertising: legacy advertising PDUs and their on-air bits.

ble_adv_pdu() builds header + AdvA + AD structures, ble_adv_bits() the preamble, access address and whitened PDU +
CRC in transmission order (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bytes_to_bits_lsb
from ...stage3_demod.waveforms.bluetooth_le import BLE_ADV_AA, ble_crc24, ble_whitening_seq


def ble_adv_pdu(adv_addr: bytes, pdu_type: int = 0, name: str = "", rng=None, extra_bytes: int = 0) -> bytes:
    """Legacy advertising PDU bytes (header + payload) for ADV_IND / ADV_NONCONN_IND / SCAN_RSP."""
    rng = rng or np.random.default_rng(0)
    payload = bytearray(adv_addr[::-1])           # AdvA transmitted LSB first (reverse of the printed MAC)
    ad = bytearray([2, 0x01, 0x06])               # flags
    if name:
        nb = name.encode()[:20]
        ad += bytes([len(nb) + 1, 0x09]) + nb
    if extra_bytes:
        ad += bytes([extra_bytes + 1, 0xFF]) + bytes(int(x) for x in rng.integers(0, 256, extra_bytes))
    payload += ad
    payload = payload[:37]
    tx_add = 1 if adv_addr[0] & 0xC0 == 0xC0 else 0
    header = bytes([pdu_type & 0xF | (tx_add << 6), len(payload)])
    return header + bytes(payload)


def ble_adv_bits(pdu: bytes, channel: int) -> np.ndarray:
    """Preamble + access address + whitened (PDU + CRC) in transmission order."""
    pdu_bits = bytes_to_bits_lsb(pdu)
    crc = ble_crc24(pdu_bits)
    body = np.concatenate([pdu_bits, crc])
    w = ble_whitening_seq(channel, len(body))
    aa = bytes_to_bits_lsb(BLE_ADV_AA.to_bytes(4, "little"))
    pre = np.array([(i + 1 + int(aa[0])) % 2 for i in range(8)], dtype=np.uint8)   # alternating, ends opposite to AA bit 0
    return np.concatenate([pre, aa, body ^ w])
