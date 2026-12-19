"""Reference transmitter of BLE advertising: legacy advertising PDUs and their on-air bits.

ble_adv_pdu() builds header + AdvA + AD structures, ble_adv_bits() the preamble, access address and whitened PDU +
CRC in transmission order (moved unchanged from decode_waveforms.py; the scenes use them).
SYNTH (BluetoothLeSynth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import bytes_to_bits_lsb
from ...stage3_demod.waveforms.bluetooth_le import BLE_ADV_AA, ble_crc24, ble_whitening_seq
from .. import modulators as _sm
from ._base import Synth, place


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


def ble_adv_bits_air(pdu: bytes, channel: int) -> np.ndarray:
    """ble_adv_bits with the preamble of the standard (Core 5.4 Vol 6 Part B 2.1.1): its last bit differs from the
    access address's first, 0 1 0 1 0 1 0 1 for 0x8E89BED6, as seen on air. ble_adv_bits (kept for the pinned scenes)
    sends the complement, whose last bit equals the AA's first, despite its comment."""
    b = ble_adv_bits(pdu, channel)
    b[:8] = 1 - b[:8]
    return b


# ------------------------------------------------------------------------------------------ test transmitter


class BluetoothLeSynth(Synth):
    """Advertising PDUs (ADV_IND / ADV_NONCONN_IND with a name and random manufacturer data) of one random-static
    advertiser on one random advertising channel, every 4-20 ms over 0.2 s, LE 1M GFSK (h 0.5, BT 0.5)."""

    waveform_id = "bluetooth_le"
    fs = 8e6
    fc_hz = 2402e6                  # channel 37 (a case picks one of the three; negatives use this one)
    bw_hz = 1.2e6
    max_f_off_hz = 60e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        dur = 0.2
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        mac = bytes(int(v) for v in rng.integers(0, 256, 6))
        mac = bytes([mac[0] | 0xC0]) + mac[1:]
        ch = int(rng.choice([37, 38, 39]))
        t, n = 0.001, 0
        while t < dur - 0.01:
            pdu = ble_adv_pdu(mac, 0 if rng.random() < 0.7 else 2, "ARGUS", rng, int(rng.integers(0, 10)))
            sym = ble_adv_bits_air(pdu, ch).astype(np.float64) * 2 - 1
            place(buf, _sm.cpm(sym, 1e6, self.fs, 0.5, 0.5, 2), self.fs, t)
            t += float(rng.uniform(0.004, 0.02))
            n += 1
        fc = {37: 2402e6, 38: 2426e6, 39: 2480e6}[ch]
        return buf, {"mac": ":".join(f"{x:02X}" for x in mac), "channel": ch, "n_packets": n, "fc_hz": fc}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c

    def check(self, truth, d):
        return bool(d.ok and truth["mac"] in d.fields.get("adv_addresses", []) and d.fields.get("channel") == truth["channel"])


SYNTH = BluetoothLeSynth()
