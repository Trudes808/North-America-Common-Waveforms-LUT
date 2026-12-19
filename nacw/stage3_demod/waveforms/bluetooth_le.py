"""Bluetooth LE advertising channels 37/38/39: access address, de-whitening, CRC-24, AdvA / PDU type / name.

Stage-3 demodulator of LE 1M advertising: GFSK frequency discrimination, the advertising access address searched at
every bit phase, de-whitening with the channel's sequence and the 24-bit CRC; the advertiser address, PDU types and
local names are read from passing PDUs. Moved from decode_waveforms.py (decode_ble_adv).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_lsb_to_bytes, bytes_to_bits_lsb, find_pattern, hamming, int_to_bits
from ...core.dsp.basic import center, find_bursts, inst_freq, lowpass, remove_dc, resample, slice_bits
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "bluetooth_le"


BLE_ADV_AA = 0x8E89BED6
BLE_ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}
BLE_PDU_TYPES = {0: "ADV_IND", 1: "ADV_DIRECT_IND", 2: "ADV_NONCONN_IND", 3: "SCAN_REQ", 4: "SCAN_RSP", 5: "CONNECT_IND", 6: "ADV_SCAN_IND", 7: "ADV_EXT_IND"}


def ble_whitening_seq(channel: int, n: int) -> np.ndarray:
    """Core spec Vol 6 Part B 3.2: x^7 + x^4 + 1, position 0 = 1, positions 1..6 = channel index MSB..LSB,
    output taken from position 6."""
    p = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = np.zeros(n, dtype=np.uint8)
    for k in range(n):
        o = p[6]
        out[k] = o
        p = [o, p[0], p[1], p[2], p[3] ^ o, p[4], p[5]]
    return out


def ble_crc24(bits: np.ndarray, init: int = 0x555555) -> np.ndarray:
    """Core spec Vol 6 Part B 3.1.1 LFSR; returns the 24 transmitted CRC bits (position 23 first)."""
    state = init
    for b in bits:
        fb = ((state >> 23) & 1) ^ int(b)
        state = ((state << 1) & 0xFFFFFF)
        if fb:
            state ^= 0x00065B
    return int_to_bits(state, 24)


def decode_ble_adv(y: np.ndarray, fs: float, channel: int) -> DemodResult:
    """GFSK 1 Mbps on an advertising channel: access address search per bit phase, de-whitening, CRC-24."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    y8, fs8 = resample(y, fs, 8e6)
    y8 = lowpass(y8, fs8, 1.1e6)
    segs = find_bursts(y8, fs8, 4e-6, 40e-6, gap_s=2e-6)
    y8, f_off = center(y8, fs8, segs)
    y8 = lowpass(y8, fs8, 0.75e6)
    sps_ = 8
    f = inst_freq(y8, fs8)
    aa = bytes_to_bits_lsb(BLE_ADV_AA.to_bytes(4, "little"))
    d.fields["carrier_offset_hz"] = round(f_off)
    addrs, types, names = {}, {}, set()
    n_ok = 0
    for a, b in segs[:3000]:
        if b - a > int(20e-3 * fs8):
            b = a + int(20e-3 * fs8)
        fseg = remove_dc(f[a:b])
        hits = []                                   # (bit position, phase) of access addresses, all phases
        for ph in range(sps_):
            bits = slice_bits(fseg, sps_, ph, 0, (b - a) // sps_)
            for pos in find_pattern(bits, aa, 1):
                hits.append((pos * sps_ + ph, ph, bits, pos + 32))
        hits.sort()
        done_until = -1
        for samp, ph, bits, start in hits:
            if samp < done_until:
                continue
            d.n_tried += 1
            body = bits[start:]
            if len(body) < 16 + 24:
                continue
            w = ble_whitening_seq(channel, len(body))
            dw = body ^ w
            hdr = bits_lsb_to_bytes(dw[:16])
            pdu_type, length = hdr[0] & 0xF, hdr[1]
            if length > 255 or 16 + 8 * length + 24 > len(dw):
                continue
            pdu_bits = dw[: 16 + 8 * length]
            crc_rx = dw[16 + 8 * length: 16 + 8 * length + 24]
            if hamming(ble_crc24(pdu_bits), crc_rx) != 0:
                continue
            done_until = samp + (16 + 8 * length + 24) * sps_
            n_ok += 1
            payload = bits_lsb_to_bytes(pdu_bits[16:])
            types[BLE_PDU_TYPES.get(pdu_type, str(pdu_type))] = types.get(BLE_PDU_TYPES.get(pdu_type, str(pdu_type)), 0) + 1
            if pdu_type in (0, 1, 2, 4, 6) and len(payload) >= 6:
                adv = ":".join(f"{x:02X}" for x in payload[5::-1])
                addrs[adv] = addrs.get(adv, 0) + 1
                i = 6
                while i + 1 < len(payload):
                    ln, typ = payload[i], payload[i + 1]
                    if ln == 0 or i + 1 + ln > len(payload):
                        break
                    if typ in (0x08, 0x09):
                        try:
                            names.add(payload[i + 2: i + 1 + ln].decode("utf-8", "replace"))
                        except Exception:  # noqa: BLE001
                            pass
                    i += 1 + ln
    d.n_ok = n_ok
    d.ok = n_ok >= 1
    d.fields.update({"channel": channel, "adv_addresses": [k for k, _ in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]], "pdu_types": types,
                "names": sorted(names)[:8], "bursts": len(segs)})
    if d.ok:
        d.evidence = f"{n_ok} LE advertising PDUs with valid CRC on ch {channel} (" + ", ".join(f"{k} x{v}" for k, v in sorted(types.items())) + \
            f"), {len(addrs)} advertisers" + (f", names {', '.join(sorted(names)[:3])}" if names else "")
        d.variant = "1M"
    d.integrity_bits = integrity_bits(24 * n_ok, d.n_tried)            # CRC-24 per PDU
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class BluetoothLe(Demodulator):
    """LE 1M advertising PDUs on the three primary advertising channels."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE advertising (1M)"
    bandwidth_hz = 2e6
    oversample = 2.0
    centre_rule = "set:2402e6,2426e6,2480e6:1.3e6"
    min_snr_db = 6.0
    integrity = "CRC-24 (polynomial 0x65B, init 0x555555) over the de-whitened PDU"
    open_fields = ("carrier_offset_hz", "channel", "adv_addresses", "pdu_types", "names", "bursts")
    encryption = "none for legacy advertising PDUs (link-layer encryption applies to connections, which are not followed)"
    sources = ("Bluetooth Core Specification 5.4 Vol 6 Part B",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_ble_adv(iq, fs, BLE_ADV_CHANNELS.get(fc, 37))     # channel index from the centre


DEMODULATOR = BluetoothLe()
