"""Reference transmitter of BLE beacon and item-tracker advertising: several advertisers on one primary advertising
channel, each sending one format as its format definition lays it out (nacw/core/ble/families.py names the sources).

The LE 1M advertising packet is built here from the Core 6.0 Vol 6 Part B text with its own shift registers
(whitening x^7 + x^4 + 1 seeded with 1 and the channel index; CRC-24 0x00065B from 0x555555), independently of the
bluetooth_le receiver this waveform's demodulator uses.
"""
from __future__ import annotations

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place

ADV_AA = 0x8E89BED6
CHANNEL_HZ = {37: 2402e6, 38: 2426e6, 39: 2480e6}


def _bits_lsb(data: bytes) -> list[int]:
    return [(b >> k) & 1 for b in data for k in range(8)]


def _whiten(bits: list[int], channel: int) -> list[int]:
    r = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]          # position 0 = 1, 1..6 = channel MSB..LSB
    out = []
    for b in bits:
        o = r[6]
        out.append(b ^ o)
        r = [o, r[0], r[1], r[2], r[3] ^ o, r[4], r[5]]
    return out


def _crc24(bits: list[int]) -> list[int]:
    r = 0x555555
    for b in bits:
        fb = ((r >> 23) & 1) ^ b
        r = (r << 1) & 0xFFFFFF
        if fb:
            r ^= 0x00065B
    return [(r >> (23 - k)) & 1 for k in range(24)]


def adv_packet_bits(pdu: bytes, channel: int) -> np.ndarray:
    """Preamble (alternating, last bit unlike the AA's first) + AA + whitened (PDU + CRC-24), air order."""
    aa = _bits_lsb(ADV_AA.to_bytes(4, "little"))
    pre = [(i + aa[0]) % 2 for i in range(8)]
    body = _bits_lsb(pdu)
    return np.array(pre + aa + _whiten(body + _crc24(body), channel), dtype=np.uint8)


def ad(typ: int, value: bytes) -> bytes:
    return bytes([len(value) + 1, typ]) + value


def family_ad(name: str, rng) -> bytes:
    """AD structures of one format (random identifiers where the format has them)."""
    r = lambda n: bytes(int(x) for x in rng.integers(0, 256, n))
    flags = ad(0x01, b"\x06")
    if name == "iBeacon":
        return flags + ad(0xFF, b"\x4c\x00" + b"\x02\x15" + r(16) + r(4) + b"\xc5")
    if name == "Apple Find My":
        return ad(0xFF, b"\x4c\x00" + b"\x12\x19" + r(25))
    if name == "Eddystone-UID":
        return flags + ad(0x03, b"\xaa\xfe") + ad(0x16, b"\xaa\xfe" + b"\x00" + b"\xee" + r(16) + b"\x00\x00")
    if name == "Eddystone-URL":
        return flags + ad(0x03, b"\xaa\xfe") + ad(0x16, b"\xaa\xfe" + b"\x10\xee\x03" + b"argus\x07")
    if name == "Google Find My Device":
        return flags + ad(0x16, b"\xaa\xfe" + b"\x40" + r(20) + r(1))
    if name == "Tile":
        return flags + ad(0x03, b"\xed\xfe") + ad(0x16, b"\xed\xfe" + r(10))
    if name == "Samsung SmartTag":
        return flags + ad(0x16, b"\x5a\xfd" + r(20))
    if name == "Exposure Notification":
        return flags + ad(0x03, b"\x6f\xfd") + ad(0x16, b"\x6f\xfd" + r(16) + r(4))
    if name == "Google Fast Pair":
        return flags + ad(0x16, b"\x2c\xfe" + r(3))
    raise ValueError(name)


FAMILIES = ("iBeacon", "Apple Find My", "Eddystone-UID", "Eddystone-URL", "Google Find My Device", "Tile", "Samsung SmartTag",
            "Exposure Notification", "Google Fast Pair")


class BleBeaconsTrackersSynth(Synth):
    """Two or three beacon / tracker advertisers (random formats, random-address types as the formats use them) and one
    plain advertiser on one advertising channel, ADV_NONCONN_IND every 5-20 ms over 0.2 s, LE 1M GFSK (h 0.5, BT 0.5)."""

    waveform_id = "ble_beacons_trackers"
    fs = 8e6
    fc_hz = 2402e6
    bw_hz = 1.2e6
    max_f_off_hz = 60e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        dur = 0.2
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        ch = int(rng.choice([37, 38, 39]))
        names = [str(x) for x in rng.choice(FAMILIES, size=int(rng.integers(2, 4)), replace=False)]
        advs = []
        for nm in names + ["plain"]:
            a = bytearray(int(x) for x in rng.integers(0, 256, 6))
            top = {"iBeacon": 0xC0, "Eddystone-UID": 0xC0, "Eddystone-URL": 0xC0}.get(nm, 0x40)   # static / resolvable private
            a[0] = (a[0] & 0x3F) | top
            data = ad(0x09, b"ARGUS") if nm == "plain" else family_ad(nm, rng)
            advs.append((nm, bytes(a), data[:31]))
        t, n = 0.001, 0
        while t < dur - 0.01:
            nm, a, data = advs[n % len(advs)]
            payload = a[::-1] + data
            pdu = bytes([0x02 | 0x40, len(payload)]) + payload                      # ADV_NONCONN_IND, TxAdd random
            sym = adv_packet_bits(pdu, ch).astype(np.float64) * 2 - 1
            place(buf, _sm.cpm(sym, 1e6, self.fs, 0.5, 0.5, 2), self.fs, t)
            t += float(rng.uniform(0.005, 0.02))
            n += 1
        return buf, {"channel": ch, "families": names, "fc_hz": CHANNEL_HZ[ch], "n_packets": n}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c

    def check(self, truth, d):
        got = d.fields.get("families", {})
        return bool(d.ok and all(f in got for f in truth["families"]) and d.fields.get("channel") == truth["channel"])


SYNTH = BleBeaconsTrackersSynth()
