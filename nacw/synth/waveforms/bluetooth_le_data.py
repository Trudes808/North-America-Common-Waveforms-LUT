"""Reference transmitter of an LE connection seen on one data channel: central and peripheral PDUs of connection events,
LE 1M or LE 2M, written from the Core 6.0 Vol 6 Part B text with its own shift registers (whitening seeded with the
channel index, CRC-24 0x00065B from the connection's CRCInit), independently of nacw/core/ble/le_phy.py.

Each event: the central's PDU, then 150 us (T_IFS) later the peripheral's; mostly empty PDUs (LLID 1, length 0) whose
NESN / SN bits advance as the standard's acknowledgement scheme does, sometimes an L2CAP or LL control PDU with random
content. Events every 7.5-45 ms (multiples of 1.25 ms), as a hopping connection returns to one channel.
"""
from __future__ import annotations

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place

DATA_CHANNEL_HZ = {k: 2404e6 + 2e6 * k if k <= 10 else 2428e6 + 2e6 * (k - 11) for k in range(37)}


def _lsb(v: int, n: int) -> list[int]:
    return [(int(v) >> k) & 1 for k in range(n)]


def _whiten(bits: list[int], channel: int) -> list[int]:
    r = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = []
    for b in bits:
        o = r[6]
        out.append(b ^ o)
        r = [o, r[0], r[1], r[2], r[3] ^ o, r[4], r[5]]
    return out


def _crc24(bits: list[int], init: int) -> list[int]:
    r = init
    for b in bits:
        fb = ((r >> 23) & 1) ^ b
        r = (r << 1) & 0xFFFFFF
        if fb:
            r ^= 0x00065B
    return [(r >> (23 - k)) & 1 for k in range(24)]


def random_aa(rng) -> int:
    """An access address obeying the main rules of Core 6.0 Vol 6 Part B 2.1.2: not the advertising AA nor within one
    bit of it, no more than six equal bits in a row, more than one transition in the six most significant bits."""
    while True:
        a = int(rng.integers(0, 1 << 32))
        b = format(a, "032b")
        if "0000000" in b or "1111111" in b or bin(a ^ 0x8E89BED6).count("1") <= 1:
            continue
        if sum(b[i] != b[i + 1] for i in range(5)) < 2:
            continue
        return a


def packet_bits(aa: int, crc_init: int, channel: int, llid: int, nesn: int, sn: int, md: int, payload: bytes, rate: float) -> np.ndarray:
    aab = _lsb(aa, 32)
    n_pre = 8 if rate < 1.5e6 else 16
    pre = [(i + aab[0] + n_pre) % 2 for i in range(n_pre)]                  # alternating, last bit unlike AA bit 0
    hdr = _lsb(llid, 2) + [nesn, sn, md, 0, 0, 0] + _lsb(len(payload), 8)
    pdu = hdr + [(b >> k) & 1 for b in payload for k in range(8)]
    return np.array(pre + aab + _whiten(pdu + _crc24(pdu, crc_init), channel), dtype=np.uint8)


class BluetoothLeDataSynth(Synth):
    """One LE connection on one data channel for 0.2 s: 6-14 events, LE 1M or 2M (random), GFSK h 0.5, BT 0.5."""

    waveform_id = "bluetooth_le_data"
    fs = 8e6
    fc_hz = 2440e6                     # data channel 18 (the middle of the band); negatives use it
    bw_hz = 2.0e6
    max_f_off_hz = 60e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 15.0          # the preamble's burst is found from ~12 dB (bursts against an 8 dB margin)
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        dur = 0.2
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        ch = int(rng.integers(0, 37))
        rate = float(rng.choice([1e6, 2e6]))
        aa, init = random_aa(rng), int(rng.integers(0, 1 << 24))
        t = 0.001 + float(rng.uniform(0, 0.005))
        sn_c = nesn_c = sn_p = nesn_p = 0
        n = 0
        while t < dur - 0.003:
            for role in (0, 1):
                if role == 0:
                    llid, pl = (1, b"") if rng.random() < 0.7 else (int(rng.choice([2, 3])), bytes(int(x) for x in rng.integers(0, 256, int(rng.integers(1, 27)))))
                    bits = packet_bits(aa, init, ch, llid, nesn_c, sn_c, 0, pl, rate)
                    sn_c ^= 1
                    nesn_p ^= 1
                else:
                    llid, pl = (1, b"") if rng.random() < 0.8 else (2, bytes(int(x) for x in rng.integers(0, 256, int(rng.integers(1, 20)))))
                    bits = packet_bits(aa, init, ch, llid, nesn_p, sn_p, 0, pl, rate)
                    sn_p ^= 1
                    nesn_c ^= 1
                x = _sm.cpm(bits.astype(np.float64) * 2 - 1, rate, self.fs, 0.5, 0.5, 2)
                place(buf, x, self.fs, t)
                t += len(bits) / rate + 150e-6
                n += 1
            t += 1.25e-3 * int(rng.integers(6, 36))
        return buf, {"aa": aa, "crc_init": init, "channel": ch, "rate": rate, "n_packets": n, "fc_hz": DATA_CHANNEL_HZ[ch]}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c

    def check(self, truth, d):
        lk = d.fields.get("links", {}).get(f"{truth['aa']:08X}")
        return bool(d.ok and lk and lk["crc_init"] == f"{truth['crc_init']:06X}" and d.variant == f"{truth['rate'] / 1e6:.0f}M")


SYNTH = BluetoothLeDataSynth()
