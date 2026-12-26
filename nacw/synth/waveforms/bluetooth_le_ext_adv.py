"""Reference transmitter of Bluetooth 5 extended advertising, apart from the receiver: the packet's shift registers are written from the specification's text (as in the beacon transmitter), the code of LE Coded
is a sum over a string of bits. Addresses and data are random numbers.

SYNTH: 80 ms of one channel: AUX_ADV_IND packets of one advertising set in one PHY, every 8 to 15 ms, on a secondary channel (LE Coded also on a primary one).
"""
from __future__ import annotations

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place

ADV_AA = 0x8E89BED6

PHYS = ("1M", "2M", "Coded S=8", "Coded S=2")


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


def ad(typ: int, value: bytes) -> bytes:
    return bytes([len(value) + 1, typ]) + value


def channel_hz(ch: int) -> float:
    return {37: 2402e6, 38: 2426e6, 39: 2480e6}.get(ch, 2404e6 + 2e6 * ch + (2e6 if ch > 10 else 0))


def aux_adv_ind(rng, data: bytes) -> bytes:
    """ADV_EXT_IND-type PDU with AdvA, AdvDataInfo and transmit power in the extended header (Core 6.0 Vol 6 Part B 2.3.4)."""
    rnd = lambda n: bytes(int(x) for x in rng.integers(0, 256, n))  # noqa: E731
    ext = bytes([0b1001001]) + rnd(6) + rnd(2) + bytes([4])
    body = bytes([len(ext)]) + ext + data
    return bytes([0x47, len(body)]) + body


def convolve(bits: list[int]) -> list[int]:
    """1 + x + x2 + x3 and 1 + x2 + x3, from zeros."""
    b = [0, 0, 0] + [int(x) for x in bits]
    return [v % 2 for i in range(3, len(b)) for v in (b[i] + b[i - 1] + b[i - 2] + b[i - 3], b[i] + b[i - 2] + b[i - 3])]


def symbols(pdu: bytes, ch: int, phy: str) -> list[int]:
    aa, body = _bits_lsb(ADV_AA.to_bytes(4, "little")), _bits_lsb(pdu)
    body = _whiten(body + _crc24(body), ch)
    if not phy.startswith("Coded"):
        n = 8 if phy == "1M" else 16
        return [(i + aa[0]) % 2 for i in range(n)] + aa + body
    s8 = phy.endswith("8")
    spread = lambda c: [s for b in c for s in ((1, 1, 0, 0) if b else (0, 0, 1, 1))]  # noqa: E731
    one = convolve(aa + ([0, 0] if s8 else [1, 0]) + [0, 0, 0])
    two = convolve(body + [0, 0, 0])
    return [0, 0, 1, 1, 1, 1, 0, 0] * 10 + spread(one) + (spread(two) if s8 else two)


class BluetoothLeExtAdvSynth(Synth):
    """SNR in 1.2 MHz (2M: in the same width, though it fills 2 MHz)."""

    waveform_id = "bluetooth_le_ext_adv"
    also_valid_as = ("bluetooth_le",)      # at 1 Msym/s the same preamble and access address: only the channel, which the tests move, tells them apart
    fs = 8e6
    fc_hz = 2440e6
    bw_hz = 1.2e6
    duration_s = 0.08
    max_f_off_hz = 60e3
    max_t_off_s = 1e-3
    phy: str | None = None
    mode: int | None = None            # the channel index (a scene puts the emission on that channel)

    def frames(self, rng):
        phy = self.phy or str(rng.choice(PHYS))
        ch = int(rng.integers(0, 37 if not phy.startswith("Coded") else 40))
        ch = ch if self.mode is None else int(self.mode)
        buf, t, n = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64), 0.5e-3, 0
        rate = 2e6 if phy == "2M" else 1e6
        size = int(rng.integers(10, 60))
        while True:
            data = ad(0x16, bytes(int(x) for x in rng.integers(0, 256, size)))
            sym = np.array(symbols(aux_adv_ind(rng, data), ch, phy), dtype=np.float64) * 2 - 1
            x = _sm.cpm(sym, rate, self.fs, 0.5, 0.5, 2)
            if t + len(x) / self.fs > self.duration_s - 1.2e-3:
                break
            place(buf, x, self.fs, t)
            n += 1
            t += len(x) / self.fs + float(rng.uniform(4e-3, 9e-3))
        return buf, {"phy": phy, "channel": ch, "packets": n, "octets": size + 2, "fc_hz": channel_hz(ch), "kind": phy}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and list(f["phys"]) == [truth["phy"]] and list(f["data_octets"]) == [truth["octets"]] and f["channel"] == truth["channel"])


SYNTH = BluetoothLeExtAdvSynth()
