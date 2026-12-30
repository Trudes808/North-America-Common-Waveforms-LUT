"""Reference transmitter of iMet packets, apart from the receiver: packets of random octets with their CRC by polynomial division, start and stop bits as text, Bell 202 tones on an FM carrier that
stays on. In memory only; no packet holds a place, a time or a measurement.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

LENGTHS = {1: 14, 2: 18, 4: 20, 5: 30}
NAMES = {1: "PTU", 2: "GPS", 3: "instrument", 4: "PTUX", 5: "GPSX"}


def crc_by_division(msg: bytes) -> int:
    v = int.from_bytes(bytes([msg[0] ^ 0x1D, msg[1] ^ 0x0F]) + msg[2:] + b"\0\0", "big")
    while v.bit_length() > 16:
        v ^= 0x11021 << (v.bit_length() - 17)
    return v


def packet(kind: int, body: bytes) -> bytes:
    p = bytes([1, kind]) + (bytes([len(body)]) if kind == 3 else b"") + body
    return p + crc_by_division(p).to_bytes(2, "big")


def random_packet(rng, kind: int) -> bytes:
    n = int(rng.integers(8, 26)) if kind == 3 else LENGTHS[kind] - 4
    return packet(kind, bytes(int(v) for v in rng.integers(0, 256, n)))


def line(p: bytes) -> str:
    return "".join("0" + format(v, "08b")[::-1] + "1" for v in p)


def carrier(text: str, fs: float, baud: float = 1200.0, deviation: float = 3200.0, seconds: float | None = None) -> np.ndarray:
    n = int((len(text) / baud if seconds is None else seconds) * fs)
    k = np.minimum((np.arange(n) / fs * baud).astype(int), len(text) - 1)
    tone = np.where(np.frombuffer(text.encode(), dtype=np.uint8)[k] == 49, 1200.0, 2200.0)
    audio = np.sin(2 * np.pi * np.cumsum(tone) / fs)
    return np.exp(2j * np.pi * np.cumsum(deviation * audio) / fs).astype(np.complex64)


class Imet4Synth(Synth):
    """1.6 s of one sonde at 48 kHz: a GPS packet and a PTU packet behind it every second, now and then an instrument's; mark tone in between. SNR in 12.5 kHz."""

    waveform_id = "radiosonde_imet4"
    fs = 48e3
    fc_hz = 403.0e6
    bw_hz = 12.5e3
    duration_s = 1.6
    max_f_off_hz = 1000.0
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        gps, ptu = (2, 5)[int(rng.integers(2))], (1, 4)[int(rng.integers(2))]
        text, kinds, at = "", [], float(rng.uniform(0.02, 0.45))
        while True:
            group = [gps, ptu] + ([3] if rng.random() < 0.3 else [])
            s = "".join(line(random_packet(rng, k)) for k in group)
            pad = int(round(at * 1200)) - len(text)
            if (len(text) + pad + len(s)) / 1200 > self.duration_s - 0.02:
                break
            text += "1" * pad + s
            kinds += [NAMES[k] for k in group]
            at += 1.0
        text += "1" * (int(self.duration_s * 1200) + 2 - len(text))
        return carrier(text, self.fs, 1200.0 * (1 + rng.uniform(-1e-4, 1e-4)), float(rng.uniform(2800, 3500)), self.duration_s), {"kinds": sorted(kinds)}

    def check(self, truth, d):
        got = [k for k, n in d.fields.get("kinds", {}).items() for _ in range(n)]
        return bool(d.ok and len(got) >= 2 and all(got.count(k) <= truth["kinds"].count(k) for k in got))


SYNTH = Imet4Synth()
