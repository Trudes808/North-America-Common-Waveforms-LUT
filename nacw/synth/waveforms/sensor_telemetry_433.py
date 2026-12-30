"""Test transmitter of 433 MHz sensor telemetry: keyed frames with arbitrary content and a valid check, in memory only.

Five published formats (AcuRite TXR family; La Crosse TX141TH and TX141W; Ambient F007TH; Inkbird ITH-20R, whose
preamble of 1.4 s is shortened to 20 ms) and a gap-coded frame without a check. The silence of 10 s and more
between two transmissions is shortened to 0.1 s; nothing in the receiver reads it. The checks are computed bit by bit here, not with the receiver's code."""
from __future__ import annotations

import numpy as np

from ._base import Synth

KINDS = ("acurite_txr", "lacrosse_tx141th", "lacrosse_tx141w", "ambient_f007th", "inkbird_ith20r", "ppm")
TYPES = {0x04: 7, 0x38: 8, 0x31: 8, 0x2F: 9, 0x25: 10}


def _bits(octets) -> list[int]:
    return [int(o) >> (7 - i) & 1 for o in octets for i in range(8)]


def acurite_frame(rng, kind: int = 0x04) -> list[int]:
    n = TYPES[kind]
    o = [int(rng.choice([0, 2, 3])) << 6 | int(rng.integers(64)), int(rng.integers(256))]
    for v in [int(rng.integers(2)) << 6 | kind] + [int(v) for v in rng.integers(0, 128, n - 4)]:
        o.append(v | (bin(v).count("1") & 1) << 7)
    return _bits(o + [sum(o) & 0xFF])


def tx141th_frame(rng) -> list[int]:
    o = [int(v) for v in rng.integers(0, 256, 4)]
    key, acc = 0xF4, 0
    for b in reversed(_bits(o)):                       # one key per bit, the last bit first; the key steps through a shift register
        acc ^= key if b else 0
        key = (key << 1 ^ (0x131 if key & 0x80 else 0)) & 0x1FF
    return _bits(o + [acc])


def tx141w_frame(rng) -> list[int]:
    b = [0, 0, 0, 0, 1] + [int(v) for v in rng.integers(0, 2, 51)]
    r = 0
    for v in b:
        top = (r >> 7 & 1) ^ v
        r = (r << 1 & 0xFF) ^ (0x31 if top else 0)
    return b + _bits([r])


def f007th_frame(rng) -> list[int]:
    o = [0x45] + [int(v) for v in rng.integers(0, 256, 4)]
    mask, c = 0x7C, 0x64                               # as its author states it: rotate right, 0x18 where a one went round, the mask added for every set bit
    for b in _bits(o):
        low = mask & 1
        mask = (mask >> 1 | low << 7) ^ (0x18 if low else 0)
        c ^= mask if b else 0
    return [1] * 10 + [0, 1] + _bits(o + [c]) + [0] * 5       # 65 bits; how many are header and how many padding is not published


def inkbird_frame(rng) -> list[int]:
    """The bits after the sync; the CRC from D3 on, start value 0x2F61, computed most significant bit first on mirrored octets (the receiver does neither)."""
    o = [0xD3, 0x91, 0x0F] + [int(v) for v in rng.integers(0, 256, 13)]
    r = 0x2F61
    for v in o:
        for i in range(8):
            r = (r << 1 & 0xFFFF) ^ (0x8005 if (r >> 15 & 1) ^ (v >> i & 1) else 0)
    m = int(f"{r:016b}"[::-1], 2)
    return _bits(o + [m & 0xFF, m >> 8])


def fsk(bits, fs: float, rate: float = 10e3, deviation: float = 20e3) -> np.ndarray:
    b = np.array([1, 0] * 100 + _bits([0x2D, 0xD4]) + list(bits) + [0, 0, 0]) * 2.0 - 1
    n = int(len(b) * fs / rate)
    return np.exp(2j * np.pi * deviation * np.cumsum(b[np.minimum((np.arange(n) * rate / fs).astype(int), len(b) - 1)]) / fs).astype(np.complex64)


def pulses(kind: str, bits: list[int], copies: int) -> list[tuple[float, float]]:
    """(pulse, gap) in us."""
    out: list = []
    if kind == "ambient_f007th":
        chips = [c for b in bits * copies for c in ((1, 0) if b else (0, 1))]
        e = [0] + [i for i in range(1, len(chips)) if chips[i] != chips[i - 1]] + [len(chips)]
        w = [500 * (j - i) for i, j in zip(e, e[1:])]
        if not chips[0]:
            w = w[1:]
        return list(zip(w[::2], w[1::2] + [500]))
    for c in range(copies):
        if kind == "ppm":
            out += [(500, 4000 if b else 2000) for b in bits] + [(500, 9000)]
        else:
            s, l, T, sync, gap = (220, 408, 612, (620, 596), 2192) if kind == "acurite_txr" else (208, 417, 625, (833, 833), 0)
            row = [(l if b else s, T - (l if b else s)) for b in bits]
            row[-1] = (row[-1][0], row[-1][1] + gap)
            out += [sync] * 4 + row
    return out


def keyed(pg, fs: float, clock: float = 1.0) -> np.ndarray:
    """The keyed carrier, edges of 20 us."""
    e = np.cumsum([v for p, g in pg for v in (p, g)]) * 1e-6 * clock * fs
    n = int(e[-1]) + 1
    a = np.zeros(n, dtype=np.float32)
    on = np.concatenate([[0.0], e[1::2][:-1]])
    for i, j in zip(on.astype(int), e[0::2].astype(int)):
        a[i:j] = 1
    k = max(int(20e-6 * fs), 1)
    return np.convolve(a, np.ones(k, dtype=np.float32) / k)[:n].astype(np.complex64)


class SensorTelemetrySynth(Synth):
    waveform_id = "sensor_telemetry_433"
    fs = 400e3
    fc_hz = 433.92e6
    bw_hz = 50e3
    max_f_off_hz = 25e3                 # the frequency-setting resonators are tens of kHz off
    max_t_off_s = 20e-3
    duration_s = 1.0
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    kind = "lacrosse_tx141w"            # the default of the stage tests (a format with a CRC: AcuRite's sum confirms nothing); the format's own tests draw each
    transmissions = 4

    def frames(self, rng):
        make = {"acurite_txr": lambda: acurite_frame(rng, int(rng.choice(list(TYPES)))), "lacrosse_tx141th": lambda: tx141th_frame(rng), "lacrosse_tx141w": lambda: tx141w_frame(rng),
                "inkbird_ith20r": lambda: inkbird_frame(rng), "ambient_f007th": lambda: f007th_frame(rng),
                "ppm": lambda: [int(v) for v in rng.integers(0, 2, 36)]}[self.kind]
        copies = {"acurite_txr": 3, "lacrosse_tx141th": 12, "lacrosse_tx141w": 4, "ambient_f007th": 3, "inkbird_ith20r": 1, "ppm": 7}[self.kind]
        clock = 1 + float(rng.uniform(-0.03, 0.03))
        parts, n = [], []
        for _ in range(self.transmissions):
            b = make()
            n.append(len(b))
            w = fsk(b, self.fs) if self.kind == "inkbird_ith20r" else keyed(pulses(self.kind, b, copies), self.fs, clock)
            parts += [w * np.exp(2j * np.pi * rng.random()), np.zeros(int(0.1 * self.fs))]
        return np.concatenate(parts[:-1]).astype(np.complex64), {"kind": self.kind, "frame_bits": sorted(set(n)), "transmissions": self.transmissions}

    def check(self, truth, d):
        return bool(d.ok and set(d.fields["formats"]) == {truth["kind"]} and set(d.fields["frame_bits"]) <= set(truth["frame_bits"]))


SYNTH = SensorTelemetrySynth()
