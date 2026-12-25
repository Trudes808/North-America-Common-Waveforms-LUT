"""Reference transmitter of Yaesu System Fusion, from the published frame layout and MMDVMHost's encoder (YSFFICH.cpp: CRC, Golay words, convolution bit by bit, the interleave table as
40 r + 2 c), not from the receiver's decoder: a header frame, communication frames, a terminator when the transmission ends inside the window. Payload bits are random.
"""
from __future__ import annotations

import numpy as np

from ...core.fec import golay
from ._base import Synth

SYNC = 0xD471C9634D
LEVEL = {0b00: 1.0, 0b01: 3.0, 0b10: -1.0, 0b11: -3.0}
RATE = 4800.0


def fich_bits(fi: int, cm: int, bn: int, bt: int, fn: int, ft: int, dev: int, mr: int, voip: int, dt: int, sql: int) -> list[int]:
    w = f"{fi:02b}00{cm:02b}{bn:02b}{bt:02b}{fn:03b}{ft:03b}0{dev}{mr:03b}{voip}{dt:02b}{sql:08b}"
    r = 0
    for c in w:
        r = ((r << 1) ^ (0x1021 if ((r >> 15) & 1) ^ int(c) else 0)) & 0xFFFF
    w += f"{r ^ 0xFFFF:016b}"
    s = "".join(f"{golay.encode24(int(w[12 * k: 12 * k + 12], 2)):024b}" for k in range(4)) + "0000"
    d1 = d2 = d3 = d4 = 0
    pairs = []
    for c in s:
        d = int(c)
        pairs.append(((d + d3 + d4) & 1, (d + d1 + d2 + d4) & 1))
        d4, d3, d2, d1 = d3, d2, d1, d
    out = [0] * 200
    for i, (a, b) in enumerate(pairs):
        n = 40 * (i % 5) + 2 * (i // 5)
        out[n], out[n + 1] = a, b
    return out


def rrc(sps: int, a: float = 0.2, span: int = 8) -> np.ndarray:
    t = np.arange(-span * sps, span * sps + 1) / sps
    d = np.pi * t * (1 - (4 * a * t) ** 2)
    ok = np.abs(d) > 1e-9
    h = np.where(ok, (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / np.where(ok, d, 1), 0.0)
    h[np.abs(t) < 1e-9] = 1 - a + 4 * a / np.pi
    k = np.abs(np.abs(4 * a * t) - 1) < 1e-9
    h[k] = a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * a)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * a)))
    return h / h.sum() * sps


def c4fm(sym: np.ndarray, fs: float, unit_hz: float) -> np.ndarray:
    sps = int(round(fs / RATE))
    up = np.zeros(len(sym) * sps)
    up[::sps] = sym
    h = rrc(sps)
    f = unit_hz * np.convolve(up, h)[len(h) // 2: len(h) // 2 + len(up)]
    return np.exp(2j * np.pi * np.cumsum(f) / fs).astype(np.complex64)


class YsfSynth(Synth):
    """0.6 s of a 70 cm repeater channel at 48 kHz."""

    waveform_id = "ysf_c4fm"
    fs = 48e3
    fc_hz = 444.5e6
    bw_hz = 12.5e3
    duration_s = 0.6
    max_f_off_hz = 500.0
    max_t_off_s = 0.03
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        narrow, dt, cm, mr = int(rng.random() < 0.3), int(rng.integers(4)), int(rng.choice([0, 1, 3])), int(rng.integers(3))
        n, ft = max(1, int(round(10 * self.duration_s)) - int(rng.integers(1, 4))), int(rng.integers(5, 8))
        start = int(rng.integers(0, 3))
        sync = [int(c) for c in f"{SYNC:040b}"]
        bits = []
        for k in range(n):
            fi = 0 if start == 0 and k == 0 else 2 if start == 2 and k == n - 1 else 1
            bits += sync + fich_bits(fi, cm, 0, 0, (start + k) % (ft + 1), ft, narrow, mr, 0, dt, 0) + [int(b) for b in rng.integers(0, 2, 720)]
        sym = np.array([LEVEL[2 * a + b] for a, b in zip(bits[::2], bits[1::2])])
        x = c4fm(sym, self.fs, 450.0 if narrow else 900.0)
        return np.concatenate([x, np.zeros(int(0.02 * self.fs), dtype=np.complex64)]), {"narrow": bool(narrow), "data": dt, "n": n}

    def check(self, truth, d):
        f = d.fields
        want = ("V/D mode 1", "data full rate", "V/D mode 2", "voice full rate")[truth["data"]]
        return bool(d.ok and f.get("deviation") == ("narrow" if truth["narrow"] else "wide") and set(f.get("data_types", {})) == {want} and f.get("check_ok", 0) <= truth["n"])


SYNTH = YsfSynth()
