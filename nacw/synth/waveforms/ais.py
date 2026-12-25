"""Reference transmitter of AIS bursts, from ITU-R M.1371 annex 2 as the catalogue record gives it: training 0101..., flag, message, check, flag, bit stuffing, NRZI, GMSK (BT 0.4, index 0.5) at
9600 bit/s, ramp of 8 bits, on the 26.67 ms slot grid. The messages hold random numbers in the right lengths; identities begin with 000, which no ship has.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth
from .aprs_ax25_1200 import check_sequence

BAUD = 9600.0
LENGTHS = {1: 168, 3: 168, 4: 168, 5: 424, 18: 168, 21: 272, 24: 160, 27: 96}
STATIONS = {1: "ship", 3: "ship", 5: "ship", 18: "ship", 24: "ship", 27: "ship", 4: "base station", 21: "aid to navigation"}


def message_bits(rng, kind: int) -> list[int]:
    b = [int(c) for c in f"{kind:06b}00" + f"{int(rng.integers(1, 999999)):030b}"]
    return b + [int(x) for x in rng.integers(0, 2, LENGTHS[kind] - len(b))]


def burst_bits(msg: list[int], first: int) -> list[int]:
    """Training, flag, stuffed message and check, flag, NRZI coded."""
    octets = bytes(int("".join(map(str, msg[i: i + 8])), 2) for i in range(0, len(msg), 8))
    flag, body, ones = [0, 1, 1, 1, 1, 1, 1, 0], [], 0
    for v in octets + check_sequence(octets):                              # each octet least significant bit first
        for j in range(8):
            x = (v >> j) & 1
            body.append(x)
            ones = ones + 1 if x else 0
            if ones == 5:
                body.append(0)
                ones = 0
    level, out = 1, []
    for x in [(first + i) % 2 for i in range(24)] + flag + body + flag:
        level = level if x else 1 - level
        out.append(level)
    return out


def gmsk(bits: list[int], fs: float, baud: float, bt: float, h: float = 0.5, ramp_bits: int = 0) -> np.ndarray:
    pad = max(ramp_bits, 2)
    a = np.array([bits[0]] * pad + list(bits) + [bits[-1]] * pad) * 2.0 - 1.0
    n = int(len(a) / baud * fs)
    f = a[np.minimum((np.arange(n) / fs * baud).astype(int), len(a) - 1)]
    s = np.sqrt(np.log(2)) / (2 * np.pi * bt) * fs / baud
    t = np.arange(-int(4 * s) - 1, int(4 * s) + 2)
    g = np.exp(-0.5 * (t / s) ** 2)
    x = np.exp(2j * np.pi * np.cumsum(np.convolve(f, g / g.sum(), mode="same")) * h * baud / 2 / fs)
    r = pad / baud * fs
    k = np.arange(n)
    env = np.clip(k / r, 0, 1) * np.clip((n - 1 - k) / r, 0, 1)
    return (x * env).astype(np.complex64)


class AisSynth(Synth):
    """0.4 s of 161.975 MHz at 48 kHz: two to six stations in slots of their own."""

    waveform_id = "ais"
    fs = 48e3
    fc_hz = 161.975e6
    bw_hz = 25e3
    duration_s = 0.4
    max_f_off_hz = 300.0
    max_t_off_s = 0.02
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        slot = 256 / BAUD
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        kinds, s = [], int(rng.integers(0, 3))
        for _ in range(int(rng.integers(2, 7))):
            kind = sorted(LENGTHS)[int(rng.integers(len(LENGTHS)))]
            y = gmsk(burst_bits(message_bits(rng, kind), int(rng.integers(2))), self.fs, BAUD * (1 + rng.uniform(-5e-5, 5e-5)), 0.4, ramp_bits=8)
            i = int((s * slot + rng.uniform(0, 3e-4)) * self.fs)
            if i + len(y) > len(x):
                break
            t = np.arange(len(y)) / self.fs
            x[i: i + len(y)] += y * np.exp(1j * (2 * np.pi * rng.uniform(-500, 500) * t + rng.uniform(0, 6.28))) * rng.uniform(0.7, 1.0)
            kinds.append(kind)
            s += int(np.ceil(len(y) / self.fs / slot)) + int(rng.integers(0, 3))
        return x.astype(np.complex64), {"kinds": sorted(kinds)}

    def check(self, truth, d):
        got = [int(k) for k, n in d.fields.get("messages", {}).items() for _ in range(n)]
        return bool(d.ok and got and all(got.count(k) <= truth["kinds"].count(k) for k in got))


SYNTH = AisSynth()
