"""Reference transmitter of the LRPT downlink of the Meteor-M satellites, written from the published descriptions (stage-2 file: sources) and apart from the receiver's code: frames of
1024 bytes with random content, a header with a spacecraft number and a running count, Reed-Solomon check symbols in four interleaved words, randomiser, sync marker, convolutional code,
QPSK or offset QPSK (then with the message differentially coded, NRZ-M) at 72,000 symbols a second, root raised cosine. Continuous: the record begins and ends inside a frame. In memory
only.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._base import Synth

RATE = 72e3
ROLL = 0.6


@lru_cache(maxsize=1)
def _field():
    exp = [1]
    for _ in range(254):
        v = exp[-1] << 1
        exp.append(v ^ 0x187 if v & 0x100 else v)
    return exp, {v: i for i, v in enumerate(exp)}


def mul(a: int, b: int) -> int:
    exp, log = _field()
    return exp[(log[a] + log[b]) % 255] if a and b else 0


@lru_cache(maxsize=1)
def _generator() -> list[int]:
    exp, _ = _field()
    g = [1]                                                            # highest power first
    for j in range(112, 144):
        r = exp[11 * j % 255]
        g = [a ^ b for a, b in zip(g + [0], [0] + [mul(r, c) for c in g])]
    return g


def check_symbols(data: list[int]) -> list[int]:
    """The remainder of data(x) x^32 by the generator."""
    g = _generator()
    r = [0] * 32
    for d in data:
        f = d ^ r[0]
        r = [a ^ mul(f, c) for a, c in zip(r[1:] + [0], g[1:])]
    return r


def pn(n: int) -> list[int]:
    s, out = [1] * 8, []
    for _ in range(8 * n):
        out.append(s[0])
        s = s[1:] + [s[0] ^ s[3] ^ s[5] ^ s[7]]
    return [int("".join(map(str, out[8 * i: 8 * i + 8])), 2) for i in range(n)]


def frame(body: list[int], randomise: bool = True) -> list[int]:
    """892 bytes with their check symbols, randomised, behind the marker."""
    out = list(body) + [0] * 128
    for w in range(4):
        out[892 + w::4] = check_symbols(body[w::4])
    if randomise:
        out = [a ^ b for a, b in zip(out, pn(1020))]
    return [0x1A, 0xCF, 0xFC, 0x1D] + out


def content(rng, satellite: int, count: int) -> list[int]:
    h = 1 << 14 | satellite << 6 | 5
    return [h >> 8, h & 255, count >> 16 & 255, count >> 8 & 255, count & 255, 0, 0, 0] + [int(v) for v in rng.integers(0, 256, 884)]


def bits_of(frames: list[list[int]]) -> np.ndarray:
    return np.unpackbits(np.array(sum(frames, []), dtype=np.uint8))


def code(bits: np.ndarray, differential: bool) -> np.ndarray:
    """(n, 2) coded bits: connection vectors 1111001 and 1011011; NRZ-M in front: a one changes the level."""
    b = np.cumsum(bits) % 2 if differential else np.asarray(bits)
    p = np.concatenate([np.zeros(6, dtype=np.int64), b.astype(np.int64)])
    d = [p[6 - j: len(p) - j] for j in range(7)]
    return np.stack([d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[6], d[0] ^ d[2] ^ d[3] ^ d[5] ^ d[6]], axis=1)


def rrc(t: np.ndarray, a: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    t = np.where(np.abs(np.abs(4 * a * t) - 1) < 1e-6, t + 1e-5, np.where(np.abs(t) < 1e-9, 1e-9, t))
    return (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (np.pi * t * (1 - (4 * a * t) ** 2))


def waveform(c: np.ndarray, fs: float, offset: bool, rate: float = RATE, roll: float = ROLL, span: int = 10) -> np.ndarray:
    """The carrier's envelope for coded bits (n, 2), without ramps: cut to where every sample sees all its pulses. A zero is a positive level; the second bit is on the quadrature axis."""
    a = (1.0 - 2.0 * c) / np.sqrt(2)
    n = int((len(a) - 2 * span - 2) / rate * fs)
    out = []
    for axis, late in ((0, 0.0), (1, 0.5 if offset else 0.0)):
        k = np.arange(n) / fs * rate + span - late
        i0 = np.floor(k).astype(int)
        x = np.zeros(n)
        for i in range(-span + 1, span + 1):
            x += a[i0 + i, axis] * rrc(k - i0 - i, roll)
        out.append(x)
    return out[0] + 1j * out[1]


def stream(rng, n_frames: int, satellite: int = 0, differential: bool = False, content=content) -> np.ndarray:
    first = int(rng.integers(0, 1 << 23))
    return code(bits_of([frame(content(rng, satellite, first + k)) for k in range(n_frames)]), differential)


class MeteorLrptSynth(Synth):
    """0.26 s at 288 kHz, two frames whole or one and two parts, up to 4 kHz off: QPSK, or offset QPSK with the differential code."""

    waveform_id = "meteor_m_lrpt"
    fs = 288e3
    fc_hz = 137.1e6
    bw_hz = RATE * (1 + ROLL)
    max_f_off_hz = 4000.0
    max_t_off_s = 1e-3
    duration_s = 0.26
    mode: str | None = None            # "QPSK", "OQPSK"; None: drawn
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        offset = bool(rng.integers(0, 2)) if self.mode is None else self.mode == "OQPSK"
        sat = int(rng.integers(0, 256))
        c = stream(rng, int(self.duration_s * RATE / 8192) + 3, sat, offset)
        n = int(self.duration_s * RATE)
        s = int(rng.integers(0, len(c) - n - 30))
        x = waveform(c[s: s + n + 24], self.fs, offset)
        return x.astype(np.complex64), {"spacecraft_number": sat, "modulation": "OQPSK" if offset else "QPSK"}

    def check(self, truth, d):
        return bool(d.ok and d.fields.get("spacecraft_number") == truth["spacecraft_number"] and d.fields.get("modulation") == truth["modulation"])


SYNTH = MeteorLrptSynth()
