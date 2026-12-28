"""Reference transmitter of RS41 frames, apart from the receiver: blocks of random octets with their CRC by polynomial division, Reed-Solomon parity by division by the generator, whitening, 320
alternating bits in front, GFSK (BT 0.5, index 1) at 4800 bit/s, one frame a second. In memory only. Every content is a random number: no block holds a sonde's identity, a place or a measurement.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, gmsk

BAUD = 4800.0
MASK = [int(v, 16) for v in ("96 83 3E 51 B1 49 08 98 32 05 59 0E F9 44 C6 26 21 60 C2 EA 79 5D 6D A1 54 69 47 0C DC E8 5C F1 F7 76 82 7F 07 99 A2 2C 93 7C 30 63 F5 10 2E 61 D0 BC B4 B6 06 AA F4 23 "
                             "78 6E 3B AE BF 7B 4C C1").split()]
PLAIN = ((0x79, 40), (0x7A, 42), (0x7C, 30), (0x7D, 89), (0x7B, 21))
NAMES = {0x79: "status", 0x7A: "sensors", 0x7C: "satellites", 0x7D: "ranges", 0x7B: "fix", 0x7E: "instrument"}


def crc_by_division(msg: bytes) -> int:
    v = int.from_bytes(bytes([msg[0] ^ 255, msg[1] ^ 255]) + msg[2:] + b"\0\0", "big")
    while v.bit_length() > 16:
        v ^= 0x11021 << (v.bit_length() - 17)
    return v


def times(a: int, b: int) -> int:
    r = 0
    while b:
        r ^= a if b & 1 else 0
        a = a << 1 ^ (0x11D if a & 0x80 else 0)
        b >>= 1
    return r


def _generator() -> list[int]:
    g, root = [1], 1                                       # lowest power first
    for _ in range(24):
        g = [times(root, lo) ^ hi for lo, hi in zip(g + [0], [0] + g)]
        root = times(root, 2)
    return g


GEN = _generator()


def parity(data: list[int]) -> list[int]:
    """Of the data x^24, x^25 ...: the remainder, x^0 first."""
    r = [0] * 24
    for v in reversed(data):
        f = v ^ r[23]
        r = [(r[i - 1] if i else 0) ^ times(f, GEN[i]) for i in range(24)]
    return r


def block(kind: int, body: bytes) -> bytes:
    return bytes([kind, len(body)]) + body + crc_by_division(body).to_bytes(2, "little")


def frame(rng, size: int = 320, body=None) -> bytes:
    """One frame before whitening; `body`: the octets from 57 on (default: a frame's blocks with random contents)."""
    if body is None:
        rnd = lambda n: bytes(int(v) for v in rng.integers(0, 256, n))                                # noqa: E731
        body = b"".join(block(k, rnd(n)) for k, n in PLAIN)
        if size > 320:
            body += block(0x7E, rnd(int(rng.integers(20, 60))))
        body += block(0x76, bytes(size - 57 - len(body) - 4))
    data = bytes([0x0F if size == 320 else 0xF0]) + body
    return bytes.fromhex("8635F44093DF1A60") + bytes(parity(list(data[0::2]))) + bytes(parity(list(data[1::2]))) + data


def on_air(f: bytes) -> list[int]:
    return [i & 1 for i in range(320)] + [(v ^ MASK[i % 64]) >> j & 1 for i, v in enumerate(f) for j in range(8)]


class RS41Synth(Synth):
    """1.75 s of one sonde at 48 kHz: at least one whole frame; one sonde in four carries a further instrument (518 octets). SNR in 10 kHz."""

    waveform_id = "radiosonde_rs41"
    fs = 48e3
    fc_hz = 403.5e6
    bw_hz = 10e3
    duration_s = 1.75
    max_f_off_hz = 1000.0
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    size: int | None = None

    def frames(self, rng):
        size = self.size or (518 if rng.random() < 0.25 else 320)
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        baud = BAUD * (1 + rng.uniform(-3e-5, 3e-5))
        t, whole = float(rng.uniform(0.0, 0.7)) if size == 320 else 0.0, 0
        while t < self.duration_s - 0.1:
            y = gmsk(on_air(frame(rng, size)), self.fs, baud, 0.5, h=1.0)
            i = int(t * self.fs)
            whole += i + len(y) <= len(x)
            y = y[: len(x) - i]
            x[i: i + len(y)] = y
            t += 1.0
        return x, {"octets": size, "whole": int(whole)}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f["frames_whole"] == truth["whole"] and set(f["frame_octets"]) == {str(truth["octets"])} and set(f["blocks"]) <= set(NAMES.values()))


SYNTH = RS41Synth()
