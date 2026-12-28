"""Reference transmitter of LMS-6 blocks, apart from the receiver: frames of random octets with a CRC-16 and random octets between them, Reed-Solomon parity by division by the generator, the convolutional
code from its register, 2-FSK at 4800 bit/s, block behind block. In memory only; no frame holds a sonde's number, a place or a measurement. The deviation (2.8 kHz) is near what was received;
the received sonde's shoulders (99 % of the power in 18 kHz, here 10 kHz) are not modelled.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, gmsk

DEVIATION_HZ = 2800.0


def times(a: int, b: int) -> int:
    r = 0
    while b:
        r ^= a if b & 1 else 0
        a = a << 1 ^ (0x187 if a & 0x80 else 0)
        b >>= 1
    return r


def power(a: int, n: int) -> int:
    r = 1
    for _ in range(n % 255):
        r = times(r, a)
    return r


def _generator() -> list[int]:
    g, step = [1], power(2, 11)                                # highest power first
    root = power(step, 112)
    for _ in range(32):
        g = [hi ^ times(lo, root) for hi, lo in zip(g + [0], [0] + g)]
        root = times(root, step)
    return g


GEN = _generator()
TIMES = [[times(v, g) for g in GEN[1:]] for v in range(256)]


def parity(data: bytes) -> bytes:
    r = [0] * 32
    for v in data:
        r = [a ^ b for a, b in zip(r[1:] + [0], TIMES[v ^ r[0]])]
    return bytes(r)


def crc_by_division(msg: bytes) -> int:
    v = int.from_bytes(msg + b"\0\0", "big")
    while v.bit_length() > 16:
        v ^= 0x11021 << (v.bit_length() - 17)
    return v


def frame(rng) -> bytes:
    f = bytes([0x24, 0x54, 0, 0]) + bytes(int(v) for v in rng.integers(0, 256, 217))
    return f + crc_by_division(f).to_bytes(2, "big")


def coded(datas: list[bytes]) -> list[int]:
    """The coded bits of blocks of 223 octets each, an octet of zeros in front of each, from a register of zeros."""
    line = "".join(format(0x1ACFFC1D, "040b") + "".join(format(v, "08b")[::-1] for v in d + parity(d)) for d in datas)
    reg, out = 0, []
    for c in line:
        reg = (reg << 1 | int(c)) & 127                        # the newest bit lowest
        out += [bin(reg & 0b1001111).count("1") & 1, 1 ^ (bin(reg & 0b1101101).count("1") & 1)]
    return out


class Lms6Synth(Synth):
    """2.2 s of one sonde at 48 kHz, cut out of its stream anywhere. SNR in 12 kHz."""

    waveform_id = "radiosonde_lms6"
    fs = 48e3
    fc_hz = 403.25e6
    bw_hz = 12e3
    duration_s = 2.2
    max_f_off_hz = 1000.0
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        s = b""
        while len(s) < 5 * 223:
            s += bytes(int(v) for v in rng.integers(0, 256, int(rng.integers(9, 40)))) + frame(rng)
        bits = coded([s[223 * i: 223 * (i + 1)] for i in range(5)])
        x = gmsk(bits, self.fs, 4800.0 * (1 + rng.uniform(-5e-5, 5e-5)), 1.0, h=2 * DEVIATION_HZ / 4800.0)
        i, n = int(rng.integers(int(0.9 * self.fs))), int(self.duration_s * self.fs)
        return x[i: i + n], {}

    def check(self, truth, d):
        return bool(d.ok and 1 <= d.fields["blocks_ok"] <= d.fields["blocks_whole"] <= 3 and d.fields["frames"] <= 2)


SYNTH = Lms6Synth()
