"""Reference transmitter of VDL Mode 2, written from the catalogue record (vdl2_136975): AVLC frames, zero insertion, Reed-Solomon by polynomial division, interleaving, header code,
scrambler, Gray-coded phase changes, pulses of the raised-cosine spectrum (roll-off 0.6). Addresses and contents are random numbers.
"""
from __future__ import annotations

import numpy as np

from ...core.fec.rs import ReedSolomon
from ._base import Synth

WORD = "000 010 011 110 000 001 101 110 001 100 011 111 101 111 100 010".split()
TRIPLET = {"000": 0, "001": 1, "011": 2, "010": 3, "110": 4, "111": 5, "101": 6, "100": 7}
CHECK_ROWS = (0b0000000011111111111110000, 0b0011111100001111111101000, 0b1100011100110000111100100, 0b1101101101010011001100010, 0b0110100111100101010100001)


def avlc(rng, src: int, dst: int, control: int, info: bytes) -> list[int]:
    """Bits of one frame between flags, zero insertion done. src, dst: address types."""
    def address(kind, last):
        v = f"{(kind << 24 | int(rng.integers(1 << 24))):028b}"[::-1]                 # sent least significant bit first
        q = int(v, 2)
        return [((q >> (7 * i)) & 0x7F) << 1 | (1 if last and i == 3 else 0) for i in range(4)]
    body = address(dst, False) + address(src, True) + [control] + list(info)
    r = 0xFFFF
    for b in body:
        for i in range(8):
            f = (r ^ (b >> i)) & 1
            r = r >> 1 ^ (0x8408 if f else 0)
    r ^= 0xFFFF
    out, run = [], 0
    for b in body + [r & 0xFF, r >> 8]:
        for i in range(8):
            bit = b >> i & 1
            out.append(bit)
            run = run + 1 if bit else 0
            if run == 5:
                out.append(0)
                run = 0
    return out


def burst_bits(frames: list[list[int]]) -> list[int]:
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    data = flag + [b for f in frames for b in f + flag]
    n = len(data)
    data = data + [0] * (-n % 8)
    octets = [sum(data[i + k] << k for k in range(8)) for i in range(0, len(data), 8)]
    rs = ReedSolomon(8, 0x187, 120, 1, 6)
    rows = [octets[i: i + 249] for i in range(0, len(octets), 249)]
    keep = [6 if len(r) == 249 else 0 if len(r) < 3 else 2 if len(r) < 31 else 4 if len(r) < 68 else 6 for r in rows]
    checks = [rs.parity(r + [0] * (249 - len(r)))[:k] for r, k in zip(rows, keep)]
    sent = [r[c] for c in range(249) for r in rows if c < len(r)] + [k[c] for c in range(6) for k in checks if c < len(k)]
    head = int("000" + f"{n:017b}"[::-1] + "00000", 2)
    head |= sum((bin(head & h).count("1") & 1) << (4 - i) for i, h in enumerate(CHECK_ROWS))
    bits = [int(c) for c in f"{head:025b}"] + [o >> k & 1 for o in sent for k in range(8)]
    reg = [int(c) for c in f"{0x6959:015b}"]                                          # reg[14] is stage 0
    out = []
    for b in bits:
        s = reg[14] ^ reg[0]
        reg = [s] + reg[:14]
        out.append(b ^ s)
    return out + [0] * (-len(out) % 3)


def waveform(bits: list[int], fs: float, rate: float = 10500.0) -> np.ndarray:
    steps = [0] * 5 + [TRIPLET[w] for w in WORD] + [TRIPLET["".join(map(str, bits[i: i + 3]))] for i in range(0, len(bits), 3)]
    a = np.exp(0.25j * np.pi * np.cumsum(steps))
    n = int((len(a) + 8) / rate * fs)
    x = np.zeros(n, dtype=complex)
    k = np.arange(n) / fs * rate - 4.0
    for i in range(-8, 9):                                                            # every sample sees 17 symbols
        j = np.floor(k).astype(int) + i
        u = k - j
        ok = (j >= 0) & (j < len(a))
        den = 1 - (1.2 * u) ** 2
        g = np.where(np.abs(den) < 1e-6, np.pi / 4 * np.sinc(1 / 1.2), np.sinc(u) * np.cos(0.6 * np.pi * u) / np.where(np.abs(den) < 1e-6, 1.0, den))
        x[ok] += a[j[ok]] * g[ok]
    return x


class Vdl2Synth(Synth):
    """0.5 s of 136.975 MHz at 84 kHz: one to four bursts of one to three frames."""

    waveform_id = "vdl2_136975"
    fs = 84e3
    fc_hz = 136.975e6
    bw_hz = 16.8e3
    duration_s = 0.5
    max_f_off_hz = 700.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, sent = float(rng.uniform(0.005, 0.05)), []
        for _ in range(int(rng.integers(1, 5))):
            fr, here = [], []
            for _ in range(int(rng.integers(1, 4))):
                src, dst = ((1, 4), (4, 1), (5, 7))[int(rng.integers(3))]
                ctl = 0xBF if dst == 7 else int(rng.choice([0x00, 0x22, 0x11, 0xBF]))          # I, I, S (receive ready), XID
                fr.append(avlc(rng, src, dst, ctl, bytes(rng.integers(0, 256, 0 if ctl == 0x11 else int(rng.integers(5, 90))).astype(np.uint8))))
                here.append("{} to {}".format(*({1: "aircraft", 4: "ground", 5: "ground", 7: "all"}[a] for a in (src, dst))))
            w = waveform(burst_bits(fr), self.fs)
            i = int(t * self.fs)
            if i + len(w) > len(x):
                if sent:
                    break
                w = waveform(burst_bits(fr[:1]), self.fs)
                here = here[:1]
            x[i: i + len(w)] += (w * np.exp(1j * (2 * np.pi * rng.uniform(-300, 300) * np.arange(len(w)) / self.fs + rng.uniform(0, 6.28))) * rng.uniform(0.7, 1.0)).astype(np.complex64)
            sent += here
            t += len(w) / self.fs + float(rng.uniform(0.005, 0.05))
        return x, {"directions": sorted(sent)}

    def check(self, truth, d):
        got = d.fields.get("directions", {})
        return bool(d.ok and got and all(n <= truth["directions"].count(k) for k, n in got.items()))


SYNTH = Vdl2Synth()
