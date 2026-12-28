"""Reference transmitter of 9600 bit/s packets (AX.25 frames, NRZI, the scrambler 1 + X^12 + X^17, filtered two-level FSK), written from J. Miller's description of the G3RUH modem and
the AX.25 2.2 frame format, not from the receiver: the scrambler is a shift register run bit by bit, the pulse the raised cosine the article gives (flat to 3300 Hz, 6 dB down at
4800 Hz, nothing past 6300 Hz). Addresses are made up (a Q in second place, which no licence has) and contents are random octets.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth
from .aprs_ax25_1200 import DIGITS, LETTERS, address, line_bits

BAUD, ROLL = 9600.0, 0.3125
CONTROL = {"UI": b"\x03\xf0", "I": b"\x22\xf0", "S": b"\x41", "U": b"\x2f"}


def frame(rng, kind: str = "UI", n: int = 100, hops: int = 0) -> bytes:
    """One frame of `kind` with n octets of random content (none for S and U), its check not included."""
    pick = lambda s, k: "".join(s[int(rng.integers(len(s)))] for _ in range(k))  # noqa: E731
    a = address("KQ" + pick(DIGITS, 1) + pick(LETTERS, 3), int(rng.integers(16)), False) + address("WQ" + pick(DIGITS, 1) + pick(LETTERS, 2), int(rng.integers(16)), hops == 0)
    for h in range(hops):
        a += address("KQ" + pick(DIGITS, 1) + pick(LETTERS, 3), h, h == hops - 1)
    return a + CONTROL[kind] + (bytes(int(v) for v in rng.integers(0, 256, n)) if kind in ("UI", "I") else b"")


def scramble(line: list[int], state: int) -> list[int]:
    """Each bit sent is the line bit plus the bits sent 12 and 17 before it (modulo 2)."""
    reg, out = [(state >> k) & 1 for k in range(17)], []
    for x in line:
        y = x ^ reg[11] ^ reg[16]
        reg = [y] + reg[:16]
        out.append(y)
    return out


def modulate(bits: list[int], fs: float, baud: float = BAUD, dev: float = 3e3) -> np.ndarray:
    """Two-level FSK at +-dev through the raised cosine, eight times the bit rate and from there to fs."""
    up = 8
    x = np.zeros(len(bits) * up)
    x[up // 2::up] = np.array(bits) * 2.0 - 1.0
    t = np.arange(-6 * up, 6 * up + 1) / up
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.sinc(t) * np.cos(np.pi * ROLL * t) / (1 - (2 * ROLL * t) ** 2)
    h[~np.isfinite(h)] = np.pi / 4 * np.sinc(1 / (2 * ROLL))
    y = np.convolve(x, h, mode="same")
    n = int(len(bits) / baud * fs)
    f = np.interp(np.arange(n) / fs * baud * up, np.arange(len(y)), y)
    return np.exp(2j * np.pi * np.cumsum(f) * dev / fs).astype(np.complex64)


class G3ruhSynth(Synth):
    """0.7 s of 435.5 MHz at 50 kHz: one or two transmissions, each a run of flags and one to three frames."""

    waveform_id = "packet_9600_g3ruh"
    fs = 50e3
    fc_hz = 435.5e6
    bw_hz = 16e3
    duration_s = 0.7
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, kinds, lengths = float(rng.uniform(0.02, 0.05)), [], []
        for _ in range(2):
            line, sent, level = [], [], 1
            for k in range(int(rng.integers(1, 4))):
                kind = ("UI", "UI", "I", "S", "U")[int(rng.integers(5))]
                fr = frame(rng, kind, int(rng.integers(10, 120)), int(rng.integers(3)) if kind == "UI" else 0)
                part = line_bits(fr, int(rng.integers(40, 120)) if k == 0 else 1, int(rng.integers(1, 4)))
                line += part if level == 1 else [1 - b for b in part]              # NRZI goes on from the level the last frame left
                level = line[-1]
                sent.append((kind, len(fr) + 2))
            y = modulate(scramble(line, int(rng.integers(1, 1 << 17))), self.fs, BAUD * (1 + rng.uniform(-5e-5, 5e-5)), float(rng.uniform(2.5e3, 3.5e3)))
            i = int(t * self.fs)
            if i + len(y) + 500 > len(x):
                break
            n = np.arange(len(y)) / self.fs
            x[i: i + len(y)] = y * np.exp(1j * (2 * np.pi * rng.uniform(-400, 400) * n + rng.uniform(0, 6.28))) * rng.uniform(0.7, 1.0)
            kinds += [k for k, _ in sent]
            lengths += [n for _, n in sent]
            t += len(y) / self.fs + float(rng.uniform(0.06, 0.15))
        return x, {"kinds": sorted(kinds), "lengths": sorted(lengths)}

    def check(self, truth, d):
        got = [k for k, n in d.fields.get("kinds", {}).items() for _ in range(n)]
        return bool(d.ok and got and all(got.count(k) <= truth["kinds"].count(k) for k in got) and set(d.fields["octets"]) <= set(truth["lengths"]))


SYNTH = G3ruhSynth()
