"""Reference transmitter of ACARS on VHF, written from the catalogue record (acars_vhf): the audio is made as continuous-phase FSK of 1200 and 2400 Hz, bit by bit, and
amplitude-modulates the carrier; the receiver works with in-phase and quadrature samples instead.

A bit equal to the one before is one whole cycle of 2400 Hz, a changed bit half a cycle of 1200 Hz. A transmission: 40 to 130 ms of ones (the pre-key), '+' '*', SYN SYN SOH,
mode, address, acknowledgement, label, block id, STX, text, ETX, check, DEL. Addresses, labels and text are made up.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

ALNUM = [ord(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]


def parity(c: int) -> int:
    return c | (0x80 if bin(c).count("1") % 2 == 0 else 0)


def block_check(data: list[int]) -> int:
    """CRC-16/KERMIT by table."""
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        table.append(c)
    r = 0
    for b in data:
        r = (r >> 8) ^ table[(r ^ b) & 0xFF]
    return r


def block(rng, kind: str) -> list[int]:
    """The characters from '+' to DEL, with parity."""
    pick = lambda n: [int(rng.choice(ALNUM)) for _ in range(n)]  # noqa: E731
    label = {"squitter": [ord("S"), ord("Q")], "general response": [ord("_"), 0x7F]}.get(kind) or [ord("H"), int(rng.choice(ALNUM))]
    bid = ord(str(int(rng.integers(10)))) if kind == "downlink" else int(rng.choice(ALNUM[:26]))
    head = [ord("2")] + [ord(".")] + pick(6) + [0x15] + label + [bid]
    text = [] if kind == "general response" else [0x02] + [int(x) for x in rng.integers(0x20, 0x5F, int(rng.integers(10, 120)))]
    body = [parity(c) for c in head + text + [0x03]]
    r = block_check(body)
    return [parity(ord("+")), parity(ord("*")), parity(0x16), parity(0x16), parity(0x01)] + body + [r & 0xFF, r >> 8, parity(0x7F)]


def audio(bits: np.ndarray, fs: float) -> np.ndarray:
    """The keyed tone, unit amplitude."""
    same = np.concatenate([[True], bits[1:] == bits[:-1]])
    f = np.where(same, 2400.0, 1200.0)
    n = int(len(bits) / 2400.0 * fs)
    t = np.arange(n) / fs * 2400.0
    k = np.minimum(t.astype(int), len(bits) - 1)
    turns = np.concatenate([[0.0], np.cumsum(f / 2400.0)])
    return np.cos(2 * np.pi * (turns[k] + (t - k) * f[k] / 2400.0))


class AcarsVhfSynth(Synth):
    """0.9 s of 131.55 MHz at 50 kHz: one to three transmissions, each on its own carrier."""

    waveform_id = "acars_vhf"
    fs = 50e3
    fc_hz = 131.55e6
    bw_hz = 8e3
    duration_s = 0.9
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, kinds = float(rng.uniform(0.01, 0.05)), []
        while True:
            kind = ("downlink", "uplink", "squitter", "general response")[int(rng.integers(4))]
            bits = np.concatenate([np.ones(int(rng.integers(100, 300)), dtype=int), [(c >> i) & 1 for c in block(rng, kind) for i in range(8)], [1] * 4])
            a = audio(bits, self.fs)
            i = int(t * self.fs)
            if i + len(a) + 100 >= len(x):
                if kinds:
                    break
                continue
            m = float(rng.uniform(0.6, 0.95))
            x[i: i + len(a)] = (1 + m * a) * np.exp(1j * (2 * np.pi * rng.uniform(-1500, 1500) * np.arange(len(a)) / self.fs + rng.uniform(0, 6.28))) * rng.uniform(0.7, 1.0)
            kinds.append(kind)
            t += len(a) / self.fs + float(rng.uniform(0.02, 0.1))
            if len(kinds) == 3:
                break
        return x, {"kinds": sorted(kinds)}

    def check(self, truth, d):
        got = [k for k, n in d.fields.get("kinds", {}).items() for _ in range(n)]
        return bool(d.ok and got and all(got.count(k) <= truth["kinds"].count(k) for k in got))


SYNTH = AcarsVhfSynth()
