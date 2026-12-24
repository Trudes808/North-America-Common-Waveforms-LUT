"""Reference transmitter of civil interrogations at 1030 MHz (ICAO Annex 10 Vol IV 3.1.1, 3.1.2.1), written from the catalogue record, not from the receiver.

A ground radar's beam passes for 40 ms: Mode A and Mode C in turn with P2, at 200 to 450 a second, Mode S-only all-calls (UF 11) and addressed interrogations (UF 4, 5, 20, 21) between them. In half
of the cases an aircraft's collision-avoidance system besides, with Mode C-only all-calls (short P4). The parity is made by long division of polynomials written as strings of bits.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

G = "1111111111111010000001001"


def divide(bits: str) -> str:
    """Remainder of the polynomial `bits` by G, 24 bits."""
    b = [int(c) for c in bits]
    for i in range(len(b) - 24):
        if b[i]:
            for k, c in enumerate(G):
                b[i + k] ^= int(c)
    return "".join(map(str, b[-24:]))


def product(a: str, b: str) -> str:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == "1":
            for j, y in enumerate(b):
                out[i + j] ^= int(y)
    return "".join(map(str, out))


def uplink(data: str, address: str) -> str:
    """`data` with its 24 parity bits: the remainder overlaid with the first 24 coefficients of G(x) A(x)."""
    r, o = divide(data + "0" * 24), product(G, address)[:24]
    return data + "".join("1" if x != y else "0" for x, y in zip(r, o))


def pulse(t, a, w):
    return np.clip(np.minimum((t - a) / 0.08 + 0.5, (a + w - t) / 0.12 + 0.5), 0, 1)


def pattern(fs: float, kind: str, rng, bits: str = "") -> np.ndarray:
    """One interrogation from 1 us before P1, unit amplitude, complex."""
    t = np.arange(int(40e-6 * fs)) / fs * 1e6 - 1.0 - rng.uniform(0, 1e6 / fs)
    y = pulse(t, 0.0, 0.8).astype(complex)
    if kind == "S":
        y += pulse(t, 2.0, 0.8)
        start = 5.25 + 0.25 * np.arange(len(bits))
        flips = np.concatenate([[4.75], start[np.array([c == "1" for c in bits])]])                 # instants of 180 degree changes
        y += pulse(t, 3.5, 16.25 if len(bits) == 56 else 30.25) * (1 - 2.0 * (np.searchsorted(flips, t, side="right") % 2))
        return y
    s = 8.0 if kind == "A" else 21.0
    y += pulse(t, 2.0 + rng.uniform(-0.1, 0.1), 0.8) * 10 ** (rng.uniform(-9, 0) / 20) + pulse(t, s + rng.uniform(-0.1, 0.1), 0.8)
    if kind == "A/C all-call":
        y += pulse(t, s + 2.0, 0.8)
    return y


class SsrInterrogationSynth(Synth):
    """60 ms of 1030 MHz at 20 MSps."""

    waveform_id = "ssr_interrogation_1030"
    fs = 20e6
    fc_hz = 1030e6
    bw_hz = 6e6
    duration_s = 0.06
    max_f_off_hz = 20e3
    max_t_off_s = 1e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        jobs, n = [], {"A": 0, "C": 0, "A/C all-call": 0, "S": 0}
        t, pri, k = float(rng.uniform(2e-3, 12e-3)), float(rng.uniform(1 / 450, 1 / 200)), 0
        while t < 0.052:
            jobs.append((t, "AC"[k % 2], ""))
            if rng.random() < 0.6:
                if rng.random() < 0.5:
                    d = "01011" + "".join(rng.choice(["0", "1"], 27))                                 # UF 11
                    jobs.append((t + pri / 2, "S", uplink(d, "1" * 24)))
                else:
                    uf = int(rng.choice([4, 5, 20, 21]))
                    d = f"{uf:05b}" + "".join(rng.choice(["0", "1"], 27 if uf < 16 else 83))
                    jobs.append((t + pri / 2, "S", uplink(d, f"{int(rng.integers(1, (1 << 24) - 1)):024b}")))
            t, k = t + pri, k + 1
        jobs.append((float(rng.uniform(0.053, 0.055)), "S", uplink("01011" + "".join(rng.choice(["0", "1"], 27)), "1" * 24)))
        if rng.random() < 0.5:
            t0 = float(rng.uniform(5e-3, 0.03))
            jobs += [(t0 + 1.13e-3 * i, "A/C all-call", "") for i in range(5)]
        for t, kind, bits in jobs:
            y = pattern(self.fs, kind, rng, bits)
            i = int(t * self.fs)
            x[i: i + len(y)] += (y * np.exp(1j * rng.uniform(0, 6.28)) * (0.8 if kind == "A/C all-call" else 1.0)).astype(np.complex64)
            n[kind] += 1
        return x, {"formats": n, "to_all": sum(1 for _, k, b in jobs if k == "S" and b.startswith("01011"))}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and 0 < f["mode_s_to_all"] <= truth["to_all"] and all(k <= truth["formats"].get(m, 0) for m, k in f["formats"].items()))


SYNTH = SsrInterrogationSynth()
