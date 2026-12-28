"""Test transmitter: several satellites of the civil L1 C/A family at once, each with its own code, Doppler and delay.

Written from IS-GPS-200N, not from the receiver: the C/A codes by the two-tap method of Table 3-Ia (the receiver delays G2), an SBAS code by its initial G2 setting (PRN code
assignments, January 2026). The navigation bits are drawn at random; each word of 30 gets its parity by the equations of 20.3.5.2 written as a running encoder, and every tenth
word begins with the preamble. Nothing in the bits is a time, an orbit or a health word, the delays and Dopplers are drawn independently of each other, and the samples exist
in memory only: there is no position in them.

The satellites' words begin at one instant and arrive within 18 ms of each other. An SBAS satellite sends random symbols of two code periods.
SNR is that of all satellites together in 2.046 MHz: C/N0 = SNR + 63.1 dB for one alone."""
from __future__ import annotations

import numpy as np

from ._base import Synth

CHIP_HZ, CARRIER_HZ = 1.023e6, 1575.42e6
TAPS = {1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9), 9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9), 16: (9, 10),
        17: (1, 4), 18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9), 23: (1, 3), 24: (4, 6), 25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6), 30: (2, 7), 31: (3, 8), 32: (4, 9)}
SBAS_G2 = {131: 0o0551, 133: 0o1731, 135: 0o1216, 138: 0o0450}
MASKS = ("111011000111110011010010", "011101100011111001101001", "101110110001111100110100", "010111011000111110011010", "101011101100011111001101", "001011011110101000100111")


def code(prn: int) -> np.ndarray:
    """+-1 chips of one period."""
    g1, out = [1] * 10, []
    g2 = [1] * 10 if prn in TAPS else [int(b) for b in f"{SBAS_G2[prn]:010b}"][::-1]
    a, b = TAPS.get(prn, (10, 10))
    for _ in range(1023):
        second = g2[a - 1] ^ g2[b - 1] if prn in TAPS else g2[9]
        out.append(1 - 2 * (g1[9] ^ second))
        g1 = [g1[2] ^ g1[9]] + g1[:9]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]] + g2[:9]
    return np.array(out, dtype=np.float64)


def words(rng, n: int, first: int) -> np.ndarray:
    """n words of 30 bits with random content and valid parity; word `first` and every tenth after it begin with the preamble."""
    m = np.array([[int(c) for c in row] for row in MASKS])
    s29, s30, out = 0, 0, []
    for w in range(n):
        d = rng.integers(0, 2, 24)
        if (w - first) % 10 == 0:
            d[:8] = (1, 0, 0, 0, 1, 0, 1, 1)
        par = (m @ d + np.array([s29, s30, s29, s30, s30, s29])) % 2
        out.append(np.concatenate([d ^ s30, par]))
        s29, s30 = int(par[4]), int(par[5])
    return np.concatenate(out)


def satellite(prn: int, fs: float, n: int, doppler: float, delay_s: float, symbols: np.ndarray, symbol_ms: int, turn: float) -> np.ndarray:
    """n samples: code x symbols on the carrier's Doppler, the code's rate with it; each sample the mean of the code over its own duration."""
    c = np.concatenate([code(prn)] * 2)
    run = np.concatenate([[0.0], np.cumsum(c)])
    t = np.arange(n) / fs
    u = (t * (1 + doppler / CARRIER_HZ) - delay_s) * CHIP_HZ + 1023.0 * symbol_ms          # chips since the first symbol began, never negative
    ms = np.floor(u / 1023.0).astype(int)
    v, w = u - 1023.0 * ms, CHIP_HZ / fs
    at = lambda x: run[x.astype(int)] + (x - np.floor(x)) * c[np.minimum(x.astype(int), 2045)]                    # noqa: E731
    return (at(v + w) - at(v)) / w * symbols[ms // symbol_ms] * np.exp(2j * np.pi * (doppler * t + turn))


def sky(rng, fs: float, seconds: float, prns, sbas=(), levels_db=None, dopplers=None) -> tuple[np.ndarray, dict]:
    n = int(seconds * fs)
    x = np.zeros(n, dtype=np.complex128)
    lead, first = int(rng.integers(0, 30)), int(rng.integers(0, 10))
    levels = rng.uniform(-6, 0, len(prns) + len(sbas)) if levels_db is None else np.asarray(levels_db, float)
    dop = rng.uniform(-5e3, 5e3, len(prns) + len(sbas)) if dopplers is None else np.asarray(dopplers, float)
    base = float(rng.uniform(0, 1e-3))
    for i, p in enumerate((*prns, *sbas)):
        if p in TAPS:
            k = int(seconds / 0.02) + 3
            s = 1.0 - 2.0 * words(rng, (k + lead) // 30 + 1, first)[lead: lead + k]
            y = satellite(p, fs, n, dop[i], base + float(rng.uniform(0, 0.018)), s, 20, float(rng.random()))
        else:
            y = satellite(p, fs, n, dop[i], float(rng.uniform(0, 1e-3)), 1.0 - 2.0 * rng.integers(0, 2, int(seconds / 2e-3) + 3), 2, float(rng.random()))
        x += 10 ** (levels[i] / 20) * y
    p = 10 ** (levels / 10)
    x /= np.sqrt(p.sum())
    return x.astype(np.complex64), {"prns": [int(p) for p in prns], "sbas": [int(p) for p in sbas], "doppler_hz": dop.tolist(), "share_db": (10 * np.log10(p / p.sum())).tolist()}


class GpsL1CaSynth(Synth):
    waveform_id = "gps_l1_ca"
    fs = 2.8e6
    fc_hz = CARRIER_HZ
    bw_hz = 2.046e6
    max_f_off_hz = 50.0               # (a receiver's clock error turns carrier and code together: it is in the Dopplers drawn)
    max_t_off_s = 1e-3
    duration_s = 1.9                  # two whole words of every satellite, wherever the first begins
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        prns = sorted(int(p) for p in rng.choice(np.arange(1, 33), 6, replace=False))
        return sky(rng, self.fs, self.duration_s, prns, (int(rng.choice(list(SBAS_G2))),))

    def check(self, truth, d):
        got = set(d.fields.get("prns", ()))
        return bool(got) and got <= set(truth["prns"]) and set(d.fields.get("sbas_prns", ())) <= set(truth["sbas"])


SYNTH = GpsL1CaSynth()
