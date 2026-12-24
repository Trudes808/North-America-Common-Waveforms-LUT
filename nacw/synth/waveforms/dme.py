"""Reference transmitter of DME (Rec. ITU-R M.2013 Table 1), written from the catalogue record, not from the receiver: pairs of sine-squared pulses, 3.5 +- 0.4 us between their
half-amplitude points and 12, 30 or 36 +- 0.2 us apart, on 1100 MHz, a channel where all three occur.

  interrogator   one to three aircraft, each 30 to 150 pairs a second at jittered instants, its own level and a carrier up to 40 kHz off
  beacon         700 to 2700 pairs a second at random instants (squitter and replies), at least 60 us apart; `beacon()` also keys an identification in Morse
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

LETTERS = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "G": "--.", "K": "-.-", "M": "--", "N": "-.", "O": "---", "R": ".-.", "S": "...", "T": "-", "U": "..-", "X": "-..-"}


def put_pair(buf: np.ndarray, fs: float, t: float, spacing_us: float, width_us: float, level: float, f_hz: float, rng) -> None:
    """One pulse pair whose first pulse peaks at t (s)."""
    ph = rng.uniform(0, 2 * np.pi)
    for k in range(2):
        c = t + k * spacing_us * 1e-6
        i0, i1 = max(int((c - width_us * 1e-6) * fs), 0), min(int((c + width_us * 1e-6) * fs) + 2, len(buf))
        x = (np.arange(i0, i1) / fs - c) * 1e6
        y = np.where(np.abs(x) < width_us, np.cos(0.5 * np.pi * x / width_us) ** 2, 0.0)          # half amplitude at +- width / 2
        buf[i0:i1] += (level * y * np.exp(1j * (2 * np.pi * f_hz * np.arange(i0, i1) / fs + ph))).astype(np.complex64)


def random_times(rng, rate: float, dur: float, dead_s: float = 60e-6) -> np.ndarray:
    return np.cumsum(dead_s + rng.exponential(max(1.0 / rate - dead_s, 1e-6), int(rate * dur * 1.5) + 8))


def beacon_times(rng, rate: float, dur: float, ident: str = "", at: float = 0.5, dot_s: float = 0.125) -> np.ndarray:
    """Pair instants of a ground beacon; `ident` keyed in Morse from `at` on: dots and dashes are trains of 1350 pairs a second in place of the random ones."""
    t = random_times(rng, rate, dur)
    x = at
    for ch in ident:
        for e in LETTERS[ch]:
            d = dot_s * (3 if e == "-" else 1)
            t = np.concatenate([t[(t < x) | (t >= x + d)], x + np.arange(int(d * 1350)) / 1350.0])
            x += d + dot_s
        x += 2 * dot_s
    return np.sort(t[t < dur - 100e-6])


class DmeSynth(Synth):
    """0.3 s of 1100 MHz at 4 MSps."""

    waveform_id = "dme"
    fs = 4e6
    fc_hz = 1100e6
    bw_hz = 0.5e6
    duration_s = 0.3
    max_f_off_hz = 5e3                  # the receiver's; each aircraft has its own besides
    max_t_off_s = 1e-3
    confirm_expected = False            # no check: VERIFIED is the ceiling
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    mode: str | None = None             # "beacon": a ground beacon of an X channel (962-1024, 1151-1213 MHz), for scenes that place it there

    def frames(self, rng, kind: str | None = None):
        kind = kind or ("ground X" if self.mode == "beacon" else ("air X", "air Y", "ground Y")[int(rng.integers(3))])
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        gap = {"air X": 12.0, "air Y": 36.0, "ground Y": 30.0, "ground X": 12.0}[kind]
        n = 0
        for _ in range(1 if kind.startswith("ground") else int(rng.integers(1, 4))):
            if kind.startswith("ground"):
                t, f = random_times(rng, rng.uniform(700, 2700), self.duration_s), rng.uniform(-10e3, 10e3)
            else:
                pri = 1 / rng.uniform(30, 150)
                t, f = np.cumsum(pri * rng.uniform(0.7, 1.3, int(self.duration_s / pri * 1.5) + 4)) - pri * rng.uniform(0, 0.7), rng.uniform(-40e3, 40e3)
            s, w, a = gap + rng.uniform(-0.2, 0.2), rng.uniform(3.1, 3.9), rng.uniform(0.7, 1.0)
            for x in t[t < self.duration_s - 60e-6]:
                put_pair(buf, self.fs, x, s, w, a, f, rng)
                n += 1
        return buf, {"kind": kind, "pairs": n}

    def check(self, truth, d):
        return d.fields.get("sender", "").startswith({"air X": "interrogator (X", "air Y": "interrogator (Y", "ground Y": "ground beacon (Y", "ground X": "ground beacon (X"}[truth["kind"]])


SYNTH = DmeSynth()
