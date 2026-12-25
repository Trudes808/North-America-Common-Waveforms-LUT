"""Reference transmitter of Mode A / C replies (ICAO Annex 10 Vol IV 3.1.1.6), written from the catalogue record, not from the receiver.

Three to six aircraft are swept by one radar beam each: runs of 6 to 14 replies at 2 to 5 ms (3.1.1.8: at most 450 interrogations a second), Mode A and Mode C taking turns,
each aircraft with its own code, altitude, level and carrier (up to 3 MHz off, 3.1.1.2.2). Pulses of 0.45 us with edges of 0.05-0.1 / 0.05-0.2 us, places within 0.05 us, SPI now and then.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth

PLACES = {"C1": 1.45, "A1": 2.90, "C2": 4.35, "A2": 5.80, "C4": 7.25, "A4": 8.70, "B1": 11.60, "D1": 13.05, "B2": 14.50, "D2": 15.95, "B4": 17.40, "D4": 18.85}


def pulse_shape(t: np.ndarray, t0: float, width: float, rise: float, fall: float) -> np.ndarray:
    """A pulse in us, `width` between its half-amplitude points, linear edges."""
    return np.clip(np.minimum((t - t0) / rise + 0.5, (t0 + width - t) / fall + 0.5), 0.0, 1.0)


def reply(fs: float, names: set, rng, spi: bool = False) -> np.ndarray:
    """One reply from 1 us before F1 (real amplitude, unit)."""
    t = np.arange(int(27e-6 * fs)) / fs * 1e6 - 1.0 - rng.uniform(0, 1e6 / fs)
    at = [0.0, 20.3] + sorted(PLACES[n] for n in names) + ([24.65] if spi else [])
    rise, fall, w = rng.uniform(0.05, 0.1), rng.uniform(0.05, 0.2), rng.uniform(0.4, 0.5)
    y = np.zeros(len(t))
    for x in at:
        y = np.maximum(y, pulse_shape(t, x + (rng.uniform(-0.05, 0.05) if x else 0.0), w, rise, fall) * 10 ** (rng.uniform(-0.5, 0.5) / 20))
    return y


def identity(rng) -> set:
    """Four octal digits as pulses, not all empty."""
    while True:
        s = {n for n in PLACES if rng.random() < 0.5}
        if s:
            return s


def altitude(rng) -> set:
    """A Gillham altitude: no D1, one of the five legal C groups."""
    c = [{"C4"}, {"C2", "C4"}, {"C2"}, {"C1", "C2"}, {"C1"}][int(rng.integers(5))]
    return c | {n for n in ("A1", "A2", "A4", "B1", "B2", "B4") if rng.random() < 0.5}


class ModeACReplySynth(Synth):
    """60 ms of 1090 MHz at 16 MSps."""

    waveform_id = "ssr_mode_ac_reply_1090"
    fs = 16e6
    fc_hz = 1090e6
    bw_hz = 3e6
    duration_s = 0.06
    max_f_off_hz = 50e3                 # besides each aircraft's own offset
    max_t_off_s = 1e-3
    confirm_expected = False            # no check: VERIFIED is the ceiling
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        n = 0
        for _ in range(int(rng.integers(3, 7))):
            a, c, spi = identity(rng), altitude(rng), rng.random() < 0.1
            lvl, f, pri = rng.uniform(0.6, 1.0), rng.uniform(-2.5e6, 2.5e6) * rng.random() ** 2, rng.uniform(2.2e-3, 5e-3)
            t = rng.uniform(1e-3, 0.03)
            for k in range(int(rng.integers(6, 15))):
                y = reply(self.fs, c if k % 2 else a, rng, spi and k % 2 == 0)
                i = int(t * self.fs)
                if i + len(y) >= len(buf):
                    break
                buf[i: i + len(y)] += (lvl * y * np.exp(1j * (2 * np.pi * f * np.arange(len(y)) / self.fs + rng.uniform(0, 2 * np.pi)))).astype(np.complex64)
                n += 1
                t += pri
        return buf, {"replies": n}

    def check(self, truth, d):
        return 0.5 * truth["replies"] <= d.fields.get("replies", 0) <= truth["replies"]


SYNTH = ModeACReplySynth()
