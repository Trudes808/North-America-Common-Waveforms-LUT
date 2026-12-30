"""Test transmitter of analogue FM video: composite 525 / 60 or 625 / 50 timing (line pulses, equalising and broad pulses, blanking, a colour burst) around random grey bars and noise-like texture, no real picture,
frequency modulated with 6 to 8 MHz between pulse tip and white and a sound carrier at 6.0 or 6.5 MHz."""
from __future__ import annotations

import numpy as np

from ._base import Synth

SYSTEMS = {"NTSC": (1.001 / 15750, 525, 3.579545e6), "PAL": (1 / 15625, 625, 4.43361875e6)}


class AnalogVideoSynth(Synth):
    """SNR in 18 MHz (carrier to noise)."""

    waveform_id = "analog_video_fpv"
    fs = 25e6
    fc_hz = 5800e6
    bw_hz = 18e6
    duration_s = 0.06
    max_f_off_hz = 100e3
    max_t_off_s = 1e-3
    confirm_expected = False
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        name = str(rng.choice(list(SYSTEMS)))
        T, lines, burst = SYSTEMS[name]
        n = int(self.duration_s * self.fs)
        t = np.arange(n) / self.fs + float(rng.uniform(0, T * lines))
        half = np.floor(t / (T / 2)).astype(int)                                  # half lines from the start of a frame
        u = t - half * (T / 2)
        in_field = half % lines                                                   # a field is `lines` half lines
        line = half // 2
        x = t - line * T
        bars = rng.random((64, 12))
        y = 0.3 + 0.7 * (0.75 * bars[(line // 9) % 64, np.minimum((x / T * 12).astype(int), 11)] + 0.25 * rng.random(n // 8 + 1)[np.arange(n) // 8])
        y[x > T - 1.5e-6] = 0.3
        y[x < 9.4e-6] = 0.3
        b = (x > 5.3e-6) & (x < 7.8e-6)
        y[b] += 0.15 * np.sin(2 * np.pi * burst * t[b])
        y[x < 4.7e-6] = 0.0
        blank = in_field < 40
        v = np.full(int(blank.sum()), 0.3)
        xb, ub, hb = x[blank], u[blank], in_field[blank]
        eq = (hb < 6) | ((hb >= 12) & (hb < 18))
        broad = (hb >= 6) & (hb < 12)
        v[eq & (ub < 2.35e-6)] = 0.0
        v[broad & (ub < T / 2 - 4.7e-6)] = 0.0
        v[(hb >= 18) & (xb < 4.7e-6)] = 0.0
        y[blank] = v
        k = np.exp(-0.5 * (np.arange(-6, 7) / 1.8) ** 2)
        y = np.convolve(y, k / k.sum(), mode="same")
        swing = float(rng.uniform(6e6, 8e6)) * (1 if rng.random() < 0.7 else -1)
        f = swing * (y - 0.5) + 0.4e6 * np.cos(2 * np.pi * float(rng.choice([6.0e6, 6.5e6])) * t)
        return np.exp(2j * np.pi * np.cumsum(f) / self.fs).astype(np.complex64), {"system": name, "kind": name}

    def check(self, truth, d):
        return d.fields.get("system") == truth["system"] and d.variant == truth["system"]


SYNTH = AnalogVideoSynth()
