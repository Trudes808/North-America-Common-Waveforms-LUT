"""Reference transmitter of air-band voice (A3E, 47 CFR 87.137 / 87.141): speech-like audio on a double-sideband carrier, keyed by hand or on all the time.

Written from the catalogue record (air_band_voice), not from the receiver: audio in 300-2500 Hz, modulation of 70 to 95 % on the peaks (87.141(a): at
most 100 %), carrier up to 20 ppm off its channel, a push-to-talk transmission inside the window in two cases of three (the carrier starts and
ends, some unmodulated carrier before the first word), else a continuous broadcast (ATIS, AWOS). Synthetic speech of the weather-radio transmitter.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth, speech_like


def am_voice(rng, fs: float, dur: float, depth: float, keyed: tuple[float, float] | None = None) -> np.ndarray:
    """The clean baseband (unit carrier): speech of peak modulation `depth`, the carrier on during `keyed` (s)."""
    a = np.convolve(speech_like(rng, fs, dur), sps.firwin(401, [300, 2500], pass_zero=False, fs=fs), mode="same")
    a /= max(float(np.percentile(np.abs(a), 99.9)), 1e-12)
    x = 1.0 + np.clip(depth * a, -1.0, 1.0)
    if keyed:
        t = np.arange(len(x)) / fs
        k = np.clip((t - keyed[0]) / 2e-3, 0, 1) * np.clip((keyed[1] - t) / 2e-3, 0, 1)
        x = np.where(k > 0, x * k, 0.0)
    return (x * np.exp(1j * rng.uniform(0, 2 * np.pi))).astype(np.complex64)


class AirBandVoiceSynth(Synth):
    """1.2 s of one channel at 50 kHz."""

    waveform_id = "air_band_voice"
    fs = 50e3
    fc_hz = 127.5e6
    bw_hz = 8e3                       # the SNR's reference band and the box
    duration_s = 1.2
    max_f_off_hz = 2500.0             # 20 ppm
    max_t_off_s = 2e-3
    confirm_expected = False          # speech carries no check: VERIFIED is the ceiling
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        depth, ptt = float(rng.uniform(0.7, 0.95)), rng.random() < 2 / 3
        keyed = (float(rng.uniform(0.0, 0.2)), float(rng.uniform(1.0, 1.2))) if ptt else None
        return am_voice(rng, self.fs, self.duration_s, depth, keyed), {"depth": depth, "ptt": ptt}

    def check(self, truth, d):
        return bool(d.fields.get("voice_stretches", 0) >= 1)


SYNTH = AirBandVoiceSynth()
