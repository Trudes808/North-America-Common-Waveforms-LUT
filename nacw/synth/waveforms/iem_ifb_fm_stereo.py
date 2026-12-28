"""Reference transmitter of a stereo in-ear monitor: the multiplex of stereo FM (sum, 19 kHz pilot, difference on 38 kHz) on a carrier in the television band.

Figures from public data: Sennheiser SR IEM G4 (peak deviation 48 kHz, pilot 19 kHz at 5 kHz), Shure PSM 300 and PSM 900 (FM, MPX stereo, 34 kHz nominal, pilot 19 kHz). No RDS. The
programme is noise shaped like music, drawn anew each time.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth


def fm(f: np.ndarray, fs: float, rng) -> np.ndarray:
    return np.exp(1j * (2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi))).astype(np.complex64)


def music(rng, fs: float, n: int) -> np.ndarray:
    """Tones with their overtones over noise that falls with frequency, 0 to 15 kHz, unit rms."""
    t = np.arange(n) / fs
    a = sps.lfilter([1.0], [1.0, -np.exp(-2 * np.pi * 800.0 / fs)], rng.standard_normal(n))
    a = 0.5 * a / np.std(a)
    for f0 in rng.uniform(80, 900, 4):
        for k in range(1, 8):
            a = a + 0.5 / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 2 * np.pi))
    a = np.convolve(a, sps.firwin(801, 15e3, fs=fs), mode="same")
    return a / max(float(np.std(a)), 1e-9)


def monitor(rng, fs: float, dur: float, dev: float = 48e3, pilot_dev: float = 5e3, width: float = 0.5, pilot_hz: float = 19e3) -> np.ndarray:
    """width: rms of the difference signal over that of the sum."""
    n = int(dur * fs)
    ph = 2 * np.pi * pilot_hz * np.arange(n) / fs + rng.uniform(0, 2 * np.pi)
    m = music(rng, fs, n) + width * music(rng, fs, n) * np.sin(2 * ph)
    m = np.clip(m / max(float(np.percentile(np.abs(m), 99.5)), 1e-9), -1, 1) * (dev - pilot_dev)
    return fm(m + pilot_dev * np.sin(ph), fs, rng)


class IemSynth(Synth):
    """0.25 s of one monitor at 600 kHz."""

    waveform_id = "iem_ifb_fm_stereo"
    overlaps = ("fm_broadcast", "hd_radio_fm")      # the same multiplex: the band tells them apart (tests/test_wf_iem_ifb_fm_stereo.py)
    fs = 600e3
    fc_hz = 540.2e6
    bw_hz = 200e3
    duration_s = 0.25
    max_f_off_hz = 26e3
    max_t_off_s = 0.0
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        dev, width = float(rng.uniform(34e3, 48e3)), float(rng.uniform(0.4, 0.9))      # (a mono mix has no difference signal: tested by itself)
        return monitor(rng, self.fs, self.duration_s, dev, float(rng.uniform(3.4e3, 5.2e3)), width), {"dev": dev, "width": width}

    def check(self, truth, d):
        return bool(d.fields.get("pilot_deviation_hz"))


SYNTH = IemSynth()
