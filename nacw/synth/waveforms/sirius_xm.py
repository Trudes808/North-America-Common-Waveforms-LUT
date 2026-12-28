"""Test transmitter of the satellite radio satellites' carriers, from the published numbers alone (sources in nacw/core/sdars.py; written from the documents, not from the receiver):
QPSK of arbitrary bits through a root raised cosine, a fixed word at the head of every frame. No source here gives the word's bits: it is drawn once a case.

  Sirius   3.7584 Msym/s, excess bandwidth 0.20, 24 fixed symbols in 1024
  XM       1.64 Msym/s, excess bandwidth 0.15, 32 fixed symbols in 3456

The SYNTH of the module sends Sirius (2322.293 MHz); XM_SYNTH an XM carrier (2333.465 MHz).
"""
from __future__ import annotations

import numpy as np

from ._base import Synth


def shaped(sym: np.ndarray, beta: float, os: int = 2) -> np.ndarray:
    """Symbols through a root raised cosine at `os` samples a symbol, cut in the frequency domain (circular)."""
    n = len(sym) * os
    up = np.zeros(n, dtype=np.complex64)
    up[::os] = sym
    f = np.abs(np.fft.fftfreq(n)) * os                                          # in symbol rates
    h = np.where(f <= (1 - beta) / 2, 1.0, np.where(f >= (1 + beta) / 2, 0.0, np.cos(np.pi / (2 * beta) * (f - (1 - beta) / 2))))
    return (np.fft.ifft(np.fft.fft(up) * h) * np.sqrt(os)).astype(np.complex64)


class SatelliteSynth(Synth):
    """0.26 s of one carrier at two (Sirius) or four samples a symbol."""

    waveform_id = "sirius_xm"
    duration_s = 0.26
    max_f_off_hz = 2500.0
    max_t_off_s = 1e-3
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def __init__(self, system: str = "Sirius", fc_hz: float = 2322.293e6):
        self.system, self.fc_hz = system, fc_hz
        self.baud, self.beta, self.word, self.frame = (3.7584e6, 0.20, 24, 1024) if system == "Sirius" else (1.64e6, 0.15, 32, 3456)
        self.os = 2 if system == "Sirius" else 4                             # (6.56 MSps: the verifier's cut fits)
        self.fs, self.bw_hz = self.os * self.baud, self.baud * (1 + self.beta)

    def frames(self, rng):
        q = lambda *shape: np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, shape)))                  # noqa: E731
        k = int(self.duration_s * self.baud / self.frame) + 1
        s = q(k, self.frame)
        s[:, : self.word] = q(self.word)
        x = shaped(np.roll(s.ravel(), -int(rng.integers(0, self.frame)))[: int(self.duration_s * self.baud)], self.beta, self.os)
        return x, {"system": self.system}

    def check(self, truth, d):
        return bool(str(d.fields.get("system", "")).startswith(truth["system"]))


SYNTH = SatelliteSynth()
XM_SYNTH = SatelliteSynth("XM", 2333.465e6)
