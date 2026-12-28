"""Test transmitter of the satellite radio repeaters' multicarrier signals, from the published numbers alone (sources in nacw/core/sdars.py; written from the documents, not from the
receiver): differential QPSK of arbitrary bits, the inverse transform, a cyclic prefix.

  Sirius   1000 data carriers, two reference carriers (one at the start of each half) and nothing at the centre, 2048 samples and 184 of guard at 8.1921375 MSps
  XM       637 carriers of which one is a reference, 2048 and 427 samples at 7.974405577 MSps; every 7.2 ms, after 23 symbols, 61.54 us of an amplitude-modulated synchronisation
           sequence whose content no source gives: arbitrary here, the same every time

The SYNTH of the module sends Sirius (2326.25 MHz); XM_SYNTH an XM ensemble (2337.49 MHz).
"""
from __future__ import annotations

import numpy as np

from ._base import Synth


def multicarrier(rng, bins, refs, guard: int, count: int) -> np.ndarray:
    """(count, 2048 + guard) unit-power symbols on transform bins `bins`; the carriers in `refs` keep their phase."""
    step = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (count, len(bins)))))
    step[0] = np.exp(2j * np.pi * rng.random(len(bins)))
    step[1:, refs] = 1.0
    X = np.zeros((count, 2048), dtype=np.complex64)
    X[:, bins] = np.cumprod(step, axis=0)
    y = np.fft.ifft(X, axis=1) * 2048 / np.sqrt(len(bins))
    return np.concatenate([y[:, 2048 - guard:], y], axis=1).astype(np.complex64)


class RepeaterSynth(Synth):
    """0.26 s of one channel at its own sampling rate."""

    waveform_id = "sirius_xm_terrestrial"
    duration_s = 0.26
    max_f_off_hz = 2500.0                      # 1 ppm
    max_t_off_s = 1e-3
    confirm_expected = False                   # no public check: VERIFIED is the ceiling
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def __init__(self, system: str = "Sirius", fc_hz: float = 2326.25e6):
        self.system, self.fc_hz = system, fc_hz
        self.fs = 8_192_137.5 if system == "Sirius" else 7_974_405.577
        self.bw_hz = 4.0e6 if system == "Sirius" else 2.48e6

    def frames(self, rng):
        n = int(self.duration_s * self.fs)
        if self.system == "Sirius":
            bins = np.concatenate([np.arange(-501, 0), np.arange(1, 502)])
            y = multicarrier(rng, bins, [0, 501], 184, n // 2232 + 1).ravel()
        else:
            frame = 7.2e-3 * self.fs
            count = int(n / frame) + 1
            y = np.zeros(int((count + 1) * frame), dtype=np.complex64)
            sym = multicarrier(rng, np.arange(-318, 319), [0], 427, 23 * count).reshape(count, -1)
            am = np.repeat(rng.choice([0.4, 1.3], 41), 12)[:490] * np.exp(1j * np.pi / 4)
            for k in range(count):
                a = int(round(k * frame))
                y[a: a + 490] = am
                y[a + 491: a + 491 + sym.shape[1]] = sym[k]
        cut = int(rng.integers(0, 2000))                                        # the recording starts anywhere in a symbol
        return y[cut: cut + n], {"system": self.system}

    def check(self, truth, d):
        return bool(str(d.fields.get("system", "")).startswith(truth["system"]))


SYNTH = RepeaterSynth()
XM_SYNTH = RepeaterSynth("XM", 2337.49e6)
