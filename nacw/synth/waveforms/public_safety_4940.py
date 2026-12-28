"""Test transmitter of public_safety_4940: clause 17 frames of random octets, 10 MHz on two neighbouring 5 MHz channels taken together (4950 MHz) or 5 MHz on the upper of the two
(nacw.core.wifi.clocked_tx)."""
from __future__ import annotations

import numpy as np

from ...core.wifi import clocked_tx
from ._base import Synth


class PublicSafety4940Synth(Synth):
    waveform_id = "public_safety_4940"
    fs = 20e6
    fc_hz = 4950e6
    bw_hz = 10e6
    max_f_off_hz = 50e3                          # 10 ppm
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng, clock: float | None = None):
        x, truth = clocked_tx.case(rng, self.fs, clock)
        if truth["width_mhz"] == 5.0:
            x = (x * np.exp(2j * np.pi * 2.5e6 / self.fs * np.arange(len(x)))).astype(np.complex64)
        return x, truth

    def check(self, truth, d):
        return clocked_tx.recovered(truth, d)


SYNTH = PublicSafety4940Synth()
