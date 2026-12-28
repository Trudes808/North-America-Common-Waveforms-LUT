"""Test transmitter of public_safety_4940: clause 17 frames of random octets at 10 MHz channel spacing (nacw.core.wifi.half_clock_tx)."""
from __future__ import annotations

from ...core.wifi import half_clock_tx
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
    also_valid_as = ("dsrc_80211p",)          # one PHY in two bands 900 MHz apart: the carrier tells them apart

    def frames(self, rng):
        return half_clock_tx.case(rng, self.fs)

    def check(self, truth, d):
        return half_clock_tx.recovered(truth, d)


SYNTH = PublicSafety4940Synth()
