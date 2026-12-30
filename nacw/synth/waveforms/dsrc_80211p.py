"""Test transmitter of dsrc_80211p: clause 17 frames of random octets at 10 MHz channel spacing (nacw.core.wifi.half_clock_tx)."""
from __future__ import annotations

from ...core.wifi import half_clock_tx
from ._base import Synth


class DsrcSynth(Synth):
    waveform_id = "dsrc_80211p"
    fs = 20e6
    fc_hz = 5900e6                               # channel 180
    bw_hz = 10e6
    max_f_off_hz = 100e3                         # 17 ppm
    max_t_off_s = 0.5e-3
    duration_s = 0.01
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    also_valid_as = ("public_safety_4940",)          # one PHY in two bands 900 MHz apart: the carrier tells them apart

    def frames(self, rng):
        return half_clock_tx.case(rng, self.fs)

    def check(self, truth, d):
        return half_clock_tx.recovered(truth, d)


SYNTH = DsrcSynth()
