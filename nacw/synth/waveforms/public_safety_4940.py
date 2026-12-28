"""Test transmitter of the 4.9 GHz band's clause 17 frames: dsrc_80211p's, on two neighbouring 5 MHz channels taken together (4950 MHz) or on the upper of the two."""
from __future__ import annotations

from .dsrc_80211p import ClockedSynth


class PublicSafety4940Synth(ClockedSynth):
    waveform_id = "public_safety_4940"
    fc_hz = 4950e6
    shift_5mhz = 2.5e6
    max_f_off_hz = 50e3                          # 10 ppm


SYNTH = PublicSafety4940Synth()
