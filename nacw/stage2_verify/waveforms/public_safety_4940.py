"""4.9 GHz band (47 CFR 90 subpart Y), clause 17 OFDM at 10 MHz channel spacing. Stage-2 verifier: the shared Wi-Fi front end on a band cut 10 MHz wide and read at twice its rate
(nacw.core.wifi.half_clock: what a frame must show, the bound, what is never read). This file holds the channels.
"""
from __future__ import annotations

from ...core.extent import BURST, STANDARD, Extent
from ...core.wifi import half_clock as hc
from ..base import Verifier

WAVEFORM_ID = "public_safety_4940"
# two neighbours of 5 MHz taken together: channels 6-13 at 4947.5 + 5 k MHz (47 CFR 90.1213(a), aggregation (b)) and the five 1 MHz channels at either end of the band as one
CHANNELS_HZ = tuple(4945e6 + 5e6 * k for k in range(9))
STEP_HZ = 5e6


def search(iq, fs: float):
    """The frames of one 10 MHz cut, in the time of a 20 MHz channel."""
    return hc.search(iq, fs)


class PublicSafety4940Verifier(hc.HalfClockVerifierPart, Verifier):
    waveform_id = WAVEFORM_ID
    name = "4.9 GHz band (47 CFR 90 subpart Y), clause 17 OFDM at 10 MHz channel spacing"
    channels_hz = CHANNELS_HZ
    step_hz = STEP_HZ
    signature = ("L-STF, L-LTF (lag-64 repetition, compact channel), L-SIG (parity, RATE, reserved, tail) and SERVICE (reserved bits zero) of 802.11 non-HT OFDM, every time twice as long; no "
                 "later format behind the lowest rate")
    false_alarm = ("twice the better of two bounds: all k frames, the larger of (N_lsig 2^-18)^k / k! (noise, anything not of this clock) and (N_low 2^-9)^k / k! over the frames at the lowest "
                   "rate (a later format at half clock); the k' frames at other rates alone, (N_lsig 2^-18)^k' / k'!. N over every channel searched. Assumed, and what a verdict on one frame rests on: every later format at half clock sends the lowest RATE code")
    sources = ("47 CFR 90.1213 (band plan of 4940-4990 MHz)", "IEEE 802.11-2020 clause 17 (OFDM PHY at 10 MHz channel spacing: preamble, SIGNAL, SERVICE, scrambler)")
    extent = Extent(STANDARD, hc.OCCUPIED_HZ, "clause 17 at 10 MHz channel spacing: 53 sub-carriers of 156.25 kHz", BURST, "L-STF to the end its L-SIG states")

    def verify_iq(self, iq, fs, fc):
        return self.judge(search(iq, fs), fc)


VERIFIER = PublicSafety4940Verifier()
