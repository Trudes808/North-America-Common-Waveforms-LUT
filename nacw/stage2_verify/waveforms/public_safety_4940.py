"""4.9 GHz band, clause 17 OFDM at 10 and 5 MHz channel spacing, signature: the 20 MHz Wi-Fi front end at half and quarter clock (nacw.core.wifi.clocked: what a frame must show, the
bound, what is never read). This file holds the channel plan.
"""
from __future__ import annotations

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.wifi import clocked
from ..base import Verifier

WAVEFORM_ID = "public_safety_4940"
# 47 CFR 90.1213(a): 5 MHz channels 6-13 at 4947.5 + 5 k MHz, and the five 1 MHz channels at either end of the band taken together; (b): any of them aggregated, so 10 MHz
# between two neighbours
CH_5 = tuple(4942.5e6 + 5e6 * k for k in range(10))
CH_10 = tuple(4945e6 + 5e6 * k for k in range(9))
PLAN = clocked.Plan(((0.5, 5e6, CH_10), (0.25, 5e6, CH_5)))


def search(iq, fs: float, fc: float) -> list:
    """The frames of one band cut at every clock that has a channel at fc (clocked.search)."""
    return clocked.search(PLAN, iq, fs, fc)


class PublicSafety4940Verifier(clocked.ClockedRows, RowsThroughBatch, Verifier):
    waveform_id = WAVEFORM_ID
    name = "4.9 GHz band, clause 17 OFDM at 10 and 5 MHz channel spacing"
    plan = PLAN
    signature = ("short and long training fields at 10 or 5 MHz channel spacing (lag-64 repetition, compact channel), SIGNAL (parity, RATE, reserved, tail), no later format behind the "
                 "lowest rate, SERVICE reserved bits zero")
    false_alarm = ("twice the better of two bounds: all k frames, the larger of (N_lsig 2^-18)^k / k! (noise, anything not of this clock) and (N_low 2^-9)^k / k! over the frames at the lowest "
                   "rate (a later format of the same clock); the k' frames at other rates alone, (N_lsig 2^-18)^k' / k'!. N over every clock and centre searched")
    sources = ("47 CFR 90.1213 (band plan of 4940-4990 MHz)", "IEEE 802.11-2020 clause 17 (OFDM PHY at 10 and 5 MHz channel spacing: preamble, SIGNAL, SERVICE, scrambler)")
    extent = Extent(DECODED, 0.0, "the clock its SIGNAL field decodes at: 53 sub-carriers of 156.25 or 78.125 kHz", BURST, "short training field to the end its SIGNAL field states")

    def verify_iq(self, iq, fs, fc):
        return self.judge(search(iq, fs, fc), fc)


VERIFIER = PublicSafety4940Verifier()
