"""DSRC / IEEE 802.11p (clause 17 OFDM at 10 and 5 MHz channel spacing, 5.9 GHz), signature: the 20 MHz Wi-Fi front end at half and quarter clock (nacw.core.wifi.clocked: what a frame must show, the
bound, what is never read). This file holds the channel plan.
"""
from __future__ import annotations

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.wifi import clocked
from ..base import Verifier

WAVEFORM_ID = "dsrc_80211p"
# 10 MHz channels 172, 174 ... 184 at 5000 + 5 n MHz. The centres of the 5 MHz channels were not found in an open source: ns-3 puts them on the 10 MHz centres "for simplification";
# the other raster is the band cut into 5 MHz from 5850 MHz (unverified). Both are searched, and the bound counts both
CH_10 = tuple(5860e6 + 10e6 * k for k in range(7))
CH_5 = CH_10 + tuple(5852.5e6 + 5e6 * k for k in range(15))
PLAN = clocked.Plan(((0.5, 10e6, CH_10), (0.25, 5e6, CH_5)))


def search(iq, fs: float, fc: float) -> list:
    """The frames of one band cut at every clock that has a channel at fc (clocked.search)."""
    return clocked.search(PLAN, iq, fs, fc)


class DsrcVerifier(clocked.ClockedRows, RowsThroughBatch, Verifier):
    waveform_id = WAVEFORM_ID
    name = "DSRC / IEEE 802.11p (clause 17 OFDM at 10 and 5 MHz channel spacing, 5.9 GHz)"
    plan = PLAN
    signature = ("short and long training fields at 10 or 5 MHz channel spacing (lag-64 repetition, compact channel), SIGNAL (parity, RATE, reserved, tail), no later format behind the "
                 "lowest rate, SERVICE reserved bits zero")
    false_alarm = ("twice the better of two bounds: all k frames, the larger of (N_lsig 2^-18)^k / k! (noise, anything not of this clock) and (N_low 2^-9)^k / k! over the frames at the lowest "
                   "rate (a later format of the same clock); the k' frames at other rates alone, (N_lsig 2^-18)^k' / k'!. N over every clock and centre searched")
    sources = ("IEEE 802.11-2020 clause 17 (OFDM PHY at 10 and 5 MHz channel spacing: preamble, SIGNAL, SERVICE, scrambler) and annex E", "ns-3 wifi-phy-operating-channel.cc (channels 172-184)", "FCC 24-123 (89 FR 100838)")
    extent = Extent(DECODED, 0.0, "the clock its SIGNAL field decodes at: 53 sub-carriers of 156.25 or 78.125 kHz", BURST, "short training field to the end its SIGNAL field states")

    def verify_iq(self, iq, fs, fc):
        return self.judge(search(iq, fs, fc), fc)


VERIFIER = DsrcVerifier()
