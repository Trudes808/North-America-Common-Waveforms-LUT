"""Wi-Fi broadcast video of drones (WFB-ng), signature: its fixed 802.11 header.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py), a recognition above the PHY. WFB-ng sends video as injected 802.11 data frames that nobody acknowledges: frame control 08 01, receiver
ff:ff:ff:ff:ff:ff, transmitter and third address equal and beginning with "WB". The HT (one stream, 20 MHz) and non-HT frames of the shared OFDM front end are decoded and the header of those with a right FCS is
compared: 100 fixed bits. OpenHD and Ruby send other headers and are not recognised. LDPC, 40 MHz and two streams are not decoded.
"""
from __future__ import annotations

import math

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.uas import wifi_link as wl
from ...core.wifi import detect, ofdm_verify
from ..base import Verifier, log10_poisson_tail

WAVEFORM_ID = "wfb_broadcast_video"
FORMATS, FIRST = (detect.NON_HT, detect.HT_MF), ()


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


def found(fe) -> tuple[list, int]:
    """([(PPDU, what it is)], frames tried)."""
    frames, tried = wl.whole_frames(fe, FORMATS, FIRST)
    out = [(i, wl.is_wfb(f) and f[12: 16]) for i, f in frames]
    return [(i, k) for i, k in out if k], tried


class WfbVideo(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """Frames of a WFB-ng broadcast video link."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi broadcast video (WFB-ng)"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "unprotected data frames to everybody whose second and third address are equal and begin with 'WB'"
    false_alarm = "(n 2^-100)^k / k! over the n frames read, k with the structure; their FCS is stage 3's to count"
    sources = ("svpcom/wfb-ng src/wifibroadcast.hpp (GPL-3.0; read, not copied)",)
    extra_try = True                    # a sender of its own, seldom met: it takes none of the ladder's tries (pipeline.cascade.uses_try)
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the format and width the PPDU's SIG field states, placed by the channel raster", BURST, "L-STF to the end the L-SIG states")
    rides_on = "wifi_ht_80211n"

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def bound_events(self, events, search):
        return log10_poisson_tail(math.log10(max(int(search["n"]), 1)) - 100 * math.log10(2), len(events)) if events else None

    def verify_iq(self, iq, fs, fc):
        return self.verify_front(search(iq, fs), fc)

    def verify_front(self, fe, fc):
        """The result of one row from its front end."""
        hits, tried = found(fe)
        events = ofdm_verify.ppdu_events(fe, [i for i, _ in hits], fc, log10_p=-100 * math.log10(2))
        size = {"n": max(tried, 1)}
        pfa = self.bound_events(events, size)
        ev = f"{len(hits)} of {tried} frames of WFB-ng on {fc / 1e6:.0f} MHz, log10 Pfa {pfa:.1f}" if hits else f"no such frame among {tried}"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements={"ppdus": int(fe.n), "frames": len(hits)}, handoff={"_fe": fe}, events=events, search=size)


VERIFIER = WfbVideo()
