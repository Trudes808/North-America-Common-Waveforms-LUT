"""Drone Remote ID (ASTM F3411) over Wi-Fi, signature: its element in a beacon, or its service in a NAN frame.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py), a recognition above the PHY: the beacons and action frames among the PPDUs of the shared OFDM front end are decoded, and one with a right FCS holds
the vendor element or the service of Remote ID with messages in it whose first octets are a known type and version (nacw/core/uas/remote_id.py). Nothing else of a message is looked at. 48 bits are fixed: the element's
OUI and type or the service's name, the message sizes. Beacons sent as 802.11b (1 Mbit/s) are not read here.
"""
from __future__ import annotations

import math

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.uas import remote_id as um
from ...core.uas import wifi_link as wl
from ...core.wifi import detect, ofdm_verify
from ..base import Verifier, log10_poisson_tail

WAVEFORM_ID = "remote_id_wifi"
FORMATS, FIRST = (detect.NON_HT,), (0x80, 0xD0, 0xE0)


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


def found(fe) -> tuple[list, int]:
    """([(PPDU, what it is)], frames tried)."""
    frames, tried = wl.whole_frames(fe, FORMATS, FIRST)
    out = [(i, um.in_mpdu(f)) for i, f in frames]
    return [(i, k) for i, k in out if k], tried


class RemoteIdWifi(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """Remote ID messages in Wi-Fi beacons and NAN service frames."""

    waveform_id = WAVEFORM_ID
    name = "Drone Remote ID over Wi-Fi (ASTM F3411)"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "a beacon with the vendor element FA:0B:BC 0D or a NAN service frame with the Remote ID service, and in it messages of 25 octets of known types"
    false_alarm = "(n 2^-48)^k / k! over the n frames read, k with the structure; their FCS is stage 3's to count"
    sources = ("ASTM F3411-22a through opendroneid-core-c (Apache-2.0)", "14 CFR 89.310, 89.320")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the format and width the PPDU's SIG field states, placed by the channel raster", BURST, "L-STF to the end the L-SIG states")
    rides_on = "wifi_ofdm_80211ag"

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def bound_events(self, events, search):
        return log10_poisson_tail(math.log10(max(int(search["n"]), 1)) - 48 * math.log10(2), len(events)) if events else None

    def verify_iq(self, iq, fs, fc):
        return self.verify_front(search(iq, fs), fc)

    def verify_front(self, fe, fc):
        """The result of one row from its front end."""
        hits, tried = found(fe)
        events = ofdm_verify.ppdu_events(fe, [i for i, _ in hits], fc, log10_p=-48 * math.log10(2))
        size = {"n": max(tried, 1)}
        pfa = self.bound_events(events, size)
        ev = f"{len(hits)} of {tried} frames with a Remote ID message on {fc / 1e6:.0f} MHz, log10 Pfa {pfa:.1f}" if hits else f"no such frame among {tried}"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements={"ppdus": int(fe.n), "frames": len(hits)}, handoff={"_fe": fe}, events=events, search=size)


VERIFIER = RemoteIdWifi()
