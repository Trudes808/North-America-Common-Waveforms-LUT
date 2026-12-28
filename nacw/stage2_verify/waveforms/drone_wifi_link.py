"""Wi-Fi from an address block of a maker of drones: ordinary 802.11 on a 20 MHz channel with addresses of DJI, Parrot, Skydio or Zipline. The maker is what is shown, not an aircraft: its cameras, hands-free sets and
other accessories have addresses of the same blocks.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py), a recognition above the PHY as wifi_awdl_apple is: the shared OFDM front end finds the PPDUs, the first octets of the non-HT ones (RTS, CTS, block
acknowledgements, beacons) are decoded, and an address in them begins with a registered prefix of such a maker (nacw/core/uas/wifi_link.py). The PHY is Wi-Fi's, so every such frame is wifi_ofdm_80211ag as
well. No address is kept: the prefix is looked up in memory.

False alarm: P(>= k of n headers) <= (n p)^k / k!, p = 3 addresses x 17 prefixes / 2^24, k the DIFFERENT addresses met (2026-12-28): frames of one station carry one address, which is met by chance once. Another Wi-Fi station cannot have such an address unless it copies one: randomised addresses carry the
"locally administered" bit, which no registered prefix has. At least two frames are asked for. What cannot be told: which of the maker's products it is.
"""
from __future__ import annotations

import math
from collections import Counter

from ...core.ble.rows import RowsThroughBatch
from ...core.events import distinct
from ...core.extent import BURST, DECODED, Extent
from ...core.uas import wifi_link as wl
from ...core.wifi import ofdm_verify, special
from ..base import Verifier, log10_poisson_tail

WAVEFORM_ID = "drone_wifi_link"
MIN_FRAMES = 2


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


class DroneWifiVerifier(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """802.11 frames whose addresses belong to a maker of small aircraft."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi from an address block of a maker of drones (its cameras and accessories included)"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "non-HT OFDM PPDUs whose MAC header holds an address with a registered prefix of DJI, Parrot, Skydio or Zipline"
    false_alarm = "(n p)^k / k! over the n headers decoded for k different addresses, p = 3 x 17 / 2^24; two frames at least"
    sources = ("IEEE registry of assigned prefixes (MA-L)", "IEEE 802.11-2020 9.2 (address fields)")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the format and width the PPDU's SIG field states, placed by the channel raster", BURST, "L-STF to the end the L-SIG states")
    rides_on = "wifi_ofdm_80211ag"

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def bound_events(self, events, search):
        if len(events) < MIN_FRAMES:
            return 0.0 if events else None
        return log10_poisson_tail(math.log10(max(int(search["n"]), 1) * wl.P_HEADER), len(distinct(events)))

    def verify_iq(self, iq, fs, fc):
        return self.verify_front(search(iq, fs), fc)

    def verify_front(self, fe, fc):
        """The result of one row from its front end and its decoded headers."""
        heads = special.heads(fe)
        hits = wl.of_heads(heads)
        idx = sorted(hits)
        events = ofdm_verify.ppdu_events(fe, idx, fc, log10_p=math.log10(wl.P_HEADER))
        for e, i in zip(events, idx):
            e.group = wl.maker_address(heads[i])[1]                 # in memory only
        size = {"n": max(len(heads), 1)}
        pfa = self.bound_events(events, size)
        makers = Counter(hits.values())
        ev = (f"{len(idx)} of {len(heads)} frame headers on {fc / 1e6:.0f} MHz hold an address of " + ", ".join(m for m, _ in makers.most_common()) + f" ({len(distinct(events))} different; an aircraft, a remote control, a camera or an accessory of that maker), log10 Pfa {pfa:.1f}" if idx
              else f"no address of a drone maker in {len(heads)} headers")
        return self.result(pfa, score=float(len(idx)), evidence=ev, measurements={"ppdus": int(fe.n), "headers_decoded": len(heads), "frames": len(idx), "addresses": len(distinct(events)), "makers": dict(makers)},
                           handoff={"_fe": fe, "ppdus": idx, "makers": dict(makers)}, events=events, search=size)


VERIFIER = DroneWifiVerifier()
