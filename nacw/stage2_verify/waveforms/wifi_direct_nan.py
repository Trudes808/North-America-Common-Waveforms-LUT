"""Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames, signature: a non-HT OFDM PPDU (the shared front end: L-STF / L-LTF tests, valid L-SIG) whose first
MPDU octets carry a P2P or NAN fixed structure: a P2P group owner's beacon / probe response (SSID 'DIRECT-'), a P2P public action frame (WFA OUI type 9), a NAN service discovery frame (to 51:6f:9a:01:00:00, WFA OUI type 0x13) or a NAN beacon (cluster ID 50:6f:9a:01:xx:xx) (nacw.core.wifi.special.PATTERNS: p2p_go 72 bits, p2p_action 56, nan_sdf 103, nan_beacon 88).

These emitters are ordinary 802.11 OFDM PPDUs; what makes them Wi-Fi Direct / NAN is fixed structure in the MAC header and
body, tested here on the first 48 octets of the PSDU (decoded at the L-SIG rate, free-end Viterbi; the FCS is
stage 3's). Timing (measured, not counted): the interval between matching frames (NAN discovery windows every 512 TU; P2P group owners beacon every ~100 TU).

False alarm: k matching PPDUs among the n headers decoded, P(>= k) <= (n sum_j 2^-bits_j)^k / k! over the
protocol's patterns (the smallest has 56 fixed bits), on top of the PHY tests of the front end.
The channel is a measurement: P2P discovery uses channels 1 / 6 / 11 and NAN channel 6 and 149, but groups operate on any channel, so every Wi-Fi channel is searched.

Events (phase 5F): one per matching PPDU, from its L-STF start to its end per L-SIG, on its 20 MHz channel
(nacw.core.wifi.special.hit_events); bound_events is the bound above over any set of them, n of the whole search.

    search(iq, fs)   the shared front end of this band (cached; the five OFDM generation verifiers use the same one)
"""
from __future__ import annotations

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.wifi import ofdm_verify, special
from ..base import Verifier

WAVEFORM_ID = "wifi_direct_nan"
PROTOCOLS = special.PROTOCOLS[WAVEFORM_ID]
SOCIAL_MHZ = (2412, 2437, 2462, 5745)


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


class WifiDirectNanVerifier(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames: its fixed MAC structure in non-HT OFDM PPDUs on any 20 MHz Wi-Fi channel."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "non-HT OFDM PPDU whose MPDU starts with a P2P (DIRECT- SSID, WFA OUI type 9 action) or NAN (SDF / cluster beacon) fixed structure"
    false_alarm = "(n sum_j 2^-bits_j)^k / k! over the n decoded MPDU headers and the protocol's fixed-field patterns (56 bits at least)"
    sources = ("Wi-Fi Alliance P2P Technical Specification (DIRECT- SSID, P2P IE OUI type 9)", "Wi-Fi Alliance NAN Specification via opendroneid-core-c wifi.c (SDF, cluster ID, OUI type 0x13)", "Linux include/linux/ieee80211.h (WLAN_OUI_TYPE_WFA_P2P)", "on air: DIRECT- group beacons with the P2P element and valid FCS on 2437 MHz")

    evidence_form = "events"            # one event per PPDU whose first octets match (special.hit_events)
    extent = Extent(DECODED, 0.0, "the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed",
                    BURST, "L-STF to the end its L-SIG states")

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def bound_events(self, events, search):
        """(n p)^k / k! over these matching PPDUs, n = the headers decoded in the whole search (special.bound_events)."""
        return special.bound_events(events, search)

    # phase 8F4: native rows (ofdm_verify.FrontEndRows: every row's front end from ofdm_verify.front_ends, kept per cut and
    # shared by the seven ids on it; the decoded headers are kept on the front end, special.heads)
    def verify_iq(self, iq, fs, fc):
        return self.verify_front(search(iq, fs), fc)

    def verify_front(self, fe, fc):
        """The result of one row from its front end and its decoded non-HT headers."""
        ev = special.evidence(fe, PROTOCOLS)
        k = ev["k"]
        events = special.hit_events(fe, ev["hits"], fc, PROTOCOLS)
        srch = special.search_of(ev)
        pfa = self.bound_events(events, srch)
        idx = sorted(ev["hits"])
        meas = {"ppdus": int(fe.n), "headers_decoded": ev["n"], "matches": ev["kinds"],
                "channel_mhz": round(fc / 1e6, 3), "social_channel": round(fc / 1e6) in SOCIAL_MHZ}
        meas.update(special.timing(fe, idx))
        if k:
            evid = (f"{k} PPDUs with the Wi-Fi Direct / NAN structure ({', '.join(f'{a} x{b}' for a, b in ev['kinds'].items())}) among "
                    f"{ev['n']} non-HT headers on {fc / 1e6:.0f} MHz, log10 Pfa {pfa:.1f}")
        else:
            evid = f"no Wi-Fi Direct / NAN structure in {ev['n']} non-HT headers ({fe.n} PPDUs) on {fc / 1e6:.0f} MHz"
        return self.result(pfa, score=float(k), evidence=evid, measurements=meas,
                           handoff={"_fe": fe, "ppdus": idx, "kinds": {int(i): ev["hits"][i] for i in idx}},
                           events=events, search=srch)


VERIFIER = WifiDirectNanVerifier()
