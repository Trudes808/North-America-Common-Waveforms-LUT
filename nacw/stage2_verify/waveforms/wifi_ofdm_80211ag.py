"""Wi-Fi non-HT OFDM (802.11a / g), signature: the shared OFDM PPDU front end (nacw.core.wifi.ppdu), and the non-HT format.

What this verifier proves about each PPDU it counts (non_ht in nacw.core.wifi.ofdm_verify):
non-HT PPDUs: RATE in L-SIG is one of the eight legacy rates; at 6 Mbps the symbols after L-SIG are BPSK, not
QBPSK, and not an RL-SIG repetition; and the SERVICE field of the first two DATA symbols, after the descrambler
seeded from its first 7 bits, has its 9 reserved bits zero.

The front end (shared by the five generations, computed once per band cut): L-STF plateaus (lag-16 repetition)
with a lag-64 pre-test, timing on the L-LTF, two channel-blind L-LTF tests (the long symbols repeat, the channel
they give is compact in time: multi-antenna transmitters send the legacy fields with cyclic shifts that defeat
a time-domain template), L-SIG decoded with a free-end Viterbi, format statistics weighted by tone SNR.

False alarm (nacw.core.wifi.ofdm_verify): the larger of two union / Poisson bounds over the k passing PPDUs,
P(>= k) <= (N 2^-b)^k / k!: noise or a non-Wi-Fi emission (N = L-SIG decodes, b = L-SIG 9 bits + the format's
checks) and a Wi-Fi PPDU of another format (N = PPDUs in the class, b = the format's checks alone). The bits are
listed there; their chance rates were measured on random LLRs. The L-LTF tests are required but not counted.

Events (phase 5F): one per PPDU that passes, from its L-STF start to its end per L-SIG, on its 20 MHz channel
(nacw.core.wifi.ofdm_verify.ppdu_events); bound_events is the same two-term bound over any set of them, with the N's
of the whole search.

    search(iq, fs)   the shared front end of this band (cached: every Wi-Fi OFDM verifier of an emission reuses it)
    VERIFIER         verified when the bound <= 10^-4; measurements: formats, SNR, CFO and the format's fields
"""
from __future__ import annotations

from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, DECODED, Extent
from ...core.wifi import ofdm_verify
from ..base import Verifier

WAVEFORM_ID = "wifi_ofdm_80211ag"
GROUP = "non_ht"


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


class WifiNonHtVerifier(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """Wi-Fi non-HT OFDM (802.11a / g): non-HT PPDUs on a 20 MHz channel (or a 20 MHz sub-channel of a wider one)."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi non-HT OFDM (802.11a / g)"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "L-STF / L-LTF (channel-blind: lag-64 repetition, compact channel), L-SIG (parity, RATE, reserved, tail), non-HT format (no QBPSK, no RL-SIG at 6 Mbps), SERVICE reserved bits zero"
    false_alarm = ("max of two Poisson / union bounds over the k passing PPDUs: (N_lsig 2^-%d)^k / k! (noise, non-Wi-Fi) and "
                   "(N_class 2^-%d)^k / k! (another Wi-Fi format); L-LTF repetition / compactness required, not counted"
                   % (ofdm_verify.BITS_A[GROUP], ofdm_verify.BITS_B[GROUP]))
    sources = ("IEEE 802.11-2020 Clause 17 (OFDM PHY: L-STF, L-LTF, L-SIG, SERVICE, scrambler)", "gr-ieee802-11 (sequences, rates, scrambler)")

    evidence_form = "events"            # one event per PPDU that passes the format's checks (ofdm_verify.ppdu_events)
    extent = Extent(DECODED, 0.0, "the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed",
                    BURST, "L-STF to the end its L-SIG states")

    # every 20 MHz channel of the box is tried and every distinct one that verifies is reported (phase 6G,
    # Verifier.merge_channels); the bound's bit counts are per format, the L-SIG decodes and PPDUs in class add over
    # the channels searched
    all_channels = True
    search_constants = ("bits_a", "bits_b")

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw, max_n=ofdm_verify.MAX_CENTRES_ALL)

    def bound_events(self, events, search):
        """The larger of the two Poisson terms over these PPDUs, with the N's of the whole search (L-SIG decodes,
        PPDUs in the class): ofdm_verify.bound_events."""
        return ofdm_verify.bound_events(events, search)

    # phase 8F4: native rows (ofdm_verify.FrontEndRows: every row's front end from ofdm_verify.front_ends, kept per cut and
    # shared by the seven ids on it; verify() / verify_many() the Wi-Fi carrier loop over one / many emissions)
    def verify_iq(self, iq, fs, fc):
        return self.verify_front(search(iq, fs), fc)

    def verify_front(self, fe, fc):
        """The result of one row from its front end (host work only: the front end's fields are on the host)."""
        r = ofdm_verify.verify_fe(fe, GROUP, "non-HT", fc)
        r["handoff"]["channel_mhz"] = round(fc / 1e6, 3)
        return self.result(self.bound_events(r["events"], r["search"]), score=r["score"], evidence=r["evidence"],
                           measurements=r["measurements"], handoff=r["handoff"], events=r["events"], search=r["search"])


VERIFIER = WifiNonHtVerifier()
