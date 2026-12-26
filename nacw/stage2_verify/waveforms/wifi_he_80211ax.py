"""Wi-Fi 6 / 802.11ax HE, signature: the shared OFDM PPDU front end (nacw.core.wifi.ppdu), and the HE format.

What this verifier proves about each PPDU it counts (he in nacw.core.wifi.ofdm_verify):
HE PPDUs (SU, ER SU, MU, TB): L-SIG at 6 Mbps with LENGTH mod 3 in {1, 2}, the RL-SIG (the symbol after L-SIG
repeats it: SNR-weighted correlation > 0.5), and HE-SIG-A (two BPSK symbols on the 52 HT tones, HT 20 MHz
interleaver, one BCC block) with a clean tail and a passing CRC-4.

The CRC-4 (nacw.core.wifi.ppdu.sig_crc4) is the four most significant bits c7..c4 of the HT-SIG CRC-8 (preset
ones, complemented) over A1 B0-B25 + A2 B0-B15. The catalog marked it unverified and phase 3E found no second
source; it is settled here on air: of the 75 HE PPDUs with RL-SIG and a clean HE-SIG-A tail in the 2026-11 Wi-Fi
captures (5180, 5220, 5240, 5500-5580 MHz), 74 carry exactly this CRC; c3..c0 of the same register matches 0,
the uncomplemented register 0, the CRC over 34 or 41 bits 1 and 2 (chance: 75 / 16 = 4.7).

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

WAVEFORM_ID = "wifi_he_80211ax"
GROUP = "he"


def search(iq, fs: float):
    """The PPDUs of one 20 MHz band cut (nacw.core.wifi.ppdu.front_end, cached per array)."""
    return ofdm_verify.cached_front_end(iq, fs)


class WifiHeVerifier(ofdm_verify.FrontEndRows, RowsThroughBatch, Verifier):
    """Wi-Fi 6 / 802.11ax HE: HE PPDUs on a 20 MHz channel (or a 20 MHz sub-channel of a wider one)."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi 6 / 802.11ax HE"
    bandwidth_hz = 20e6
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    min_snr_db = 0.0
    signature = "legacy preamble + L-SIG (6 Mbps, LENGTH mod 3 != 0), RL-SIG repetition, HE-SIG-A tail and CRC-4"
    false_alarm = ("max of two Poisson / union bounds over the k passing PPDUs: (N_lsig 2^-%d)^k / k! (noise, non-Wi-Fi) and "
                   "(N_class 2^-%d)^k / k! (another Wi-Fi format); L-LTF repetition / compactness required, not counted"
                   % (ofdm_verify.BITS_A[GROUP], ofdm_verify.BITS_B[GROUP]))
    sources = ("IEEE 802.11ax-2021 Clause 27 (HE PHY: RL-SIG, L-SIG LENGTH rule, HE-SIG-A)", "Linux ath11k hal_rx.h (HE-SIG-A bit positions)", "MathWorks wlanFormatDetect (format rules)", "on-air check of the CRC-4 (74 / 75 HE PPDUs)")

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
        r = ofdm_verify.verify_fe(fe, GROUP, "HE", fc)
        r["handoff"]["channel_mhz"] = round(fc / 1e6, 3)
        return self.result(self.bound_events(r["events"], r["search"]), score=r["score"], evidence=r["evidence"],
                           measurements=r["measurements"], handoff=r["handoff"], events=r["events"], search=r["search"])


VERIFIER = WifiHeVerifier()
