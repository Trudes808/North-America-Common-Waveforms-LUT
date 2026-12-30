"""802.11 OFDM in a 5 MHz channel: the non-HT PHY at a quarter of its clock (IEEE 802.11-2020 clause 17, "5 MHz channel spacing"). Some drones use it, the DJI Mavic Mini's "enhanced Wi-Fi" among them.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Every time of the signal is four times that of a 20 MHz channel and every frequency a quarter, so the band is cut 5 MHz wide and handed to the shared
Wi-Fi front end (nacw/core/wifi/ppdu.py) as if it had been sampled four times as fast; the PPDUs it finds pass the same tests as wifi_ofdm_80211ag (L-STF, L-LTF, L-SIG, SERVICE) and carry the same bound.
Times and frequencies of the events are put back.
"""
from __future__ import annotations

from dataclasses import replace

from ...core.extent import BURST, Extent, STANDARD
from ...core.wifi import ofdm_verify
from ..base import Verifier

WAVEFORM_ID = "wifi_ofdm_5mhz"
GROUP = "non_ht"
SLOW = 4
CHANNELS_2G4_HZ = tuple(2407e6 + 5e6 * k for k in range(1, 14))


def search(iq, fs: float):
    """The PPDUs of one 5 MHz cut, in the time of a 20 MHz channel."""
    return ofdm_verify.cached_front_end(iq, fs * SLOW)


def put_back(events: list, fc: float) -> list:
    """Events of the front end in the signal's own time and frequency."""
    f = lambda x: None if x is None else fc + (x - fc) / SLOW                                    # noqa: E731
    return [replace(e, t0=e.t0 * SLOW, t1=e.t1 * SLOW, f_lo=f(e.f_lo), f_hi=f(e.f_hi),
                    emission=None if e.emission is None else (e.emission[0] * SLOW, e.emission[1] * SLOW, f(e.emission[2]), f(e.emission[3]))) for e in events]


class NarrowOfdmVerifier(Verifier):
    """802.11 non-HT OFDM PPDUs at a quarter of the clock."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi OFDM in a 5 MHz channel (802.11 quarter clock)"
    bandwidth_hz = 5e6
    oversample = 1.0
    centre_rule = "set:" + ",".join(f"{f:.0f}" for f in CHANNELS_2G4_HZ) + ":1.6e6"
    min_snr_db = 0.0
    min_duration_s = 4e-4
    signature = "L-STF, L-LTF, L-SIG and SERVICE of 802.11 non-HT OFDM, every time four times as long"
    false_alarm = "as wifi_ofdm_80211ag: the larger of two union bounds over the passing PPDUs (L-SIG decodes; PPDUs in class)"
    sources = ("IEEE 802.11-2020 clause 17 (5 MHz channel spacing)", "seen on air: DroneDetect V2, Mavic Mini")
    evidence_form = "events"
    extent = Extent(STANDARD, 4.15e6, "802.11 OFDM at a quarter of the clock: 53 carriers of 78.125 kHz", BURST, "L-STF to the end the L-SIG states, times four")
    search_constants = ("bits_a", "bits_b")
    occupied_hz = 4.15e6
    extra_try = True                    # found by the channel search of pipeline.emitters: takes none of the ladder's tries (pipeline.cascade.uses_try)
    raster_hz = CHANNELS_2G4_HZ

    def centres(self, em, cand=None):
        return super().centres(em, cand) if em.fc < 5e9 else [em.fc]

    def bound_events(self, events, search):
        return ofdm_verify.bound_events(events, search)

    def verify_iq(self, iq, fs, fc):
        fe = search(iq, fs)
        r = ofdm_verify.verify_fe(fe, GROUP, "5 MHz non-HT", fc)
        r["handoff"]["_fe"] = fe
        m = r["measurements"]
        for k in ("cfo_hz_median",):
            if m.get(k) is not None:
                m[k] = m[k] / SLOW
        return self.result(self.bound_events(r["events"], r["search"]), score=r["score"], evidence=r["evidence"], measurements=m, handoff=r["handoff"], events=put_back(r["events"], fc), search=r["search"])


VERIFIER = NarrowOfdmVerifier()
