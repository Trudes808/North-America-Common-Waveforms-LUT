"""LTE-V2X sidelink (C-V2X, PC5) of vehicles and roadside units, 5895-5925 MHz. Signature: the reference symbols of the control channel, and the synchronisation signals where sent.

Stage-2 verifier (nacw/stage2_verify/base.py has the conventions; the search is nacw.core.lte.sidelink):

  cut(em)      the detector box plus a margin (uplink_rx.cut, shared with the uplink waveforms)
  search(...)  active segments, cyclic-prefix timing at 15 kHz, the symbol grid; then at every start symbol and every subcarrier
                 1. the control channel: 24 subcarriers that carry one fixed sequence (TS 36.211 Table 9.8-2) in symbols 2, 5, 8 and 11 of a subframe at one common delay, and do
                    not carry it in the data symbols between. Every sender uses the same sequence, so one test finds all; most units keep satellite time and send nothing else known
                 2. the synchronisation subframe: PSSS (root 26 or 37) in two adjacent symbols and one of 168 SSSS in two more, ten symbols later, at the same delay. Both forms
                    of the SSSS are tried; the subframe-0 form is the device-to-device sidelink's (modes 1 and 2), and where it fits better this id says nothing

One event per control block or synchronisation subframe: its time on the air (a subframe less its last symbol, a guard) and the resource blocks that hold energy from the control block
up. Two senders side by side are two events: each begins with a control block of its own.

What separates it from an LTE uplink: that one has its reference symbols once a slot, seven symbols apart, and (for two resource blocks) one of thirty sequences by cell. From an NR
uplink: the sequences of 24 are other ones. From Wi-Fi and 802.11p: 15 kHz subcarriers with a 4.7 us prefix. A chirp or a line comb has a smooth spectrum in every symbol: the
control channel's sequence is a table of quarter turns, not a Zadoff-Chu sequence, and a waveform that repeats itself fails the contrast with the data symbols.
"""
from __future__ import annotations

import time

from ...core.extent import BURST, DECODED, Extent
from ...core.lte import sidelink as S
from ...core.lte import uplink_rx as rx
from ...core.types import Event, OutOfSpan, VerifyResult
from ..base import Verifier, poisson_bound

WAVEFORM_ID = "cv2x_pc5"
cut, cut_spans = rx.cut, rx.cut_spans
SOURCES = ("3GPP TS 36.211 V15.14.0: 5.5.1 (base sequences), 5.6, 9.2.5, 9.4, 9.6, 9.7 (synchronisation), 9.8 (Tables 9.8-1, -2, -3)",
           "3GPP TS 36.212 V15.12.0: 5.1.3.1, 5.1.4.2, 5.2.2.8, 5.4.1 (SL-BCH), 5.4.3 (SCI format 1)",
           "3GPP TS 36.213 V15.13.0: 14.1.1.4C, 14.1.5, 14.2.1, 14.2.4", "3GPP TS 36.331 V15.13.0: MasterInformationBlock-SL-V2X, SL-CommResourcePoolV2X",
           "3GPP TS 36.101 (band 47, 5855-5925 MHz)", "47 CFR part 90 subpart M and part 95 subpart L, FCC 24-123 (5895-5925 MHz)")


def search(iq, fs: float, fc_hz: float = 0.0, band_hz: float | None = None, spans=None) -> S.Search:
    """The control-block and synchronisation search of one band (the demodulator calls it when it runs on its own)."""
    return S.search(iq, fs, min(0.95 * fs, band_hz or 0.9 * fs), spans)


def events_of(res: S.Search, fc: float) -> list:
    """One Event per subframe found, times from the start of the cut, absolute frequencies. `stats` holds measurements only."""
    out = []
    for i, f in enumerate(res.found):
        lo, hi = S.place_hz(res.fe, f)
        out.append(Event(f.t0, f.t0 + S.ON_AIR_S, fc + lo, fc + hi, kind=f.kind, log10_p=f.log10_p, stats={"rb": f.rb, "snr_db": round(f.snr_db, 1), "index": i}))
    return out


class Cv2xVerifier(Verifier):
    """Control-channel reference symbols and synchronisation subframes of the LTE-V2X sidelink in the active segments of a band."""

    waveform_id = WAVEFORM_ID
    name = "C-V2X sidelink (LTE-V2X PC5, modes 3 and 4)"
    bandwidth_hz = 10.4e6             # nominal cut (a channel of 10 MHz and the oscillator's error, so that three channels cover the band): `verify` cuts the box plus margins instead
    oversample = 1.25
    centre_rule = "box"
    min_snr_db = -10.0
    min_duration_s = 0.0009
    cost = 3.0
    signature = ("control channel: the LTE base sequence u = 8 of 24 subcarriers (TS 36.211 Table 9.8-2) in symbols 2, 5, 8, 11 of a 1 ms subframe at one of four cyclic shifts, absent from "
                 "the symbols between; synchronisation: two adjacent PSSS (Zadoff-Chu 63, root 26 or 37) and two adjacent SSSS (subframe-5 form) ten symbols later")
    false_alarm = (
        "One reference symbol: the L values reduced to their phases, given independent Rayleigh magnitudes (circular Gaussian for any input with independent uniform phases), times the "
        "conjugate sequence, to delay: the energy fraction in W taps is Beta(W, L - W), exactly. Four symbols at one delay, of which the three weakest count (one symbol that really carries the sequence, as an LTE uplink's may, proves nothing): their sum of -ln p lies below an Erlang(3) variable; times the L delays (which hold all four "
        "cyclic shifts) [control, L = 24, W = 2], times 62 delays x 2 roots x 168 identities x 2 forms [synchronisation, L = 62, W = 3]. The bound is the Poisson form over the events, "
        "N = every start symbol of every active segment x every subcarrier of the band, for both kinds; places passed over because their reference symbols do not resemble one another are "
        "counted. An event also needs each reference symbol at p <= 0.37 with a fifth of the mean evidence, and their mean evidence 2.5 times that of the six data symbols between: conditions, which only take events away")
    sources = SOURCES
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the control block's two resource blocks and the shared channel its reference symbols follow (3GPP TS 36.213, 14.1.1.4C)",
                    BURST, "a subframe less its last symbol, 0.929 ms (3GPP TS 36.211, 9.2.5)")

    def bound_events(self, events, search):
        """The Poisson form over these events with the places of the whole search."""
        if not events or not search:
            return None
        return poisson_bound([e.log10_p for e in events], search["n"])

    def _cut(self, em):
        iq, fs, t0, band = cut(em, self.oversample)
        return iq, fs, float(t0 or 0.0), band

    def verify(self, em, cand=None):
        """The box plus margins, as the uplink waveforms cut it (one array for all of them); in file mode only the track's own time (em.meta["spans"])."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return self.skipped(f"SNR {em.snr_db:.0f} dB")
        try:
            iq, fs, t0, band = self._cut(em)
        except OutOfSpan:
            return self.skipped("band outside the source")
        try:
            r = self._verify_band(iq, fs, em.fc, band, cut_spans(em, t0, len(iq), fs))
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            r = self.error_result(ex)
        r.attempted = True
        r.handoff.setdefault("fc_hz", em.fc)
        r.handoff.setdefault("fs_hz", fs)
        r.handoff["band_hz"] = band
        self.place(r, em.fc, t0, len(iq), fs)
        r.seconds = time.time() - t_start
        return r

    def verify_iq(self, iq, fs, fc):
        return self._verify_band(iq, fs, fc, min(self.bandwidth_hz, 0.9 * fs))

    def _verify_band(self, iq, fs, fc, band, spans=None) -> VerifyResult:
        if len(iq) < self.min_duration_s * fs:
            return self.result(None, evidence=f"record shorter than {self.min_duration_s * 1e3:.1f} ms", events=[])
        res = search(iq, fs, fc, band, spans)
        size = {"n": res.n}
        events = events_of(res, fc)
        ctl, syn = [e for e in events if e.kind == "control"], [e for e in events if e.kind == "sync"]
        meas = {"control_blocks": len(ctl), "sync_subframes": len(syn), "places_searched": res.n, "segments": 0 if res.fe is None else res.fe.B}
        if ctl:
            meas["resource_blocks"] = sorted({e.stats["rb"] for e in ctl})
        if syn:
            meas["sync_roots"] = sorted({f.root for f in res.found if f.kind == "sync"})
        pfa = self.bound_events(events, size) if events else 0.0
        meas["log10_pfa"] = round(pfa, 1)
        ev = (f"C-V2X sidelink: {len(ctl)} control block(s), {len(syn)} synchronisation subframe(s) at 15 kHz (log10 Pfa {pfa:.1f} over {res.n:.0f} places)" if events
              else f"no sidelink reference symbols in {meas['segments']} segment(s), {res.n:.0f} places")
        return self.result(pfa, score=-pfa, evidence=ev, measurements=meas, handoff={"_search": res, "band_hz": band}, events=events, search=size)


VERIFIER = Cv2xVerifier()
