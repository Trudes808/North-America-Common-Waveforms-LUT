"""802.11 OFDM in a 5 MHz channel: the FCS of its frames, and whose they are when an address says so.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py) on the front end of stage 2. 32 bits for each frame that passes its FCS and the 18 of the
L-SIG and SERVICE checks that located it, net of log2 C(L-SIG decodes, frames) (the joint form of the base class); a frame sent again is one check and one of a repeated octet none (2026-12-28). Returned: counts by kind of frame, the
maker when an address or an element belongs to a maker of small aircraft (nacw/core/uas/wifi_link.py), the state of the Protected bit. Not returned: addresses, network names, any octet of a body.
"""
from __future__ import annotations

import math
import time

from ...core.events import constant, copies, distinct
from ...core.types import DemodResult, Payload
from ...core.uas import wifi_link as wl
from ...core.wifi import ofdm_demod, ofdm_verify, psdu
from ...stage2_verify.waveforms import wifi_ofdm_5mhz as s2
from ..base import Demodulator, joint_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CONFIRM_BITS = 24.0
MAX_PSDUS = 256


class NarrowOfdm(Demodulator):
    """Frames of a 5 MHz channel to their FCS."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "FCS CRC-32 per frame, net of the PSDUs tried"
    open_fields = ("frames_checked", "makers", "frame_kinds")
    encryption = "Protected Frame bit of the data frames read"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.VERIFIER.centres(em)

    def check_events(self, events, search):
        events = distinct(events)
        bits = joint_from(events, search.get("windows", len(events)), search.get("tried", len(events)))
        return bits, bits >= CONFIRM_BITS, False

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        fe = h["_fe"] if h is not None and "_fe" in h else s2.search(iq, fs)
        idx = list(ofdm_verify.format_evidence(fe, s2.GROUP)["idx"]) if fe.n else []
        res = psdu.decode(fe, ofdm_demod.pick_in_spans(fe, idx, MAX_PSDUS, None, order=lambda fe_, ix, n: ix[:n]))
        got = [(r.index, m) for r in res for m in r.mpdus if not constant(m)]
        d = DemodResult(WAVEFORM_ID)
        d.n_ok, d.n_tried = len(got), sum(r.n_fcs_tried for r in res)
        d.events = s2.put_back(ofdm_verify.ppdu_events(fe, [i for i, _ in got], fc, kind="MPDU", bits=32.0, log10_p=-ofdm_verify.BITS_A[s2.GROUP] * math.log10(2)), fc)
        for e, (_, m) in zip(d.events, got):
            e.group = hash(m)                                      # tells copies apart, in memory only
        d.search = {"tried": int(d.n_tried) - copies(d.events), "windows": int(ofdm_verify.format_evidence(fe, s2.GROUP)["n_lsig"]) if fe.n else 1}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        frames = [m for _, m in got]
        d.fields = {"frames_checked": len(got), "channel_mhz": round(fc / 1e6, 1), **wl.summary(frames)}
        makers = list(d.fields["makers"])
        if d.ok:
            d.variant = f"{makers[0]}_5MHz" if makers else "5MHz"
            d.payload, d.encryption = wl.protection(frames)
            d.depth = "D2"
            d.evidence = f"{d.n_ok} of {d.n_tried} frames pass their FCS ({d.integrity_bits:.0f} bits)" + (f"; addresses of {', '.join(makers)}" if makers else "")
        else:
            d.depth, d.payload = ("D1" if idx else ""), Payload.NOT_ATTEMPTED
            d.evidence = f"{len(idx)} PPDUs, {d.n_ok} FCS passes of {d.n_tried} tried"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = NarrowOfdm()
