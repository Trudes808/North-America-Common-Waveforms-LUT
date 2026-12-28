"""Wi-Fi broadcast video (WFB-ng): the FCS of its frames.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). 32 bits a frame, net of log2 C(PSDUs tried, passed); a frame sent again is one check (2026-12-28). Returned: frames and links counted. Not returned: the link's number, any octet of a body; no video
is touched (it is encrypted).
"""
from __future__ import annotations

import time

from ...core.events import copies, distinct
from ...core.types import DemodResult, Payload
from ...core.uas import wifi_link as wl
from ...core.wifi import ofdm_demod, ofdm_verify, special
from ...stage2_verify.waveforms import wfb_broadcast_video as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CONFIRM_BITS = 24.0


def _finish(fe, fc: float, t0: float) -> DemodResult:
    d = DemodResult(WAVEFORM_ID)
    hits, tried = s2.found(fe)
    d.n_ok, d.n_tried = len(hits), tried
    d.events = ofdm_verify.ppdu_events(fe, [i for i, _ in hits], fc, kind="MPDU", bits=32.0)
    for e, f in zip(d.events, [f for _, f in wl.whole_frames(fe, s2.FORMATS, s2.FIRST)[0] if wl.is_wfb(f)]):
        e.group = hash(f)                                          # tells copies apart, in memory only
    d.search = {"tried": int(tried) - copies(d.events)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields = {"frames_checked": len(hits), "channel_mhz": round(fc / 1e6, 1)}
    if d.ok:
        d.fields["links"] = len({k for _, k in hits})                  # told apart in memory
        d.variant, d.payload, d.encryption = "WFB-ng", Payload.ENCRYPTED_INFERRED, DEMODULATOR.encryption
        d.depth = "D2"
        d.evidence = f"{len(hits)} of {tried} frames of WFB-ng pass their FCS ({d.integrity_bits:.0f} bits)"
    else:
        d.payload, d.evidence = Payload.NOT_ATTEMPTED, f"no such frame among {tried}"
    d.seconds = time.time() - t0
    return d


class WfbVideo(ofdm_demod.DecodeRows, Demodulator):
    """Frames of a WFB-ng broadcast video link."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    integrity = "FCS CRC-32 per frame with the structure, net of the PSDUs tried"
    open_fields = ("frames_checked", "links")
    encryption = "the packets inside are sealed with ChaCha20-Poly1305 by the published design; the 802.11 Protected bit is not set"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def check_events(self, events, search):
        return special.check_events(distinct(events), search, CONFIRM_BITS)

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        return _finish(h["_fe"] if h is not None and "_fe" in h else s2.search(iq, fs), fc, time.time())

    def decode_fronts(self, pairs, fcs, t0):
        return [_finish(fe, fc, t0) for (fe, _), fc in zip(pairs, fcs)]


DEMODULATOR = WfbVideo()
