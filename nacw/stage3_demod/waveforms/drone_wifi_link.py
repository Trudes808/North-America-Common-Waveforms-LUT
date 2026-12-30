"""Wi-Fi from an address block of a maker of drones: the FCS of the frames whose addresses named the maker.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). 32 bits for each frame that passes its FCS and still holds the maker's prefix, net of log2 C(PSDUs tried, passed); a frame sent again is one check (2026-12-28). Returned: the maker, counts by
kind of frame, whether data frames are protected. **Not returned: addresses, network names, any octet of a body.**
"""
from __future__ import annotations

import time

from ...core.events import copies, distinct
from ...core.types import DemodResult, Payload
from ...core.uas import wifi_link as wl
from ...core.wifi import ofdm_demod, ofdm_verify, psdu, special
from ...stage2_verify.waveforms import drone_wifi_link as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CONFIRM_BITS = 24.0
MAX_PSDUS = 64


def _matched(fe, handoff):
    if handoff is not None and "_fe" in handoff:
        return list(handoff.get("ppdus", []))
    return sorted(wl.of_heads(special.heads(fe)))


def _selection(fe, idx, spans):
    return ofdm_demod.pick_in_spans(fe, idx, MAX_PSDUS, spans, order=lambda fe_, ix, n: ix[:n])


def _finish(fe, idx: list, res: list, fc: float, t0: float) -> DemodResult:
    d = DemodResult(WAVEFORM_ID)
    frames, ppdus = [], []
    for r in res:
        for m in r.mpdus:
            if wl.maker(m) or wl.maker_elements(m):
                frames.append(m)
                ppdus.append(r.index)
    d.n_ok, d.n_tried = len(frames), sum(r.n_fcs_tried for r in res)
    d.events = ofdm_verify.ppdu_events(fe, ppdus, fc, kind="MPDU", bits=32.0)
    for e, m in zip(d.events, frames):
        e.identity = {"maker": wl.maker(m) or wl.maker_elements(m)}            # the maker's name, nothing of the address
        e.group = hash(m)                                                      # tells copies apart, in memory only
    d.search = {"tried": int(d.n_tried) - copies(d.events)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields = {"frames_checked": len(frames), "channel_mhz": round(fc / 1e6, 1), **wl.summary(frames)}
    makers = list(d.fields["makers"])
    if d.ok:
        d.variant = f"{makers[0]}_WiFi"
        d.payload, d.encryption = wl.protection(frames)
        d.depth = "D2"
        d.evidence = f"{d.n_ok} of {d.n_tried} frames with an address of {', '.join(makers)} pass their FCS ({d.integrity_bits:.0f} bits)"
    else:
        d.depth, d.payload = ("D1" if idx else ""), Payload.NOT_ATTEMPTED
        d.evidence = f"{len(idx)} headers with a maker's address, {d.n_ok} FCS passes of {d.n_tried} tried"
    d.seconds = time.time() - t0
    return d


class DroneWifi(ofdm_demod.DecodeRows, Demodulator):
    """Frames between addresses of a drone maker, to their FCS."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = "FCS CRC-32 per frame that holds the maker's address, net of the PSDUs tried"
    open_fields = ("frames_checked", "makers", "frame_kinds")
    encryption = "Protected Frame bit of the data frames read"
    sources = s2.VERIFIER.sources
    evidence_form = "events"

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def check_events(self, events, search):
        return special.check_events(distinct(events), search, CONFIRM_BITS)

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        fe = h["_fe"] if h is not None and "_fe" in h else s2.search(iq, fs)
        idx = _matched(fe, h)
        return _finish(fe, idx, psdu.decode(fe, _selection(fe, idx, h.get("box_spans") if h is not None else None)), fc, t0)

    def decode_fronts(self, pairs, fcs, t0):
        idxs = [_matched(fe, h) for fe, h in pairs]
        res = psdu.decode_many([(fe, _selection(fe, ix, h.get("box_spans") if h is not None else None)) for (fe, h), ix in zip(pairs, idxs)])
        return [_finish(fe, ix, r, fc, t0) for (fe, _), ix, r, fc in zip(pairs, idxs, res, fcs)]


DEMODULATOR = DroneWifi()
