"""Enhanced ShockBurst and ShockBurst: rates, lengths, packet counters, acknowledgements, and how many addresses there are.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The frames came with the verifier's search (nacw/core/dsp/esb.py): there the check is the search. Integrity: 16 bits (8) for every frame of
one address whose content passes independently, net of every check that was made (log2 of the verifier's bound). One frame never confirms: 16 bits less the search. Two confirm only where few checks were made.

**What the frame carries is not returned.** A payload may be what somebody types. Addresses and payloads stay in memory to tell devices and repeated contents apart; no field, evidence text or event says
one, whole or in part. The format has no encryption indicator, and what the payloads are is not looked at.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.dsp import esb
from ...core.dsp import fsk_rows as fr
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import nordic_esb_2g4_gfsk as s2
from ..base import CONFIRM_BITS, Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


def decode(h: dict) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    size = h["_size"]
    good = [es for es in s2.by_group(h["_events"]).values() if -s2.log2_group(es, size)[0] >= 13.3]
    events = [e for es in good for e in es]
    for e in events:
        e.bits, e.kind = float(e.stats["_frame"].crc), "CRC"
    fs = [e.stats["_frame"] for e in events]
    d.events, d.search = events, dict(size)
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, size)
    d.n_ok, d.n_tried = len(fs), int(h.get("checks", 1))
    en = [f for f in fs if f.layout == "ESB"]
    d.fields.update({"frames": len(fs), "devices": len(good), "rates": {m: k for m in esb.RATE if (k := sum(f.mode == m for f in fs))}, "check_bits": sorted({f.crc for f in fs}),
                     "payload_octets": dict(sorted(Counter(f.length for f in en).items())), "acknowledgements": sum(f.length == 0 for f in en), "no_ack_frames": sum(f.no_ack for f in en),
                     "packet_ids": len({f.pid for f in en}), "shockburst_frames": len(fs) - len(en)})
    if len({f.length for f in en}) > 1:                         # with one length the split between address and length field is a guess
        d.fields["address_octets"] = sorted({f.address for f in en})
    if fs:
        d.variant = "ESB" if en else "ShockBurst"
        d.evidence = (f"{len(fs)} frames whose CRC-{'/'.join(map(str, d.fields['check_bits']))} holds, {len(good)} address{'es' if len(good) > 1 else ''}, {', '.join(d.fields['rates'])}"
                      + (f", {d.fields['acknowledgements']} acknowledgements" if en else "") + f"; {d.integrity_bits:.0f} bits net of {d.n_tried} checks")
        d.payload, d.encryption, d.depth = Payload.UNKNOWN, "not signalled by the format; payloads are not looked at", "D2"
    else:
        d.evidence = "no address with frames whose check holds"
    d.seconds = time.time() - t0
    return d


class NordicEsb(fr.DeviceDemodRows, Demodulator):
    """Enhanced ShockBurst frames to their CRC; no address and no payload leaves."""

    waveform_id = WAVEFORM_ID
    name = "Enhanced ShockBurst / ShockBurst (nRF24 family)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-16 (0x1021 from 0xFFFF) or CRC-8 (0x07 from 0xFF) of several frames of one address, counted by independent content, net of every check made"
    open_fields = ("frames", "devices", "rates", "check_bits", "payload_octets", "acknowledgements", "no_ack_frames", "packet_ids", "shockburst_frames", "address_octets")
    encryption = "none signalled; keyboards of several makers encrypt inside the payload, which is not looked at"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor
    identity_linked = True
    search_constants = ("same",)

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else self.stage2.centres(em)

    def check_events(self, events, search):
        bits = max((-s2.log2_group(es, search)[0] for es in s2.by_group(events).values()), default=0.0)
        return float(bits), bool(events), False

    def confirmed_identities(self, events, search, owed=0.0):
        return {g: None for g, es in s2.by_group(events).items() if -s2.log2_group(es, search)[0] - owed >= CONFIRM_BITS}

    def check_linked(self, events, search, known, n_known):
        b = [-s2.log2_group(es, search, max(int(n_known), 1))[0] for g, es in s2.by_group(events).items() if g in known]
        return (float(max(b)), True, False) if b else (0.0, False, False)

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_events" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = NordicEsb()
