"""DroneID bursts to their checks: CRC-24A of the turbo block and CRC-16 of the message in it.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py), nacw/core/uas/droneid.py: channel from the two reference symbols, QPSK in its four quarter turns, descrambler, LTE turbo decoder. Integrity:
40 bits for a message (both checks), equal messages counted once, less two bits for the quarter turns and log2 C(tried, passed). One burst confirms.

**Not returned: the serial number, every position (aircraft, home, pilot), the clock, the state flags and the identifier the message holds.** What comes out is the format, the kind of message, its version
and length, whether the checks held, and counts. The payload is in the clear, by the published work; that is all that is said of it.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.types import DemodResult, Payload, StageRow
from ...core.uas import droneid as di
from ...stage2_verify.waveforms import dji_droneid_ocusync as s2
from ..base import Demodulator, integrity_from

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 24.0
KINDS = {0x10: "flight record", 0x11: "text record"}
MAX_BURSTS = 64


def decode(bursts: list, fc: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    use = sorted(sorted(bursts, key=lambda b: b["p"])[:MAX_BURSTS], key=lambda b: b["at"])
    ms = di.decode([(b["z"], b["from"], b["offset"]) for b in use])
    d.events, d.n_tried, d.n_ok = [], len(ms), sum(m.ok for m in ms)
    for b, m in zip(use, ms):
        if m.ok:
            e = s2.burst_event(b, fc, bits=float(di.CHECK_BITS - 2))
            e.group = m.same                                   # in memory only (core.types.Event.group is never written out)
            d.events.append(e)
    d.search = {"tried": max(d.n_tried, 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields = {"bursts": len(bursts), "messages_checked": d.n_ok}
    if ms:
        d.fields["blocks_with_crc24"] = sum(m.block_ok for m in ms)
        d.fields["snr_db_median"] = round(float(np.median([m.snr_db for m in ms])), 1)
    good = [m for m in ms if m.ok]
    if good:
        d.fields["message_types"] = dict(Counter(KINDS.get(m.kind, f"0x{m.kind:02x}") for m in good))
        d.fields["message_lengths"] = sorted({m.length for m in good})
        d.fields["versions"] = sorted({m.version for m in good if m.version >= 0})
        at = [e.t0 for e in d.events]
        if len(at) > 1:
            d.fields["shortest_interval_s"] = round(float(min(np.diff(at))), 3)
    d.variant = "DJI_DroneID"
    if d.ok:
        d.payload, d.encryption, d.depth = Payload.CLEAR, "none: the message is scrambled with a fixed sequence, not encrypted", "D2"
        d.evidence = f"{d.n_ok} of {d.n_tried} bursts pass CRC-24A and CRC-16 ({d.integrity_bits:.0f} bits); contents not kept"
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read", "D1" if ms else ""
        d.evidence = f"{d.n_tried} bursts tried, no message passes its checks" if ms else "no DroneID burst"
    d.seconds = time.time() - t0
    return d


class DroneId(fr.DeviceDemodRows, Demodulator):
    """DroneID to its checks; nothing that names or places an aircraft or a person comes out."""

    waveform_id = WAVEFORM_ID
    name = "DJI DroneID burst (OcuSync 2 and later)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "CRC-24A of the turbo block and CRC-16 of the message, each message once, net of the quarter turns and bursts tried"
    open_fields = ("bursts", "messages_checked", "blocks_with_crc24", "message_types", "message_lengths", "versions", "shortest_interval_s", "snr_db_median")
    encryption = "none: scrambled with a fixed sequence (Schiller et al., NDSS 2023)"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.VERIFIER.centres(em)

    def check_events(self, events, search):
        once: dict = {}
        for e in events:
            once.setdefault(e.group, e)
        if not once:
            return 0.0, False, False
        bits = integrity_from([e.bits for e in once.values()], int(max(search.get("tried", len(once)), len(once))))
        return bits, bits >= OK_MIN_BITS, False

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the bursts came with the search

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_bursts" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h["_bursts"], rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = DroneId()
