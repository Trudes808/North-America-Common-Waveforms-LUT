"""Commands of an EPC Gen2 reader: their checks, command types, and the link the reader asks for (Tari, backscatter link frequency, encoding, session, target, Q).

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). Every command's check is tried once, at the place its preamble gives. Integrity: 16 bits for a command with CRC-16, 5 for a Query,
commands of equal content counted once, less log2 C(tried, held): 24 bits confirm, so Queries alone need five different ones and a single CRC-16 command stays verified.
Not returned: Select masks, handles, the numbers a reader acknowledges, access data. What the tags answer is not demodulated.
Payload state: the commands are in the clear; the standard has no indicator for the reader's part.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import uhf_rfid_gen2_reader_900 as s2
from ..base import Demodulator, integrity_from

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 24.0


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    cs, f_off = handoff["_commands"], handoff["_f_off"]
    checked = [c for c in cs if c["check"]]
    good = [c for c in checked if c["ok"]]
    d.events = [s2.command_event(c, f_off, fc, bits=float(s2.CHECK_BITS[c["check"]])) for c in good]
    d.n_tried, d.n_ok = len({c["bits"].tobytes() for c in checked}), len(s2.distinct(d.events))
    d.search = {"tried": max(d.n_tried, 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    q = [c for c in good if c["name"] == "Query"]
    names = Counter(c["name"] for c in cs if c["ok"] is not False)
    d.fields.update({"commands": dict(names), "commands_checked": len(good)})
    if q:
        d.fields.update({"tari_us": round(float(np.median([c["tari"] for c in q])), 2), "link_frequency_khz": round(float(np.median([c["dr"] / c["trcal"] for c in q])) * 1e3, 1),
                         "encoding": sorted({c["encoding"] for c in q}), "session": sorted({c["session"] for c in q}), "target": sorted({c["target"] for c in q}), "q": sorted({c["q"] for c in q})})
    d.evidence = (f"{len(good)} of {len(checked)} commands with a check pass it (" + ", ".join(f"{k} x{v}" for k, v in names.most_common()) + f"; {d.integrity_bits:.0f} bits)") if cs else "no reader command"
    d.variant = "RFID_reader" if good else ""
    if d.ok:
        d.payload, d.encryption, d.depth = Payload.CLEAR, "none: reader commands are sent in the clear", "D4"
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (too few checks)", "D1" if good else ""
    d.seconds = time.time() - t0
    return d


class Gen2Reader(fr.DeviceDemodRows, Demodulator):
    """Gen2 reader commands to their CRC-5 and CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "EPC Gen2 UHF RFID reader (ISO/IEC 18000-63)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-16 (Select and access commands) and CRC-5 (Query), each content once, net of log2 C(tried, held); 24 bits confirm"
    open_fields = ("commands", "commands_checked", "tari_us", "link_frequency_khz", "encoding", "session", "target", "q")
    encryption = "none for the reader's commands"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        es = s2.distinct(events)
        if not es:
            return 0.0, False, False
        bits = integrity_from([e.bits for e in es], int(max(search.get("tried", len(es)), len(es))))
        return bits, bits >= OK_MIN_BITS, False

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the commands came with the search

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_commands" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = Gen2Reader()
