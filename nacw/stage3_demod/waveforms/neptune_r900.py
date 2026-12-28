"""Neptune R900 messages: 42 digits -> 21 symbols of GF(32) -> the Reed-Solomon check -> how many messages, how many pass.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier hands over every message's digits. The check is errors-only-detected (nothing is corrected): 25 bits of parity and
3.6 of legal pairs (core.fec.r900), 28.6 a message. In the joint form (nacw/stage3_demod/base.py) a message also has its preamble's bits, net of the places searched. One message of a
meter confirms: a hopper is seen once on a channel every 700 s. Zeros pass the check like any linear code's: a message whose data are one or two symbols over and over is refused (by
the verifier, and here again).

The meter number, the reading, the flags and every other field stay in memory and are not taken apart: nothing of the message is returned but its length and whether it passes.
"""
from __future__ import annotations

import time

from ...core.dsp import fsk_rows as fr
from ...core.fec import r900
from ...core.types import DemodResult, Payload, StageRow
from ...stage2_verify.waveforms import neptune_r900 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    hits = handoff.get("_hits", [])
    d = DemodResult(WAVEFORM_ID)
    good = [h for h in hits if r900.passes(s := r900.symbols_of(h["digits"])) and not r900.constant(s)]
    d.n_tried, d.n_ok = len(hits), len(good)
    d.events = [s2.message_event(h, fc, kind="RS(31,26)", bits=r900.CHECK_BITS, log10_p=s2.LOG10_PRE) for h in good]
    d.search = {"tried": max(len(hits), 1), "windows": max(int(handoff.get("windows", 1)), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields.update({"messages": len(hits), "messages_ok": len(good), "message_chips": s2.CHIPS if hits else None})
    d.variant = "R900" if hits else ""
    if d.ok:
        d.evidence = f"{len(good)} of {len(hits)} R900 messages pass the Reed-Solomon check over GF(32) ({d.integrity_bits:.0f} bits)"
        d.payload, d.encryption, d.depth = Payload.CLEAR, "none: the consumption message has no encryption field and is sent in the clear", "D2"
    else:
        d.evidence = f"{len(hits)} R900 messages, none passes the Reed-Solomon check" if hits else "no R900 message"
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no message passed its check)", "D1" if hits else ""
    d.seconds = time.time() - t0
    return d


class R900(fr.DeviceDemodRows, Demodulator):
    """R900 consumption messages to their Reed-Solomon check."""

    waveform_id = WAVEFORM_ID
    name = "Neptune R900"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = ("five parity symbols of a Reed-Solomon code over GF(32) (25 bits, no correction) and 21 legal digit pairs (3.6 bits); in the joint form with the preamble's bits, net of "
                 "log2 C(N, k) over the verifier's places; constant messages refused")
    open_fields = ("messages", "messages_ok", "message_chips")
    encryption = "none: sent in the clear"
    sources = ("bemasher/rtlamr r900/r900.go", "merbanan/rtl_433 src/devices/neptune_r900.c")
    evidence_form = "events"
    joint_form = True
    names_variant = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(s2.distinct(events), search)

    def frames_together(self, channels: list[list]) -> tuple[float, list[bool]]:
        """A message confirms its own channel or none: channels share nothing (every meter hops by itself)."""
        return 0.0, [False] * len(channels)

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the digits came with the search

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_hits" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = R900()
