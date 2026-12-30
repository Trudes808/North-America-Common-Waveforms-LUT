"""Itron ERT interval data messages: the two CRC-16s of a 92-byte packet -> how many packets, IDM or NetIDM, how many pass.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier hands over every packet's bits. Both checks are CRC-16 0x1021 from 0xFFFF, sent inverted:
  bytes 88-89     over the endpoint number (bytes 9-12)
  bytes 90-91     over bytes 4-89
A random word passes both with 2^-32: CHECK_BITS = 32 a packet, less log2 of the packets tried. **One packet confirms**, and one sent again is the same check. The all-zero word and every other constant word fail them (tests). A packet
whose endpoint number is zero, or whose content is one or two byte values over and over, is refused although its checks pass: it is no meter's.

NetIDM is told from IDM by the low half of the endpoint type, 8 for a net meter (rtl_433); the checks are the same. The endpoint number, the readings, the intervals, the counters and flags stay
in memory: counts, kinds and length are returned.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.fec.crc import crc16_ccitt_false
from ...core.types import DemodResult, Payload, StageRow
from ...stage2_verify.waveforms import itron_idm as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID
CHECK_BITS = 32.0


def checks(p: bytes) -> bool:
    """Both CRC-16s of a 92-byte packet."""
    return len(p) == s2.BYTES and all(crc16_ccitt_false(part) ^ 0xFFFF == int.from_bytes(crc, "big") for part, crc in ((p[9:13], p[88:90]), (p[4:90], p[90:92])))


def empty(p: bytes) -> bool:
    """No meter's packet: its number is zero, or its content one or two values over and over."""
    return p[9:13] == bytes(4) or len(set(p[13:88])) < 3


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    hits, fs = handoff.get("_hits", []), handoff.get("_fs", 1.0)
    kinds: Counter = Counter()
    d.events = []
    for h in hits:
        p = np.packbits(h["bits"]).tobytes()
        if checks(p) and not empty(p):
            kind = "NetIDM" if p[8] & 15 == 8 else "IDM"
            kinds[kind] += 1
            d.events.append(s2.packet_event(h, fc, fs, kind=kind, bits=CHECK_BITS))
            d.events[-1].group = hash(p[4:])                       # what the checks cover: a wrong bit in the preamble makes no other packet
    d.n_tried, d.n_ok = len(hits), sum(kinds.values())
    d.search = {"tried": max(len(hits), 1), "windows": max(int(handoff.get("windows", 1)), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields.update({"packets": len(hits), "packets_ok": d.n_ok, "kinds": dict(kinds), "packet_bytes": s2.BYTES if hits else None})
    d.variant = "ERT_meter" if hits else ""
    if d.ok:
        d.evidence = f"{d.n_ok} of {len(hits)} ERT interval packets (" + ", ".join(f"{k} x{n}" for k, n in sorted(kinds.items())) + f") pass both CRC-16s ({d.integrity_bits:.0f} bits)"
        d.payload, d.encryption, d.depth = Payload.CLEAR, "none: IDM and NetIDM have no encryption field and are sent in the clear", "D2"
    else:
        d.evidence = f"{len(hits)} ERT interval packets, none passes both CRC-16s" if hits else "no IDM packet"
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no packet passed its checks)", "D1" if hits else ""
    d.seconds = time.time() - t0
    return d


class ItronIdm(fr.DeviceDemodRows, Demodulator):
    """IDM and NetIDM packets to their two CRC-16s."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-16 0x1021 over the endpoint number and over bytes 4-89, both from 0xFFFF and sent inverted: 32 bits a packet, net of log2 C(packets tried, passed); empty packets refused"
    open_fields = ("packets", "packets_ok", "kinds", "packet_bytes")
    encryption = "none: sent in the clear"
    sources = ("bemasher/rtlamr idm/idm.go, netidm/netidm.go", "merbanan/rtl_433 src/devices/ert_idm.c")
    evidence_form = "events"
    names_variant = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(s2.distinct(events), search)

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the bits came with the search

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_hits" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = ItronIdm()
