"""DECT (6.0): A-field R-CRC after the verifier's S-field hits -> header (TA, Q1, BA), RFPI from NT identity tails.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/dect.py) finds
the RFP / PP S-fields at their bit phase; this module reads the 64-bit A-field that follows each one (no second
search) and checks its R-CRC: g(x) = x^16 + x^10 + x^8 + x^7 + x^3 + 1 (0x0589), init 0, final XOR 0x0001, over
a0-a47 (EN 300 175-3 6.2.5.2; gr-dect2 packet_decoder_impl.cc calc_rcrc). Two hypotheses per hit: the bits as
received and inverted (a spectrally inverted receiver turns an RFP burst into a PP-looking one).

Header a0-a7 (EN 300 175-3 7.1.2): TA a0-a2 (0/1 Ct, 2 Nt on connectionless, 3 Nt identities, 4 Qt system
information, 5 escape, 6 Mt MAC control, 7 Pt paging / first PP transmission), Q1 a3, BA a4-a6 (B-field
identification), Q2 a7. TA = 3 tails a8-a47 carry the 40-bit RFPI (RFP bursts) / identity.

Integrity: 16 check bits per A-field that passes, net of every hypothesis tried (2 per hit): integrity_bits(16 n_ok,
n_tried, n_ok). One A-field stays `weak` (VERIFIED); two or more may confirm. A-fields of equal bits are one check (2026-12-27: core.events.distinct, n_tried
counts each word once too): a base that sends nothing but its identity stays VERIFIED until another A-field (Qt, Mt, Ct, a handset's) passes.
Events (phase 5F): one per hit whose A-field passes (16 bits), over its packet on its burst's carrier, with the RFPI of
an RFP Nt tail as identity; search = the hypotheses tried; check_events: the integrity form, weak below two A-fields.
Not in the joint form (phase 6B round 2, nacw/stage3_demod/base.py): the sync term the verifier counts is the 16-bit
sync word within 2 errors, 2 patterns (p = 2 ball(16, 2) / 2^16 per window: 7.9 bits; the 1010 preamble is not
counted), below the window penalty log2 N of its search (32-bit windows inside bursts x 4 phases: 12.2 bits at the
test record's N = 4692, about 17 for one second of an active base), so one A-field would be worth 16 - log2 2 + 7.9 -
log2 N = 10.7 bits there against 16 - log2(6 tried) = 13.4 in the integrity form, and three 34.7 against 43.7.
Not done: the B-field X-CRC (4 bits over sampled bits, descrambling by frame number) is not checked, and the
B-field (voice / data) is not read. Encryption has no per-burst flag in DECT: it is switched on by an MT
"encryption control" message, which is not decoded here, so the encryption state is "not read".
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.bits import bits_to_int
from ...core.dsp import fsk_rows as fr
from ...core.events import distinct
from ...core.fec.crc import crc_msb
from ...core.fec.gf2 import crc_value
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import dect as s2
from ..base import Demodulator, integrity_bits, usable_handoff  # noqa: F401  (integrity_bits: the figure check_events gives)

WAVEFORM_ID = s2.WAVEFORM_ID
DECT_FS = s2.DECT_FS
DECT_SYNC_RFP = s2.DECT_SYNC_RFP
DECT_SYNC_PP = s2.DECT_SYNC_PP
DECT_RCRC_GEN = 0x0589             # x^16 + x^10 + x^8 + x^7 + x^3 + 1
DECT_RCRC_XOROUT = 0x0001
DECT_P32_BITS = s2.P32_BITS        # S 32 + A 64 + B 320 + X 4
TA_NAMES = {0: "Ct", 1: "Ct", 2: "Nt_cl", 3: "Nt", 4: "Qt", 5: "escape", 6: "Mt", 7: "Pt"}


def dect_rcrc(bits48: np.ndarray) -> int:
    return crc_msb(bits48, DECT_RCRC_GEN, 16, 0, 0) ^ DECT_RCRC_XOROUT


def _afields(soft, hits: list[dict]) -> np.ndarray:
    """The 64 A-field bits after every hit's S-field, at the hit's phase: (hits, 64) uint8 host, 2 = past the record."""
    xp = xp_of(soft)
    if not hits:
        return np.zeros((0, 64), dtype=np.uint8)
    P, n_sym = soft.shape
    ph = xp.asarray(np.array([h["phase"] for h in hits]))
    sy = xp.asarray(np.array([h["sym"] + 32 for h in hits]))
    idx = sy[:, None] + xp.arange(64)[None, :]
    vals = soft[ph[:, None], xp.minimum(idx, n_sym - 1)]
    bits = to_host((vals > 0).astype(xp.uint8))
    bits[to_host(idx >= n_sym)] = 2
    return bits


def decode_dect(y, fs: float, handoff: dict | None = None, fc: float = 0.0, afields: np.ndarray | None = None) -> DemodResult:
    """A-fields after the verifier's S-field hits (handoff) or after a fresh stage-2 front end + search. Every hit whose
    A-field passes is one event (16 bits, its packet, its burst's carrier at fc + the measured offset). `afields`: the hits' A-field bits
    (_afields) when the caller has read them (demod_rows, one transfer for every row)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits = handoff["_front_end"], handoff.get("hits", [])
    else:
        fe = s2.front_end(y, fs)
        found, _ = s2.search(fe)
        hits = [h for h in found if s2.DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= s2.DEV_RANGE_HZ[1]]
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    a = _afields(s2.phases_soft(fe.f, s2.DECT_SPS), hits) if afields is None else afields
    full = ~(a == 2).any(axis=1)
    cand = np.concatenate([a[full], 1 - a[full]]).astype(np.uint8)          # as received, then inverted
    which = [(i, inv) for inv in (False, True) for i in np.flatnonzero(full)]
    d.n_tried = len({r.tobytes() for r in cand})
    ok = np.zeros(len(cand), dtype=bool)
    if len(cand):
        crc = crc_value(cand[:, :48], DECT_RCRC_GEN, 16, init=0, xorout=DECT_RCRC_XOROUT)
        rx = np.array([bits_to_int(r[48:64]) for r in cand], dtype=np.uint64)
        ok = to_host(crc).astype(np.uint64) == rx
    kinds, tas, rfpis, qt, done = {}, {}, {}, 0, set()
    fields = []
    passed, idents, words = [], [], []
    for j in np.flatnonzero(ok):
        i, inv = which[j]
        if i in done:
            continue
        done.add(i)
        h = hits[i]
        kind = h["kind"] if not inv else {"RFP": "PP", "PP": "RFP"}[h["kind"]]
        a48 = cand[j][:48]
        hdr = bits_to_int(a48[:8])
        ta = hdr >> 5
        kinds[kind] = kinds.get(kind, 0) + 1
        tas[TA_NAMES[ta]] = tas.get(TA_NAMES[ta], 0) + 1
        idents.append({})
        passed.append(h)
        words.append(hash(cand[j].tobytes()))
        if ta == 3:
            rf = f"{bits_to_int(a48[8:48]):010X}"
            rfpis[rf] = rfpis.get(rf, 0) + 1
            if kind == "RFP":
                idents[-1] = {"rfpi": rf}
        if ta == 4:
            qt += 1
        fields.append({"sample": h["sample"], "kind": kind, "ta": ta, "q1": (hdr >> 4) & 1, "ba": (hdr >> 1) & 7,
                       "inverted": bool(inv)})
    n = len(done)
    d.n_ok = n
    d.events = s2.hit_events(fe, passed, fc, kind="A-field", bits=16.0, identities=idents)
    for e, w in zip(d.events, words):
        e.group = w
    d.search = {"tried": max(d.n_tried, 1)}
    # = integrity_bits(16 n, max(n_tried, 1), n), ok with one A-field, weak below two: the band and any subset alike
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields.update({"bursts": int(len(fe.start)), "syncs": len(hits), "kinds": kinds, "ta": tas,
                     "rfpi": [k for k, _ in sorted(rfpis.items(), key=lambda kv: -kv[1])][:4], "qt": qt,
                     "a_fields": fields[:12]})
    if d.ok:
        d.evidence = (f"DECT {n} A-fields pass the R-CRC (" + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())) + "; "
                      + ", ".join(f"{k} x{v}" for k, v in sorted(tas.items())) + ")"
                      + (f", RFPI {d.fields['rfpi'][0]}" if rfpis else "") + (" (one A-field: not confirmed)" if d.weak else ""))
        d.variant = "RFP" if "RFP" in kinds else "PP"
        d.payload = Payload.UNKNOWN
        d.encryption = "not read: DECT has no per-burst flag (MT encryption-control messages are not decoded)"
        d.depth = "D3"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} S-fields, no A-field passes the R-CRC"
    d.seconds = time.time() - t0
    return d


class Dect(fr.DeviceDemodRows, Demodulator):
    """DECT 6.0 bursts on the five US carriers."""

    waveform_id = WAVEFORM_ID
    name = "DECT 6.0"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("A-field R-CRC-16 (0x0589, init 0, XOR 0x0001, over a0-a47) after an RFP / PP S-field: 16 bits per A-field "
                 "net of the hypotheses (2 per hit: as received and inverted); two A-fields of different content to confirm")
    open_fields = ("carrier_offset_hz", "bursts", "syncs", "kinds", "ta", "rfpi", "qt", "a_fields")
    encryption = ("not read: no per-burst flag; ciphering is switched on by MT encryption-control messages, which are not "
                  "decoded (the B-field is not read)")
    sources = ("ETSI EN 300 175-2 V2.9.1", "ETSI EN 300 175-3 V2.9.1 (A-field, R-CRC, TA codes)", "gr-dect2 packet_decoder_impl.cc")
    evidence_form = "events"            # one event per A-field that passes the R-CRC (16 bits); weak below two

    def check_events(self, events, search):
        """The integrity form over these A-fields (16 bits each net of the hypotheses of the whole search); ok with
        one, weak (VERIFIED only) with fewer than two."""
        es = distinct(events)
        bits, ok, _ = super().check_events(es, search)
        return bits, ok, len(es) < 2

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        s, rows = batch.memo["soft"], [(h["_row"], x) for h in hs for x in h.get("hits", [])]
        if not rows:
            return [np.zeros((0, 64), dtype=np.uint8) for _ in hs]
        v = fr.fetch(s.windows([r for r, _ in rows], [x["phase"] for _, x in rows], [x["sym"] + 32 for _, x in rows], 64))[0]
        bits = np.where(np.isnan(v), 2, v > 0).astype(np.uint8)
        return np.split(bits, np.cumsum([len(h.get("hits", [])) for h in hs])[:-1])

    def decode(self, iq, fs, handoff, fc, data):
        return decode_dect(iq, fs, handoff, fc=fc, afields=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Dect()
