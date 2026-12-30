"""Itron ERT SCM / SCM+ packets from the verifier's sync hits: checksum -> meter id, type, consumption, tamper.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/itron_ert.py)
measures the chip rate per burst, integrates the Manchester chips at the best offset and finds the SCM / SCM+ syncs
(polarity included); this module slices each packet at its hit without searching again and checks it:

  * SCM (96 bits): BCH(255,239)-shortened check, generator 0x6F63, init 0, over bits 16-95 (bytes 2-11 must
    divide to 0; rtlamr scm.go, rtl_433 ert_scm.c). Fields (rtlamr bit slices): id = bits 21-22 + 56-79 (26 bits),
    physical tamper 24-25, type 26-29, encoder tamper 30-31, consumption 32-55.
  * SCM+ (16 bytes): protocol id 0x1E, CRC-16/CCITT poly 0x1021 init 0xFFFF over bytes 2-13, transmitted inverted
    (XOR 0xFFFF; = rtlamr's "residue 0x1D0F" over bytes 2-15 = rtl_433's init 0x0971 over bytes 2-13: checked in
    tests/test_wf_itron_ert.py). The f60ea81 decoder read the residue as an XOR value (CRC ^ 0x1D0F) and also
    accepted a plain CRC: neither is the on-air form. Its synthetic scenes still use CRC ^ 0x1D0F, so that form is
    accepted as a second hypothesis (counted: two hypotheses per SCM+ packet). Fields: type byte 3, id bytes 4-7,
    consumption 8-11, tamper 12-13; id 0 rejected (rtlamr).

Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py): every packet whose check passes was located
by the verifier's sync at that very bit (<= 2 errors, either polarity, at the chip offset chosen on magnitudes, so the
bits are fair coins under noise): p = 2 ball(21, 2) / 2^21 per window for the SCM preamble (-log2 p = 12.1 bits),
2 ball(24, 2) / 2^24 for the SCM+ sync + protocol id (14.8 bits: s2.SYNC_LOG10_P), counted at the search's threshold
whatever the hit's own errors; its check (c = 16) was tried at m = 1 (SCM) or 2 (SCM+: the two CRC forms) hypotheses
there. The N windows are those of the verifier's whole search, n21 + n24 (21-bit windows for SCM, 24-bit for SCM+, the
rows' bits at the chosen offset; overlapping pieces twice): C(n21, k21) C(n24, k24) <= C(N, k), so k packets are worth
sum (c - log2 m - log2 p) - log2 C(N, k). One SCM packet: 28.1 - log2 N (17.3 bits in the 0.25 s test record, N =
1814) where the integrity form gave 16 - log2(16 tried) = 12.0; two SCM packets 56.3 - log2 C(N, 2) = 35.6 there.
Round 3, the floor of the stage-3 base (JOINT_MIN_CHECK_BITS = 16): an SCM packet's check sits on it (16 - log2 1) and
keeps its sync term; an SCM+ packet's (16 - log2 2 = 15) is below it, so SCM+ counts its check alone, 16 - log2 C(tried,
n), until the legacy ^0x1D0F hypothesis is dropped. The joint form is the better one while N < 2^12 x tried (packets' own bursts give ~200
windows each): a cut full of foreign bursts (N up to 400 rows x 60 ms) is where it is not. One packet stays `weak`
(VERIFIED) whatever its bits (it never reaches 24: that needs N <= 17); two or more may confirm.
Events (phase 5F): one per packet whose check passes (16 bits, its sync term in log10_p and stats["check_tries"]), over
its 96 / 128 bits on its own carrier; the meter id is a device address and is never an identity. search = the
hypotheses tried ("tried") and the verifier's windows ("windows"); check_events: the joint form, weak below two.
Copies (2026-12-27): a packet sent again with the same bits is one check, however often it comes (core.events.distinct over Event.group, the hash of its bits; "tried"
counts each word once too): a meter that repeats one reading stays VERIFIED, a second meter or another reading confirms.
Payload: SCM / SCM+ carry no encryption (readings in the clear). IDM / NetIDM (0x16A31C) are not decoded.
Legacy defect fixed: the evidence looked a meter's type up by id only; it now uses (kind, id).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int
from ...core.dsp import fsk_rows as fr
from ...core.events import distinct
from ...core.fec.crc import crc16_ccitt_false, crc16_poly
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import itron_ert as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID
ERT_CHIP_RATE = s2.ERT_CHIP_RATE
ERT_FS = s2.ERT_FS
SCM_PREAMBLE = s2.SCM_PREAMBLE
SCMPLUS_PREAMBLE = s2.SCMPLUS_PREAMBLE
SCM_BCH_POLY = 0x6F63
SCMPLUS_XOROUT = 0xFFFF            # rtlamr residue 0x1D0F <=> CRC transmitted inverted (CRC-16/GENIBUS)
SCMPLUS_LEGACY_XOROUT = 0x1D0F     # the f60ea81 synthetic encoder's form
SCMPLUS_FORMS = {"genibus": SCMPLUS_XOROUT, "legacy^1D0F": SCMPLUS_LEGACY_XOROUT}
CHECK_TRIES = {"SCM": 1, "SCM+": len(SCMPLUS_FORMS)}         # check hypotheses per located packet (the joint form's m)


def scm_parse(bits96: np.ndarray) -> dict | None:
    data = bits_to_int(bits96).to_bytes(12, "big")
    if crc16_poly(data[2:12], SCM_BCH_POLY, 0) != 0:
        return None
    b = bits96
    ert_id = (bits_to_int(b[21:23]) << 24) | bits_to_int(b[56:80])
    if ert_id == 0:
        return None
    return {"kind": "SCM", "id": ert_id, "type": bits_to_int(b[26:30]), "tamper_phy": bits_to_int(b[24:26]), "tamper_enc": bits_to_int(b[30:32]),
            "consumption": bits_to_int(b[32:56])}


def scmplus_parse(bits128: np.ndarray) -> dict | None:
    data = bits_to_int(bits128).to_bytes(16, "big")
    if data[2] != s2.SCMPLUS_PROTOCOL_ID:
        return None
    crc_rx = int.from_bytes(data[14:16], "big")
    c = crc16_ccitt_false(data[2:14], 0xFFFF)
    form = next((name for name, x in SCMPLUS_FORMS.items() if (c ^ x) == crc_rx), None)
    if form is None:
        return None
    eid = int.from_bytes(data[4:8], "big")
    if eid == 0:
        return None
    return {"kind": "SCM+", "id": eid, "type": data[3], "consumption": int.from_bytes(data[8:12], "big"), "tamper": int.from_bytes(data[12:14], "big"), "crc_form": form}


def meter_summary(pkts: list[dict], limit: int = 3) -> str:
    """'SCM id 123 (type 4), SCM+ id 123 (type 0x9C)': one entry per (kind, id), its type looked up by (kind, id)."""
    seen: dict[tuple[str, int], int] = {}
    for p in pkts:
        seen.setdefault((p["kind"], p["id"]), p["type"])
    parts = [f"{k} id {i} (type {t if k == 'SCM' else f'0x{t:02X}'})" for (k, i), t in list(seen.items())[:limit]]
    return ", ".join(parts)


UNCHECKED = 16                   # the first bits of a packet of either kind, the sync's, are not covered by its check: a wrong one there makes no other word (2026-12-28)


def decode_ert(y, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    """SCM / SCM+ packets at the verifier's hits (handoff) or after a fresh stage-2 front end + search. Every packet
    whose check passes is one event (16 bits with its hit's sync term, its span, its carrier at fc + the measured
    offset)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_bits" in handoff:
        fe, hits, rows_bits = handoff["_front_end"], handoff.get("hits", []), handoff["_bits"]
        n_win = int(handoff["windows"]) if "windows" in handoff else s2.row_windows(rows_bits)
    else:
        fe = s2.front_end(y, fs)
        found, info = s2.search(fe)
        hits = [h for h in found if h["manchester"] >= s2.MANCHESTER_MIN]
        rows_bits = info["_bits"]
        n_win = int(info["n21"]) + int(info["n24"])
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    pkts, passed, words, tried = [], [], [], set()          # words: the bits of the packets that passed; tried: every word its check was tried on
    for h in hits:
        b = np.asarray(rows_bits[h["row"]], dtype=np.uint8)
        if h["inv"]:
            b = 1 - b
        p = h["bit"]
        if h["kind"] == "SCM":
            if p + s2.SCM_BITS > len(b):
                continue
            w = b[p: p + s2.SCM_BITS]
            r = scm_parse(w)
        else:
            if p + s2.SCMPLUS_BITS > len(b):
                continue
            w = b[p: p + s2.SCMPLUS_BITS]
            r = scmplus_parse(w)
        word = w[UNCHECKED:].tobytes()
        if (h["kind"], word) not in tried:
            tried.add((h["kind"], word))
            d.n_tried += CHECK_TRIES[h["kind"]]
        if r:
            words.append(word)
            r["chip_rate_hz"] = h["chip_rate_hz"]
            r["inverted"] = h["inv"]
            pkts.append(r)
            passed.append(h)
    n = len(pkts)
    d.n_ok = n
    d.events = s2.hit_events(fe, passed, fc, kind="packet", bits=16.0)
    for e, h, w in zip(d.events, passed, words):       # the joint form: the sync term of the hit the check passed at
        e.group = hash(w)                              # of the packet's checked bits, in memory only: copies count once by it (core.events.distinct), and
        #                                                pipeline.images tells a receiver's product of a packet by it (a product's unchecked sync bits may differ)
        e.log10_p = s2.SYNC_LOG10_P[h["kind"]]
        e.stats["check_tries"] = CHECK_TRIES[h["kind"]]
    d.search = {"tried": max(d.n_tried, 1), "windows": max(int(n_win), 1)}
    # the joint form over the verifier's windows, ok with one packet, weak below two: the band and any subset alike
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    meters = {}
    for p in pkts:
        meters.setdefault((p["kind"], p["id"]), {"kind": p["kind"], "id": p["id"], "type": p["type"], "packets": 0})
        meters[(p["kind"], p["id"])]["packets"] += 1
    rates = [h["chip_rate_hz"] for h in hits]
    d.fields.update({"packets": pkts[:12], "meters": list(meters.values())[:12], "bursts": int(len(fe.start)),
                     "sync_hits": len(hits), "chip_rate_hz": (round(float(np.median(rates)), 1) if rates else None)})
    if d.ok:
        kinds = sorted({p["kind"] for p in pkts})
        d.evidence = (f"{n} ERT {'/'.join(kinds)} packets pass the checksum: " + meter_summary(pkts)
                      + (" (one packet or copies of one: not confirmed)" if d.weak else ""))
        d.variant = "ERT_meter"
        d.payload = Payload.CLEAR
        d.encryption = "none: SCM / SCM+ readings are sent in the clear (no encryption field in these formats)"
        d.depth = "D4"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} SCM / SCM+ syncs, no packet passes the BCH / CRC-16"
    d.seconds = time.time() - t0
    return d


class ItronErt(fr.DeviceDemodRows, Demodulator):
    """Itron ERT SCM / SCM+ meter readings in the 900 MHz ISM band."""

    waveform_id = WAVEFORM_ID
    name = "Itron ERT (SCM / SCM+)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("SCM: BCH(255,239)-shortened 16-bit check 0x6F63 over bits 16-95; SCM+: CRC-16/CCITT init 0xFFFF over bytes "
                 "2-13 sent inverted (rtlamr residue 0x1D0F; the legacy synthetic ^0x1D0F form counted as a second hypothesis) "
                 "with protocol id 0x1E and a non-zero id; in the joint form: 16 bits per packet net of its hypotheses plus its "
                 "sync term (12.1 SCM / 14.8 SCM+ bits), net of log2 C(N, k) over the verifier's windows; two packets of different content to confirm")
    open_fields = ("carrier_offset_hz", "packets", "meters", "bursts", "sync_hits", "chip_rate_hz")
    encryption = "none: SCM / SCM+ readings are sent in the clear"
    sources = ("bemasher/rtlamr scm/scm.go, scmplus/scmplus.go", "merbanan/rtl_433 src/devices/ert_scm.c, scmplus.c")
    evidence_form = "events"            # one event per packet whose BCH / CRC-16 passes (16 bits); weak below two
    joint_form = True                   # each packet event carries its hit's sync term (s2.SYNC_LOG10_P, CHECK_TRIES)

    def check_events(self, events, search):
        """The joint form over these packets (16 bits each net of its hypotheses, plus its sync term, net of the
        windows of the whole search: base check_events), equal packets once; ok with one, weak (VERIFIED only) with fewer than two."""
        es = distinct(events)
        bits, ok, _ = super().check_events(es, search)
        return bits, ok, len(es) < 2

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        return [None] * len(hs)              # the bits and the hits' carriers came with the search: nothing to read

    def decode(self, iq, fs, handoff, fc, data):
        return decode_ert(iq, fs, handoff, fc=fc)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = ItronErt()
