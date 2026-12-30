"""POCSAG 512 / 1200 / 2400: BCH(31,21) + even parity codewords after each verified sync -> addresses (RIC, function).

Stage-3 demodulator of POCSAG pagers. It takes the transmissions the verifier found (stage2_verify/waveforms/
pocsag.py: front end, sync codeword chains with their rate, bit phase and polarity) and, without searching again,
reads the 16 codewords of every batch whose sync codeword was matched, at that phase and polarity; each codeword is
checked by BCH(31,21) + even parity WITHOUT correction. Address codewords (flag 0) give the RIC (18 address bits +
the 3-bit frame position) and the 2 function bits; idle codewords are counted; message codewords (flag 1) are only
counted: their content is not decoded or retained. Without a verifier result it runs the stage-2 front end and
search itself and decodes every chain the search returns.

Integrity: 11 check bits (10 BCH + parity) per codeword that passes without correction. The all-zero and all-one words
are valid codewords that a constant tone or a stuck slicer produce, so they are neither tried nor counted. `ok` needs
two passing codewords and 16 bits.
Phase 6B round 2, the joint form (nacw/stage3_demod/base.py; several checks per located packet:
nacw/core/joint_packets.py): ONE packet is a batch, located by its sync codeword at the rate, bit phase and polarity
the verifier matched; its codewords are read at that position only. Sync term p per batch: the anchor of a chain
matched with <= 2 errors, p(32, 2) = 529 / 2^32 (-log2 p = 22.95); a later batch's sync, tested at its place k x 544
bits after the anchor, with <= 3 errors, p(32, 3) = 5489 / 2^32 (19.58); the preamble is not counted. j codewords
passing among the n_b (<= 16) read in the batch: c = 11 j, m = C(n_b, j). K batches among the N windows of the
verifier's search (32-bit windows x bit phases x 2 polarities x 3 rates, search["windows"]):
    sum over batches (11 j - log2 C(n_b, j) - log2 p) - log2 C(N, K)  bits.
ONE full batch (16 of 16) is worth 176 + 22.95 - log2 N: 182.8 at N = 72058 (the test transmitter's 1.1 s case),
177.0 at N = 4.0e6 (a 60 s capture); before, 176 - log2 C(n_tried, 16), 176 when it is the only batch read. A part of
a batch with its sync: 3 codewords 30.7 bits at N = 72058, where the integrity form gave 33 - log2 C(n_tried, 3), 19.0
at the 47 codewords of a three-batch transmission. Round 3, the floor of the stage-3 base (JOINT_MIN_CHECK_BITS = 16,
on 11 j - log2 C(n_b, j)): three codewords of a batch pass it, one or two do not and count alone net of the codewords
tried (2 codewords: 15.1 bits, no sync term).
Events (phase 5F): one per codeword that passes (11 bits), over its 32 bits, on the carrier of its transmission; group
= its batch, stats["check_tries"] = n_b, and the batch's sync term (log10_p) on its first passing codeword only;
search = {"tried": the codewords read, "windows": N}; check_events: the joint form per batch (joint_packets) with the
two-codeword / 16-bit rule, for the whole band and any subset alike.
Copies (2026-12-27): a codeword that comes again (the idle word fills a transmission) is one check, however often it passes; n_b and "tried" stay the
codewords read, copies included, so that no figure rises.
Payload: POCSAG has no encryption indicator; message content is not decoded -> Payload.UNKNOWN, encryption "no
indicator in the protocol; message content not retained".
Legacy defect fixed here: the old decoder kept the best of every (segment, rate, phase, polarity) hypothesis by its
count of passing codewords, counted only the winner's codewords as tried, and netted 11 n_ok bits against log2 n_tried
(as if one codeword had passed) instead of log2 C(n_tried, n_ok); now the positions come from the verifier, every
codeword read is counted, and the constant words a dead carrier produces earn nothing.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.fec.bch import BCH3121_GEN, bch3121_check_batch
from ...core.events import distinct_checks, span_event
from ...core.joint_packets import joint_packets
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import pocsag as s2
from ..base import Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
POCSAG_GEN = BCH3121_GEN         # BCH(31,21) generator (core.fec.bch)
POCSAG_SYNC = s2.POCSAG_SYNC
POCSAG_IDLE = s2.POCSAG_IDLE
POCSAG_RATES = s2.POCSAG_RATES
OK_MIN_CODEWORDS = 2
MAX_CHAINS = 64                  # transmissions decoded per band
OK_MIN_BITS = 16.0
CODEWORD_BITS = 11.0             # 10 BCH + even parity, uncorrected
ANCHOR_LOG10_P = s2.ANCHOR_LOG10_P    # a batch's sync term: the anchor of its chain, p(32, 2)
FOLLOW_LOG10_P = s2.FOLLOW_LOG10_P    # ... a later batch's sync at its 544-bit place, p(32, 3)
_W32 = (1 << np.arange(31, -1, -1, dtype=np.uint64)).astype(np.uint64)


def _words(bits: np.ndarray) -> np.ndarray:
    """(n, 32) 0/1 -> (n,) uint64, MSB first."""
    return (bits.astype(np.uint64) * _W32[None, :]).sum(axis=1)


def decode_pocsag(y, fs: float, handoff: dict | None = None, fc: float = 0.0,
                  soft_bits: list | None = None) -> DemodResult:
    """POCSAG batches: from the verifier's chains (handoff) or a fresh stage-2 search. Every codeword that passes is
    one event (11 bits, its 32 bits, the transmission's carrier at fc + the measured offset). `soft_bits`: per chain the
    (batches, 512) soft bits after its syncs when the caller has read them (demod_rows, one transfer for every row)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, chains = handoff["_front_end"], handoff.get("chains", [])
        n_win = int(handoff.get("windows", 1))
    else:
        fe = s2.front_end(y, fs)
        chains, n_win = s2.search(fe)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    soft_cache = {}
    addrs: dict[tuple[int, int], int] = {}
    n_ok = n_tried = n_idle = n_msg = n_degen = n_batches = 0
    rates = {}
    inverted = None
    events = []
    for ci, c in enumerate(chains[:MAX_CHAINS]):
        starts = [s + 32 for s in c["syncs"]]
        if soft_bits is not None:
            v = soft_bits[ci]
        else:
            key = (c["sps"], c["step"])
            if key not in soft_cache:
                soft_cache[key] = s2.phases_soft(fe.f, c["sps"], c["step"])
            v = s2.soft_at(soft_cache[key], [c["row"]] * len(starts), starts, 16 * 32)
        c_ok = 0
        f_c = fc + s2.carrier_offset_hz(fe, int(c["sample"]))
        sps, ph = int(c["sps"]), int(c["sample"]) - int(c["sym"]) * int(c["sps"])
        for b in range(len(starts)):
            row = v[b]
            n_full = int(np.isfinite(row).sum() // 32)
            if n_full == 0:
                continue
            n_batches += 1
            bits = ((row[: 32 * n_full] > 0) ^ c["inverted"]).astype(np.uint8).reshape(n_full, 32)
            b_events, b_words, n_b = [], [], 0           # this batch's passing codewords, their words, the codewords read in it
            good = bch3121_check_batch(bits)
            for j, cw in enumerate(_words(bits)):
                cw = int(cw)
                if cw in (0, 0xFFFFFFFF):
                    n_degen += 1
                    continue
                n_tried += 1
                n_b += 1
                if not good[j]:
                    continue
                n_ok += 1
                c_ok += 1
                b_words.append(cw)
                a = (starts[b] + 32 * j) * sps + ph
                b_events.append(span_event(a / fe.fs, min(a + 32 * sps, max(int(fe.n), a + 1)) / fe.fs, f_c, s2.OCCUPIED_HZ,
                                           "codeword", bits=CODEWORD_BITS))
                if cw == POCSAG_IDLE:
                    n_idle += 1
                elif (cw >> 31) & 1:
                    n_msg += 1                       # message codeword: counted, content not decoded
                else:
                    ric = (((cw >> 13) & 0x3FFFF) << 3) | (j // 2)
                    func = (cw >> 11) & 3
                    addrs[(ric, func)] = addrs.get((ric, func), 0) + 1
            for i, e in enumerate(b_events):      # one packet: its group, its n_b, its sync term on the first only
                e.group = n_batches
                e.stats = {"check_tries": n_b, "sync": "anchor" if b == 0 else "follow", "word": hash(b_words[i])}
                if i == 0:
                    e.log10_p = ANCHOR_LOG10_P if b == 0 else FOLLOW_LOG10_P
            events.extend(b_events)
        if c_ok:
            rates[c["rate"]] = rates.get(c["rate"], 0) + c_ok
            if inverted is None:
                inverted = c["inverted"]
    d.n_ok, d.n_tried = n_ok, n_tried
    d.events, d.search = events, {"tried": n_tried, "windows": max(int(n_win), 1)}
    # the joint form per batch (module docstring), ok with >= 2 codewords and >= 16 bits: the band and any subset alike
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(events, d.search)
    rate = max(rates, key=rates.get) if rates else (chains[0]["rate"] if chains else None)
    d.fields.update({"baud": rate, "syncs": int(sum(len(c["syncs"]) for c in chains[:MAX_CHAINS])), "batches": n_batches,
                     "codewords_ok": n_ok, "codewords": n_tried, "idle": n_idle, "message_codewords": n_msg,
                     "constant_words": n_degen,
                     "addresses": [{"ric": r, "func": fn, "n": n}
                                   for (r, fn), n in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]],
                     "inverted": inverted, "transmissions": len(chains)})
    d.ok = ok
    if d.ok:
        d.variant = f"POCSAG {rate:g}"
        d.evidence = (f"POCSAG {rate:g} bit/s: {n_batches} batch(es), {n_ok}/{n_tried} codewords pass BCH(31,21) + parity "
                      f"uncorrected ({n_idle} idle, {n_msg} message), {len(addrs)} address(es)"
                      + (f" e.g. RIC {next(iter(addrs))[0]}" if addrs else "") + f"; {d.integrity_bits:.0f} integrity bits")
        d.payload = Payload.UNKNOWN
        d.encryption = "no indicator in the protocol; message content not retained"
        d.depth = "D3" if addrs else "D2"
    else:
        d.depth = "D1" if chains else ""
        d.evidence = (f"{len(chains)} sync chain(s), {n_ok}/{n_tried} codewords pass" if chains else "no sync codeword")
    d.seconds = time.time() - t0
    return d


class Pocsag(fr.DeviceDemodRows, Demodulator):
    """POCSAG paging at 512, 1200 and 2400 bps."""

    waveform_id = WAVEFORM_ID
    name = "POCSAG paging"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("BCH(31,21) + even parity, uncorrected, on the 16 codewords of every batch whose sync was matched: "
                 "11 bits per passing codeword, net of log2 C(read, passed) in its batch, with the batch's sync term "
                 "(22.95 bits anchor, 19.58 later batch) once, net of log2 C(windows, batches) (the joint form; constant "
                 "all-0 / all-1 words excluded)")
    open_fields = ("carrier_offset_hz", "baud", "syncs", "batches", "codewords_ok", "codewords", "idle", "message_codewords",
                   "addresses", "inverted")
    encryption = "no indicator in the protocol: payload UNKNOWN, message content is not decoded or retained"
    sources = ("ITU-R M.584-2 Annex 1", "multimon-ng pocsag.c (4b396ad)")
    evidence_form = "events"            # one event per codeword that passes BCH(31,21) + parity (11 bits)
    joint_form = True                   # per batch, its sync term once (module docstring, core.joint_packets)

    def check_events(self, events, search):
        """The joint form over these codewords grouped by batch (core.joint_packets: per batch 11 j - log2 C(n_b, j)
        and its sync term once, net of log2 C(N, batches), N = search["windows"]), equal codewords once
        (core.events.distinct_checks); ok with at least OK_MIN_CODEWORDS different ones and OK_MIN_BITS."""
        if not events:
            return 0.0, False, False
        events = distinct_checks(events, lambda e: e.group)
        bits = joint_packets(events, search.get("windows", len(events)), search.get("tried", len(events)))
        return bits, len(events) >= OK_MIN_CODEWORDS and bits >= OK_MIN_BITS, False

    stage2 = s2.VERIFIER

    @staticmethod
    def own_search(handoff):
        return dict(handoff, chains=handoff["_chains"])          # every chain, as decode_pocsag's own search

    def frames_of(self, batch, hs):
        out = [[None] * len(h.get("chains", [])[:MAX_CHAINS]) for h in hs]
        reads, at = [], []
        for rate, s in batch.memo["soft"].items():
            w = [(i, j, h["_row"], c["row"], y + 32) for i, h in enumerate(hs) for j, c in enumerate(h.get("chains", [])[:MAX_CHAINS])
                 if c["rate"] == rate for y in c["syncs"]]
            if w:
                at.append([(i, j) for i, j, *_ in w])
                reads.append(s.windows([x[2] for x in w], [x[3] for x in w], [x[4] for x in w], 16 * 32))
        for key, v in zip(at, fr.fetch(*reads)):
            k = 0
            while k < len(key):                                  # a chain's batches are neighbours in the table
                i, j = key[k]
                n = len(hs[i]["chains"][j]["syncs"])
                out[i][j] = v[k: k + n]
                k += n
        return out

    def decode(self, iq, fs, handoff, fc, data):
        return decode_pocsag(iq, fs, handoff, fc=fc, soft_bits=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Pocsag()
