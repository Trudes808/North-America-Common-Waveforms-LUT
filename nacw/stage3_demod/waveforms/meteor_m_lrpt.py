"""LRPT downlink of the Meteor-M weather satellites, stage 3: frames whose Reed-Solomon words are right, and the spacecraft number in their header.

Integrity: a frame holds four words of the (255, 223) code, 256 check bits each, less what the corrections made could have arranged (rs.decode_bits: 256 bits for a word without an
error, 238 with one, 45 with sixteen), net of the places a frame can begin at (8192), the senses and the differential code (4), and the verifier's hypotheses (48): 20.6 bits. One word
right is enough, so one frame confirms: 113.8 ms if the look holds exactly it, 227.6 ms from any instant.
**Words that say nothing.** The code is linear and cyclic: a word of zeros passes, so does any byte repeated 255 times, and patterns of 3 and 5 bytes. The randomiser itself is a word
of the code, so a dead stream passes with it on or off. A word counts only if its 32 check symbols hold DIFFERENT values or more both before and after the randomiser is taken off (random
symbols hold 30). The real downlink sends frames of zeros as filler, up to six in a row in one recording of received frames of 2009: they are counted apart and confirm nothing.
A word that comes again is one check (2026-12-28): Event.group holds (hash, bits) of each word of a frame that counts, in memory only.
Reported: counts, the modulation, the measured symbol rate, whether the message is differentially coded, and the spacecraft number (8 bits, CGMS 04 section 3). Not returned: any
content; no picture is decoded.
Encryption: the header's insert zone is mission specific and not read.
"""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.events import span_event
from ...core.fec import ccsds
from ...core.fec.rs import decode_bits
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import meteor_m_lrpt as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
DIFFERENT = 12                      # values among the 32 check symbols of a word that counts
RATE = s2.RATE
STARTS = 4.0 * s2.FRAME_BITS * s2.HYPOTHESES
BITS = tuple(decode_bits(255, 223, 8, e) for e in range(17))


def frames(bits, grid) -> tuple:
    """(first bit of every whole frame of the grid, their (P, 1020) bytes behind the marker as sent)."""
    xp = xp_of(bits)
    p, sense, diff = grid
    u = bits[1:] ^ bits[:-1] if diff else bits ^ sense
    first = np.arange(p, int(u.shape[0]) - s2.FRAME_BITS + 1, s2.FRAME_BITS)
    if not len(first):
        return first, None
    b = u[xp.asarray(first)[:, None] + xp.arange(32, s2.FRAME_BITS)[None, :]].reshape(len(first), ccsds.CODED, 8)
    v = xp.zeros(b.shape[:2], dtype=xp.uint8)
    for i in range(8):
        v |= b[:, :, i] << (7 - i)
    return first, v


def check(sent, worth: list | None = None) -> list:
    """Per frame of (P, 1020) bytes: (words right, bits that count, words that say nothing, version, spacecraft number). `worth` takes, per frame, the (hash, bits) of the words that count: in memory
    only, it tells copies apart."""
    xp = xp_of(sent)
    pn = ccsds.randomiser()
    words, errs = (to_host(v) for v in ccsds.rs_words(sent ^ xp.asarray(pn)))
    raw = words ^ pn.reshape(255, ccsds.DEPTH).T[None]
    out = []
    for w, r, e in zip(words, raw, errs):
        ok = e >= 0
        says = [bool(o) and min(len(set(x[223:].tolist())) for x in (q, z)) >= DIFFERENT for o, q, z in zip(ok, w, r)]
        head = (int(w[0][0]) << 8 | int(w[1][0])) if ok[0] and ok[1] and says[0] and says[1] else None
        out.append((int(ok.sum()), sum(BITS[int(n)] for n, s in zip(e, says) if s), int(ok.sum()) - sum(says), None if head is None else head >> 14, None if head is None else head >> 6 & 255))
        if worth is not None:
            worth.append(tuple((hash(q.tobytes()), BITS[int(n)]) for q, n, s in zip(w, e, says) if s))
    return out


class MeteorLrpt(Demodulator):
    """Frames of the LRPT downlink, counted."""

    waveform_id = WAVEFORM_ID
    name = "Meteor-M LRPT downlink, 72,000 symbols/s"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "Reed-Solomon (255, 223), four words a frame, less the corrections and the places, senses and hypotheses tried; words of few values count nothing"
    open_fields = ("frames", "frames_ok", "frames_of_zeros", "modulation", "differential", "symbol_rate_hz", "spacecraft_number")
    encryption = "no indicator read"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    occupied_hz = s2.OCCUPIED_HZ
    all_channels = True

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.carriers(em.fc, em.bw)

    def check_events(self, events, search):
        worth: dict = {}
        for e in events:
            for word, b in e.group or ((id(e), e.bits),):
                worth[word] = max(b, worth.get(word, 0.0))
        bits = sum(worth.values())
        if not bits:
            return 0.0, False, False
        return max(bits - math.log2(max(search.get("starts", STARTS), 1.0)), 0.0), True, False

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        h = h if h is not None and "_pieces" in h else s2.VERIFIER.verify_iq(iq, fs, fc).handoff
        d = DemodResult(WAVEFORM_ID, attempted=True)
        d.events, d.search = [], {"starts": STARTS * len(s2.pieces(len(iq), fs)[0])}
        parts = h.get("_pieces", [])
        got: dict = {}                                                          # start in seconds -> (what was measured, differential, what check() says)
        for t, p in parts:
            if p["_grid"] is None:
                continue
            first, sent = frames(p["_bits"], p["_grid"])
            m = p["_measured"]
            worth: list = []
            for k, g, own in zip(first.tolist(), check(sent, worth) if len(first) else [], worth):
                a = max(t + k / RATE, 0.0)
                near = next((q for q in got if abs(q - a) < 0.01), None)        # the same frame in the next piece
                if near is None or g[1] > got[near][2][1]:
                    got.pop(near, None)
                    got[a] = (m, bool(p["_grid"][2]), g, own)
        if not got:
            d.evidence = "no whole frame in the look" if parts else "no signal with this code"
            d.seconds = time.time() - t0
            return d
        for a in sorted(got):
            m, _, g, own = got[a]
            if g[1]:
                d.events.append(span_event(a, min(a + s2.FRAME_BITS / RATE, len(iq) / fs), fc + m["carrier_offset_hz"], s2.OCCUPIED_HZ, "frame", bits=float(g[1]), group=own))
        d.n_ok, d.n_tried = len(d.events), len(got)
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        m, diff, *_ = max(got.values(), key=lambda v: v[2][1])
        d.fields = {"frames": len(got), "frames_ok": d.n_ok, "frames_of_zeros": sum(g[0] == 4 and g[2] == 4 for _, _, g, _ in got.values()), "modulation": m["modulation"], "differential": diff,
                    "symbol_rate_hz": m["symbol_rate_hz"]}
        ids = Counter(g[4] for _, _, g, _ in got.values() if g[3] == 1)            # version 01: the VCDU
        if ids:
            s, n = ids.most_common(1)[0]
            if 2 * n > sum(ids.values()):
                d.fields["spacecraft_number"] = s
        if d.ok:
            d.variant = "Meteor_LRPT"
            d.payload, d.encryption, d.depth = Payload.PROPRIETARY, self.encryption, "D2"
        d.evidence = f"{d.n_ok} of {len(got)} whole frames with right Reed-Solomon words" + (f", {d.fields['frames_of_zeros']} more of zeros that count nothing" if d.fields["frames_of_zeros"] else "")
        d.seconds = time.time() - t0
        return d


DEMODULATOR = MeteorLrpt()
