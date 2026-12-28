"""Iridium downlink, stage 3: the block codes that say which kind of burst it is, on the bursts the verifier placed. Nothing else of a burst is read.

    ring alert     three BCH(31,21) words with parity: 33 check bits less 5 for a word with one error mended and 9 for two. Tried once on a simplex burst. One such burst confirms.
    broadcast      four check bits and two such words: 26. Tried with the next on a duplex burst (two ways). One without errors confirms, with the verifier's term.
    traffic        the link control word: 16 check bits, one of two ways, so 15: under the library's floor for crediting the word in front (JOINT_MIN_CHECK_BITS). One verifies, two confirm.
    paging, time and location      by their fixed opening words alone: verified. No check of theirs is tried.

A burst with fewer than 16 check bits net of errors and ways (15 for traffic) does not count. All these codes are linear: a word of zeros passes every one, and a word of ones passes the BCH
with its parity. Symbols that repeat every one to four symbols are therefore refused before a check is asked (core/fec/iridium.dull), and so is a first word without information.
Bursts whose code words are the same bits are one check, whatever follows them (2026-12-28): traffic that repeats one link control word stays verified.
Returned: bursts by kind, satellite and beam numbers of the infrastructure. Never: the pages behind a ring alert, the assignments behind a broadcast, link control words, payload.
Payload state: clear says that the satellite's own numbers were read; unknown, that a link control word passed and nothing more was looked at. Encryption is not looked at.
"""
from __future__ import annotations

import math
import time
from collections import Counter

from ...core.events import span_event
from ...core.fec import iridium as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import iridium as s2
from ..base import JOINT_MIN_CHECK_BITS, Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
SYMBOLS = {"ring alert": 48, "broadcast": 35, "traffic": 23}           # what the code covers, from the burst's first symbol behind the unique word


def check(x: dict):
    """(kind, check bits, ways tried, what it says) of one burst, kind None where nothing passes."""
    c = x["changes"]
    if x["kind"] == "simplex":
        r = fec.ring_alert(c)
        return ("ring alert", r["bits"], 1, r) if r and r["bits"] >= JOINT_MIN_CHECK_BITS else (None, 0.0, 1, {})
    if x["kind"] == "duplex":
        r = fec.broadcast(c)
        if r and r["bits"] - 1 >= JOINT_MIN_CHECK_BITS:
            return "broadcast", r["bits"], 2, r
        bits = fec.link_control(c)
        return ("traffic", bits, 2, {}) if bits else (None, 0.0, 2, {})
    return None, 0.0, 0, {}


class Iridium(Demodulator):
    """Block codes of ring alert, broadcast and traffic bursts."""

    waveform_id = WAVEFORM_ID
    name = "Iridium downlink"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "BCH(31,21) with parity: three words of a ring alert (33 bits), two and a (7,3) word of a broadcast (26), the link control word of a traffic burst (16); net of errors mended and ways tried"
    open_fields = ("channel", "kinds", "bursts_checked", "satellites", "beams", "words_mended")
    encryption = "not looked at: no user payload is read"
    sources = s2.VERIFIER.sources + ("arXiv 2402.05042 II-B", "31C3 talk 'Iridium Pager Hacking', 2014", "muccc/iridium-toolkit (field order, broadcast and link control codes: one source)")
    evidence_form = "events"
    occupied_hz = s2.WIDTH_HZ
    joint_form = True
    all_channels = True

    def centres(self, em, ver=None):
        return self.verified_channels(ver) or s2.VERIFIER.centres(em)

    def channel_summary(self, r):
        return {k: r.fields[k] for k in ("channel", "kinds", "satellites", "beams") if k in r.fields}

    def check_events(self, events, search):
        return super().check_events(s2.distinct(events), search)

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        v = ver if h is not None and "_hits" in h else s2.VERIFIER.verify_iq(iq, fs, fc)
        hits = (h if v is ver else v.handoff).get("_hits", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        kinds, sats, beams, events, tried, mended = Counter(), Counter(), Counter(), [], 0, 0
        for x in hits:
            kind, bits, ways, says = check(x)
            tried += ways
            kinds[kind or x["kind"]] += 1
            if kind is None:
                continue
            mended += says.get("mended", 0)
            who = {k: says[k] for k in ("satellite", "beam") if k in says}
            if who:
                sats[who["satellite"]] += 1
                beams[who["beam"]] += 1
            noise, word = 27 * math.log10(max(1 - x["rho2"], 1e-12)), s2.log10_word(x["errors"])
            events.append(span_event(max(x["t0"], 0.0), min(x["t1"], len(iq) / fs), fc + x["f_hz"], s2.WIDTH_HZ, kind, log10_p=max(noise, word), bits=bits, identity=who, group=(kind, hash(x["changes"][: SYMBOLS[kind]].tobytes())),
                                     stats={"check_tries": ways}))
        d.events, d.search = events, {"tried": max(tried, 1), "windows": v.search.get("n", 1.0)}
        d.n_tried, d.n_ok = len(hits), len(events)
        d.integrity_bits, d.ok, d.weak = self.check_events(events, d.search)
        d.fields = {"channel": s2.channel_of(fc), "kinds": dict(kinds), "bursts_checked": len(events), "satellites": dict(sats), "beams": dict(beams), "words_mended": mended}
        if d.ok:
            d.payload, d.encryption, d.depth = (Payload.CLEAR if sats else Payload.UNKNOWN), self.encryption, "D3" if sats else "D2"      # (clear: the station's own numbers)
        d.evidence = f"{len(events)} of {len(hits)} bursts with the right block code (" + ", ".join(f"{n} {k}" for k, n in kinds.items()) + ")"
        d.seconds = time.time() - t0
        return d


DEMODULATOR = Iridium()
