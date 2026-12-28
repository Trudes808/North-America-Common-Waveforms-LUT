"""Motorola Type II trunking control channel: the outbound signalling words behind the preambles stage 2 found (core.fec.smartnet: rate 1/2 parity, 10-bit cyclic check, flush bit).

What a word is worth: 76 bits carry 27, so 49 check bits; at most two wrong bits are put right, log2(1 + 76 + 2850) = 11.5 given back: 37.5 bits. A search that chose among 1344 places a second
pays 10.4 (11.4 for two seconds): one word would do by the numbers; TWO DISTINCT words are asked for, because one pattern that repeats every 84 bits is one chance, not many. **And at least half of the
words located on the carrier must pass** (2026-12-28): the generator is one of three that two sources leave, the three share a factor, and a genuine word passes a wrong one in one case of sixteen, so that carriers of either other
generator had been confirmed. A genuine carrier passes nearly all. A constant or
alternating stretch does not pass (the autosynchronisation sequence is there for that), and the word whose 27 bits are all zero or all one is turned down all the same.

Kinds, by the 10-bit field, from US 4,692,945 (308: the first of a pair) and US 5,239,680 (3C0 system status; 308 then 30B with the six bits 001010 in front: the system's own number, in the first
word's 16 bits). Everything else is "other": grants are not told from the rest, and nothing of them is kept. The system number is reported when the same one was announced twice."""
from __future__ import annotations

import numpy as np

from ...core.fec import smartnet as fec
from ...stage2_verify.waveforms import motorola_type2_control as s2
from ...core.trunk.demod import TrunkControlDemodulator

WAVEFORM_ID = s2.WAVEFORM_ID
PAIR, STATUS, SYSTEM = 0x308, 0x3C0, 0x30B
OPCODE = 0b001010
_W = 1 << np.arange(26, -1, -1, dtype=np.int64)


class MotorolaType2Control(TrunkControlDemodulator):
    waveform_id = WAVEFORM_ID
    name = "Motorola Type II control channel"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    min_snr_db = 6.0
    stage2 = s2.VERIFIER
    suffix = "SmartNet"
    word_bits = fec.WORD_BITS
    min_share = 0.5
    occupied_hz = s2.WIDTH_HZ
    integrity = ("rate 1/2 parity, 10-bit cyclic check and flush bit of every signalling word: 49 bits less log2 of the 2927 patterns of up to two wrong bits put right, 37.5 a word; words that repeat "
                 "count once, two distinct ones and half of all located are asked for, net of log2 C(tried, passed) and of the places stage 2 chose from")
    open_fields = TrunkControlDemodulator.open_fields + ("system_id",)
    sources = ("US 4,312,070", "US 5,784,388", "US 5,239,680 (fields)")

    def search(self, iq, fs):
        return s2.search(iq, fs)

    def read(self, lock):
        d, ok, _ = fec.decode(lock["soft"][:, 8:] > 0)
        out = []
        for j in np.flatnonzero(ok):
            w = int(d[j].astype(np.int64) @ _W)
            if w in (0, (1 << 27) - 1):
                continue
            low = w & 0x3FF
            kind = {PAIR: "first of a pair", STATUS: "system status"}.get(low, "system number" if low == SYSTEM and w >> 21 == OPCODE else "other")
            out.append((0, fec.FRAME, int(j), w, kind))
        return out, len(d)

    def about(self, words):
        ids: dict = {}
        for (i, a, ka), (j, _, kb) in zip(words, words[1:]):
            if j == i + 1 and ka == "first of a pair" and kb == "system number":
                ids[a >> 11] = ids.get(a >> 11, 0) + 1
        best = max(ids, key=ids.get) if ids else None
        return {"system_id": f"{best:04X}"} if best is not None and ids[best] >= 2 else {}


DEMODULATOR = MotorolaType2Control()
