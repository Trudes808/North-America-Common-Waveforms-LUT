"""Vaisala RS41 radiosonde (400.15 to 406 MHz), signature: 64 bits of a frame that every such sonde sends alike, in GFSK at 4800 bit/s.

  words       the header (8 octets), and three stretches of 8 octets of the filler block that ends a plain frame of 320 octets: 17 zeros between a kind, a length and a check, whitened like the
              rest, so 168 known bits on the air
  search      the discriminator behind a one-bit mean (nacw.core.dsp.fm_sync); each word fitted at every sample with the sonde's own carrier offset and deviation, either polarity (a receiver
              may mirror the band); MAX_ERR bits wrong at most. Words of one frame are one frame
  frame       from its header or its filler the frame's place is known: 66.7 ms of alternating bits, then 320 or 518 octets

False alarm. V(64, e) / 2^64, tier e charged MAX_ERR + 1; N = samples searched x words x polarities; Poisson form over the frames, the best k charged with their number. One header without an error
among the 38,400 samples of a second: 10^-13; with 6 errors 10^-5.
The alternating bits before the header (a tone of 2400 Hz) and the cadence of one frame a second are measured and count nothing.

What a short look reaches: a word takes 13.3 ms and lies whole in a look of 20 to 30 ms only when that look falls on the header or on the filler (10, 17 and 19 of 400 looks of 20, 25 and 30 ms at a sonde on the air).
The look then verifies; nothing between the two is known beforehand, so any other look of that length says "FSK at 4800 bit/s" and no more.

Received: a public recording of an RS41 (32 s) has 33 of 33 frames, keyed off in between (600 ms on, 400 ms off), 320 alternating bits in front of each, 99 % of the power in 7.7 kHz.

Sources: Vaisala RS41 data sheets (400.15 to 406 MHz, GFSK, 4800 bit/s, deviation 4.8 kHz peak to peak, EN 302 054); header, whitening and layout: nacw/core/fec/rs41.py.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ...core.fec import rs41 as fr
from ..base import LOG10_2, Verifier, log10_ball

WAVEFORM_ID = "radiosonde_rs41"

BAUD, HALF_HZ = fr.BAUD, 5.5e3
BITS, MAX_ERR = 64, 6
PLACES = {0: "header", **{fr.FILLER_AT + k: "filler" for k in (0, 6, 13)}}       # first octet of each word
PLAIN = (fr.FILLER_AT, fr.FILLER_AT + 13)                                         # these two hold the length 17 or its check: only a plain frame has them
WORDS = np.array([fr.line_bits(fr.whiten((fr.HEADER if p == 0 else fr.FILLER[p - fr.FILLER_AT:])[:8], p)) for p in PLACES], dtype=np.uint8)
LINES = 2.0 * WORDS - 1.0                                                        # a 1 is the higher frequency
RHO_MIN = 0.55
UNIT_HZ = (1100.0, 3400.0)
WHITE = 8 * len(fr.MASK)
LEAD_BITS = 320                                                                  # alternating bits before the header (one source, and seen on a received recording)
OCCUPIED_HZ = 10e3


def word_log10_p(e: int) -> float:
    return log10_ball(BITS, e) - BITS * LOG10_2 + math.log10(MAX_ERR + 1)


def _one_frame(have: float, bit: float, p: int) -> bool:
    """Whether a word that puts a frame's start at `bit` belongs to the frame that starts at `have`. Whitening comes back every 64 octets, so that a long filler (518 octets) holds the zeros'
    words again and again: such a hit says where the whitening is and not which 64 octets of the frame these are."""
    d = bit - have
    if p == 0:
        return abs(d) < 2.0
    k = round(d / WHITE)
    return abs(d - k * WHITE) < 2.0 and abs(k) * WHITE < 8 * fr.LONG


def search(X, fs: float) -> tuple:
    """([frames of each row], places a row, symbols). A frame: {bit (of its first octet, in bits of the row), dc, unit (its sign the polarity), err, words, n (octets), typed}."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    got, places = [], 0.0
    for p, w, line in zip(PLACES, WORDS, LINES):
        h = fm_sync.find(b, line, RHO_MIN, 8, UNIT_HZ, sign=0)
        places += 2 * h.places
        if not len(h):
            continue
        v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, BITS)
        err = to_host(((v > 0) != xp_of(v).asarray(w > 0)).sum(axis=1))
        got += [(int(e), -float(q), int(r), float(s) / b.sps - 8 * p, p, float(d), float(u)) for e, q, r, s, d, u in zip(err, np.round(h.rho, 5), h.row, h.sample, h.dc, h.unit) if e <= MAX_ERR]
    for e, _, r, bit, p, dc, unit in sorted(got, key=lambda g: (g[4] > 0, *g)):
        same = next((q for q in out[r] if _one_frame(q["bit"], bit, p)), None)
        if same is None:
            out[r].append({"bit": bit, "dc": dc, "unit": unit, "err": e, "words": {p}, "n": fr.SHORT, "typed": p in PLAIN})
        else:
            same["words"].add(p)
            same["typed"] |= p in PLAIN and abs(same["bit"] - bit) < 2.0
    ask = [(r, q) for r, qs in enumerate(out) for q in qs if not q["typed"]]
    if ask:                                                                       # the frame's length, from its own octet
        t = to_host(fm_sync.read(b, [r for r, _ in ask], np.array([round(q["bit"] * b.sps) for _, q in ask], dtype=np.int64), [q["dc"] for _, q in ask], [q["unit"] for _, q in ask], 8 * fr.DATA, 8))
        want = np.array([fr.line_bits(fr.whiten(bytes([fr.TYPES[n]]), fr.DATA)) for n in (fr.SHORT, fr.LONG)])
        for (_, q), v in zip(ask, t):
            if np.isfinite(v).all():
                wrong = ((v > 0) != want).sum(axis=1)
                if wrong.min() <= 1:
                    q.update(n=(fr.SHORT, fr.LONG)[int(wrong[1] < wrong[0])], typed=True)
    for qs in out:
        qs.sort(key=lambda q: q["bit"])
    return out, places, b


class RS41Verifier(Verifier):
    """RS41 frames: the header or the filler, whitened, in GFSK at 4800 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "Vaisala RS41 radiosonde"
    bandwidth_hz = 20e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.0145
    signature = (f"64 bits of the RS41 frame (its header, or a stretch of the filler that ends a plain frame), whitened, at most {MAX_ERR} wrong, in GFSK at 4800 bit/s of 1.1 to 3.4 kHz deviation")
    false_alarm = ("V(64, e) / 2^64 over every sample (8 a bit) of the record, for four words and both polarities, tiers charged; Poisson form over frames; the alternating bits before the header "
                   "count nothing")
    sources = ("Vaisala RS41 data sheets (air interface)", "RS41_Decoding (frame description)", "sondedump and rs1729/RS (cross-check of the constants)")
    evidence_form = "events"
    extent = Extent(STANDARD, 8.5e3, "GFSK at 4800 bit/s, deviation 2.4 kHz (Vaisala data sheets), BT 0.5: 99 % of the power",
                    BURST, "320 alternating bits, then 320 or 518 octets from the header on (RS41_Decoding)")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 24.0            # estimated from AIS (10.6 measured) with twice the words; to be measured on a device

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        found, places, b = search(X, fs)
        return [self._result(fc, q, places, b.f.shape[1] / b.fs) for fc, q in zip(fcs, found)]

    def _result(self, fc, hits, places, seconds):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no RS41 header or filler", events=[], search=size, handoff={"_frames": []})
        ev = []
        for h in hits:
            t0, t1 = (h["bit"] - 0.5) / BAUD, (h["bit"] - 0.5 + 8 * h["n"]) / BAUD
            f = fc + h["dc"]
            ev.append(span_event(max(t0, 0.0), min(t1, seconds), f, OCCUPIED_HZ, "frame", log10_p=word_log10_p(h["err"]), stats={"n_err": h["err"]},
                                 emission=(max(t0 - LEAD_BITS / BAUD, 0.0), min(t1, seconds), f - OCCUPIED_HZ / 2, f + OCCUPIED_HZ / 2)))
        pfa = self.bound_events(ev, size)
        gaps = np.diff([h["bit"] for h in hits]) / BAUD
        step = float(np.median(gaps / np.maximum(np.round(gaps), 1))) if len(gaps) else None
        meas = {"frames": len(hits), "headers": sum(0 in h["words"] for h in hits), "fillers": sum(max(h["words"]) > 0 for h in hits), "carrier_offset_hz": round(float(np.median([h["dc"] for h in hits]))),
                "deviation_hz": round(float(np.median([abs(h["unit"]) for h in hits]))), "mirrored": bool(np.median([h["unit"] for h in hits]) < 0), "word_errors": [h["err"] for h in hits][:16],
                **({"frame_period_s": round(step, 4)} if step else {})}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} RS41 frames by {meas['headers']} headers and {meas['fillers']} fillers (bits wrong of 64: {meas['word_errors'][:4]}), deviation "
                           f"{meas['deviation_hz']} Hz" + (f", {step:.3f} s apart" if step else "") + f", {size['n']:.0f} places" + (f", log10 Pfa {pfa:.1f}" if pfa is not None else "")), measurements=meas,
                           handoff={"_frames": list(zip(hits, ev))}, events=ev, search=size)

    def bound_events(self, events, search):
        """The Poisson form over the k least likely frames, the best k charged with their number."""
        ps = sorted(e.log10_p for e in events if e.log10_p is not None)
        if not ps:
            return None
        k = np.arange(1, len(ps) + 1)
        c = np.cumsum(ps) + math.log10(max(search["n"], 1.0)) * k - np.array([math.lgamma(i + 1) for i in k]) / math.log(10)
        return min(0.0, float(c.min()) + math.log10(len(ps)))


VERIFIER = RS41Verifier()
