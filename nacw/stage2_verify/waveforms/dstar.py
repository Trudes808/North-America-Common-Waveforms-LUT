"""D-STAR (JARL STD 7.0, DV mode), signature: the frame sync behind its bit sync at the start of a transmission, and the 24-bit resynchronisation pattern every 420 ms inside it, in GMSK at
4800 bit/s.

  search   the discriminator behind a one-bit mean (nacw.core.dsp.fm_sync), a 1 being the higher frequency; two words fitted at every sample with their own carrier offset and deviation:
           the last 24 bits of 1010... with the 15 of the frame sync (39 bits), and the resynchronisation pattern (24 bits, 10101010101 1010001 1010001 as sent)
  bound    both words name the same grid: the first pattern follows the frame sync by the 660 bits of the header and 72 of voice, the others every 2016 bits (nacw.core.dsp.sync_grid)

False alarm. V(39, e) / 2^39 and V(24, e) / 2^24 a sample, tier e charged; the first word anywhere among N samples (two words), every further one within GRID_TOL samples of a
point of its grid. A pattern alone never verifies (10^-7.2 a place, some 40,000 places a second); two patterns 420 ms apart without an error: 10^-8.4; a frame sync without an error: 10^-6.
Patterns whose neighbourhood (72 voice bits before, the next frame) repeats an earlier one's count once, unless the voice is the vocoder's published silence frame.

Sources: JARL, D-STAR technical requirements 2.1.1, 2.1.2; MMDVM DStarRX.cpp (FRAME_SYNC_DATA, DATA_SYNC_DATA); the catalogue record dstar.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.dsp.sync_grid import grid_bound, on_grid
from ...core.events import span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ...core.fec import dstar as fec
from ..base import Verifier, log10_pattern_p

WAVEFORM_ID = "dstar"

BAUD, HALF_HZ = 4800.0, 2.8e3          # 2.3 to 4.2 kHz tried: from 6 to 10 dB this finds the most
WORDS = {"header": np.array([1, 0] * 12 + [int(c) for c in "111011001010000"], dtype=np.uint8), "pattern": np.array([int(c) for c in "101010101011010001101000"], dtype=np.uint8)}
MAX_ERR = {"header": 3, "pattern": 2}
RHO_MIN = {"header": 0.70, "pattern": 0.70}
UNIT_HZ = (450.0, 1700.0)
SUPER = 2016                          # bits between patterns
TO_PATTERN = 39 + fec.CODED + 72      # from the start of the header word to the first pattern
GRID_TOL = 4                          # samples of 1/8 bit
COPY_SHARE = 0.95
OCCUPIED_HZ = 6e3
AFTER = 24 + 20 * 96                  # bits read from a pattern's start on: itself and the next 20 frames


def word_log10_p(kind: str, e: int) -> float:
    return log10_pattern_p(len(WORDS[kind]), e) + math.log10(MAX_ERR[kind] + 1)


def _copies(bits: np.ndarray) -> list[bool]:
    """Of the patterns of one row (H, 72 + AFTER; -1: not there), in order: does the frame before and behind repeat an earlier one's?"""
    out = []
    part = np.concatenate([bits[:, :72], bits[:, 96: 192]], axis=1)
    for i, s in enumerate(part):
        silent = (s[:72] == fec.NULL_VOICE).mean() >= 0.9
        copy = False
        for k in range(i):
            both = (s >= 0) & (part[k] >= 0)
            copy |= bool(not silent and both.sum() >= 40 and (s == part[k])[both].mean() >= COPY_SHARE)
        out.append(copy)
    return out


def search(X, fs: float) -> tuple:
    """(Symbols, [words of each row], places a row, soft header bits (H, 660), hard bits about the patterns (H, 72 + AFTER))."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    soft, near, places = {}, {}, 0.0
    for kind, w in WORDS.items():
        h = fm_sync.find(b, 2.0 * w - 1, RHO_MIN[kind], 30, UNIT_HZ)
        places += h.places
        if not len(h):
            continue
        v = to_host(fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, len(w)))
        err = ((v > 0) != w).sum(axis=1)
        use = np.flatnonzero((err <= MAX_ERR[kind]) & ~np.isnan(v).any(axis=1))
        if not len(use):
            continue
        a = (h.row[use], h.sample[use], h.dc[use], h.unit[use])
        if kind == "header":
            soft = fm_sync.read(b, *a, len(w), fec.CODED)
        else:
            r = fm_sync.read(b, *a, -72, 72 + AFTER)
            near = to_host(xp_of(r).where(xp_of(r).isnan(r), -1, (r > 0).astype(np.int8))).astype(np.int8)
        for j, i in enumerate(use):
            q = float(h.sample[i]) / b.sps
            out[int(h.row[i])].append({"kind": kind, "k": j, "bit": q, "grid": q + (TO_PATTERN if kind == "header" else 0), "err": int(err[i]), "dc": float(h.dc[i]), "unit": float(h.unit[i]), "copy": False})
    for q in out:
        q.sort(key=lambda h: h["bit"])
        p = [h for h in q if h["kind"] == "pattern"]
        if p:
            for h, c in zip(p, _copies(near[[h["k"] for h in p]])):
                h["copy"] = c
    return b, out, places, soft if len(soft) else None, near if len(near) else None


class DstarVerifier(Verifier):
    """D-STAR: frame sync and resynchronisation patterns on one 420 ms grid, GMSK at 4800 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "D-STAR (DV, GMSK 4800 bit/s)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.18
    extra_try = True
    signature = (f"bit sync and 15-bit frame sync 111011001010000 (39 bits, <= {MAX_ERR['header']} wrong) or the 24-bit pattern 101010101011010001101000 (<= {MAX_ERR['pattern']} wrong) every "
                 "2016 bits, GMSK at 4800 bit/s")
    false_alarm = ("V(39, e) / 2^39 and V(24, e) / 2^24, the first word over every sample (8 a bit) for either, the others over the points of the first one's 2016-bit grid; patterns between repeated "
                   "frames count once")
    sources = ("JARL D-STAR technical requirements (STD 7.0) 2.1", "MMDVM DStarRX.cpp")
    evidence_form = "events"
    extent = Extent(STANDARD, 6e3, "emission designator 6K00F7W (GMSK at 4800 bit/s)", FRAMES, "header and voice frames of 420 ms", join_s=0.45)
    occupied_hz = OCCUPIED_HZ
    search_constants = ("samples",)
    rows_native = True
    row_bytes_factor = 12.0            # 5.8 measured, 20 rows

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
        b, found, places, soft, near = search(X, fs)
        return [self._result(fc, q, places, b, soft, near) for fc, q in zip(fcs, found)]

    def bound_events(self, events, search):
        e = [x for x in events if not x.stats.get("copy")] or list(events)[:1]
        return grid_bound([x.stats["grid"] for x in e], [x.log10_p for x in e], SUPER, GRID_TOL / 8 + 0.01, search["n"], search["samples"] / 8) if e else None

    def _result(self, fc, hits, places, b, soft, near):
        size = {"n": max(places, 1.0), "samples": float(b.f.shape[1])}
        if not hits:
            return self.result(None, evidence="no D-STAR frame sync or resynchronisation pattern", events=[], search=size, handoff={"_words": [], "_soft": None, "_near": None})
        end = b.f.shape[1] / b.fs
        ev = []
        for h in hits:
            t = (h["bit"] - 0.5) / BAUD
            n = 39 + fec.CODED if h["kind"] == "header" else SUPER
            nxt = min([(o["bit"] - 0.5) / BAUD for o in hits if o["bit"] > h["bit"] + 24] + [end])
            ev.append(span_event(max(t, 0.0), max(min(t + n / BAUD, nxt), t + 24 / BAUD), fc + h["dc"], OCCUPIED_HZ, h["kind"], log10_p=word_log10_p(h["kind"], h["err"]),
                                 stats={"grid": round(h["grid"], 3), "n_err": h["err"], "copy": h["copy"]}))
        pfa = self.bound_events(ev, size)
        g = on_grid([e.stats["grid"] for e in ev], SUPER, GRID_TOL / 8 + 0.01)
        n = {k: sum(hits[i]["kind"] == k for i in g) for k in WORDS}
        meas = {"carrier_offset_hz": round(float(np.median([hits[i]["dc"] for i in g]))), "headers": n["header"], "patterns": n["pattern"], "words": len(hits),
                "deviation_hz": round(float(np.median([hits[i]["unit"] for i in g]))), "word_errors": [hits[i]["err"] for i in g][:16]}
        if len(g) >= 2:
            d = ev[g[-1]].stats["grid"] - ev[g[0]].stats["grid"]
            if d:
                meas["bit_rate_hz"] = round(BAUD * round(d / SUPER) * SUPER / d, 1)
        return self.result(pfa, score=float(len(g)), evidence=(f"{n['header']} D-STAR frame syncs and {n['pattern']} resynchronisation patterns (bits wrong: {meas['word_errors'][:4]}) on one 420 ms "
                           f"grid, GMSK at 4800 bit/s, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_words": [(h, e) for h, e in zip(hits, ev)], "_soft": soft, "_near": near}, events=ev, search=size)


VERIFIER = DstarVerifier()
