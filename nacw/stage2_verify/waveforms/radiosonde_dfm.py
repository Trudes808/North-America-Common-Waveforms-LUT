"""Graw DFM radiosonde (400.15 to 406 MHz), signature: the 16-bit sync of a frame in Manchester code at 2500 chips/s, two opposite chips for every bit behind it, and codewords that are codewords.

  search      the discriminator behind a one-chip mean (nacw.core.dsp.fm_sync); the 32 chips of the sync fitted at every sample, either polarity, at most MAX_ERR wrong
  frame       the 264 bits behind it where the record holds them: pairs of equal chips (at most a fifth of those seen), Hamming (8, 4) codewords (nacw/core/fec/dfm.py)

False alarm, the weaker of two bounds over the frames, Poisson form:
  random chips                 V(32, e) / 2^32, the tier charged, x V(n, f) / 2^n for f violations in n pairs; N = samples searched x 2 polarities
  another Manchester FSK       its chips are opposite for free: V(16, e) / 2^16, the tier charged, x the chance of its codewords; N = the places a bit can begin
A sync alone therefore verifies nothing against another Manchester sender: a whole frame does (224 ms), or three syncs. A look of 20 to 30 ms never does.
Sources: Graw DFM-17 data sheet (GFSK, below 12 kHz, 20 kHz steps); frame: nacw/core/fec/dfm.py. The deviation is not published: 0.8 to 4.5 kHz is accepted.
Received: a public recording of a DFM-09 (60 s) has 267 of 267 whole frames right, one behind the other without a gap.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.events import span_event
from ...core.extent import FRAMES, NOT_STATED, Extent
from ...core.fec import dfm as fr
from ..base import LOG10_2, Verifier, log10_ball, poisson_bound

WAVEFORM_ID = "radiosonde_dfm"

BAUD, HALF_HZ = fr.BAUD, 4.5e3
CHIPS, MAX_ERR = 32, 3
SYNC = np.array([c for j in range(15, -1, -1) for c in ((0, 1) if fr.SYNC >> j & 1 else (1, 0))], dtype=np.uint8)
RHO_MIN = 0.6
UNIT_HZ = (800.0, 4500.0)
OCCUPIED_HZ = 12e3
FRAME_S = 2 * fr.BITS / BAUD


def _tail(n: int, e: int) -> float:
    return log10_ball(n, e) - n * LOG10_2


def random_log10_p(e: int, pairs: int, bad: int) -> float:
    return _tail(CHIPS, e) + math.log10(MAX_ERR + 1) + (min(0.0, _tail(pairs, bad)) if pairs else 0.0)


def manchester_log10_p(e: int, code_log2: float) -> float:
    return _tail(16, e) + math.log10(MAX_ERR + 1) + code_log2 * LOG10_2


def search(X, fs: float) -> tuple:
    """([frames of each row], places a row). A frame: {t0 (s, first chip), dc, unit, err, pairs, bad, whole, code: (fixed, failed, values) or None}."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ)
    h = fm_sync.find(b, 2.0 * SYNC - 1.0, RHO_MIN, CHIPS, UNIT_HZ, sign=0)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    if not len(h):
        return out, 2 * h.places
    v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, 2 * fr.BITS)
    err = to_host(((v[:, :CHIPS] > 0) != xp_of(v).asarray(SYNC > 0)).sum(axis=1))
    keep = np.flatnonzero(err <= MAX_ERR)
    if not len(keep):
        return out, 2 * h.places
    v = to_host(v[xp_of(v).asarray(keep)])
    for i, s in zip(keep, v):
        n = int(np.isfinite(s).sum()) // 2
        a, c = s[: 2 * n: 2], s[1: 2 * n: 2]
        bad = int(((a[16:] > 0) == (c[16:] > 0)).sum())
        whole = n == fr.BITS
        if bad > max(1, (n - 16) // 5):
            continue
        out[int(h.row[i])].append({"t0": (float(h.sample[i]) / b.sps - 0.5) / BAUD, "dc": float(h.dc[i]), "unit": float(h.unit[i]), "err": int(err[i]), "pairs": n - 16, "bad": bad, "whole": whole,
                                   "code": fr.check(c > a) if whole else None, "same": hash(fr.values(c > a)) if whole else None})
    return [_apart(q) for q in out], 2 * h.places


def _apart(hits: list[dict]) -> list[dict]:
    """The hits without those inside a frame whose codewords are codewords: among 264 bits the sync comes up again with one bit wrong once in fifteen frames."""
    sure = [h for h in hits if h["code"] and fr.log2_p(*h["code"]) < 0]
    kept = [h for h in hits if h in sure or all(abs(h["t0"] - s["t0"]) > 0.95 * FRAME_S for s in sure)]
    return sorted(kept, key=lambda h: h["t0"])


class DfmVerifier(Verifier):
    """DFM frames: sync, Manchester code, codewords."""

    waveform_id = WAVEFORM_ID
    name = "Graw DFM radiosonde"
    bandwidth_hz = 20e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.05
    signature = (f"the 32 chips of the DFM sync (at most {MAX_ERR} wrong) in 2-FSK at 2500 chips/s, opposite chips in every pair behind it (at most a fifth not), Hamming (8, 4) codewords in the frame")
    false_alarm = ("the weaker of V(32, e) / 2^32 x V(n, f) / 2^n for random chips and V(16, e) / 2^16 x the chance of the codewords for another Manchester sender, over every sample (8 a chip) or place of "
                   "a bit, both polarities; Poisson form over frames")
    sources = ("Graw DFM-17 data sheet (GFSK, below 12 kHz)", "sondedump and rs1729/RS (two descriptions of the frame: constants compared, no code)")
    evidence_form = "events"
    extent = Extent(NOT_STATED, 0.0, "the maker gives an upper limit (12 kHz) and no deviation", FRAMES, "frames follow one another without a gap: from the first found to the last (280 bits each)", join_s=0.5)
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 16.0            # estimated from AIS (10.6 measured); to be measured on a device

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
        found, places = search(X, fs)
        return [self._result(fc, q, places, X.shape[1] / fs) for fc, q in zip(fcs, found)]

    def _result(self, fc, hits, places, seconds):
        size = {"n": max(places, 1.0)}
        ev = []
        for h in hits:
            lp = fr.log2_p(*h["code"]) if h["code"] else 0.0
            ev.append(span_event(max(h["t0"], 0.0), min(h["t0"] + FRAME_S, seconds), fc + h["dc"], OCCUPIED_HZ, "frame", log10_p=random_log10_p(h["err"], h["pairs"], h["bad"]),
                                 stats={"n_err": h["err"], "code_log2": round(lp, 2)}))
        pfa = self.bound_events(ev, size) if ev else None
        if not hits:
            return self.result(None, evidence="no DFM sync in Manchester code", events=[], search=size, handoff={"_frames": []})
        on = sum(bool(h["code"]) and h["code"][1] == 0 for h in hits)
        meas = {"frames": len(hits), "whole": sum(h["whole"] for h in hits), "of_codewords": on, "carrier_offset_hz": round(float(np.median([h["dc"] for h in hits]))),
                "deviation_hz": round(float(np.median([abs(h["unit"]) for h in hits]))), "mirrored": bool(np.median([h["unit"] for h in hits]) < 0), "sync_errors": [h["err"] for h in hits][:16],
                "pairs": sum(h["pairs"] for h in hits), "equal_pairs": sum(h["bad"] for h in hits)}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} DFM syncs (chips wrong of 32: {meas['sync_errors'][:4]}), {meas['equal_pairs']} of {meas['pairs']} pairs of chips not Manchester, "
                           f"{on} of {meas['whole']} whole frames of codewords, deviation {meas['deviation_hz']} Hz, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_frames": list(zip(hits, ev))}, events=ev, search=size)

    def bound_events(self, events, search):
        if not events:
            return None
        n = max(float(search["n"]), 1.0)
        a = sorted(e.log10_p for e in events)
        b = sorted(manchester_log10_p(e.stats["n_err"], e.stats["code_log2"]) for e in events)
        best = lambda ps, m: min(poisson_bound(ps[:k], m) for k in range(1, len(ps) + 1)) + math.log10(len(ps))      # noqa: E731
        return min(0.0, max(best(a, n), best(b, n / 16)))


VERIFIER = DfmVerifier()
