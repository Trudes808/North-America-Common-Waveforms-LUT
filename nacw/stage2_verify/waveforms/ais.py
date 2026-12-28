"""AIS (ITU-R M.1371), signature: the training sequence with its flag in 9600 bit/s GMSK, and a second flag exactly where the message type it announces ends.

  search      the discriminator behind a one-bit mean (nacw.core.dsp.fm_sync); the 32 line bits of training and flag (0011 0011 ... after NRZI) fitted at every sample, with the
              burst's own carrier offset and deviation (a peak deviation of 1500 to 3400 Hz)
  frame       the bits behind the flag, NRZI undone, up to the next flag, bit stuffing removed (nacw.core.dsp.hdlc); the first six bits are the message type
  signature   at most MAX_ERR of the 31 bits that NRZI leaves of training and flag wrong, and a length that the type has

False alarm. V(31, e) / 2^31 for the word; for the length the number of octet lengths the type may have x 2^-8 (a flag where one of them ends), at most 1. N = samples searched, twice (the training may begin with a 0 or a 1), tier e charged
MAX_ERR + 1; Poisson form over bursts. A clean position report among the 154,000 places of a second: 10^-6.1. A burst without a second flag, or
with a length of another type, is reported and counts nothing: the training is a tone of 2400 Hz, which voiced speech and other periodic audio make as well (six "words" in one second of
FM voice, wave 3E).
Not in the number: the slot grid (bursts start a multiple of 26.67 ms apart) is measured and reported.

Sources: ITU-R M.1371-5 annex 2 (3.2.2 training and flags, 3.2.1 NRZI, 2.5 GMSK), annex 8 table 46 ff (lengths); AIS-catcher.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync, hdlc
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_ball

WAVEFORM_ID = "ais"

BAUD, HALF_HZ = 9600.0, 6.0e3
FLAG = [0, 1, 1, 1, 1, 1, 1, 0]
WORDS = np.array([[0, 1] * 12 + FLAG, [1, 0] * 12 + FLAG], dtype=np.uint8)       # data bits before NRZI; the training may begin with either
LINES = np.cumprod(np.where(WORDS == 1, 1, -1), axis=1)                           # the line level: a 0 changes it
RHO_MIN = 0.75
UNIT_HZ = (1100.0, 3400.0)
MAX_ERR = 2
SLOT_S = 256 / 9600
MAX_BITS = 1300                                                                    # five slots
OCCUPIED_HZ = 16e3
OCTETS = {**{t: range(21, 22) for t in (1, 2, 3, 4, 9, 11, 18, 22)}, 5: range(53, 54), 6: range(11, 127), 7: range(9, 22, 4), 8: range(7, 127), 10: range(9, 10), 12: range(9, 127),
          13: range(9, 22, 4), 14: range(5, 127), 15: (11, 14, 20), 16: (12, 18), 17: range(10, 103), 19: range(39, 40), 20: range(9, 21), 21: range(34, 46), 23: range(20, 21),
          24: (20, 21), 25: range(5, 22), 26: range(8, 134), 27: range(12, 13)}
# octets of each message type, check not included


def word_log10_p(e: int) -> float:
    return log10_ball(31, e) - 31 * LOG10_2 + math.log10(MAX_ERR + 1)


def length_log10_p(kind: int, n: int) -> float:
    """log10 of the chance that a flag ends a message of this type at a length it may have; 0 when this one does not."""
    a = OCTETS.get(kind, ())
    return min(0.0, math.log10(len(a)) - 8 * LOG10_2) if n in a else 0.0


def search(X, fs: float) -> tuple:
    """([bursts of each row], places a row). A burst: {t0, t1, dc, unit, err, kind, n (octets with the check), closed, ok}."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ)
    hs = [fm_sync.find(b, w, RHO_MIN, 40, UNIT_HZ, sign=0) for w in LINES]
    which = np.repeat([0, 1], [len(h) for h in hs])
    h = fm_sync.Hits(*(np.concatenate([getattr(x, k) for x in hs]) for k in ("row", "sample", "unit", "dc", "rho")), 2 * hs[0].places)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    if not len(h):
        return out, h.places
    v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, 32 + MAX_BITS)
    xp = xp_of(v)
    n = to_host((~xp.isnan(v)).sum(axis=1)).astype(np.int64)
    s = v > 0
    bits = (s[:, 1:] == s[:, :-1]).astype(xp.uint8)                               # bit j of the word, j >= 1, is column j - 1
    err = to_host((bits[:, : 31] != xp.asarray(WORDS[which][:, 1:])).sum(axis=1))
    use, last = [], {}
    for i in np.lexsort((h.sample, -np.round(h.rho, 5), err)):                    # one word per place, the better of the two
        got = last.setdefault(int(h.row[i]), [])
        if err[i] <= MAX_ERR and all(abs(h.sample[i] - o) > 40 * b.sps for o in got):
            got.append(int(h.sample[i]))
            use.append(int(i))
    if not use:
        return out, h.places
    use = np.array(sorted(use, key=lambda i: (h.row[i], h.sample[i])))
    f = hdlc.frames(bits[xp.asarray(use)][:, 23:], np.maximum(n[use] - 24, 0), 7, 160)      # from the flag on
    at = {int(r): i for i, r in reversed(list(enumerate(f.row))) if f.start[i] == 8}
    for r, i in enumerate(use):
        t = float(h.sample[i]) / b.fs
        q = {"t0": t - 0.5 / BAUD, "t1": t + 32 / BAUD, "dc": float(h.dc[i]), "unit": abs(float(h.unit[i])), "err": int(err[i]), "kind": None, "n": 0, "closed": False, "ok": False}
        k = at.get(r)
        if k is not None:
            q.update(kind=int(f.octets[k, 0]) >> 2, n=int(f.n_bytes[k]), closed=True, ok=bool(f.fcs_ok[k]),
                     t1=t + (23 + float(f.end[k]) + 8.5) / BAUD)
        out[int(h.row[i])].append(q)
    return out, h.places


class AisVerifier(Verifier):
    """AIS bursts: training sequence and flag in GMSK at 9600 bit/s, closed at the length of the message type."""

    waveform_id = WAVEFORM_ID
    name = "AIS (ITU-R M.1371)"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "set:161.975e6,162.025e6,156.775e6,156.825e6:12.6e3"
    min_snr_db = 0.0
    min_duration_s = 0.03
    signature = (f"24 bits of training and the flag (at most {MAX_ERR} of 31 bits wrong) in 9600 bit/s NRZI GMSK of 1.5 to 3.4 kHz deviation, a second flag at a length the message type "
                 "has")
    false_alarm = ("V(31, e) / 2^31 x (octet lengths of the type) / 256, over every sample (8 a bit) of the record, for both trainings; Poisson form over bursts; a burst without a fitting second flag "
                   "does not count")
    sources = ("ITU-R M.1371-5 annexes 2 and 8", "AIS-catcher")
    evidence_form = "events"
    extent = Extent(STANDARD, 10e3, "GMSK at 9600 bit/s, BT 0.4 (ITU-R M.1371-5 annex 2): 99 % of the power",
                    BURST, "training sequence to end flag (M.1371-5 annex 2); the ramps, 8 bits at each end, are outside")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 20.0            # 10.6 measured, 20 rows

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
        return [self._result(fc, q, places) for fc, q in zip(fcs, found)]

    def _result(self, fc, hits, places):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no AIS training sequence with its flag", events=[], search=size, handoff={"_bursts": []})
        ev = [span_event(max(h["t0"], 0.0), h["t1"], fc + h["dc"], OCCUPIED_HZ, "burst", log10_p=word_log10_p(h["err"]) + (length_log10_p(h["kind"], h["n"] - 2) if h["closed"] else 0.0),
                         stats={"n_err": h["err"], "type": h["kind"], "fits": h["closed"] and length_log10_p(h["kind"], h["n"] - 2) < 0}) for h in hits]
        pfa = self.bound_events(ev, size)
        fit = [h for h in hits if h["closed"] and length_log10_p(h["kind"], h["n"] - 2) < 0]
        t = np.array([h["t0"] for h in fit])
        off = np.abs(((t - t[0]) / SLOT_S + 0.5) % 1.0 - 0.5) * SLOT_S if len(t) else t
        meas = {"channel_mhz": round(fc / 1e6, 3), "bursts": len(hits), "of_a_type_s_length": len(fit), "carrier_offset_hz": round(float(np.median([h["dc"] for h in hits]))),
                "deviation_hz": round(float(np.median([h["unit"] for h in hits]))), "word_errors": [h["err"] for h in hits][:16], "on_slot_grid": int((off <= 5e-4).sum())}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} AIS bursts (training and flag, bits wrong of 31: {meas['word_errors'][:4]}), {len(fit)} closed at a length of their "
                           f"message type, deviation {meas['deviation_hz']} Hz, {size['n']:.0f} places" + (f", log10 Pfa {pfa:.1f}" if pfa is not None else "")), measurements=meas,
                           handoff={"_bursts": [(h, e.log10_p) for h, e in zip(hits, ev)]}, events=ev, search=size)

    def bound_events(self, events, search):
        """The Poisson form over the k least likely of the bursts of a type's length, the best k charged with their number."""
        ps = sorted(e.log10_p for e in events if e.stats.get("fits"))
        if not ps:
            return None
        ln = math.log10(max(search["n"], 1.0))
        c = np.cumsum(ps) + ln * np.arange(1, len(ps) + 1) - np.array([math.lgamma(k + 1) for k in range(1, len(ps) + 1)]) / math.log(10)
        return min(0.0, float(c.min()) + math.log10(len(ps)))


VERIFIER = AisVerifier()
