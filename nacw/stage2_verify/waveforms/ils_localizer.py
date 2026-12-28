"""ILS localizer (108.10 to 111.95 MHz), signature: a carrier amplitude-modulated by two tones at 90 and 150 Hz, locked to each other, that hold nearly all of the modulation
below 250 Hz.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the measuring is nacw/core/dsp/navaid.py:

  carriers          the two strongest lines within 9 kHz of the channel (a two-frequency localizer has two, 5 to 14 kHz apart: Annex 10 Vol I 3.1.3.2.1), each divided by its own carrier
  localizer_tones   every block of 0.2 s: the least-squares pair at 90 and 150 Hz, both scaled together by -2.5 to +2.5 % (3.1.3.5.3 a: the tolerance; 3.1.3.5.3.3: the lock)
  _judge            the tests below

What is tested, and what does not have it
-----------------------------------------
  * THE PAIR (the bound). r is the share of the in-phase energy between 40 and 250 Hz in the two tones. White noise gives r > x with probability (1 - x)^b (1 + b x), b = (D - 4) / 2, in the
    D = 80 or so dimensions of a block, exactly. The bound is the BEST block's alone (what repeats every 0.2 s repeats its chance match), times scales, blocks and lines. r >= 0.6.
    Noise that repeats every 1/30 s has only seven lines there, two of them the pair's: the pair is four of its 28 dimensions, its share of the energy on those lines exceeds x with
    probability (1 - x)^12 (1 + 12 x), and the bound is never better than that.
  * BOTH TONES: each 5 % deep or more, together 15 to 80 % (3.1.3.5.3.6.1: 30 to 60 % within coverage), and each deeper than any other line at 45 to 245 Hz. Mains hum is at 60, 120 and 180 Hz: orthogonal
    to both tones over 0.2 s. A voice's pitch gives one of the two at most, with its double.
  * AMPLITUDE modulation: 6 dB or more in phase over quadrature (hum on an oscillator is frequency modulation).
  * IT STAYS: half of the blocks or more hold it.
  * ITS CHANNEL: one of the 40 on odd tenths of a megahertz from 108.10 to 111.95 MHz (AIM 1-1-9).

90, 120 and 150 Hz can only be told apart over several periods: the least a look must hold is 0.2 s. A stored look of 20 to 30 ms CANNOT verify a localizer; it stays with stage 1's candidate.

NOT returned: the difference of the two depths (DDM), which says on which side of the approach the receiver stands. Localizer-type directional aids (LDA, SDF) send the same signal. No check:
VERIFIED is the ceiling. Missed: a receiver so far off the course that one tone is under 5 %.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import navaid
from ...core.extent import MEASURED, STRETCH, Extent
from ...core.types import Level
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "ils_localizer"

CHANNELS_HZ = tuple(108.0e6 + 50e3 * k for k in range(80) if (k // 2) % 2 == 1)      # AIM TBL 1-1-9
HALF_HZ = 1.02e3                    # 2K04A2A: the identification's side bands
REACH_HZ = 9e3
MAX_S = 1.0
SHARE_MIN = 0.6
STAYS_MIN = 0.5
MIRROR_MIN_DB = 6.0
TONE_MIN = 0.05
SUM_RANGE = (0.15, 0.80)


def judge(s: navaid.Tones, i: int) -> dict:
    """The figures of one carrier and, in `fails`, what speaks against a localizer."""
    k = int(s.r[i].argmax())
    weak, both = np.minimum(s.d90[i], s.d150[i]), s.d90[i] + s.d150[i]
    hold = (s.r[i] >= SHARE_MIN) & (weak >= TONE_MIN) & (weak > s.other[i]) & (both >= SUM_RANGE[0]) & (both <= SUM_RANGE[1]) & (s.mirror_db[i] >= MIRROR_MIN_DB)
    m = {"share": float(s.r[i][k]), "log10_p": float(s.log10_p[i][k]), "scale": float(np.median(s.scale[i][hold])) if hold.any() else float(s.scale[i][k]), "depth_sum": float(both[k]), "weaker": float(weak[k]),
         "other": float(s.other[i][k]), "mirror_db": float(s.mirror_db[i][k]), "stays": float(hold.mean()), "blocks": int(s.r.shape[1])}
    f = []
    if m["share"] < SHARE_MIN:
        f.append(f"90 and 150 Hz hold {100 * m['share']:.0f} % of the modulation below 250 Hz")
    if m["weaker"] < TONE_MIN:
        f.append(f"the weaker of the two tones is {100 * m['weaker']:.1f} % deep")
    if m["weaker"] <= m["other"]:
        f.append("another line is deeper than one of the two")
    if not SUM_RANGE[0] <= m["depth_sum"] <= SUM_RANGE[1]:
        f.append(f"{100 * m['depth_sum']:.0f} % deep together")
    if m["mirror_db"] < MIRROR_MIN_DB:
        f.append(f"side bands do not mirror each other ({m['mirror_db']:.1f} dB in phase over quadrature)")
    if m["stays"] < STAYS_MIN:
        f.append(f"it does not stay ({100 * m['stays']:.0f} % of the blocks)")
    m["fails"] = f
    return m


def search(X, fs: float) -> tuple:
    """(carriers, their figures block by block) of every row of X (B, N); None in place of the figures without a carrier."""
    c = navaid.carriers(X, fs, REACH_HZ, max_s=MAX_S)
    return c, navaid.localizer_tones(c) if len(c.row) else None


class IlsLocalizerVerifier(Verifier):
    """The 90 / 150 Hz pair on the 40 localizer channels."""

    waveform_id = WAVEFORM_ID
    name = "ILS localizer"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "set:" + ",".join(f"{f:.0f}" for f in CHANNELS_HZ) + ":37.5e3"
    min_snr_db = 0.0
    min_duration_s = 0.2
    ceiling = Level.VERIFIED
    signature = "carrier amplitude-modulated in phase by two tones at 90 and 150 Hz, locked to each other, that hold 60 % or more of the modulation between 40 and 250 Hz, block after block"
    false_alarm = ("(1 - r)^b (1 + b r), b = (D - 4) / 2: the chance that two tones hold the share r of white noise in the D dimensions of a 0.2 s block, or the like share of noise that repeats every 1/30 s "
                   "(four of 28 dimensions) if that is larger, for the best block alone, times 11 frequency scales x "
                   "blocks x lines; both tones present and deeper than any other line, their depth, mirrored side bands and staying are conditions")
    sources = ("ICAO Annex 10 Vol I 3.1.3.2.1, 3.1.3.5.1 to 3.1.3.5.3.6.1, 3.1.3.9 (localizer)", "14 CFR 171.47", "ITU-R SM.1009-1, SM.1140", "FAA Order 6050.32B app. 6 (2K04A2A, 8K00A9W)", "AIM 1-1-9 (channels)")
    evidence_form = "window"
    extent = Extent(MEASURED, 0.0, "each carrier found with the pair on it +- 1.02 kHz (2K04A2A); both carriers of a two-frequency localizer (8K00A9W)", STRETCH, "a localizer is on all the time")
    occupied_hz = 2 * HALF_HZ
    rows_native = True
    row_bytes_factor = 16.0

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
        c, s = search(X, fs)
        if s is None:
            return [self.result(None, evidence="no carrier", search={"window_s": c.seconds}) for _ in fcs]
        per = [[] for _ in fcs]
        for i, b in enumerate(c.row):
            per[int(b)].append((judge(s, i), float(c.f0[i]), float(c.line_db[i])))
        return [self._result(fc, q, s, c.seconds) for fc, q in zip(fcs, per)]

    def _result(self, fc, found, s, dur):
        if not found:
            return self.result(None, evidence="no carrier", search={"window_s": dur})
        m, f, db = min(found, key=lambda q: (len(q[0]["fails"]) > 0, q[0]["log10_p"]))
        n = s.tried * m["blocks"] * len(found)
        pfa = min(0.0, m["log10_p"] + math.log10(n)) if not m["fails"] else None
        on = [g for q, g, _ in found if not q["fails"] and q["log10_p"] + math.log10(n) <= VERIFY_MAX_LOG10_PFA] or [f]
        meas = {"channel_mhz": round(fc / 1e6, 3), "carrier_offset_hz": round(f), "line_db": round(db, 1), "seconds": round(dur, 3), "pair_share": round(m["share"], 3), "tone_scale": round(m["scale"], 3),
                "depth_sum": round(m["depth_sum"], 3), "mirror_db": round(m["mirror_db"], 1), "stays": round(m["stays"], 2), "blocks": m["blocks"], "carriers": len(on)}
        text = (f"carrier {f:+.0f} Hz from {fc / 1e6:.2f} MHz: 90 and 150 Hz (x {m['scale']:.3f}) hold {100 * m['share']:.0f} % of the modulation below 250 Hz, together {100 * m['depth_sum']:.0f} % deep, "
                f"in {100 * m['stays']:.0f} % of {m['blocks']} blocks")
        e = self.window_event(fc + f, 0.0, dur, log10_p=pfa)
        e.f_lo, e.f_hi = fc + min(on) - HALF_HZ, fc + max(on) + HALF_HZ
        search = {"n": n, "window_s": dur}
        if m["fails"]:
            return self.result(None, evidence="no localizer: " + "; ".join(m["fails"]) + f" ({text})", measurements=meas, events=[e], search=search)
        return self.result(pfa, score=-pfa, evidence=text + (", on both carriers of a two-frequency localizer" if len(on) > 1 else "") + f", log10 Pfa {pfa:.1f}; a localizer carries no check",
                           measurements=meas, handoff={"carrier_offset_hz": f}, events=[e], search=search)


VERIFIER = IlsLocalizerVerifier()
