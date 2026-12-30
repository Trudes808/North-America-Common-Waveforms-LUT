"""VHF omnidirectional range (VOR, 108 to 117.95 MHz), signature: a carrier whose amplitude carries a 9960 Hz subcarrier that is frequency-modulated at 30 Hz with a
deviation ratio of 16.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the measuring is nacw/core/dsp/navaid.py:

  carriers         the two strongest lines within 5 kHz of the channel, each divided by its own carrier
  vor_subcarrier   every block of 1/30 s against 288 templates exp(j R sin(2 pi 30 t + phase)) (96 phases, R = 15.3, 16, 16.7) at 9960 Hz +- 110 Hz
  _judge           the tests below

What is tested, and what does not have it
-----------------------------------------
  * THE SUBCARRIER'S OWN MODULATION (the bound). The share r of the energy within 750 Hz of 9960 Hz that one template explains. Noise there gives r > x with probability
    (1 - x)^(D - 1) in D = 1500 Hz x block dimensions (50 for 1/30 s, 30 for 20 ms), exactly. The first bound is that of the BEST block alone, times every template, frequency, block
    and line evaluated: a signal that repeats itself every 1/30 s would bring one chance match back in every block, so blocks are not multiplied. A tone at 9960 Hz, a comb,
    data or a sweep spreads over the templates: r stays below 0.3.
  * OR ALL BLOCKS TOGETHER, from 0.13 s on: in noise -(D - 1) ln(1 - r) of one template is exponential, so the sum over K blocks is a gamma variable, exactly; one template, one frequency and
    one 30 Hz (41 rates within 1 %) for all blocks, all of them counted. That needs independent blocks, so what the template leaves may not repeat from block to block (correlation over lags of 1 to 10
    blocks below 0.15: noise 0.02 to 0.1, noise repeated with a period that fits 30 Hz 0.8 and more), and either half of the window must hold a quarter of the sum. This reaches some 9 dB lower than a block.
    Two tests are made, so both bounds are doubled.
  * AMPLITUDE modulation of the carrier: both side bands, mirrored, in phase with the carrier (3 dB or more over quadrature), 8 to 60 % deep (nominal 30 %).
  * IT STAYS: half of the blocks or more hold it, at one phase of 30 Hz (within a tenth of a turn) and one subcarrier frequency.
  * ITS CHANNEL: an even tenth of a megahertz (x.x0, x.x5) below 112 MHz, any 50 kHz channel above; the odd tenths are localizers (`ils_localizer`).

The least a look must hold is 20 ms (0.6 of a period of the 30 Hz modulation, which is what tells this subcarrier from a tone): a stored look of 20 to 30 ms can verify a VOR. The
30 Hz amplitude modulation itself needs two periods (67 ms) and is reported from there on; the identification needs seconds (stage 3).

NOT returned: the phase between the two 30 Hz modulations. It is the bearing of the receiver from the station. Conventional and Doppler stations differ only in which of the
two turns with the bearing, which one receiver at rest cannot tell; both verify. A VOR carries no check, so VERIFIED is the ceiling. An avionics test set sends the same signal.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import navaid
from ...core.extent import STANDARD, STRETCH, Extent
from ...core.types import Level
from ..base import LOG10_2, VERIFY_MAX_LOG10_PFA, Verifier, log10_gamma_tail

WAVEFORM_ID = "vor"

CHANNELS_HZ = tuple(108.0e6 + 50e3 * k for k in range(200) if k >= 80 or (k // 2) % 2 == 0)      # AIM 1-1-3, 1-1-9: 40 below 112 MHz, 120 from there to 117.95 MHz
BAND_HZ = 20.9e3                    # 20K9A9W, 20K9A2A
REACH_HZ = 5e3
MAX_S = 1.0                         # of a longer cut the first second
SHARE_MIN = 0.3                     # of the best block
HOLD_MIN = 0.15                     # of a block that counts as holding it
HOLD_LOG10_P = -2.0
STAYS_MIN = 0.5
MIRROR_MIN_DB = 3.0
DEPTH_RANGE = (0.08, 0.60)
PHASE_TURNS, SUB_HZ = 0.1, 45.0
NAV_MIN_S = 2.0 / navaid.F_NAV
REPEAT_MAX, HALF_MIN = 0.15, 0.25   # the blocks together: what the template leaves does not repeat, and either half of the window has its part


def judge(s: navaid.Subcarrier, i: int) -> dict:
    """The figures of one carrier and, in `fails`, what speaks against a VOR."""
    k = int(s.r[i].argmax())
    turn = np.abs((s.phase[i] - s.phase[i][k] + 0.5) % 1.0 - 0.5)
    hold = (s.r[i] >= HOLD_MIN) & (s.log10_p[i] <= HOLD_LOG10_P) & (turn <= PHASE_TURNS) & (np.abs(s.f_sub[i] - s.f_sub[i][k]) <= SUB_HZ)
    m = {"share": float(s.r[i][k]), "log10_p": float(s.log10_p[i][k]), "subcarrier_hz": float(np.median(s.f_sub[i][hold])) if hold.any() else float(s.f_sub[i][k]),
         "deviation_ratio": float(np.mean(s.ratio[i][hold])) if hold.any() else float(s.ratio[i][k]), "subcarrier_depth": float(np.median(s.depth[i][hold])) if hold.any() else float(s.depth[i][k]),
         "mirror_db": float(np.median(s.mirror_db[i][hold])) if hold.any() else float(s.mirror_db[i][k]), "stays": float(hold.mean()), "blocks": int(s.r.shape[1])}
    f = []
    if m["share"] < SHARE_MIN:
        f.append(f"no subcarrier at 9960 Hz modulated at 30 Hz with a ratio of 16 ({100 * m['share']:.0f} % of the energy there)")
    if m["mirror_db"] < MIRROR_MIN_DB:
        f.append(f"its side bands do not mirror each other ({m['mirror_db']:.1f} dB in phase over quadrature)")
    if m["stays"] < STAYS_MIN:
        f.append(f"it does not stay ({100 * m['stays']:.0f} % of the blocks)")
    if not DEPTH_RANGE[0] <= m["subcarrier_depth"] <= DEPTH_RANGE[1]:
        f.append(f"{100 * m['subcarrier_depth']:.0f} % deep")
    m["fails"] = f
    return m


def search(X, fs: float) -> tuple:
    """(carriers, their figures block by block) of every row of X (B, N); None in place of the figures without a carrier."""
    c = navaid.carriers(X, fs, REACH_HZ, max_s=MAX_S)
    return c, navaid.vor_subcarrier(c) if len(c.row) else None


def judge_pool(p: dict, i: int) -> dict | None:
    """The same figures from all blocks together; None where the blocks are not independent, or the sum is one half's."""
    m = {"share": None, "log10_p": log10_gamma_tail(p["blocks"], float(p["sum"][i])), "subcarrier_hz": float(p["f_sub"][i]), "deviation_ratio": float(p["ratio"][i]), "subcarrier_depth": float(p["depth"][i]),
         "mirror_db": float(p["mirror_db"][i]), "blocks": int(p["blocks"]), "repeat": float(p["repeat"][i]), "fails": []}
    ok = m["repeat"] <= REPEAT_MAX and p["half"][i] >= HALF_MIN and m["mirror_db"] >= MIRROR_MIN_DB and DEPTH_RANGE[0] <= m["subcarrier_depth"] <= DEPTH_RANGE[1]
    return m if ok else None


class VorVerifier(Verifier):
    """The 9960 Hz subcarrier of a VOR on the 160 channels the plan gives them."""

    waveform_id = WAVEFORM_ID
    name = "VHF omnidirectional range (VOR)"
    bandwidth_hz = 32e3               # 9960 + 480 + 30 Hz on either side, 5 kHz off the channel
    oversample = 2.0
    centre_rule = "set:" + ",".join(f"{f:.0f}" for f in CHANNELS_HZ) + ":37.5e3"      # (a box over a neighbour's edge is asked for both)
    min_snr_db = 0.0
    min_duration_s = 0.02
    ceiling = Level.VERIFIED
    signature = "carrier amplitude-modulated by a 9960 Hz subcarrier that is itself frequency-modulated at 30 Hz with a deviation ratio of 16, both side bands mirrored, held from block to block"
    false_alarm = ("the better of two, each doubled. One block: (1 - r)^(D - 1): the chance that one template holds the share r of white noise in D = 1500 Hz x block dimensions, for the best block alone, times templates x frequencies "
                   "(about 5,000 a block) x blocks x lines. All blocks: the gamma tail of the sum of -(D - 1) ln(1 - r), times templates x frequencies x 41 rates of the 30 Hz (about 200,000) x lines, only where what the "
                   "template leaves does not repeat from block to block; mirrored side bands, depth and staying are conditions")
    sources = ("14 CFR 171.7 (VOR: Annex 10 Vol I 3.3)", "ITU-R SM.1009-1, SM.1140 (30 Hz, 9960 Hz)", "FAA report, DTIC ADA087311 (480 Hz, index 16, 30 % each)", "FAA Order 6050.32B app. 6 (20K9A9W, 20K9A2A)",
               "AIM 1-1-3, 1-1-9 (channels)")
    evidence_form = "window"
    extent = Extent(STANDARD, BAND_HZ, "emission designator 20K9A9W / 20K9A2A (FAA Order 6050.32B app. 6)", STRETCH, "a station is on all the time")
    occupied_hz = BAND_HZ
    rows_native = True
    row_bytes_factor = 24.0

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
        nav = navaid.tone_depth(c, navaid.F_NAV) if c.seconds >= NAV_MIN_S else None
        per = [[] for _ in fcs]
        for i, b in enumerate(c.row):
            m, p = judge(s, i), judge_pool(s.pooled, i) if s.pooled else None
            m["log10_n"] = math.log10(s.tried * m["blocks"])
            if p is not None:
                p["log10_n"] = math.log10(s.pooled["tried"])
                p["share"], p["stays"] = m["share"], m["stays"]
                if p["log10_p"] + p["log10_n"] < (0.0 if m["fails"] else m["log10_p"] + m["log10_n"]) and (m["fails"] or m["log10_p"] + m["log10_n"] > 2 * VERIFY_MAX_LOG10_PFA):
                    m = p                      # (a block that says it alone is left to say it)
            per[int(b)].append((m, float(c.f0[i]), float(c.line_db[i]), None if nav is None else float(nav[i])))
        return [self._result(fc, q, s, c.seconds) for fc, q in zip(fcs, per)]

    def _result(self, fc, found, s, dur):
        if not found:
            return self.result(None, evidence="no carrier", search={"window_s": dur})
        m, f, db, nav = min(found, key=lambda q: (len(q[0]["fails"]) > 0, q[0]["log10_p"] + q[0]["log10_n"]))
        together = "repeat" in m
        n = m["log10_n"] + math.log10(len(found)) + LOG10_2
        pfa = min(0.0, m["log10_p"] + n) if not m["fails"] else None
        meas = {"channel_mhz": round(fc / 1e6, 3), "carrier_offset_hz": round(f), "line_db": round(db, 1), "seconds": round(dur, 3), "subcarrier_share": round(m["share"], 3),
                "subcarrier_hz": round(m["subcarrier_hz"]), "deviation_ratio": round(m["deviation_ratio"], 1), "subcarrier_depth": round(m["subcarrier_depth"], 3),
                "mirror_db": round(m["mirror_db"], 1), "stays": round(m["stays"], 2), "blocks": m["blocks"], "together": together}
        if nav is not None:
            meas["nav_30hz_depth"] = round(nav, 3)
        text = (f"carrier {f:+.0f} Hz from {fc / 1e6:.2f} MHz: {'all blocks together, ' if together else ''}{100 * m['share']:.0f} % of the energy about 9960 Hz in the best block is a subcarrier at {m['subcarrier_hz']:.0f} Hz swung {m['deviation_ratio']:.1f} x 30 Hz, "
                f"{100 * m['subcarrier_depth']:.0f} % deep, in {100 * m['stays']:.0f} % of {m['blocks']} blocks" + (f"; 30 Hz {100 * nav:.0f} % deep" if nav is not None else ""))
        ev = [self.window_event(fc + f, 0.0, dur, log10_p=pfa)]
        search = {"n": 10.0 ** n, "window_s": dur}
        if m["fails"]:
            return self.result(None, evidence="no VOR: " + "; ".join(m["fails"]) + f" ({text})", measurements=meas, events=ev, search=search)
        return self.result(pfa, score=-pfa, evidence=text + f", log10 Pfa {pfa:.1f}; a VOR carries no check", measurements=meas, handoff={"carrier_offset_hz": f}, events=ev, search=search)


VERIFIER = VorVerifier()
