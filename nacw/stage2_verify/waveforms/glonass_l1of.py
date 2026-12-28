"""GLONASS L1 standard-precision signal (L1OF), signature: its one 511-chip code on carriers of the 562.5 kHz raster, found by correlation under the noise at 1598.0625 to 1605.375 MHz.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the arithmetic is nacw/core/dsp/glonass_code.py over the acquisition of ca_code.py. Source: GLONASS Interface Control Document,
L1 / L2, edition 5.1 (2008), 3.3.1.1 (carriers), 3.3.1.6 (-161 dBW and up), 3.3.2.1 (code), 3.3.2.2 (elements of 10 ms).

What is searched: every channel whose main lobe the band holds (14 at most), 5 ms coherent (an element is 10 ms: every other block at least holds no edge), Doppler +-SPAN_HZ in bins 100 Hz apart,
2048 code phases; over 0.1 s, and over 0.3 s when nothing is found there.

The bound. A cell's tail (ca_code.acquire: exact for noise of any spectrum, for lines, and for what repeats) times every cell of every look. The code's own side: at another Doppler or on another
channel it stands 27 dB down (1 / sqrt(511)), so a channel NEAR_FAR_DB under another one whose carrier is a whole number of kHz away is not listed.

What it cannot tell: a repeater, a signal generator or a recording played back sends the same code; two satellites on opposite sides of the Earth share a channel. No check is read here:
verified at most. A box of the detector there is something else, unless the codes hold BOX_SHARE of the band's power (gps_l1_ca has the same rule); the pipeline looks without a box (emitters.BURIED)."""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import ca_code as ca
from ...core.dsp import glonass_code as gl
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "glonass_l1of"
SPAN_HZ = 10e3
BLOCK_MS = 5
LOOKS_MS = (100, 300)                 # `search` takes any: 1 s should gain some 2.5 dB on 0.3 s for three times the work
NEAR_FAR_DB = 20.0
BOX_SHARE = 0.25


def search(iq, fs: float, fc: float, looks_ms=LOOKS_MS) -> dict:
    """{found: [satellite], channels searched, cells, ms, best: the smallest bound with the cells paid for}. A satellite: channel, log10_pfa, doppler_hz, phase, cn0_dbhz, share."""
    have = int(len(iq) / fs * 1e3 / BLOCK_MS) * BLOCK_MS
    chans = gl.held(fs, fc)
    cells, best, found, ms = 0, 0.0, [], 0
    for want in looks_ms if chans else ():
        if min(want, have) < 1.5 * ms or min(want, have) < 20:
            continue
        ms = min(want, have)
        looks = []
        for k in chans:
            x, rate = gl.cutter(k, fc)(iq, fs, ms)
            a = ca.acquire(x, rate, (0,), BLOCK_MS, SPAN_HZ, gl.FAMILY)
            looks.append((k, a, ca.power_share(x, rate, 0, float(a.doppler_hz[0]), float(a.phase[0]), gl.FAMILY)))
            cells += a.cells
        pay = math.log10(cells)
        for k, a, share in looks:
            lp = float(a.log10_p[0]) + pay
            best = min(best, lp)
            if lp <= VERIFY_MAX_LOG10_PFA:
                cn0 = 10 * math.log10(max(float(a.ratio[0]), 1e-9) / (BLOCK_MS * 1e-3))
                if share > 0.02:                                # far above the noise the levelled statistic saturates
                    cn0 = max(cn0, 10 * math.log10(share / max(1.0 - share, 0.01) * ca.RATE))
                found.append({"channel": k, "log10_pfa": lp, "doppler_hz": float(a.doppler_hz[0]), "phase": float(a.phase[0]), "cn0_dbhz": cn0, "share": share})
        if found:
            break
    found.sort(key=lambda s: -s["cn0_dbhz"])
    kept: list = []
    for s in found:
        f = s["channel"] * gl.STEP_HZ + s["doppler_hz"]
        if not any(q["cn0_dbhz"] - s["cn0_dbhz"] >= NEAR_FAR_DB and abs((q["channel"] * gl.STEP_HZ + q["doppler_hz"] - f + 500) % 1000 - 500) <= 300 for q in kept):
            kept.append(s)
    return {"found": kept, "channels": chans, "cells": cells, "ms": ms, "best": best}


class GlonassL1ofVerifier(Verifier):
    """The 511-chip code on the GLONASS L1 raster, by acquisition."""

    waveform_id = WAVEFORM_ID
    name = "GLONASS L1OF"
    bandwidth_hz = 8.3345e6                    # 13 steps and one main lobe
    oversample = 1.1
    centre_rule = f"fixed:{gl.CENTRE_HZ}"
    min_snr_db = -60.0
    min_duration_s = 0.02
    search_s = LOOKS_MS[-1] * 1e-3 + 1e-3
    cost = 50.0
    signature = "the 511-chip code 1 + X^5 + X^9 repeated every 1 ms at 511 kchip/s on carriers 1602 MHz + k x 562.5 kHz, k = -7 to +6, by correlation over channel, Doppler and code phase"
    false_alarm = ("tail of the strongest cell's power summed over the blocks (what the blocks have in common measured from the spread over the code phases) times all cells of all looks: "
                   "14 channels x 202 Doppler bins x 2048 code phases a look, 10^6.8; 10^7.1 cells after both looks")
    sources = ("GLONASS ICD L1, L2, edition 5.1 (2008), 3.3.1.1, 3.3.1.6, 3.3.2.1, 3.3.2.2",)
    evidence_form = "window"
    occupied_hz = 8.3345e6
    extent = Extent(STANDARD, 8.3345e6, "the 14 carriers and their main lobes, 1598.0625 - 0.511 to 1605.375 + 0.511 MHz (ICD 3.3.1.4)", STRETCH, "a satellite sends without a pause")
    row_bytes_factor = 20.0
    max_rows = 1

    def row_result(self, x, fs, row):
        boxed = getattr(row.em, "track_id", None) is not None
        r = super().row_result(x[: int(0.02 * fs) + 1] if boxed else x, fs, row)
        share = (r.measurements or {}).get("power_share", 0.0)
        if boxed and r.verified and share < BOX_SHARE:
            return self.result(None, evidence=f"GLONASS codes beneath it, with {100 * share:.1f} % of a channel's power at most: the box is something else", measurements=r.measurements)
        return r

    def verify_iq(self, iq, fs, fc):
        s = search(iq, fs, fc)
        size = {"n": float(max(s["cells"], 1)), "window_s": s["ms"] * 1e-3}
        if not s["channels"]:
            return self.result(None, evidence="no channel of the raster lies in the band", search=size)
        if not s["found"]:
            return self.result(s["best"] if s["ms"] else None, evidence=f"no GLONASS code on {len(s['channels'])} channels in {s['ms']} ms (log10 Pfa {s['best']:.1f}, {s['cells']:.2g} cells)", search=size,
                               measurements={"searched_ms": s["ms"]})
        lead = min(s["found"], key=lambda k: k["log10_pfa"])
        lp = lead["log10_pfa"]
        meas = {"channels": [k["channel"] for k in s["found"]], "doppler_hz": [round(k["doppler_hz"]) for k in s["found"]], "cn0_dbhz": [round(k["cn0_dbhz"], 1) for k in s["found"]],
                "searched_ms": s["ms"], "searched_channels": len(s["channels"]), "power_share": round(max(k["share"] for k in s["found"]), 4), "channel_mhz": round(gl.CENTRE_HZ / 1e6, 5)}
        text = (f"GLONASS codes on {len(s['found'])} of {len(s['channels'])} channels in {s['ms']} ms, the clearest k = {lead['channel']:+d} at {lead['doppler_hz']:+.0f} Hz, {lead['cn0_dbhz']:.0f} dB-Hz, "
                f"log10 Pfa {lp:.1f} over {s['cells']:.2g} cells")
        return self.result(lp, score=-lp, evidence=text, measurements=meas, search=size, handoff={"satellites": s["found"], "fc_searched": fc})


VERIFIER = GlonassL1ofVerifier()
