"""Galileo E1 open service, signature: the 4092-chip pilot codes (E1-C) of satellites 1 to 36 with their square sub-carrier, found by correlation under the noise at 1575.42 MHz.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the arithmetic is nacw/core/dsp/galileo_code.py over the acquisition of ca_code.py. Source: Galileo Open Service Signal-In-Space
Interface Control Document, issue 2.2 (November 2025): Table 2 (carrier), Eq. 11 and 12 with Table 10 (sub-carriers), Annex C.8 (codes), 3.6.1 (code n is satellite n).

What is searched: 36 codes, one code period (4 ms) coherent, Doppler +-SPAN_HZ in bins 125 Hz apart, 16384 code phases; over 40 ms, and over 120 ms when nothing is found there. A block that does
not begin with the code period holds a turn of the secondary code every other time: up to 4 dB of the pilot are lost, 2 dB on average.

The bound. A cell's tail (ca_code.acquire: exact for noise of any spectrum, for lines, and for what repeats) times every cell of every look. Another satellite's code stands 24.8 dB down (published
codes, equal Doppler), a GPS code on the same carrier further (tests): a code NEAR_FAR_DB under the strongest is not listed.

What it cannot tell: a repeater, a signal generator or a recording played back sends the same codes. No check is read here: verified at most. A box of the detector there is something else,
unless the codes hold BOX_SHARE of the band's power (gps_l1_ca has the same rule); the pipeline looks without a box (emitters.BURIED)."""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import ca_code as ca
from ...core.dsp import galileo_code as ga
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "galileo_e1_os"
FC_HZ = ca.L1_HZ
SPAN_HZ = 8e3                         # 5 kHz for a satellite and a receiver at rest, the rest for a receiver's clock (1.9 ppm)
LOOKS_MS = (40, 120)
NEAR_FAR_DB = 19.0
BOX_SHARE = 0.25


def search(iq, fs: float, looks_ms=LOOKS_MS, svids=ga.SVIDS) -> dict:
    """{found: [satellite], cells, ms, best: the smallest bound with the cells paid for}. A satellite: svid, log10_pfa, doppler_hz, phase, cn0_dbhz (the pilot's), share."""
    have = int(len(iq) / fs * 1e3 / ga.CODE_MS) * ga.CODE_MS
    cells, best, found, ms = 0, 0.0, [], 0
    for want in looks_ms:
        if min(want, have) < 1.5 * ms or min(want, have) < 20:
            continue
        ms = min(want, have)
        x, rate = ga.to_rate(iq, fs, ms)
        a = ca.acquire(x, rate, tuple(svids), ga.CODE_MS, SPAN_HZ, ga.FAMILY)
        cells += a.cells
        lp = a.log10_p + math.log10(cells)
        best = min(best, 0.0, float(lp.min()))
        for i in np.flatnonzero(lp <= VERIFY_MAX_LOG10_PFA):
            s = {"svid": int(a.prns[i]), "log10_pfa": float(lp[i]), "doppler_hz": float(a.doppler_hz[i]), "phase": float(a.phase[i]),
                 "cn0_dbhz": 10 * math.log10(max(float(a.ratio[i]), 1e-9) / (ga.CODE_MS * 1e-3))}
            s["share"] = ca.power_share(x, rate, s["svid"], s["doppler_hz"], s["phase"], ga.FAMILY)
            if s["share"] > 0.02:                               # far above the noise the levelled statistic saturates
                s["cn0_dbhz"] = max(s["cn0_dbhz"], 10 * math.log10(s["share"] / max(1.0 - s["share"], 0.01) * ga.RATE))
            found.append(s)
        if found:
            break
    found.sort(key=lambda s: -s["cn0_dbhz"])
    return {"found": [s for s in found if found[0]["cn0_dbhz"] - s["cn0_dbhz"] < NEAR_FAR_DB], "cells": cells, "ms": ms, "best": best}


class GalileoE1OsVerifier(Verifier):
    """E1-C codes at 1575.42 MHz, by acquisition."""

    waveform_id = WAVEFORM_ID
    name = "Galileo E1 open service"
    bandwidth_hz = 4.15e6
    oversample = 1.15
    centre_rule = f"fixed:{FC_HZ}"
    min_snr_db = -60.0
    min_duration_s = 0.02
    search_s = LOOKS_MS[-1] * 1e-3 + 1e-3
    cost = 60.0
    signature = "an E1-C primary code of satellites 1 to 36, 4092 chips every 4 ms at 1.023 Mchip/s with a square sub-carrier of 1.023 MHz, by correlation over Doppler and code phase"
    false_alarm = ("tail of the strongest cell's power summed over the blocks (what the blocks have in common measured from the spread over the codes) times all cells of all looks: 36 codes x 130 Doppler "
                   "bins x 16384 code phases a look, 10^7.9; 10^8.2 cells after both looks")
    sources = ("Galileo OS SIS ICD, issue 2.2 (November 2025), Table 2, Table 10, Eq. 11 and 12, 3.6.1, Annex C.8",)
    evidence_form = "window"
    occupied_hz = 4.092e6
    extent = Extent(STANDARD, 4.092e6, "main lobes of the 1.023 MHz sub-carrier at 1.023 Mchip/s, null to null (ICD Table 10)", STRETCH, "a satellite sends without a pause")
    row_bytes_factor = 60.0
    max_rows = 1

    def row_result(self, x, fs, row):
        boxed = getattr(row.em, "track_id", None) is not None
        r = super().row_result(x[: int(0.02 * fs) + 1] if boxed else x, fs, row)
        share = (r.measurements or {}).get("power_share", 0.0)
        if boxed and r.verified and share < BOX_SHARE:
            return self.result(None, evidence=f"Galileo codes beneath it, with {100 * share:.1f} % of the band's power: the box is something else", measurements=r.measurements)
        return r

    def verify_iq(self, iq, fs, fc):
        s = search(iq, fs)
        size = {"n": float(max(s["cells"], 1)), "window_s": s["ms"] * 1e-3}
        if not s["found"]:
            return self.result(s["best"] if s["ms"] else None, evidence=f"no Galileo E1-C code in {s['ms']} ms (log10 Pfa {s['best']:.1f}, {s['cells']:.2g} cells)", search=size, measurements={"searched_ms": s["ms"]})
        lead = min(s["found"], key=lambda k: k["log10_pfa"])
        lp = lead["log10_pfa"]
        share = 2 * sum(k["share"] for k in s["found"])                                   # the pilot is half of a satellite's power
        meas = {"svids": [k["svid"] for k in s["found"]], "doppler_hz": [round(k["doppler_hz"]) for k in s["found"]], "cn0_dbhz": [round(k["cn0_dbhz"], 1) for k in s["found"]],
                "searched_ms": s["ms"], "power_share": round(share, 4), "channel_mhz": round(fc / 1e6, 4)}
        text = (f"{len(s['found'])} Galileo E1-C codes in {s['ms']} ms, the clearest satellite {lead['svid']} at {lead['doppler_hz']:+.0f} Hz, {lead['cn0_dbhz']:.0f} dB-Hz, "
                f"log10 Pfa {lp:.1f} over {s['cells']:.2g} cells")
        return self.result(lp, score=-lp, evidence=text, measurements=meas, search=size, handoff={"satellites": s["found"]})


VERIFIER = GalileoE1OsVerifier()
