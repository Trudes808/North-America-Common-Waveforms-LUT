"""Civil GPS L1 C/A (and SBAS L1, the same code family), signature: one of the family's codes, found by correlation under the noise at 1575.42 MHz.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the arithmetic is nacw/core/dsp/ca_code.py. Sources: IS-GPS-200N 3.3.1.1 (carrier), 3.3.2.3 and Table 3-Ia (codes),
3.3.2.4 (20 code periods a data bit), 6.3.1 (-158.5 dBW and up); L1 C/A PRN code assignments, January 2026 (SBAS codes).

What is searched
  GPS   PRN 1 to 32, 10 ms coherent (a data bit is 20 ms: every other block at least holds no bit edge), Doppler bins 50 Hz apart
  SBAS  the 11 of PRN 120 to 158 in sight of the USA, 1 ms coherent (its symbols are 2 ms), Doppler bins 500 Hz apart
over +-SPAN_HZ (5 kHz for a satellite and a receiver at rest, the rest for a receiver's clock: 3 ppm) and 2048 code phases; first over 0.1 s, and when nothing is found there over up to
0.3 s, the code's drift with the Doppler followed.

The bound. A cell's tail (ca_code.acquire) times every cell of every look: codes x Doppler bins x code phases. The tail holds for noise of any spectrum, a carrier or
a comb (no bin weighs more than the noise beside it) and for signals that repeat (what the blocks have in common is measured and taken into the tail). A strong satellite shows in other codes 21.6 dB
down and more (the family's cross-correlation, 65 / 1023 at zero Doppler; IS-GPS-200 bounds it at -21.1 dB): a code NEAR_FAR_DB under another one at the same Doppler modulo 1 kHz is not listed.

What it cannot tell: a repeater, a signal generator or a recording played back sends the same code; QZSS and codes of the family that are not
searched are not found. No check is read here: verified at most.

A box. The signal lies 20 dB and more under the noise in its own 2 MHz, so a box of the detector there is something else, even when satellites are found beneath it. Asked about a track (row.em.track_id),
the verifier says so unless the codes hold BOX_SHARE of the band's power. The pipeline looks for the satellites without a box (pipeline.emitters, BURIED)."""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import ca_code as ca
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "gps_l1_ca"
FC_HZ = ca.L1_HZ
SPAN_HZ = 10e3
GPS = tuple(ca.GPS_DELAY)
SBAS = (121, 124, 125, 131, 133, 135, 136, 138, 139, 148, 158)      # WAAS (131, 133, 135, 138) and those whose place over the equator can be seen from a part of the USA, Alaska and Hawaii with it
GPS_MS, SBAS_MS = 10, 1
LOOKS_MS = (100, 300)                 # `search` takes any: 1 s gains 3 dB on 0.3 s for three times the work
NEAR_FAR_DB = 19.0
BOX_SHARE = 0.25


def search(iq, fs: float, looks_ms=LOOKS_MS) -> dict:
    """{found: [satellite], cells, ms, best: the smallest bound with the cells paid for}. A satellite: prn, log10_pfa, doppler_hz, phase, cn0_dbhz."""
    have = int(len(iq) / fs * 1e3 / GPS_MS) * GPS_MS
    cells, best, found, ms = 0, 0.0, [], 0
    for want in looks_ms:
        if min(want, have) < 1.5 * ms or min(want, have) < GPS_MS:
            continue
        ms = min(want, have)
        x, rate = ca.to_rate(iq, fs, ms)
        looks = [ca.acquire(x, rate, GPS, GPS_MS, SPAN_HZ), ca.acquire(x, rate, SBAS, SBAS_MS, SPAN_HZ)]
        cells += sum(a.cells for a in looks)
        pay = math.log10(cells)
        best = min([best] + [min(0.0, float(a.log10_p.min()) + pay) for a in looks])
        for a in looks:
            for i in np.flatnonzero(a.log10_p + pay <= VERIFY_MAX_LOG10_PFA):
                found.append({"prn": int(a.prns[i]), "log10_pfa": float(a.log10_p[i]) + pay, "doppler_hz": float(a.doppler_hz[i]), "phase": float(a.phase[i]),
                              "cn0_dbhz": 10 * math.log10(max(float(a.ratio[i]), 1e-9) / (a.coherent_ms * 1e-3)), "bin_hz": 500.0 / a.coherent_ms})
        if found:
            hold = [ca.power_share(x, rate, s["prn"], s["doppler_hz"], s["phase"]) for s in found]
            for s, q in zip(found, hold):
                s["share"] = q
                if q > 0.02:                                # far above the noise the levelled statistic saturates
                    s["cn0_dbhz"] = max(s["cn0_dbhz"], 10 * math.log10(q / max(1.0 - sum(hold), 0.01) * ca.RATE))
            break
    found.sort(key=lambda s: -s["cn0_dbhz"])
    kept: list = []
    for s in found:
        near = [k for k in kept if k["cn0_dbhz"] - s["cn0_dbhz"] >= NEAR_FAR_DB and abs((k["doppler_hz"] - s["doppler_hz"] + 500) % 1000 - 500) <= 3 * max(k["bin_hz"], s["bin_hz"])]
        if not near:
            kept.append(s)
    return {"found": kept, "cells": cells, "ms": ms, "best": best}


class GpsL1CaVerifier(Verifier):
    """C/A codes at 1575.42 MHz, by acquisition."""

    waveform_id = WAVEFORM_ID
    name = "GPS L1 C/A (and SBAS L1)"
    bandwidth_hz = 2.1e6
    oversample = 1.3
    centre_rule = f"fixed:{FC_HZ}"
    min_snr_db = -60.0
    min_duration_s = 0.02
    search_s = LOOKS_MS[-1] * 1e-3 + 1e-3      # as much of a recording as the search reads
    cost = 50.0
    signature = "a C/A code of PRN 1 to 32 or an SBAS code of those of PRN 120 to 158 in sight of the USA, repeated every 1 ms at 1.023 Mchip/s, by correlation over Doppler and code phase"
    false_alarm = ("tail of the strongest cell's power summed over the blocks (what the blocks have in common measured from the spread over the codes) times all cells of all looks: 32 codes x 402 Doppler "
                   "bins x 2048 code phases and 11 x 42 x 2048 a look, 10^7.4; 10^7.7 cells after both looks")
    sources = ("IS-GPS-200N 3.3.1.1, 3.3.2.3, 3.3.2.4, Table 3-Ia, 6.3.1", "L1 C/A PRN Code Assignments, January 2026 (SBAS)")
    evidence_form = "window"
    occupied_hz = 2.046e6
    extent = Extent(STANDARD, 2.046e6, "main lobe of 1.023 Mchip/s, null to null (IS-GPS-200N 3.3.2.3)", STRETCH, "a satellite sends without a pause")
    row_bytes_factor = 60.0
    max_rows = 1

    def row_result(self, x, fs, row):
        boxed = getattr(row.em, "track_id", None) is not None
        r = super().row_result(x[: int(0.02 * fs) + 1] if boxed else x, fs, row)
        share = (r.measurements or {}).get("power_share", 0.0)
        if boxed and r.verified and share < BOX_SHARE:
            return self.result(None, evidence=f"C/A codes beneath it, with {100 * share:.1f} % of the band's power: the box is something else", measurements=r.measurements)
        return r

    def verify_iq(self, iq, fs, fc):
        s = search(iq, fs)
        size = {"n": float(max(s["cells"], 1)), "window_s": s["ms"] * 1e-3}
        gps, sbas = [k for k in s["found"] if k["prn"] <= 32], [k for k in s["found"] if k["prn"] > 32]
        if not s["found"]:
            return self.result(s["best"] if s["ms"] else None, evidence=f"no C/A code in {s['ms']} ms (log10 Pfa {s['best']:.1f}, {s['cells']:.2g} cells)", search=size)
        lp = min(k["log10_pfa"] for k in s["found"])
        lead = min(s["found"], key=lambda k: k["log10_pfa"])
        share = sum(k["share"] for k in s["found"])
        meas = {"prns": [k["prn"] for k in gps], "sbas_prns": [k["prn"] for k in sbas], "doppler_hz": [round(k["doppler_hz"]) for k in gps + sbas], "cn0_dbhz": [round(k["cn0_dbhz"], 1) for k in gps + sbas],
                "searched_ms": s["ms"], "power_share": round(share, 4), "channel_mhz": round(fc / 1e6, 4)}
        text = (f"{len(gps)} GPS and {len(sbas)} SBAS codes in {s['ms']} ms, the clearest PRN {lead['prn']} at {lead['doppler_hz']:+.0f} Hz, {lead['cn0_dbhz']:.0f} dB-Hz, "
                f"log10 Pfa {lp:.1f} over {s['cells']:.2g} cells")
        return self.result(lp, score=-lp, evidence=text, measurements=meas, search=size, handoff={"satellites": s["found"]})


VERIFIER = GpsL1CaVerifier()
