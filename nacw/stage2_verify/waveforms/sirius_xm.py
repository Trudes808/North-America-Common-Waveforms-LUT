"""Satellite carriers of satellite radio (2320-2345 MHz), signature: the training sequence that comes back at the published interval, with the symbol-rate line.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Six channels, each with one numerology (nacw.core.sdars, where every constant has its source):
  2322.293, 2330.207 MHz                       Sirius: QPSK at 3.7584 Msym/s, 24 fixed symbols in every 1024 (3670.3 a second)
  2333.465, 2335.305, 2342.205, 2344.045 MHz   XM: QPSK at 1.64 Msym/s, 32 fixed symbols in every 3456 (474.5 a second)
Two tests; the second only helps the first (`together`):
  training   core.sdars.search at a lag of one frame: what a frame repeats of the one before, over every start of the frame. The sequences themselves are not needed (none is
             published with its bits here). The XM preamble's rate was measured on a satellite by others (arXiv 2609.09393).
  line       core.sdars.line: the spectrum of the envelope's square at exactly the symbol rate. Any keyed sender has such lines, and one may lie there: by itself it stays a candidate.
The satellites are weak on an antenna without gain, and near a repeater 20 dB or more below it: this verifier has been shown on its test transmitter only.
"""
from __future__ import annotations

import math

from ...core import sdars
from ...core.extent import DECODED, STRETCH, Extent
from ...core.types import Level
from ..base import Verifier

WAVEFORM_ID = "sirius_xm"
PLAN = sdars.SATELLITE


LINE_ALONE = -3.0              # log10: what the line says at most. exp(-ratio) is about noise; a keyed sender has lines at every multiple of its clock, 50 kHz to 1 MHz apart, and one of them within
                               # the 100 Hz looked at in one clock of 250 to 5000 (one of 1,850 keyed trains verified by its line alone, 10^-8, on 2026-12-28)


def together(training: float, line: float) -> float:
    """log10 of the bound of a row: the training sequence by itself, or with the line, which counts for LINE_ALONE at most (the product q of two independent chances has the chance q (1 - ln q));
    the better, the choice paid for. The line alone never verifies."""
    q = training + max(line, LINE_ALONE)
    return min(0.0, min(training, q + math.log10(1.0 - q * math.log(10.0))) + math.log10(2.0))


def search(x, fs: float, f) -> list[dict]:
    """Every row of (B, N) at the numerology f: the repeated training sequence, helped by the symbol-rate line (together)."""
    out = []
    for r, s in zip(sdars.search(x, fs, f), sdars.line(x, fs, f)):
        out.append({**r, "log10_p": together(r["log10_p"], s["log10_p"]), "how": "training sequence" + (" and symbol-rate line" if s["log10_p"] <= LINE_ALONE else ""),
                    "rate_offset_hz": round(s.get("offset_hz", 0.0), 1), "log10_line": round(s["log10_p"], 1), "log10_training": round(r["log10_p"], 1)})
    return out


class SiriusXmVerifier(sdars.PlanRows, Verifier):
    """Training sequence of the satellites' QPSK carriers, with their symbol rate."""

    waveform_id = WAVEFORM_ID
    name = "SiriusXM satellite carrier (QPSK)"
    bandwidth_hz = 4.6e6
    oversample = 1.2
    centre_rule = "set:" + ",".join(f"{c:.0f}" for c, _ in PLAN) + ":0.6e6"
    min_snr_db = -15.0
    min_duration_s = 0.055                      # XM: 24 frames of 2.107 ms
    cost = 14.0
    ceiling = Level.VERIFIED
    signature = ("24 symbols that come back after 1024 at 3.7584 Msym/s (Sirius, 2322.293 and 2330.207 MHz) or 32 after 3456 at 1.64 Msym/s (XM, 2333.465, 2335.305, 2342.205, "
                 "2344.045 MHz), helped by the line of the envelope's square at that symbol rate")
    false_alarm = ("training: exp(-|sum (r - b)|^2 / sum (|r|^2 + |b|^2)) over the frames of 0.25 s, r a frame's normalised correlation with the next, b its mean elsewhere in the frame, x every start "
                   "of the frame (2048 or 6912 samples), the exponent divided by the row's own figure at 32 other distances (1 but for a signal that comes back); line: exp(-ratio to its surroundings) x twice the cells within 100 Hz, never better than 10^-3 and nothing by itself; x 2 for the choice x channels tried x "
                   "numerologies tried")
    sources = ("US 8,260,192 B2 / WO 2008/121413 (figures 5, 6, 7)", "US 9,036,720 B2 (1024-symbol frame)", "arXiv 2609.09393 (table I; preamble rate measured)",
               "FCC DOC-288552A1 (2320.0-2324.5 and 2328.0-2332.5 MHz, 4M50G7E)")
    evidence_form = "window"
    extent = Extent(DECODED, 0.0, "the numerology found says whose carrier it is: 1.20 x 3.7584 MHz or 1.15 x 1.64 MHz", STRETCH, "a satellite is on all the time")
    all_channels = True
    rows_native = True
    max_rows = 8
    row_bytes_factor = 60.0
    plan = PLAN
    what = "training sequence"

    verify_iq = sdars.PlanRows.verify_iq      # named here so that Verifier.__init_subclass__ guards it (core.stage_engine)

    def look(self, x, fs, f):
        return search(x, fs, f)


VERIFIER = SiriusXmVerifier()
