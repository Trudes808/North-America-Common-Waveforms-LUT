"""Satellite carriers of satellite radio (2320-2345 MHz), signature: the training sequence that comes back at the published interval, or the symbol-rate line.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). Six channels, each with one numerology (nacw.core.sdars, where every constant has its source):
  2322.293, 2330.207 MHz                       Sirius: QPSK at 3.7584 Msym/s, 24 fixed symbols in every 1024 (3670.3 a second)
  2333.465, 2335.305, 2342.205, 2344.045 MHz   XM: QPSK at 1.64 Msym/s, 32 fixed symbols in every 3456 (474.5 a second)
Two tests, the better one counts and the choice is paid for:
  training   core.sdars.search at a lag of one frame: what a frame repeats of the one before, over every start of the frame. The sequences themselves are not needed (none is
             published with its bits here). The XM preamble's rate was measured on a satellite by others (arXiv 2609.09393).
  line       core.sdars.line: the spectrum of the envelope's square at exactly the symbol rate.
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


def search(x, fs: float, f) -> list[dict]:
    """Every row of (B, N) at the numerology f: the better of the repeated training sequence and the symbol-rate line, the choice paid for."""
    out = []
    for r, s in zip(sdars.search(x, fs, f), sdars.line(x, fs, f)):
        how = "training sequence" if r["log10_p"] <= s["log10_p"] else "symbol-rate line"
        out.append({**r, "log10_p": min(0.0, min(r["log10_p"], s["log10_p"]) + math.log10(2)), "how": how, "rate_offset_hz": round(s.get("offset_hz", 0.0), 1),
                    "log10_line": round(s["log10_p"], 1), "log10_training": round(r["log10_p"], 1)})
    return out


class SiriusXmVerifier(sdars.PlanRows, Verifier):
    """Training sequence or symbol rate of the satellites' QPSK carriers."""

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
                 "2344.045 MHz), or the line of the envelope's square at that symbol rate")
    false_alarm = ("training: exp(-|sum (r - b)|^2 / sum (|r|^2 + |b|^2)) over the frames of 0.25 s, r a frame's normalised correlation with the next, b its mean elsewhere in the frame, x every start "
                   "of the frame (2048 or 6912 samples), the exponent divided by the row's own figure at 32 other distances (1 but for a signal that comes back); line: exp(-ratio to its surroundings) x twice the cells within 100 Hz; x 2 for the better of them x channels tried x "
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
