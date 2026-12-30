"""Analogue FM video (5.8 GHz links of drones, 2.4 GHz wireless cameras), signature: the line and field pulses of composite video on a constant-envelope carrier.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; nacw/core/dsp/fm_video.py). The frequency of the carrier is the picture signal. It must hold a pulse of 4.7 us, lower than the rest of the line, at the
line rate of 525 / 60 or 625 / 50 television, in 70 % of the lines at least; at least two field pulses a whole number of fields apart; the blanking level on both sides of the pulse; the pulse at one place in the line from piece to piece; and an envelope that varies by less than SPREAD.

False alarm: against an FM signal of another content each line passes with about one chance in 13 (the pulse may lie anywhere), which 700 lines make negligible; a signal that is periodic at the line rate by itself
would pass that part, so the bound does not count lines beyond LINES_COUNTED (10^-22) and the field pulses, which such a signal lacks, are a condition. What it cannot tell: which device sends the picture, or a
television modulator on the bench. Not used on 1.2-1.3 GHz.
"""
from __future__ import annotations

import math

from ...core.dsp import fm_video as fv
from ...core.extent import Extent, NOT_STATED, STRETCH
from ...core.types import Event
from ..base import Verifier

WAVEFORM_ID = "analog_video_fpv"
SHARE = 0.7
SPREAD = 0.35
LINES_COUNTED = 20
FIELDS = 2
PORCH, STEP, STEADY = (0.2, 1.3), 0.5, 0.8                # the blanking level: this far above the tip at least, and the same before and after the pulse within this (of the picture's height above the tip); the share of pieces whose pulse stays in place


def search(iq, fs: float):
    return fv.search(iq[: int(0.25 * fs)], fs)


class AnalogVideo(Verifier):
    """Composite video on an FM carrier: line pulses, field pulses, constant envelope."""

    waveform_id = WAVEFORM_ID
    name = "Analogue FM video"
    bandwidth_hz = 20e6
    oversample = 1.2
    centre_rule = "box"
    min_snr_db = 6.0
    min_duration_s = fv.MIN_SECONDS
    signature = "FM whose baseband has 4.7 us pulses at 15,734 or 15,625 Hz, lowest in their line, and field pulses at 59.94 or 50 Hz"
    false_alarm = "13^-lines for the pulse's place in each line, at most 20 lines counted, times 4 (system, polarity) x the places of the pulse; two field pulses and a constant envelope are conditions"
    sources = ("ITU-R BT.1700, SMPTE 170M (composite video timing)", "47 CFR 15.249, 97")
    extra_try = True
    evidence_form = "window"
    extent = Extent(NOT_STATED, 0.0, "the deviation is not measured; channels are 18 to 20 MHz wide", STRETCH, "a video sender is on all the time")
    occupied_hz = 18e6

    def verify_iq(self, iq, fs, fc):
        r = search(iq, fs)
        size = {"window_s": min(len(iq) / fs, 0.25)}
        if r is None:
            return self.result(None, 0.0, "no television line rate in the carrier's frequency", {}, {}, search=size)
        ok = r.good >= SHARE * r.lines and r.fields >= FIELDS and r.spread <= SPREAD and r.swing_hz > 3e5 and PORCH[0] <= r.porch <= PORCH[1] and r.step <= STEP and r.steady >= STEADY
        pfa = min(0.0, -min(r.good, LINES_COUNTED) * math.log10(13) + math.log10(4 * 160)) if ok else 0.0
        meas = {"system": r.system, "lines": r.good, "lines_judged": r.lines, "field_pulses": r.fields, "envelope_spread": round(r.spread, 3), "swing_mhz": round(r.swing_hz / 1e6, 2), "porch": round(r.porch, 2), "porch_step": round(r.step, 2), "steady": round(r.steady, 2)}
        ev = f"{r.system} video on FM: line pulse lowest in {r.good} of {r.lines} lines, {r.fields} field pulses in step, envelope spread {r.spread:.2f}" + (f", log10 Pfa {pfa:.1f}" if ok else "; not enough")
        return self.result(pfa, score=float(r.good), evidence=ev, measurements=meas, handoff={"system": r.system},
                           events=[Event(0.0, size["window_s"], fc - 0.5 * self.occupied_hz, fc + 0.5 * self.occupied_hz, kind="window", window=True, log10_p=pfa)] if ok else [], search=size)


VERIFIER = AnalogVideo()
