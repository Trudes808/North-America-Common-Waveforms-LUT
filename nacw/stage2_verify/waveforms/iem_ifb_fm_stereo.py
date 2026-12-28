"""Stereo in-ear monitors, signature: the 19 kHz pilot of stereo FM on a carrier OUTSIDE the FM broadcast band.

Measuring and conditions as in wireless_mic_uhf (nacw/core/dsp/wbfm.py; nothing of the discriminator output below 15.5 kHz is kept):
  * THE PILOT (the bound): the strongest bin within 19 kHz +- 6 Hz (and what the window resolves) against the noise within 2.5 kHz of it: P <= n (1 + r / m)^-m, floored at 10^-12;
  * conditions: constant envelope, on all the time; at 19 kHz to 2 Hz and what the window resolves; the only line from 16.5 to 21.5 kHz (another a quarter as strong excludes it: the guard band
    of the multiplex holds nothing else); its deviation 2.5 to 6.5 kHz (Sennheiser: 5 kHz; Shure states 34 kHz nominal and the pilot's frequency); the 99th percentile of the whole deviation at most 80 kHz.
The difference signal on 38 kHz is measured (the line of its square at twice the pilot's double) and reported, not asked for: a mono mix has none.

Against fm_broadcast, whose multiplex is the same:
  * the band decides. A carrier from 87 to 109 MHz is never tried here (`centres`), and fm_broadcast does not look outside 87.8 to 108.1 MHz;
  * what else differs is measured and says "station" or "monitor" to a reader, not to the verifier: a station peaks at 75 kHz and its pilot is 6.75 to 7.5 kHz (47 CFR 73.322; monitors: 34 to 48 kHz and
    3.4 to 5 kHz), it carries RDS on 57 kHz nine times in ten, and it sits on odd tenths of a MHz. A translator's studio link at 944 to 952 MHz carries a station's whole multiplex:
    there only those figures tell (`like_a_station` in the measurements: pilot deviation of 6.5 kHz and more), and such a carrier is refused.

log10_p_line: what the conditions are worth against a line of another origin (its place among the 5 kHz compared, its level among four decades), 10^-3.5 at 0.02 s, 10^-4.0 at 0.25 s.
No check exists: VERIFIED is the ceiling. The mono variants (cue, IFB) have a tone key and are wireless_mic_uhf's.

Sources: Sennheiser ew G4 specifications (SR IEM G4: MPX pilot 19 kHz, +-5 kHz; nominal / peak +-24 / +-48 kHz, via the catalogue); Shure PSM 300 and PSM 900 specification sheets (FM, MPX stereo, +-34 kHz
nominal, pilot 19 kHz, as a search engine quotes them); 47 CFR 73.322, 74.802, 74.861.
"""
from __future__ import annotations

import math

from ...core.dsp import wbfm
from ...core.extent import MEASURED, STRETCH, Extent
from ...core.types import Level
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "iem_ifb_fm_stereo"

PILOT_HZ, SEARCH_HALF_HZ = 19e3, 6.0
TOL_HZ, TOL_PER_S = 2.0, 0.1
BESIDE_HZ = (16.5e3, 21.5e3)
FLOOR_REACH_HZ = 2.5e3
LEVEL_HZ = (2.5e3, 6.5e3)              # from the upper end on it is a broadcast station's pilot (8 to 10 % of 75 kHz, less what a narrower filter takes)
BROADCAST_HZ = (87e6, 109e6)


def search(X, fs: float) -> tuple:
    """(front end, the strongest line at 19 kHz, how well the sidebands about its double mirror each other) of every row of X (B, N)."""
    a = wbfm.wbfm_rows(X, fs)
    half = SEARCH_HALF_HZ + 1.0 / a.seconds
    lines = wbfm.supersonic_line(a, PILOT_HZ - half, PILOT_HZ + half, FLOOR_REACH_HZ, BESIDE_HZ)
    return a, lines, wbfm.suppressed_carrier(a, lines, 2)


class IemVerifier(Verifier):
    """The stereo multiplex's pilot on a carrier outside the broadcast band."""

    waveform_id = WAVEFORM_ID
    name = "Stereo in-ear monitor"
    bandwidth_hz = 250e3
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.02
    ceiling = Level.VERIFIED
    signature = "19 kHz pilot of stereo FM at 2.5 to 6.5 kHz deviation on an FM carrier of constant envelope that is on all the time, outside 87 to 109 MHz"
    false_alarm = ("n (1 + r / m)^-m: the strongest of the n periodogram bins at 19 kHz over a floor estimated from m, floored at 1e-12: a statement about noise. Constant envelope, the only line "
                   "from 16.5 to 21.5 kHz, its deviation and its frequency are conditions, worth 10^-3.5 to 10^-4.0 against a line of another origin")
    sources = ("Sennheiser ew G4 specifications", "Shure PSM 300 and PSM 900 specification sheets", "47 CFR 73.322, 74.802, 74.861")
    evidence_form = "window"
    extent = Extent(MEASURED, 0.0, "99 % of the power of the averaged spectrum above its floor; the rule allows 200 kHz", STRETCH, "the transmitter is on all the time")
    occupied_hz = 200e3
    rows_native = True
    row_bytes_factor = 12.0

    def centres(self, em, cand=None):
        return [f for f in super().centres(em, cand) if not BROADCAST_HZ[0] <= f <= BROADCAST_HZ[1]]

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
        a, lines, diff = search(X, fs)
        return [self._result(a, b, lines[b], diff[b], fc) for b, fc in enumerate(fcs)]

    def _result(self, a, b, line, diff, fc):
        if line is None:
            return self.result(None, evidence="no spectrum above the programme", events=[], search={"n": 1})
        if BROADCAST_HZ[0] <= fc + a.carrier[b] <= BROADCAST_HZ[1]:
            return self.result(None, evidence="in the FM broadcast band", events=[], search={"n": line.n_bins})
        tol = TOL_HZ + TOL_PER_S / a.seconds
        fails = wbfm.carrier_fails(a, b)
        if line.other > wbfm.OTHER_MAX:
            fails.append(f"another line of the guard band {line.other:.2g} times as strong")
        if abs(line.freq - PILOT_HZ) > tol:
            fails.append(f"{line.freq - PILOT_HZ:+.1f} Hz off")
        if line.amp >= LEVEL_HZ[1]:
            fails.append(f"a broadcast station's pilot ({line.amp / 1e3:.1f} kHz)")
        elif line.amp < LEVEL_HZ[0]:
            fails.append(f"pilot deviation {line.amp / 1e3:.2g} kHz")
        share = 2 * tol / (BESIDE_HZ[1] - BESIDE_HZ[0])
        m = {"pilot_offset_hz": round(float(line.freq - PILOT_HZ), 2), "pilot_deviation_hz": round(line.amp), "difference_db": None if diff is None else round(10 * math.log10(max(diff, 1e-12)), 1),
             "log10_p": max(wbfm.LOG10_FLOOR, line.log10_p()), "log10_p_line": round(math.log10(share) + math.log10(math.log10(LEVEL_HZ[1] / LEVEL_HZ[0]) / wbfm.LEVEL_DECADES), 2), "fails": fails}
        return wbfm.window_result(self, VERIFY_MAX_LOG10_PFA, a, b, line, fc, m, f"pilot {line.freq:.1f} Hz", line.amp)


VERIFIER = IemVerifier()
