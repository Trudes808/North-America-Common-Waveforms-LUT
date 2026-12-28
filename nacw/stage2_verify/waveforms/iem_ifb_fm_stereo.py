"""Stereo in-ear monitors, signature: the 19 kHz pilot of stereo FM on a carrier OUTSIDE the FM broadcast band.

Measuring and conditions as in wireless_mic_uhf (nacw/core/dsp/wbfm.py; nothing of the discriminator output below 15.5 kHz is kept):
The bound is the worse of two figures.
  * NOISE: the strongest bin within 19 kHz +- 6 Hz (and what the window resolves) against the noise within 2.5 kHz of it: P <= n (1 + r / m)^-m, floored at 10^-12.
  * A LINE OF ANOTHER ORIGIN: its place in the guard band (2 Hz and three standard deviations of the reading, on either side, of 5 kHz) times its level (2.5 to 5.8 kHz among those the look would have
    shown), 10^-3.0 to 10^-3.9 together at 22 ms, times what a line does not have: THE DIFFERENCE SIGNAL, two sidebands about twice the pilot that mirror each other with the phase the pilot sets
    (wbfm.locked_subcarrier): exp(-C^2 / K). It counts from 10^-1 on. A wide mix is worth 10^-8 at 22 ms and 20 dB. A mono mix has the pilot alone, is reported and stays a candidate in all but the strongest looks.
  * conditions, counted for nothing: constant envelope, on all the time; the only line from 16.5 to 21.5 kHz (another a quarter as strong excludes it: the guard band of the multiplex holds nothing
    else); the 99th percentile of the whole deviation at most 80 kHz.

Against fm_broadcast, whose multiplex is the same:
  * the band decides. A carrier from 87 to 109 MHz is never tried here (`centres`), and fm_broadcast does not look outside 87.8 to 108.1 MHz;
  * what else differs is measured and says "station" or "monitor" to a reader, not to the verifier: a station peaks at 75 kHz and its pilot is 6.0 to 7.5 kHz (47 CFR 73.322; monitors: 34 to 48 kHz and
    5 kHz where it is stated), it carries RDS on 57 kHz nine times in ten, and it sits on odd tenths of a MHz. A translator's studio link at 944 to 952 MHz carries a station's whole multiplex:
    there only those figures tell, and a carrier with a pilot of 5.8 kHz and more is refused.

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
TOL_HZ = 2.0                            # 47 CFR 73.322(a)(3); a monitor's sheet says 1 Hz
BESIDE_HZ = (16.5e3, 21.5e3)
FLOOR_REACH_HZ = 2.5e3
PAIR_MIN = -1.0                         # log10: a lock that chance gives one carrier in ten counts for nothing
LEVEL_HZ = (2.5e3, 5.8e3)              # monitors: 5 kHz; from the upper end on it is a broadcast station's pilot (8 to 10 % of 75 kHz: 6.0 to 7.5 kHz)
BROADCAST_HZ = (87e6, 109e6)


def search(X, fs: float) -> tuple:
    """(front end, the strongest line at 19 kHz, the subcarrier locked to it) of every row of X (B, N)."""
    a = wbfm.wbfm_rows(X, fs)
    half = SEARCH_HALF_HZ + 1.0 / a.seconds
    lines = wbfm.supersonic_line(a, PILOT_HZ - half, PILOT_HZ + half, FLOOR_REACH_HZ, BESIDE_HZ)
    return a, lines, wbfm.locked_subcarrier(a, lines)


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
    signature = "19 kHz pilot of stereo FM and the difference signal locked to twice it, at 2.5 to 5.8 kHz deviation on an FM carrier of constant envelope that is on all the time, outside 87 to 109 MHz"
    false_alarm = ("the worse of two. Noise: n (1 + r / m)^-m, the strongest of the n periodogram bins at 19 kHz over a floor estimated from m, floored at 1e-12. A line of another origin: its place in the "
                   "guard band (2 Hz and the reading's accuracy, of 5 kHz) times its level (2.5 to 5.8 kHz of those the look would have shown) times exp(-C^2 / K), the chance that the phases of K pairs of "
                   "bins about twice the line follow the line's own to a sum of cosines C: the 38 kHz difference signal. Constant envelope and the only line from 16.5 to 21.5 kHz are conditions")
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
        tol = TOL_HZ + line.accuracy_hz(a.seconds)
        fails = wbfm.carrier_fails(a, b)
        if line.other > wbfm.OTHER_MAX:
            fails.append(f"another line of the guard band {line.other:.2g} times as strong")
        if abs(line.freq - PILOT_HZ) > tol:
            fails.append(f"{line.freq - PILOT_HZ:+.1f} Hz off")
        if line.amp >= LEVEL_HZ[1]:
            fails.append(f"a broadcast station's pilot ({line.amp / 1e3:.1f} kHz)")
        elif line.amp < LEVEL_HZ[0]:
            fails.append(f"pilot deviation {line.amp / 1e3:.2g} kHz")
        pair, cosine, _ = diff or (0.0, 0.0, 0)
        chance = 2 * tol / (BESIDE_HZ[1] - BESIDE_HZ[0]) * line.level_share(*LEVEL_HZ)
        m = {"pilot_offset_hz": round(float(line.freq - PILOT_HZ), 2), "pilot_deviation_hz": round(line.amp), "subcarrier_lock": round(cosine, 2), "log10_p_subcarrier": round(pair, 1),
             "log10_p_noise": max(wbfm.LOG10_FLOOR, line.log10_p()), "log10_p_line": min(0.0, math.log10(max(chance, 1e-12)) + (pair if pair <= PAIR_MIN else 0.0)), "fails": fails}
        return wbfm.window_result(self, VERIFY_MAX_LOG10_PFA, a, b, line, fc, m, f"pilot {line.freq:.1f} Hz", line.amp)


VERIFIER = IemVerifier()
