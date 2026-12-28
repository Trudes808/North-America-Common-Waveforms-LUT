"""Analogue wireless microphones, signature: a carrier that is on all the time, of constant envelope, frequency-modulated, with one supersonic tone (the tone key or pilot
that opens the receiver's squelch) at a maker's frequency and a maker's deviation.

The measuring is nacw/core/dsp/wbfm.py; nothing of the discriminator output below 15.5 kHz is kept, only three statistics of the deviation.

The bound is the worse of two figures.
  * NOISE. The strongest bin of the discriminator's periodogram from 24.9 to 33.1 kHz against the noise beside it: an exponential over a mean estimated from m bins, P <= n (1 + r / m)^-m over
    the n bins searched (zero-padded bins count as independent, which is on the safe side), floored at 10^-12.
  * A LINE OF ANOTHER ORIGIN, anywhere in the 8.2 kHz searched and of any level that this look would have shown (its logarithm even from the weakest tone the noise term lets through to 100 kHz).
    The chance that it meets a LISTED tone: twice (50 ppm for the crystal, and what the reading may be off: three standard deviations, 4 Hz at 22 ms and 30 dB, 0.1 Hz at 0.25 s) over 8.2 kHz,
    times the share of the levels within the maker's deviation (32.768 kHz: 2.25 to 7.5 kHz; 29.997 kHz: 1.5 to 2.5 kHz), summed over the tones listed. The stronger and longer the look, the
    less a chance is left: 10^-3.3 at 22 ms and 10 dB, 10^-3.9 at 0.25 s and 10 dB, 10^-4.1 at best. So it would pass 10^-4 only in a strong, long look (0.25 s from about 25 dB, 1 s from 15 dB).
    A tone elsewhere from 25 to 32 kHz (Lectrosonics' 256 tones, whose list is not public) covers most of the band: 10^-0.4 to 10^-0.7. It is evidence and would never verify.
    The even spread is an assumption: 32.768 kHz is the crystal of every clock, and a device that lets its clock into its own carrier at some kHz of deviation would be taken for a microphone.
    Therefore TONE_VERIFIES is False: the figures, the tone and the conditions met are reported, no bound is claimed and the level stays CANDIDATE.
Counted for nothing, because a clock's line has them as well or because no figure can be put on them (the tone's steadiness, the programme beside it, the 25 kHz steps of the carrier, whose tolerance is as wide):
  * constant envelope: <p^2> / <p>^2 at most KURT_MAX within a millisecond (1 for FM, 2 for noise; 1.45 at about 4 dB in 210 kHz). The pilot of a television station stands in the
    station's own noise-like signal and fails here;
  * on all the time: no millisecond of the window 20 dB under the strongest;
  * the only line from 15.6 to 40 kHz: another a quarter as strong excludes it (combs, stereo multiplexes with their 19 kHz, a television set's line rate, pulses, data);
  * the tone's deviation is 1.2 to 9 kHz, the whole deviation's 99th percentile at most 80 kHz (47 CFR 74.861(e)(3): 75), asked where noise does not set it;
  * a tone that is not listed: PROGRAMME_MIN_HZ rms and more beside the tone and the noise, or it is refused. A spread-spectrum clock sweeps at 30 to 33 kHz and carries nothing else.

Time: 20 ms (min_duration_s) show the tone from 5 to 10 dB in 200 kHz and do not verify it; so does a stored look of 20 to 30 ms.
What it cannot tell: whose system it is beyond the tone, a microphone from a cue transmitter (IFB), nor one without a tone. 30.720 kHz has one public source (the filing of FCC ID BEK9E3UH16) and is not
listed until it has a second. No check exists in the format. Digital microphones are another thing (proprietary, not built).

Sources: 47 CFR 74.802, 74.861, 15.236; Shure U2 and UC2 service manuals (tone key: 32.768 kHz crystal; 45 kHz deviation); Lectrosonics IFBR1a data (29.997 kHz, 2 kHz deviation, +-20 kHz),
UM400 manual (256 tones, 25 to 32 kHz), LT and SMWB data (3 and 5 kHz deviation, +-75 kHz); tuning procedure of FCC ID BEK9E3UH16 (32.768 kHz, 6 kHz deviation), as a search engine quotes it.
"""
from __future__ import annotations

import math

from ...core.dsp import wbfm
from ...core.extent import MEASURED, STRETCH, Extent
from ...core.types import Level
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "wireless_mic_uhf"

TONE_VERIFIES = False                 # a tone is measured and reported, the level stays candidate: 10^-4.1 at best holds only if foreign lines are spread evenly, and at 32.768 kHz
#                                       (every clock's crystal) they are not. Proof on air lifts it here (docs/dev/reports, the wireless-microphone package)

# tone: (name, deviation it may have). 32.768 kHz: makers' figures of 3 to 6 kHz with a quarter on either side; 29.997 kHz: 2 kHz with a quarter
LISTED = {32768.0: ("32.768 kHz tone key", (2.25e3, 7.5e3)), 29997.0: ("29.997 kHz pilot", (1.5e3, 2.5e3))}
CRYSTAL = 50e-6                         # a quartz of either cut over temperature and age
SEARCH_HZ = (24.9e3, 33.1e3)
RANGE_HZ = (24.99e3, 32.01e3)
RANGE_NAME = "one of 256 tones, 25 to 32 kHz"
BESIDE_HZ = (15.6e3, 40e3)
FLOOR_REACH_HZ = 3e3
LEVEL_HZ = (1.2e3, 9e3)
PROGRAMME_MIN_HZ = 1.5e3


def measure(a: wbfm.WbfmRows, b: int, l: wbfm.Line) -> dict:
    off = l.accuracy_hz(a.seconds)
    near = min(LISTED, key=lambda f: abs(f - l.freq))
    name, (lo, hi) = LISTED[near]
    listed = abs(near - l.freq) <= off + CRYSTAL * near and lo <= l.amp <= hi
    prog, noise = wbfm.programme_rms(a, b, l)
    fails = wbfm.carrier_fails(a, b)
    if l.other > wbfm.OTHER_MAX:
        fails.append(f"another line {l.other:.2g} times as strong")
    if not LEVEL_HZ[0] <= l.amp <= LEVEL_HZ[1]:
        fails.append(f"tone deviation {l.amp / 1e3:.2g} kHz")
    if not listed:
        if not RANGE_HZ[0] <= l.freq <= RANGE_HZ[1]:
            fails.append(f"{l.freq:.0f} Hz is no maker's tone")
        elif prog < max(PROGRAMME_MIN_HZ, noise):
            fails.append(f"a tone at {l.freq:.0f} Hz and nothing else on the carrier ({prog / 1e3:.1f} kHz rms)")
    width = SEARCH_HZ[1] - SEARCH_HZ[0]
    # a line anywhere in the band searched, of any level that would have been seen: the chance that it meets one of the listed tones, all of them counted, or the range
    chance = sum(2 * (off + CRYSTAL * f) / width * l.level_share(*lv) for f, (_, lv) in LISTED.items()) if listed else (RANGE_HZ[1] - RANGE_HZ[0]) / width * l.level_share(*LEVEL_HZ)
    return {"tone_hz": round(float(near if listed else l.freq), 1), "tone_offset_hz": round(float(l.freq - near), 1) if listed else None, "tone_system": name if listed else RANGE_NAME,
            "tone_deviation_hz": round(l.amp), "programme_rms_hz": round(prog), "log10_p_noise": max(wbfm.LOG10_FLOOR, l.log10_p()),
            "log10_p_line": min(0.0, math.log10(max(chance, 1e-12))), "fails": fails}


def search(X, fs: float) -> tuple:
    """(front end, the strongest supersonic line) of every row of X (B, N)."""
    a = wbfm.wbfm_rows(X, fs)
    return a, wbfm.supersonic_line(a, *SEARCH_HZ, FLOOR_REACH_HZ, BESIDE_HZ)


class WirelessMicVerifier(Verifier):
    """A supersonic tone on a wide-band FM carrier."""

    waveform_id = WAVEFORM_ID
    name = "Analogue wireless microphone"
    bandwidth_hz = 250e3
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.02
    ceiling = Level.VERIFIED if TONE_VERIFIES else Level.CANDIDATE
    signature = ("one supersonic tone at a maker's frequency (32.768, 29.997 kHz; from 25 to 32 kHz it is reported and never verifies) and deviation (1.2 to 9 kHz) on an FM carrier of "
                 "constant envelope that is on all the time")
    false_alarm = ("the worse of two. Noise: n (1 + r / m)^-m, the strongest of n periodogram bins from 24.9 to 33.1 kHz over a floor estimated from m, floored at 1e-12. A line of another origin: the "
                   "share of the 8.2 kHz searched that lies within the crystal's 50 ppm and the reading's accuracy of a listed tone, times the share of the levels the look would have shown that lies "
                   "within the maker's deviation, summed over the tones listed. Constant envelope and the only line from 15.6 to 40 kHz are conditions and count for nothing")
    sources = ("47 CFR 74.802, 74.861, 15.236", "Shure U2 and UC2 service manuals", "Lectrosonics IFBR1a, UM400, SMWB data")
    evidence_form = "window"
    extent = Extent(MEASURED, 0.0, "99 % of the power of the averaged spectrum above its floor: products differ (+-20 to +-75 kHz), the rule allows 200 kHz", STRETCH, "the carrier is on as long as the microphone")
    occupied_hz = 200e3
    rows_native = True
    row_bytes_factor = 12.0

    def bound_events(self, events, search):
        return super().bound_events(events, search) if TONE_VERIFIES else None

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
        a, lines = search(X, fs)
        return [self._result(a, b, lines[b], fc) for b, fc in enumerate(fcs)]

    def _result(self, a, b, line, fc):
        if line is None:
            return self.result(None, evidence="no spectrum above the programme", events=[], search={"n": 1})
        m = measure(a, b, line)
        return wbfm.window_result(self, VERIFY_MAX_LOG10_PFA, a, b, line, fc, m, f"tone {line.freq:.1f} Hz ({m['tone_system']})", m["tone_deviation_hz"])


VERIFIER = WirelessMicVerifier()
