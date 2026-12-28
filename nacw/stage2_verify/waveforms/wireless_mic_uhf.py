"""Analogue wireless microphones, signature: a carrier that is on all the time, of constant envelope, frequency-modulated, with one supersonic tone (the tone key or pilot
that opens the receiver's squelch) at a maker's frequency and a maker's deviation.

The measuring is nacw/core/dsp/wbfm.py; nothing of the discriminator output below 15.5 kHz is kept, only three statistics of the deviation.

  * THE TONE (the bound). The strongest bin of the discriminator's periodogram from 24.9 to 33.1 kHz against the noise beside it. For noise a bin is exponential; the mean it is held
    against is itself estimated from m bins, so P <= n (1 + r / m)^-m over the n bins searched (zero-padded bins count as independent, which is on the safe side). Floored at 10^-12.
Conditions, not in the number, because noise is not the only thing with a line:
  * constant envelope: <p^2> / <p>^2 at most KURT_MAX within a millisecond (1 for FM, 2 for noise; 1.45 at about 4 dB in 210 kHz). The pilot of a television station stands in the
    station's own noise-like signal and fails here, although its segment syncs put a line at 2 x 12.94 kHz = 25.87 kHz into the discriminator;
  * on all the time: no millisecond of the window 20 dB under the strongest;
  * the only line from 17 to 40 kHz: another a quarter as strong excludes it (combs, stereo multiplexes with their 19 kHz, pulses, data);
  * the tone's deviation is 1.2 to 9 kHz (published: 2, 3, 5 and 6 kHz), the whole deviation's 99th percentile at most 80 kHz (47 CFR 74.861(e)(3): 75), asked where noise does not set it;
  * its frequency: one of LISTED (32.768, 30.720, 29.997 kHz: quartz) to 4 Hz and what the window resolves; or anywhere from 25 to 32 kHz (Lectrosonics' 256 tones, whose
    list is not public), and then only on a carrier that something else modulates as well: PROGRAMME_MIN_HZ rms and more beside the tone and the noise. A spread-spectrum clock sweeps at
    30 to 33 kHz and carries nothing else.

log10_p_line in the measurements is what those conditions are worth against a line of another origin: the share of the 8.2 kHz searched that the list covers, times the share of four decades of level.
It is 10^-2.8 at 0.02 s and 10^-3.2 at 0.25 s for a listed tone and 10^-0.7 for one of the 256. So 10^-12 says "not noise" and no more; that it is a microphone rests on the
conditions together and on the band stage 1 looked it up in.

Time: 20 ms (min_duration_s) resolve 50 Hz and place a tone to about 5 Hz, enough for the list; a stored look of 20 to 30 ms is long enough from about 8 dB in 200 kHz.
What it cannot tell: whose system it is beyond the tone (32.768 kHz is a watch crystal several makers use), a microphone from a cue receiver's transmitter (IFB), nor one without a tone (first
generation Sennheiser evolution, narrow-band VHF). No check exists in the format: VERIFIED is the ceiling. Digital microphones are another thing (proprietary, not built).

Sources: 47 CFR 74.802, 74.861, 15.236; Shure U2 and UC2 service manuals (tone key: 32.768 kHz crystal; 45 kHz deviation); Lectrosonics IFBR1a data (29.997 kHz, 2 kHz deviation, +-20 kHz),
UM400 manual (256 tones, 25 to 32 kHz), SMWB data (5 kHz deviation, +-75 kHz); tuning procedure of FCC ID BEK9E3UH16 (32.768 and 30.720 kHz, 6 kHz deviation), as a search engine quotes it.
"""
from __future__ import annotations

import math

from ...core.dsp import wbfm
from ...core.extent import MEASURED, STRETCH, Extent
from ...core.types import Event, Level
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "wireless_mic_uhf"

LISTED = {32768.0: "32.768 kHz tone key", 30720.0: "30.720 kHz tone", 29997.0: "29.997 kHz pilot"}
SEARCH_HZ = (24.9e3, 33.1e3)
RANGE_HZ = (24.99e3, 32.01e3)
RANGE_NAME = "one of 256 tones, 25 to 32 kHz"
BESIDE_HZ = (17e3, 40e3)
FLOOR_REACH_HZ = 3e3
TOL_HZ, TOL_PER_S = 4.0, 0.1
LEVEL_HZ = (1.2e3, 9e3)
LEVEL_DECADES = 4.0
OTHER_MAX = 0.25
KURT_MAX = 1.45
STEADY_MIN = 0.01
P99_MAX_HZ, P99_KURT = 80e3, 1.15       # ... asked from about 10 dB in the filter on: below it the discriminator's noise reaches further than any programme
PROGRAMME_MIN_HZ = 1.5e3
LOG10_FLOOR = -12.0


def carrier_fails(a: wbfm.WbfmRows, b: int) -> list[str]:
    """What speaks against a frequency-modulated carrier that is on all the time."""
    f = []
    if a.kurt[b] > KURT_MAX:
        f.append(f"envelope not constant ({a.kurt[b]:.2f})")
    if a.steady[b] < STEADY_MIN:
        f.append("not on all the time")
    if a.p99[b] > P99_MAX_HZ and a.kurt[b] <= P99_KURT:
        f.append(f"deviation {a.p99[b] / 1e3:.0f} kHz")
    return f


def measure(a: wbfm.WbfmRows, b: int, l: wbfm.Line) -> dict:
    tol = TOL_HZ + TOL_PER_S / a.seconds
    near = min(LISTED, key=lambda f: abs(f - l.freq))
    listed = abs(near - l.freq) <= tol
    prog, noise = wbfm.programme_rms(a, b, l)
    fails = carrier_fails(a, b)
    if l.other > OTHER_MAX:
        fails.append(f"another line {l.other:.2g} times as strong")
    if not LEVEL_HZ[0] <= l.amp <= LEVEL_HZ[1]:
        fails.append(f"tone deviation {l.amp / 1e3:.2g} kHz")
    if not listed:
        if not RANGE_HZ[0] <= l.freq <= RANGE_HZ[1]:
            fails.append(f"{l.freq:.0f} Hz is no maker's tone")
        elif prog < max(PROGRAMME_MIN_HZ, noise):
            fails.append(f"a tone at {l.freq:.0f} Hz and nothing else on the carrier ({prog / 1e3:.1f} kHz rms)")
    share = 2 * tol * len(LISTED) / (SEARCH_HZ[1] - SEARCH_HZ[0]) if listed else (RANGE_HZ[1] - RANGE_HZ[0]) / (SEARCH_HZ[1] - SEARCH_HZ[0])
    return {"tone_hz": round(float(near if listed else l.freq), 1), "tone_offset_hz": round(float(l.freq - near), 1) if listed else None, "tone_system": LISTED[near] if listed else RANGE_NAME,
            "tone_deviation_hz": round(l.amp), "programme_rms_hz": round(prog), "log10_p": max(LOG10_FLOOR, l.log10_p()),
            "log10_p_line": round(math.log10(share) + math.log10(math.log10(LEVEL_HZ[1] / LEVEL_HZ[0]) / LEVEL_DECADES), 2), "fails": fails}


class WirelessMicVerifier(Verifier):
    """A supersonic tone on a wide-band FM carrier."""

    waveform_id = WAVEFORM_ID
    name = "Analogue wireless microphone"
    bandwidth_hz = 250e3
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.02
    ceiling = Level.VERIFIED
    signature = ("one supersonic tone at a maker's frequency (32.768, 30.720, 29.997 kHz, or 25 to 32 kHz under a programme) and deviation (1.2 to 9 kHz) on an FM carrier of "
                 "constant envelope that is on all the time")
    false_alarm = ("n (1 + r / m)^-m: the strongest of n periodogram bins from 24.9 to 33.1 kHz over a floor estimated from m, floored at 1e-12: a statement about noise. Constant envelope, "
                   "the only line from 17 to 40 kHz, its deviation and its frequency are conditions; against a line of another origin they are worth 10^-2.8 to 10^-3.2 (listed) or 10^-0.7 (range)")
    sources = ("47 CFR 74.802, 74.861, 15.236", "Shure U2 and UC2 service manuals", "Lectrosonics IFBR1a, UM400, SMWB data", "FCC ID BEK9E3UH16 tuning procedure")
    evidence_form = "window"
    extent = Extent(MEASURED, 0.0, "99 % of the power of the averaged spectrum above its floor: products differ (+-20 to +-75 kHz), the rule allows 200 kHz", STRETCH, "the carrier is on as long as the microphone")
    occupied_hz = 200e3
    rows_native = True
    row_bytes_factor = 12.0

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
        a = wbfm.wbfm_rows(X, fs)
        lines = wbfm.supersonic_line(a, *SEARCH_HZ, FLOOR_REACH_HZ, BESIDE_HZ)
        return [self._result(a, b, lines[b], fc) for b, fc in enumerate(fcs)]

    def _result(self, a, b, line, fc):
        if line is None:
            return self.result(None, evidence="no spectrum above the programme", events=[], search={"n": 1})
        m = measure(a, b, line)
        return window_result(self, a, b, line, fc, m, f"tone {line.freq:.1f} Hz ({m['tone_system']})", m["tone_deviation_hz"])


def window_result(ver, a, b, line, fc, m, what: str, dev: float):
    """The VerifyResult of one row from its measurements (`log10_p`, `fails`): one window event over the band measured."""
    size = {"n": line.n_bins}
    fails, lp = m.pop("fails"), m.pop("log10_p")
    lo, hi = (float(x) for x in a.band[b])
    meas = {"carrier_offset_hz": round(float(a.carrier[b])), "occupied_hz": round(hi - lo), "deviation_p99_hz": round(float(a.p99[b])), "envelope": round(float(a.kurt[b]), 2),
            "cnr_db": round(a.cnr_db(b), 1), "line_db": round(10 * math.log10(max(line.ratio, 1e-12)), 1), "bins": line.n_bins, **m}
    text = f"{what} {meas['line_db']:.0f} dB over the noise, deviation {dev / 1e3:.1f} kHz, carrier {a.carrier[b] / 1e3:+.1f} kHz, {(hi - lo) / 1e3:.0f} kHz wide"
    if lp > VERIFY_MAX_LOG10_PFA:
        return ver.result(None, evidence=f"no line above the noise ({text})", measurements=meas, events=[], search=size)
    if fails:
        return ver.result(None, evidence="refused: " + "; ".join(fails) + f" ({text})", measurements=meas, events=[], search=size)
    ev = [Event(0.0, (a.n + 1) / a.fs, fc + lo, fc + hi, kind="window", window=True, log10_p=lp)]
    pfa = ver.bound_events(ev, size)
    return ver.result(pfa, score=-pfa, evidence=text + f", log10 Pfa {pfa:.1f}; no check exists", measurements=meas, handoff={"carrier_offset_hz": meas["carrier_offset_hz"]}, events=ev, search=size)


VERIFIER = WirelessMicVerifier()
