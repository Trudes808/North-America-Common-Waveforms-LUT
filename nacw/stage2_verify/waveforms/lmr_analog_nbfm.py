"""Analogue narrowband FM voice of land-mobile radio (11K0F3E, 16K0F3E), signature: speech on an FM carrier.

What the verifier measures (nacw/core/dsp/nbfm.py): the keyed stretches of the channel, and in each of them
  * frames of 50 ms whose audio (250 to 1800 Hz) repeats itself 75 to 330 times a second: the voiced sounds of speech. Noise, noise-like audio and random data do not repeat;
  * how the repetition rate moves: a voice changes its pitch from syllable to syllable, a clock that sweeps, a comb of lines, an idle pattern or a flag run keep theirs.
Conditions, not in the number: the envelope is constant (a frequency modulation, not AM, PSK, pulses or noise), the deviation is that of a 12.5 or 25 kHz channel, at least
MIN_PITCHES different pitches, no single one in more than SAME_MAX of the voiced frames, and MIN_GLIDES times a slide from one frame to the next (paging idles jump between
rates: FLEX passed for speech in 2 of 6 records before this was asked).

False alarm: the binomial tail of the voiced among the loud frames, P_VOICED each. Audio that does not repeat passes for voiced in fewer than 1 of 1,000 frames (measured:
tests/test_wf_lmr_analog_nbfm.py); P_VOICED = 0.02 is what the bound charges. It is not let below 10^FLOOR a transmission: other sound with a moving pitch, music or a siren, passes as well.

What it cannot tell: whose voice it is, nor the service: the weather channels are left out by their frequencies (noaa_weather_radio), a marine or a railroad channel looks
the same. Speech carries no check, so VERIFIED is the ceiling. The sub-audible tone or code (nacw/core/dsp/subaudible.py) is a parameter of the channel that stage 3 reports.

Sources: 47 CFR 90.207, 90.209, 90.211 (emissions, deviation); the catalogue records lmr_analog_nbfm, ctcss, dcs_cdcss.
"""
from __future__ import annotations

import numpy as np

from ...core.channels import NWR_CHANNELS_HZ
from ...core.dsp import nbfm
from ...core.events import span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ...core.tails import log10_binom_sf
from ...core.types import Level
from ..base import Verifier

WAVEFORM_ID = "lmr_analog_nbfm"

P_VOICED = 0.02
FLOOR = -8.0
MIN_VOICED = 5
MIN_PITCHES, PITCH_APART = 3, 0.05    # different: more than 5 % apart, and not a multiple of each other
SAME_MAX = 0.75
MOSTLY = 0.7                          # where this share of the frames is voiced two pitches will do (a word or two); paging idles between two rates in a third of its frames
MIN_GLIDES, GLIDE_MAX = 3, 1.3         # a voice slides from one pitch to the next, a machine stands or jumps: FLEX 0 to 2 in 62 transmissions, speech 2 to 15, 3 and more in 116 of 119
KURT_MAX = 1.45                       # <p^2> / <p>^2 in the channel: 1.3 at 7 dB, 2 for noise
DEV_HZ = (600.0, 6500.0)              # 99th percentile of the deviation
OCCUPIED_HZ = 11e3
NWR_GUARD_HZ = 6e3


def pitches(p: np.ndarray) -> tuple[int, float]:
    """(different pitches, share of the commonest) among the voiced frames' pitches; a frame read at a multiple or a fraction of another's rate counts as the same."""
    left, n, top = np.asarray(p, dtype=float), 0, 0
    total = max(len(left), 1)
    while len(left):
        r = left[:, None] / left[None, :]
        r = np.maximum(r, 1 / r)
        same = np.abs(r / np.round(r) - 1) <= PITCH_APART
        k = same.sum(axis=0)
        j = int(k.argmax())
        top = max(top, int(k[j]))
        left = left[~same[:, j]]
        n += 1
    return n, top / total


def glides(voiced: list, fa: float) -> int:
    """Neighbouring voiced frames between which the pitch slides: by more than the reading's step, by less than GLIDE_MAX."""
    n = 0
    for (i, f), (j, g) in zip(voiced, voiced[1:]):
        n += j - i == 1 and abs(fa / f - fa / g) >= 1.5 and max(f, g) / min(f, g) <= GLIDE_MAX
    return int(n)


def measure(a: "nbfm.NbfmRows", v: "nbfm.Voiced", dev: np.ndarray, s: int) -> dict:
    p = np.array([x[1] for x in v.voiced[s]])
    n, top = pitches(p)
    slide = glides(v.voiced[s], a.fa)
    k, F = len(p), int(v.frames[s])
    m = {"voiced": k, "frames": F, "pitches": n, "glides": slide, "commonest_pitch": round(top, 2), "envelope": round(float(a.kurt[s]), 2), "deviation_p99_hz": round(float(dev[s])),
         "cnr_db": round(float(a.cnr_db[s]), 1), "log10_p": max(FLOOR, log10_binom_sf(k, F, P_VOICED)) if F else 0.0}
    f = []
    if m["envelope"] > KURT_MAX:
        f.append(f"envelope not constant ({m['envelope']:.2f})")
    if not DEV_HZ[0] <= dev[s] <= DEV_HZ[1]:
        f.append(f"deviation {dev[s]:.0f} Hz")
    if k < MIN_VOICED:
        f.append(f"{k} of {F} frames voiced")
    elif top > SAME_MAX or n < (MIN_PITCHES if k < MOSTLY * F else 2):
        f.append(f"the pitch stands still ({n} pitches, {100 * top:.0f} % at one)")
    elif slide < MIN_GLIDES:
        f.append(f"the pitch jumps and does not slide ({slide} glides)")
    m["fails"] = f
    return m


def search(X, fs: float) -> tuple:
    """(stretches, their voiced frames, their deviation) of every row of X (B, N)."""
    a = nbfm.nbfm_rows(X, fs)
    return a, nbfm.voiced(a), nbfm.deviation(a)


class LmrAnalogNbfmVerifier(Verifier):
    """Speech on a constant-envelope FM carrier."""

    waveform_id = WAVEFORM_ID
    name = "Analogue land-mobile FM voice"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.5
    ceiling = Level.VERIFIED
    extra_try = True                  # tried besides the ladder's four
    signature = (f"keyed carrier of constant envelope and land-mobile deviation whose audio is voiced: 50 ms frames that repeat 75 to 330 times a second, at {MIN_PITCHES} "
                 "different pitches or more")
    false_alarm = (f"binomial tail of the voiced among the loud 50 ms frames at {P_VOICED} each (below 0.001 measured on audio that does not repeat), not below 10^{FLOOR:.0f} a "
                   "transmission; constant envelope, deviation and a pitch that moves are conditions")
    sources = ("47 CFR 90.207, 90.209, 90.211", "docs/catalog/03_lmr_paging_amateur.yaml: lmr_analog_nbfm")
    evidence_form = "events"
    extent = Extent(STANDARD, 11e3, "emission designator 11K0F3E (47 CFR 90.207, 90.209): Carson, 2 x (2.5 + 3.0) kHz",
                    FRAMES, "the keyed carrier, measured to 5 ms", keyed=True)
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 12.0            # 3.6 measured, 20 rows of one or two transmissions; more with many short ones

    def centres(self, em, cand=None):
        return [f for f in super().centres(em, cand) if min(abs(f - c) for c in NWR_CHANNELS_HZ) > NWR_GUARD_HZ]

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
        a, v, dev = search(X, fs)
        per = [[] for _ in fcs]
        for s in range(len(a)):
            m = measure(a, v, dev, s)
            if min(abs(fcs[int(a.row[s])] + a.carrier[s] - c) for c in NWR_CHANNELS_HZ) <= NWR_GUARD_HZ:
                m["fails"].append("a weather channel's carrier")
            per[int(a.row[s])].append((s, m))
        return [self._result(fc, q, a) for fc, q in zip(fcs, per)]

    def _result(self, fc, found, a):
        good = [(s, m) for s, m in found if not m["fails"]]
        size = {"n": max(len(found), 1)}
        ev = [span_event(a.t0[s], a.t1[s], fc + a.carrier[s], OCCUPIED_HZ, "transmission", log10_p=m["log10_p"], stats={"voiced": m["voiced"], "frames": m["frames"]}) for s, m in good]
        if not found:
            return self.result(None, evidence="no carrier keyed on the channel", events=[], search=size)
        s, m = min(good or found, key=lambda q: (q[1]["log10_p"], -q[1]["frames"]))
        meas = {"carrier_offset_hz": round(float(a.carrier[s])), "transmissions": len(good), "keyed_s": round(float(sum(a.t1[i] - a.t0[i] for i, _ in good)), 3),
                **{k: x for k, x in m.items() if k not in ("fails", "log10_p")}}
        text = f"carrier {a.carrier[s]:+.0f} Hz, {a.t1[s] - a.t0[s]:.2f} s: {m['voiced']} of {m['frames']} frames voiced at {m['pitches']} pitches, deviation {m['deviation_p99_hz']} Hz"
        if not good:
            return self.result(None, evidence="not voice: " + "; ".join(m["fails"]) + f" ({text})", measurements=meas, events=[], search=size)
        pfa = self.bound_events(ev, size)
        return self.result(pfa, score=-pfa, evidence=text + f", log10 Pfa {pfa:.1f}; speech carries no check", measurements=meas,
                           handoff={"_audio": a, "_stretches": [i for i, _ in good]}, events=ev, search=size)


VERIFIER = LmrAnalogNbfmVerifier()
