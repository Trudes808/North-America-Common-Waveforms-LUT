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
the same. Speech carries no check, so VERIFIED is the ceiling.

The second look (nacw/core/dsp/subaudible.py): a transmission in which nobody speaks, or too little, has no voiced frames, and yet most of them carry the squelch signalling of
analogue land mobile: a CTCSS tone or the repeated word of a digital coded squelch (DCS). Where the speech test fails on a carrier of constant envelope, that signalling is looked for, below
300 Hz only. A DCS word verifies the transmission by itself (`by`: "dcs" in place of "speech"). A tone does not: it is reported (`ctcss_hz` in the measurements, and in the evidence) and the level stays
candidate, because every steady line within 0.5 % of a listed tone is one to it, two in five of all lines, and carriers of digital voice have such lines (TONE_VERIFIES). It is no waveform id of its own: the same carrier, channel and box, and the speech over it
belongs to it. Its bound is the chance that noise, the residue of speech or a drifting carrier hold one of the 51 tones in frequency and phase through the pieces of 140 ms, or repeat one of
the 104 words, floored at 10^FLOOR_TONE and 10^FLOOR_DCS, and charged for the three ways to verify. A tone needs 0.74 s of keyed
carrier (five pieces), a code 0.58 s (three words of 171 ms, and the edges); a cut of 0.5 s (min_duration_s) is speech's own need. The tone's number holds against noise, speech and drift only. Mains hum is left out by its frequencies, combs of lines (the frame rates of digital voice: 100.0, 200.0 and 233.3 Hz are multiples of 1 / 60 ms) by the share of one line and by the data over them.

Sources: 47 CFR 90.207, 90.209, 90.211 (emissions, deviation); the catalogue records lmr_analog_nbfm, ctcss, dcs_cdcss.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.channels import NWR_CHANNELS_HZ
from ...core.dsp import nbfm
from ...core.dsp.subaudible import subaudible
from ...core.events import span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ...core.tails import log10_binom_sf
from ...core.types import Level
from ..base import Verifier

WAVEFORM_ID = "lmr_analog_nbfm"

P_VOICED = 0.02
FLOOR = -8.0
FLOOR_DCS = -4.8                      # what a code word is worth against a sender that repeats itself: 2,392 of the 2^23 words, one word tried (10^-3.54); a sender at 134.4 bit/s whose frame of 4 to
                                      # 64 bits comes back after 171.1 ms (0.0153 of 30,000; at a rate of its own 0.003 to 0.0045); WAYS. More repeats do not lower it
DCS_VERIFIES = True                   # False: a code is only reported, like a tone
FLOOR_TONE = -5.0                     # another steady line at a listed tone: only its frequency, strength and purity speak against it
TONE_VERIFIES = False                 # a tone is measured and reported, the level stays candidate: 108 of 300 steady lines placed at random in 60 to 260 Hz pass for a listed one
TONE_WEIGHT = 1.0                     # ... and counts among the measured fields that agree with the record as much as the deviation does (core.library.DESCRIPTOR_WEIGHTS): it is worth 1.3 bits
OVER_VOICE = 2.0                      # two pitches will do for speech only where the power below 262 Hz is no more than this times that of 300 to 1200 Hz: hum of two mains lines gives two
QUIET, SOME_VOICED = 0.5, 0.15         # a tone verifies where the voice band is quiet (power below 262 Hz over that of 300 to 1200 Hz), or where some of its frames are voiced: a data carrier
                                      # is as loud as speech there (0.18 to 0.30 on air) and never voiced
WAYS = 3                              # speech, tone, code
MIN_VOICED = 5
MIN_PITCHES, PITCH_APART = 3, 0.05    # different: more than 5 % apart, and not a multiple of each other
SAME_MAX = 0.75
MOSTLY = 0.7                          # where this share of the frames is voiced two pitches will do (a word or two); paging idles between two rates in a third of its frames
MIN_GLIDES, GLIDE_MAX = 3, 1.3         # a voice slides from one pitch to the next, a machine stands or jumps: FLEX 0 to 2 in 62 transmissions, speech 2 to 15, 3 and more in 116 of 119
KURT_MAX = 1.45                       # <p^2> / <p>^2 in the channel: 1.3 at 7 dB, 2 for noise
KURT_SUB = 1.6                        # ... for the second look, whose own test is the stronger: 4.5 dB (tests/test_wf_lmr_subaudible.py)
DEV_HZ = (600.0, 6500.0)              # 99th percentile of the deviation
DEV_SUB_HZ = 200.0                    # ... of a carrier with nothing but its tone or code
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
    m["by"] = "speech"
    return m


def second_look(m: dict, r: dict, dev: float) -> None:
    """A stretch whose speech test failed, judged by its sub-audible signalling (subaudible's result r)."""
    lp = r.get("log10_p", 0.0)
    by = "dcs" if r.get("dcs") else "ctcss"
    if m["envelope"] > KURT_SUB or not DEV_SUB_HZ <= dev <= DEV_HZ[1]:
        return
    data = r.get("over_voice", 0.0) < QUIET and m["voiced"] < max(2, SOME_VOICED * m["frames"])
    if lp >= 0 or (by == "ctcss" and (data or not TONE_VERIFIES)) or (by == "dcs" and not DCS_VERIFIES):
        if r.get("ctcss_hz") and lp + math.log10(WAYS) <= -4 and not data:        # what a best guess is raised by (pipeline.cascade._supported)
            m["supports"] = {"name": "ctcss_tone", "weight": TONE_WEIGHT, "evidence": sub_text(r) + ", not proof: other steady lines lie as near a listed tone"}
        if r.get("ctcss_hz"):
            m["ctcss_hz"] = r["ctcss_hz"]
        if r.get("ctcss_hz") or r.get("dcs"):
            m["fails"].append(sub_text(r) + (": data over it" if lp < 0 and TONE_VERIFIES else ": a multiple of the mains frequency" if r.get("mains") else ": not enough by itself"))
        return
    m.update(by=by, log10_p=max(FLOOR_DCS if by == "dcs" else FLOOR_TONE, lp + math.log10(WAYS)), fails=[])


def sub_text(r: dict) -> str:
    if r.get("ctcss_hz"):
        return f"CTCSS {r['ctcss_hz']:.1f} Hz in {r['tone_pieces']} of {r['pieces']} pieces of 140 ms, {r['line_dev_hz']} Hz of deviation"
    if r.get("dcs"):
        return f"a DCS word {r['dcs_words']} times, {r['dcs_wrong']} of {r['dcs_bits']} bits wrong"
    return "no sub-audible tone or code"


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
                 "different pitches or more; or, without speech, a DCS word that repeats, below 300 Hz (a CTCSS tone is reported and does not verify)")
    false_alarm = (f"binomial tail of the voiced among the loud 50 ms frames at {P_VOICED} each (below 0.001 measured on audio that does not repeat), not below 10^{FLOOR:.0f} a "
                   f"transmission; constant envelope, deviation and a pitch that moves are conditions. Without speech: noise, speech residue or drift "
                   f"repeating one of 104 DCS words, times {WAYS} ways to verify, not below 10^{FLOOR_DCS:.1f}: against a sender that repeats itself the word counts once (10^-3.5), and that it does so after "
                   "171.1 ms (10^-1.8 or less, measured)")
    sources = ("47 CFR 90.207, 90.209, 90.211", "docs/catalog/03_lmr_paging_amateur.yaml: lmr_analog_nbfm", "ETSI TS 103 236 V1.1.1 (CTCSS, DCS)")
    evidence_form = "events"
    extent = Extent(STANDARD, 11e3, "emission designator 11K0F3E (47 CFR 90.207, 90.209): Carson, 2 x (2.5 + 3.0) kHz",
                    FRAMES, "the keyed carrier, measured to 5 ms", keyed=True)
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 12.0            # 3.6 measured, 20 rows of one or two transmissions; more with many short ones

    def centres(self, em, cand=None):
        return [f for f in super().centres(em, cand) if min(abs(f - c) for c in NWR_CHANNELS_HZ) > NWR_GUARD_HZ]

    def bound_events(self, events, search):
        """Transmissions with speech each count. Those with a code word count as one, the best: it is one sender's one word, however often it is keyed."""
        dcs = sorted((e for e in events if e.stats.get("by") == "dcs"), key=lambda e: e.log10_p)[:1]
        ps = [super(LmrAnalogNbfmVerifier, self).bound_events(q, search) for q in ([e for e in events if e.stats.get("by") != "dcs"], dcs) if q]
        return min(ps, default=None)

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
        ms = [measure(a, v, dev, s) for s in range(len(a))]
        sub = subaudible(a) if any((m["fails"] or m["pitches"] == 2) and m["envelope"] <= KURT_SUB for m in ms) else None      # (stage 3 asks for it itself where nobody needed it here)
        a.sub = sub
        for s, m in enumerate(ms):
            if sub is not None and not m["fails"] and m["pitches"] == 2 and sub[s].get("over_voice", 0.0) > OVER_VOICE:
                m["fails"].append(f"two pitches, and {sub[s]['over_voice']:.0f} times the power below the voice band")
            if m["fails"] and sub is not None:
                second_look(m, sub[s], float(dev[s]))
            if min(abs(fcs[int(a.row[s])] + a.carrier[s] - c) for c in NWR_CHANNELS_HZ) <= NWR_GUARD_HZ:
                m["fails"].append("a weather channel's carrier")
            per[int(a.row[s])].append((s, m))
        return [self._result(fc, q, a) for fc, q in zip(fcs, per)]

    def _result(self, fc, found, a):
        good = [(s, m) for s, m in found if not m["fails"]]
        size = {"n": max(len(found), 1)}
        ev = [span_event(a.t0[s], a.t1[s], fc + a.carrier[s], OCCUPIED_HZ, "transmission", log10_p=m["log10_p"], stats={"voiced": m["voiced"], "frames": m["frames"], "by": m["by"]}) for s, m in good]
        if not found:
            return self.result(None, evidence="no carrier keyed on the channel", events=[], search=size)
        s, m = min(good or found, key=lambda q: (q[1]["log10_p"], -q[1]["frames"]))
        meas = {"carrier_offset_hz": round(float(a.carrier[s])), "transmissions": len(good), "keyed_s": round(float(sum(a.t1[i] - a.t0[i] for i, _ in good)), 3),
                **{k: x for k, x in m.items() if k not in ("fails", "log10_p")}}
        text = f"carrier {a.carrier[s]:+.0f} Hz, {a.t1[s] - a.t0[s]:.2f} s: {m['voiced']} of {m['frames']} frames voiced at {m['pitches']} pitches, deviation {m['deviation_p99_hz']} Hz"
        if m["by"] != "speech":
            text = f"carrier {a.carrier[s]:+.0f} Hz, {a.t1[s] - a.t0[s]:.2f} s: {sub_text(a.sub[s])}; {m['voiced']} of {m['frames']} frames voiced"
        if not good:
            return self.result(None, evidence="not voice: " + "; ".join(m["fails"]) + f" ({text})", measurements=meas, events=[], search=size)
        pfa = self.bound_events(ev, size)
        return self.result(pfa, score=-pfa, evidence=text + f", log10 Pfa {pfa:.1f}; " + ("speech carries no check" if m["by"] == "speech" else "neither tone nor code carries a check that confirms"), measurements=meas,
                           handoff={"_audio": a, "_stretches": [i for i, _ in good]}, events=ev, search=size)


VERIFIER = LmrAnalogNbfmVerifier()
