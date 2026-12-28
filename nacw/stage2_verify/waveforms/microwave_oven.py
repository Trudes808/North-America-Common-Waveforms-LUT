"""Microwave oven (the leakage of its magnetron at 2.45 GHz), signature: one strong carrier without modulation that is on for part of every cycle of the 60 Hz mains (or of every half cycle), beginning
and ending at the same places, and that moves over half a megahertz or more on the same course each time.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on nacw/core/dsp/mains.py. What is published and used:
  * a transformer supply feeds the magnetron in one half of each cycle (at most 8 ms on in 16.7 ms); an inverter supply rectifies both halves and is off for 1 to 2 ms around each zero: US 8,295,773 B2
  * the carrier is moved by the supply's ripple, its AM and FM are sinusoids of the mains frequency, and wide-band transients stand at both ends of the on-time: Taher, Misurac, LoCicero, Ucci (IIT),
    "Microwave oven signal interference mitigation for Wi-Fi communication systems", CCNC 2008; Nassar, Lin, Evans, ICC 2011, on the same model
  * ISM band 2400-2500 MHz without a limit on the radiated energy: 47 CFR 18.301, 18.305(a)

False alarm, two alternatives, the weaker counts:
  * senders whose bursts have nothing to do with the mains: mains.lattice, the binomial tail of the cycles filled at both edges, times all lattices tried
  * a device that sends every 16.667 ms by a clock of its own: it fits the lattice for nothing. It is excluded by conditions, not by the number: the carrier must stand alone in 1.5 MHz (no packet of
    Wi-Fi), stay on 2 to 9 ms, cover MIN_WANDER_HZ within that time (a sender on a channel keeps its carrier to 0.1 MHz) take the same course in every
    cycle, and be gone in between (a sweep that starts again is not). The bound never says more than CAP.
**What it cannot tell from an oven** (2026-12-28, tests/test_negative_sets.py HARD_LIMITS): the carrier of another device that sweeps a megahertz or more in 2 to 9 ms at the mains rate, as a motion sensor or radar that sends one sweep per
frame of 60 or 120 a second does. It meets every condition (9 of 9 verified in the audit); at 50 frames a second, or with a sweep of 0.3 MHz, none does.
No integrity check exists, so this waveform stops at verified. It has not been seen on a recording: the levels and courses it was tried on are its test transmitter's.
"""
from __future__ import annotations

import numpy as np

from ...core.dsp import mains
from ...core.events import span_event
from ...core.extent import BURST, MEASURED, Extent
from ...core.types import Level
from ..base import Verifier

WAVEFORM_ID = "microwave_oven"
MIN_WANDER_HZ, MIN_ALIKE = 0.5e6, 0.7
MIN_CYCLES, MIN_FILLED = 5, 0.5
MAX_GOES_ON = 0.4
CAP = -8.0


def search(T: mains.Track, b: int, seconds: float) -> tuple[list, mains.Fit]:
    ons = mains.on_periods(T, b)
    return ons, mains.lattice(ons, seconds)


class MicrowaveOvenVerifier(Verifier):
    """A carrier switched and pulled by the mains."""

    waveform_id = WAVEFORM_ID
    name = "Microwave oven (magnetron leakage)"
    bandwidth_hz = 24e6
    oversample = 1.25
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.1
    ceiling = Level.VERIFIED
    signature = ("one carrier alone in 1.5 MHz, on for 2 to 9 ms in every cycle (or half cycle) of 60 +- 0.2 Hz at the same place of the cycle, moving 0.5 MHz or more on the same course each time")
    false_alarm = ("binomial tail of the mains cycles whose on-period begins and ends within 0.4 ms of its place, times all lattices tried; never below 10^-8, because a sender with a clock of 16.67 ms "
                   "is excluded by conditions (wander, repeated course, no modulation), not by a number; NOT excluded: a device that sweeps 1 MHz or more in 2 to 9 ms, 60 or 120 times a second")
    sources = ("US 8,295,773 B2 (on-times of the two supplies)", "Taher, Misurac, LoCicero, Ucci, CCNC 2008 (AM and FM at the mains frequency)", "47 CFR 18.301, 18.305(a)")
    extent = Extent(MEASURED, 0.0, "the span the carrier covers in an on-period plus 1.5 MHz; no standard fixes it", BURST, "each on-period, in steps of 70 us; never the whole time")
    evidence_form = "events"
    occupied_hz = 5e6
    rows_native = True
    row_bytes_factor = 3.0
    extra_try = True                   # its record is tied with Bluetooth, Wi-Fi and 802.15.4 records, whose verifiers must not lose their try to it: pipeline.cascade.uses_try

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def bound_events(self, events, search):
        """A track's own on-periods: those on the lattice the whole search found, the same tail over its cycles."""
        k = len({int(e.stats["cycle"]) for e in events})
        if k < MIN_CYCLES or k < MIN_FILLED * float(search.get("cycles", 1)):
            return None
        return max(CAP, min(0.0, mains._tail(int(search["cycles"]) - 1, k - 1, float(search["p"])) + float(search["log10_tries"])))

    search_constants = ("cycles", "p", "log10_tries")

    def _many(self, X, fs, fcs):
        T = mains.track_rows(X, fs)
        return [self._result(T, b, fc, X.shape[1] / fs) for b, fc in enumerate(fcs)]

    def _result(self, T, b, fc, seconds):
        ons, fit = search(T, b, seconds)
        if not fit.members:
            return self.result(None, evidence=f"no carrier that is switched with the mains ({len(ons)} carriers of 2 to 9 ms)", events=[], search={"cycles": 1, "p": 1.0, "log10_tries": 0.0})
        own = [ons[i] for i in fit.members]
        span, alike = mains.wander(own)
        still = mains.goes_on(T, b, own)
        P = fit.period_s
        n = len(ons)
        size = {"cycles": fit.cycles, "p": min(0.9, n / fit.cycles * 2 * mains.EDGE_S / P) * min(0.9, 2 * mains.EDGE_S / (min(mains.ON_S[1], P) - mains.ON_S[0])),
                "log10_tries": float(np.log10(n * mains.STEPS * 2))}
        ev = [span_event(o.t0, o.t1, fc + 0.5 * (o.f.min() + o.f.max()), o.f.max() - o.f.min() + mains.LINE_HZ, "on period", log10_p=float(np.log10(size["p"])),
                         stats={"cycle": int(round((o.t0 - own[0].t0) / P))}) for o in own]
        pfa = self.bound_events(ev, size)
        supply = "inverter" if P < 0.012 else "transformer"
        m = {"on_periods": len(own), "cycles": fit.cycles, "mains_hz": round((0.5 if supply == "inverter" else 1.0) / P, 2), "supply": supply, "on_ms": round(1e3 * float(np.median([o.t1 - o.t0 for o in own])), 2),
             "wander_hz": round(span, -4), "alike": round(alike, 2), "centre_hz": round(fc + float(np.median([np.median(o.f) for o in own])), -4)}
        text = (f"carrier on for {m['on_ms']} ms in {m['on_periods']} of {m['cycles']} {'half ' if supply == 'inverter' else ''}cycles of {m['mains_hz']} Hz, moving {span / 1e6:.1f} MHz each time (alike {alike:.2f})")
        why = [t for t, bad in (("too few cycles", pfa is None), ("the carrier is not switched off", still > MAX_GOES_ON), (f"the carrier stands still ({span / 1e6:.2f} MHz)", span < MIN_WANDER_HZ), (f"its course differs from cycle to cycle ({alike:.2f})", alike < MIN_ALIKE)) if bad]
        if why:
            return self.result(None, evidence="not an oven: " + "; ".join(why) + f" ({text})", measurements=m, events=[], search=size)
        return self.result(pfa, score=float(len(own)), evidence=text + f", log10 Pfa {pfa:.1f}; an oven has no check", measurements=m, handoff={"on_periods": len(own)}, events=ev, search=size)


VERIFIER = MicrowaveOvenVerifier()
