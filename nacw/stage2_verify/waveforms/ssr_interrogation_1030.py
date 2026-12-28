"""Secondary-radar interrogations at 1030 MHz, civil formats only (ICAO Annex 10 Vol IV): Mode A, Mode C, the all-calls with P4, Mode S uplink. Signature: their pulses in their places, and for
Mode S the differential phase keying inside P6.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); nacw/core/dsp/ssr_uplink.py holds the formats and says what each is worth:

  Mode A / C    P1 and P3 of 0.8 us 8 or 21 us apart, P2 or P4 in place, nothing else near. Against pulses at random instants 10^-1.4 without P2, 10^-2.9 with it, 10^-4.1 with P4, times every
                pulse of the record: one proves nothing, a radar's or an aircraft's run of them (three with P2 in a quiet record) does
  Mode S        behind P1 - P2 a pulse of 16.25 or 30.25 us that changes its phase by 0 or 180 degrees every 0.25 us: 56 or 112 changes, each near one of the two by chance in 0.32 of
                cases, so 10^-27 or less; capped at 10^-12, because something else that is keyed at 4 Mbit/s behind two such pulses would do it too. One is enough
An addressed Mode S interrogation cannot be checked without the aircraft's address; one to everybody can (stage 3).
Any other spacing or format of this frequency is passed over without a word.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ...core.dsp import pulse_edges, ssr_uplink
from ...core.dsp.fsk import lowpass
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier, poisson_bound

WAVEFORM_ID = "ssr_interrogation_1030"
CUT_HZ, TAPS = 4.2e6, 49
FLOOR = 5.0
OCCUPIED_HZ = 6e6
MODE_S_FLOOR = -12.0


def search(y, fs: float, p) -> list:
    """The interrogations of one filtered row y among its pulses p, in time order; a pattern of pulses inside a Mode S interrogation is part of that."""
    s, _ = ssr_uplink.mode_s(y, fs, p)
    taken = [(x.t - 1e-6, x.t + x.end_us * 1e-6) for x in s]
    return sorted(s + [x for x in ssr_uplink.pulse_formats(p) if not any(a <= x.t <= b for a, b in taken)], key=lambda x: x.t)


class SsrInterrogationVerifier(Verifier):
    """Pulse patterns and P6 keying of civil interrogations."""

    waveform_id = WAVEFORM_ID
    name = "SSR interrogation (Mode A / C / S)"
    bandwidth_hz = 10e6
    oversample = 1.5
    centre_rule = "fixed:1030e6"
    min_snr_db = 0.0
    min_duration_s = 1e-3
    signature = "P1 - P3 8 or 21 us with P2 / P4 in place, or P1 - P2 2 us and a P6 of 16.25 or 30.25 us keyed by 180 degrees at 4 Mbit/s"
    false_alarm = "pulses at random instants falling on the places of a format (n! (0.44 / 24.5)^n x 2), and the binomial tail of P6's phase changes (0.32 each), over every pulse of the record; Poisson form"
    sources = ("ICAO Annex 10 Vol IV 3.1.1.1-3.1.1.5, 3.1.2.1 (as reproduced in CAD 10 Vol IV; catalogue)",)
    evidence_form = "events"
    extent = Extent(STANDARD, 6e6, "0.8 us pulses and 0.25 us phase chips (ICAO Annex 10 vol IV, 3.1.1.4 and 3.1.2.1): nine tenths of the power",
                    BURST, "P1 to P3 or P4, or to the end of P6")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 6.0

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            y = lowpass(stack_rows(X, ids, n), fs, CUT_HZ, TAPS)
            for b, (i, p) in enumerate(zip(ids, pulse_edges.pulses(y, fs, floor=FLOOR))):
                out[i] = self._result(y[b], fs, p, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        y = lowpass(iq[None, :], fs, CUT_HZ, TAPS)
        return self._result(y[0], fs, pulse_edges.pulses(y, fs, floor=FLOOR)[0], fc)

    def _result(self, y, fs, p, fc):
        found = search(y, fs, p)
        size = {"n": max(len(p.t), 1)}
        ev = [span_event(x.t, x.t + x.end_us * 1e-6, fc, OCCUPIED_HZ, "interrogation", log10_p=max(x.log10_p, MODE_S_FLOOR), stats={"format": x.kind}) for x in found]
        if not found:
            return self.result(None, evidence=f"no interrogation among {len(p.t)} pulses", measurements={"pulses": len(p.t)}, events=[], search=size, handoff={"_found": []})
        n = Counter(x.kind for x in found)
        pfa = poisson_bound([e.log10_p for e in ev], size["n"])
        return self.result(pfa, score=len(found), evidence=", ".join(f"{k} {('Mode ' + f) if len(f) == 1 else f}" for f, k in sorted(n.items())) + f" interrogations among {len(p.t)} pulses, log10 Pfa {pfa:.1f}",
                           measurements={"pulses": len(p.t), "formats": dict(n), "level_db": round(float(np.median([x.level_db for x in found])), 1)},
                           handoff={"_found": found}, events=ev, search=size)


VERIFIER = SsrInterrogationVerifier()
