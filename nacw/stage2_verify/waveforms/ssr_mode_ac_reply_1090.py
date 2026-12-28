"""Mode A / C replies at 1090 MHz, signature: two framing pulses 20.3 us apart with every pulse between them on the 1.45 us grid, all of 0.45 us and equal,
the middle place empty and the reply standing alone.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). core/dsp/pulse_edges.py lists the pulses of the band by their leading edges, widths and
levels; core/dsp/ssr.py finds the replies among them and says what one is worth: against pulses at random instants 10^-1.8 to 10^-8, growing with the number
of pulses in it, over every pulse of the record as a possible first one. **A single reply of three or four pulses does not verify; one with five or more in a
quiet record, or two ordinary ones, do.** Noise is covered by the same bound: its peaks are pulses at random instants. Equal replies in a row are
reported and not counted.

What does not pass, and why: a Mode S reply (a pulse in every microsecond, half of them off the 1.45 us grid, and of 0.5 or 1 us), DME pairs and radar pulses (their
width; nothing 20.3 us later), a pulse train of constant interval (a pulse before F1 or after F2 within 3 us, or no pulse between them: the code without a pulse is
never counted), on-off keying (pulses run together).
The codes are read in process to tell equal replies; they are never returned.
Sources: ICAO Annex 10 Vol IV 3.1.1.2, 3.1.1.6 (as reproduced in CAD 10 Vol IV; catalogue record ssr_mode_ac_reply_1090).
"""
from __future__ import annotations

import numpy as np

from ...core.dsp import pulse_edges, ssr
from ...core.dsp.fsk import lowpass
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier

WAVEFORM_ID = "ssr_mode_ac_reply_1090"
REPLY_US = ssr.FRAME_US + 0.45
OCCUPIED_HZ = 3e6
CUT_HZ, TAPS = 2.5e6, 65             # the receive filter: a 0.45 us pulse and a carrier 1 MHz off pass it whole, one 3 MHz off at half its amplitude
FLOOR = 5.0                         # a pulse's power, averaged over 0.4 us, over the noise's mean
MIN_INFO = 1                        # the code without a pulse is two pulses 20.3 us apart: not counted


def search(X, fs: float) -> list:
    """The pulses of every row after the receive filter."""
    return pulse_edges.pulses(lowpass(X, fs, CUT_HZ, TAPS), fs, floor=FLOOR)


class ModeACVerifier(Verifier):
    """Mode A / C replies: framing pulses, grid, widths, equal levels."""

    waveform_id = WAVEFORM_ID
    name = "SSR Mode A / C reply"
    bandwidth_hz = 8e6                  # replies are up to 3 MHz off 1090 (3.1.1.2.2)
    oversample = 1.3
    centre_rule = "fixed:1090e6"
    min_snr_db = 0.0
    min_duration_s = 1e-3
    extra_try = True
    signature = "pulses of 0.45 us, F1 and F2 20.3 us apart, those between them on the 1.45 us grid, X empty, equal levels, nothing else within 3 us"
    false_alarm = ("against pulses at random instants (noise peaks too): (j + 1) a (12 a)^j a reply, a = 0.36 / 20.3, j its information pulses, times every pulse of the record; "
                   "Poisson form over the replies; repetition not counted")
    sources = ("ICAO Annex 10 Vol IV 3.1.1.2, 3.1.1.6",)
    evidence_form = "events"
    extent = Extent(STANDARD, 4.4e6, "0.45 us pulses (ICAO Annex 10 vol IV, 3.1.1.6): the main lobe, null to null",
                    BURST, "framing pulse to framing pulse, 20.75 us")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 6.0

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, p in zip(ids, search(stack_rows(X, ids, n), fs)):
                out[i] = self._result(p, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        return self._result(search(iq[None, :], fs)[0], fc)

    def _result(self, p, fc):
        r = [x for x in ssr.replies(p) if x.n >= MIN_INFO]
        size = {"n": max(len(p.t), 1)}
        ev = [span_event(x.t, x.t + REPLY_US * 1e-6, fc, OCCUPIED_HZ, "reply", log10_p=x.log10_p, stats={"pulses": x.n + 2}) for x in r]
        meas = {"pulses": len(p.t), "replies": len(r)}
        if not r:
            return self.result(None, evidence=f"no Mode A / C reply among {len(p.t)} pulses", measurements=meas, events=[], search=size)
        again, run = ssr.equal_runs(r)
        meas.update(equal_to_one_before=again, longest_run=run, spi=sum(x.spi for x in r), altitude_like=sum(ssr.altitude_like(x.code) for x in r),
                    level_db=round(float(np.median([x.p_db for x in r])), 1), info_pulses=round(float(np.mean([x.n for x in r])), 1))
        pfa = self.bound_events(ev, size)
        return self.result(pfa, score=len(r), evidence=f"{len(r)} replies among {len(p.t)} pulses ({meas['info_pulses']:.1f} pulses between the frames on average), longest run of equal "
                           f"replies {run}, log10 Pfa {pfa:.1f}; a reply carries no check", measurements=meas, handoff={"replies": len(r)}, events=ev, search=size)


VERIFIER = ModeACVerifier()
