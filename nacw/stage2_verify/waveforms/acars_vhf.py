"""ACARS on VHF, signature: on an AM carrier, 2400 bit/s minimum-shift keying of 1200 / 2400 Hz, the characters SYN SYN SOH and behind them characters of odd parity.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py). core/dsp/am.py finds the carrier and its keyed stretches (0.06 s and more), core/dsp/acars.py demodulates the audio
and reads the characters. A hit's term is

    P(24 random bits within e errors of the sync, either polarity)  x  P(at most b of n random characters have even parity),

n the characters from the mode to ETX or ETB (13 at least in a whole block), times every sample of the stretch as a place for the sync. A 1200 / 2400 Hz keying with another
content (the null that counts: noise gives no such correlation) passes with that probability; the sync alone, found anywhere in a second, is worth 10 bits and never verifies.
Voice, an unmodulated carrier and VDL2 have no keying that holds the phase of 24 bits.
Sources: acarsdec (msk.c, acars.c), libacars via the catalogue record acars_vhf; channels 47 CFR 87.173. ARINC 618 itself was not read.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import acars, am
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_ball

WAVEFORM_ID = "acars_vhf"
BAND_HZ = 8e3
MIN_CHARS = 12
MIN_STRETCH_S = 0.06
LINES, LINE_SEP_HZ, REACH_HZ = 4, 250.0, 4e3      # transmissions of different aircraft follow each other on carriers up to 2.7 kHz (20 ppm) off; every line tried is in the search


def log10_block(b: acars.Block) -> float:
    n = len(b.chars)
    return log10_ball(len(acars.SYNC), b.sync_errors) - (len(acars.SYNC) - 1) * LOG10_2 + log10_ball(n, b.bad) - n * LOG10_2


def search(X, fs: float) -> tuple:
    """(carriers, the audio of their keyed stretches, the blocks in it, the places searched per stretch) of every row of X (B, N)."""
    a = am.am_rows(X, fs, reach_hz=REACH_HZ, n_lines=LINES, sep_hz=LINE_SEP_HZ, min_s=MIN_STRETCH_S, trim=False)
    m = acars.audio(a)
    return (a, m, *acars.blocks(m))


class AcarsVerifier(Verifier):
    """ACARS blocks on an AM carrier."""

    waveform_id = WAVEFORM_ID
    name = "ACARS (VHF, AM-MSK)"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "raster:25e3:118.0e6:12.6e3"
    min_snr_db = 0.0
    min_duration_s = 0.1
    signature = "AM carrier, 2400 bit/s MSK of 1200 / 2400 Hz, SYN SYN SOH, characters of odd parity up to ETX or ETB"
    false_alarm = "24-bit sync within 2 errors in either polarity times the binomial tail of the parity of the characters behind it, over every sample of the keyed stretches (8 a bit); Poisson form"
    sources = ("TLeconte/acarsdec msk.c, acars.c", "szpajder/libacars acars.c", "47 CFR 87.173")
    evidence_form = "events"
    extent = Extent(STANDARD, 6e3, "AM of 2400 bit/s MSK about 1800 Hz (ARINC 618): 2 x (1800 + 1200) Hz",
                    NOT_STATED, "the block is placed; the carrier is keyed up to 128 characters before it")
    occupied_hz = BAND_HZ
    rows_native = True
    row_bytes_factor = 16.0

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
        a, m, found, win = search(X, fs)
        per, size = [[] for _ in fcs], [0.0] * len(fcs)
        for s, r in enumerate(m.carrier):
            size[int(a.row[r])] += float(win[s])
        for b in found:
            r = int(m.carrier[b.stretch])
            if len(b.chars) >= MIN_CHARS and b.bad <= len(b.chars) / 8:
                per[int(a.row[r])].append((float(a.f0[r]), float(a.line_db[r]), b))
        return [self._result(fc, q, n) for fc, q, n in zip(fcs, per, size)]

    def _result(self, fc, hits, places):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no SYN SYN SOH with characters behind it" + ("" if places else " (no carrier)"), events=[], search=size,
                               handoff={"_blocks": []})
        ev = [span_event(b.t0, max(b.t1, b.t0 + 1e-3), fc + f, BAND_HZ, "block", log10_p=log10_block(b), stats={"characters": len(b.chars), "parity_errors": b.bad}) for f, _, b in hits]
        pfa = self.bound_events(ev, size)
        n, bad = sum(len(b.chars) for _, _, b in hits), sum(b.bad for _, _, b in hits)
        meas = {"channel_mhz": round(fc / 1e6, 4), "carrier_offset_hz": round(hits[0][0]), "line_db": round(hits[0][1], 1), "blocks": len(hits), "characters": n, "parity_errors": bad}
        return self.result(pfa, score=len(hits), evidence=f"{len(hits)} ACARS blocks (SYN SYN SOH), {n - bad} of {n} characters with odd parity, log10 Pfa {pfa:.1f}", measurements=meas,
                           handoff={"_blocks": [(f, b, e.log10_p) for (f, _, b), e in zip(hits, ev)]}, events=ev, search=size)


VERIFIER = AcarsVerifier()
