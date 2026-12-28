"""Lockheed Martin LMS-6 radiosonde, the 403 MHz model (400.25 to 405.875 MHz), signature: the CCSDS sync marker through the CCSDS convolutional code, in 2-FSK at 4800 coded bits a second.

  word        the 64 coded bits of 0x1ACFFC1D behind an octet of zeros, which these sondes send between two blocks
  search      the discriminator behind a one-bit mean (nacw.core.dsp.fm_sync), the word fitted at every sample with its own carrier offset and deviation, either polarity; MAX_ERR bits wrong at most
  block       one marker every 4160 coded bits (867 ms), an octet of zeros between two blocks; the spacing is measured, reported and not charged as evidence

False alarm. V(64, e) / 2^64, tier e charged MAX_ERR + 1; N = samples searched x 2; Poisson form over markers. One marker without an error in a second: 10^-13.8.
What it does not tell: the marker and both codes are a standard of space telemetry. Another sender of such blocks at 4800 bit/s in FSK would verify; stage 3 tells it apart, by the order of the bits in
an octet (nacw/core/fec/ccsds.py).
A look of 20 to 30 ms verifies when a marker lies whole in it (13.3 ms of every 867 ms; 3, 6 and 9 of 200 looks of 20, 25 and 30 ms).

Sources: CCSDS 131.0-B (marker, codes); rs1729/RS lms6/README.md (that this sonde uses them; no code read); RECESSIM wiki, LMS-6 (the 16 carriers in steps of 375 kHz, FSK, 16K8F1D).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ...core.fec import ccsds
from ..base import LOG10_2, Verifier, log10_ball

WAVEFORM_ID = "radiosonde_lms6"
BAUD, HALF_HZ = 4800.0, 5.5e3
WORD = ccsds.coded(ccsds.MARKER_BITS)           # behind an octet of zeros
MAX_ERR = 6
RHO_MIN = 0.55
UNIT_HZ = (1200.0, 5000.0)
BLOCK = 2 * ccsds.BLOCK_BITS                    # coded bits of a block, and from one to the next
PERIOD = BLOCK + 16
OCCUPIED_HZ = 16.8e3


def word_log10_p(e: int) -> float:
    return log10_ball(len(WORD), e) - len(WORD) * LOG10_2 + math.log10(MAX_ERR + 1)


def search(X, fs: float) -> tuple:
    """([markers of each row], places a row, seconds). A marker: {bit (coded bit of the row where its block begins), dc, unit, err}."""
    b = fm_sync.symbols(X, fs, BAUD, HALF_HZ)
    h = fm_sync.find(b, 2.0 * WORD - 1.0, RHO_MIN, len(WORD), UNIT_HZ, sign=0)
    out: list[list[dict]] = [[] for _ in range(X.shape[0])]
    if len(h):
        v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, len(WORD))
        err = to_host(((v > 0) != xp_of(v).asarray(WORD > 0)).sum(axis=1))
        for r, s, d, u, e in zip(h.row, h.sample, h.dc, h.unit, err):
            if e <= MAX_ERR:
                out[int(r)].append({"bit": float(s) / b.sps, "dc": float(d), "unit": float(u), "err": int(e)})
    return out, 2 * h.places, b.f.shape[1] / b.fs


class Lms6Verifier(Verifier):
    """The coded sync marker of LMS-6 blocks."""

    waveform_id = WAVEFORM_ID
    name = "Lockheed Martin LMS-6 radiosonde, 403 MHz"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.0125
    signature = f"the 64 coded bits of the CCSDS marker 0x1ACFFC1D (rate 1/2, constraint length 7; at most {MAX_ERR} wrong) in 2-FSK at 4800 bit/s of 1.2 to 5 kHz deviation"
    false_alarm = ("V(64, e) / 2^64 over every sample (8 a bit), both polarities, tiers charged; Poisson form over markers; another FSK sender of CCSDS blocks at this rate is not told apart before stage 3")
    sources = ("CCSDS 131.0-B (marker and codes)", "rs1729/RS lms6/README.md (their use by this sonde)", "RECESSIM wiki LMS-6 (carriers, 16K8F1D)")
    evidence_form = "events"
    extent = Extent(STANDARD, OCCUPIED_HZ, "emission designator 16K8F1D (RECESSIM wiki, LMS-6); a received one has 99 % of its power in 18.3 kHz",
                    NOT_STATED, "blocks of 867 ms are placed; what lies before the first marker and behind the last block is not")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 16.0            # estimated from AIS (10.6 measured); to be measured on a device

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
        found, places, seconds = search(X, fs)
        return [self._result(fc, q, places, seconds) for fc, q in zip(fcs, found)]

    def _result(self, fc, hits, places, seconds):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no coded CCSDS marker at 4800 bit/s", events=[], search=size, handoff={"_blocks": []})
        ev = []
        for h in hits:
            t0 = (h["bit"] - 0.5) / BAUD
            ev.append(span_event(max(t0, 0.0), min(t0 + BLOCK / BAUD, seconds), fc + h["dc"], OCCUPIED_HZ, "block", log10_p=word_log10_p(h["err"]), stats={"n_err": h["err"]}))
        pfa = self.bound_events(ev, size)
        gap = np.diff([h["bit"] for h in hits])
        on = int((np.abs(gap - np.round(gap / PERIOD) * PERIOD) < 3 * np.maximum(np.round(gap / PERIOD), 1)).sum()) if len(gap) else 0
        meas = {"markers": len(hits), "on_block_spacing": on, "carrier_offset_hz": round(float(np.median([h["dc"] for h in hits]))), "deviation_hz": round(float(np.median([abs(h["unit"]) for h in hits]))),
                "mirrored": bool(np.median([h["unit"] for h in hits]) < 0), "word_errors": [h["err"] for h in hits][:16]}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} coded CCSDS markers at 4800 bit/s (bits wrong of 64: {meas['word_errors'][:4]}), {on} of {len(gap)} spacings a multiple of 4160 bits, "
                           f"deviation {meas['deviation_hz']} Hz, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas, handoff={"_blocks": list(zip(hits, ev))}, events=ev, search=size)

    def bound_events(self, events, search):
        """The Poisson form over the k least likely markers, the best k charged with their number."""
        ps = sorted(e.log10_p for e in events if e.log10_p is not None)
        if not ps:
            return None
        k = np.arange(1, len(ps) + 1)
        c = np.cumsum(ps) + math.log10(max(search["n"], 1.0)) * k - np.array([math.lgamma(i + 1) for i in k]) / math.log(10)
        return min(0.0, float(c.min()) + math.log10(len(ps)))


VERIFIER = Lms6Verifier()
