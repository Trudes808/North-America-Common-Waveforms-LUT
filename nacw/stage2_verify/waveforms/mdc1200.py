"""MDC1200 signalling, signature: the preamble and the 40-bit sync word 07092A446F in fast FSK of 1200 and 1800 Hz at 1200 bit/s on a narrowband FM carrier.

  carriers  the keyed stretches of the channel and their audio (nacw.core.dsp.nbfm); a burst is found wherever it lies in one, before, after or between speech
  search    the audio about 1500 Hz behind the matched filter of MSK (nacw.core.dsp.ffsk), the 40 sync bits correlated at every sample (8 a bit), then the 40 bits and the 24 of the
            preamble before them sliced

False alarm. Two tests of a place, the better one times two: the sync word within e of 40 bits, or sync word and preamble within e' of 64 (a repeater may cut the preamble);
V(40, e) / 2^40 and V(64, e') / 2^64, times 2 for the sign the correlation leaves open. N = samples searched; Poisson form over bursts. Bursts whose coded block repeats an earlier
one's count once: noise that repeats brings its chance match back.
Numbers: a clean burst among the 9,600 places of a second: 10^-14; 5 of 64 bits wrong: 10^-8.

Sources: M. Kaufman, mdc-encode-decode (mdc_encode.c _enc_leader, mdc_decode.c, which takes up to 5 of 40 wrong); the catalogue record mdc1200.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host
from ...core.dsp import ffsk, nbfm
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ...core.fec import mdc1200 as fec
from ..base import LOG10_2, Verifier, log10_pattern_p

WAVEFORM_ID = "mdc1200"

BAUD, CENTRE_HZ = 1200.0, 1500.0
SYNC = np.array([(0x07092A446F >> (39 - i)) & 1 for i in range(40)], dtype=np.uint8)
PREAMBLE = np.array([0, 1] * 12, dtype=np.uint8)
SYNC_MAX, ALL_MAX = 5, 10
COPY_SHARE = 0.95
OCCUPIED_HZ = 11.2e3                  # 11K2F2D


def burst_log10_p(e40: int, e64: int) -> float:
    return min(log10_pattern_p(40, e40), log10_pattern_p(64, e64)) + 2 * LOG10_2


def search(X, fs: float) -> tuple:
    """(stretches, bursts, places per stretch). A burst: {stretch, t0, t1, e40, e64, soft (two blocks of 112 bits on the backend: row `k` of `blocks`), copy}, and the blocks."""
    a = nbfm.nbfm_rows(X, fs, min_s=0.1)
    b = ffsk.baseband(a, CENTRE_HZ, BAUD)
    s, p, ph, places = ffsk.find_sync(b, SYNC, a.t0, a.t1, gap_bits=60)
    if not len(s):
        return a, [], places, None
    soft = ffsk.read_bits(b, s, p, ph, -24, 64 + 2 * fec.BLOCK)
    bits = (to_host(soft) > 0).astype(np.uint8)
    e40 = (bits[:, 24:64] != SYNC).sum(axis=1)
    e64 = e40 + (bits[:, :24] != PREAMBLE).sum(axis=1)
    out: list[dict] = []
    kept: dict[int, list] = {}
    for i in np.flatnonzero((e40 <= SYNC_MAX) & ((e40 <= 2) | (e64 <= ALL_MAX))):
        blk = bits[i, 64: 64 + fec.BLOCK]
        before = kept.setdefault(int(a.row[s[i]]), [])
        copy = any((blk == k).mean() >= COPY_SHARE for k in before)
        before.append(blk)
        t = p[i] / b.fs
        out.append({"k": int(i), "stretch": int(s[i]), "t0": max(t - 24 / BAUD, float(a.t0[s[i]])), "t1": min(t + (40 + fec.BLOCK) / BAUD, float(a.t1[s[i]])), "e40": int(e40[i]), "e64": int(e64[i]),
                    "copy": copy})
    return a, out, places, soft[:, 64:]


class Mdc1200Verifier(Verifier):
    """MDC1200 bursts in the audio of a narrowband FM channel."""

    waveform_id = WAVEFORM_ID
    name = "MDC1200 signalling burst"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.15
    extra_try = True
    signature = "24 bits of preamble and the 40-bit sync word 07092A446F, fast FSK of 1200 / 1800 Hz at 1200 bit/s (1800 Hz where the bit changes), in the audio of an FM carrier"
    false_alarm = ("2 x the better of V(40, e) / 2^40 and V(64, e') / 2^64, x 2 signs, over every sample (8 a bit) of the keyed stretches; Poisson form over bursts, repeated blocks "
                   "counted once")
    sources = ("mdc-encode-decode mdc_encode.c, mdc_decode.c",)
    evidence_form = "events"
    extent = Extent(STANDARD, 11.2e3, "emission designator 11K2F2D", NOT_STATED, "a burst inside a voice transmission: the carrier is keyed before and after it")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 12.0            # 3.6 measured, 20 rows of one or two transmissions; more with many short ones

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
        a, found, places, blocks = search(X, fs)
        per, size = [[] for _ in fcs], np.zeros(len(fcs))
        for s, n in enumerate(places):
            size[a.row[s]] += n
        for h in found:
            per[a.row[h["stretch"]]].append((float(a.carrier[h["stretch"]]), h))
        return [self._result(fc, q, float(n), blocks) for fc, q, n in zip(fcs, per, size)]

    def bound_events(self, events, search):
        first = [e for e in events if not e.stats.get("copy")] or list(events)[:1]      # a track of its own may hold the copy only
        if not first:
            return None
        return min(0.0, len(first) * math.log10(max(search["n"], 1.0)) + sum(e.log10_p for e in first) - math.lgamma(len(first) + 1) / math.log(10))

    def _result(self, fc, hits, places, blocks):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no MDC1200 sync word" + ("" if places else " (no carrier)"), events=[], search=size, handoff={"_bursts": [], "_blocks": None})
        ev = [span_event(h["t0"], h["t1"], fc + f, OCCUPIED_HZ, "burst", log10_p=burst_log10_p(h["e40"], h["e64"]), stats={"n_err": h["e40"], "copy": h["copy"]}) for f, h in hits]
        pfa = self.bound_events(ev, size)
        meas = {"carrier_offset_hz": round(hits[0][0]), "bursts": len(hits), "sync_errors": [h["e40"] for _, h in hits][:16], "preamble_errors": [h["e64"] - h["e40"] for _, h in hits][:16]}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} bursts with the MDC1200 sync word 07092A446F (bits wrong of 40: {meas['sync_errors'][:4]}) in 1200 / 1800 Hz fast FSK, "
                           f"{size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_bursts": [(f, h, e.log10_p) for (f, h), e in zip(hits, ev)], "_blocks": blocks}, events=ev, search=size)


VERIFIER = Mdc1200Verifier()
