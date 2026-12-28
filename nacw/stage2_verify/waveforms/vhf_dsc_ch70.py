"""Digital selective calling on marine VHF channel 70, signature: the phasing sequence of a call in 1300 / 2100 Hz tones at 1200 bit/s on a narrowband FM channel.

  carriers   the keyed stretches of the channel and their audio (nacw.core.dsp.nbfm); nothing of it is kept but the tones' bits
  bits       1300 against 2100 Hz over one bit at ten bit phases (afsk_channel.tone_bits). The lower tone is the one and the higher the zero (M.493 1.4): one polarity, and a spectrum
             the wrong way round changes nothing of it
  phasing    the DX character 125 in six places and the RX characters 111, 110 ... 104 in eight, the format specifier's two places left open (nacw.core.fec.dsc), at every bit place of
             every phase, the places where only a part of the sequence lies inside the stretch as well
  call       the bits behind the phasing read once more, five at a time (tone_sequence)
  end        where the end-of-sequence character stands with its repeats; no check is looked at here

False alarm. A place is judged on n bits: the RX characters that lie in the stretch (80 at most) and the DX character once (10), with its mean number of wrong bits rounded up: the same
character six times is one character, and whatever repeats after 20 bits (60 Hz) would match it six times over. V(n, e) / 2^n, at most 10^-12 to be kept. N = bit places x 10 phases of all
stretches, the partial places before and behind included. The bound is N times the best call's: the sequence is the same in every call, so a second one says nothing new. The dot
pattern before the phasing is counted and not charged: any tone pair keyed at the bit rate makes one.

Least signal: 40 judged bits, that is three RX characters and the DX ones between them, 50 bits or 42 ms, and they must lie inside the phasing (133 ms of a call of 0.45 to 0.55 s).
Sources: Recommendation ITU-R M.493-16 Annex 1, 1.1 to 1.4, 3.2 to 3.4, Figure A1-1; 47 CFR 80.359(b), 80.373(f).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import nbfm
from ...core.dsp.afsk_channel import PHASES, tone_bits
from ...core.dsp.tone_sequence import tone_sequence
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ...core.fec import dsc
from ..base import LOG10_2, Verifier, log10_ball

WAVEFORM_ID = "vhf_dsc_ch70"

BAUD, TONES = 1200.0, (1300.0, 2100.0)         # a one, a zero
CH70_HZ = 156.525e6
OCCUPIED_HZ = 12.6e3                            # Carson: 2 x (2.0 x 2.1 kHz + 2.1 kHz)
DOTS = 20
STREAM = [v for p in zip([dsc.DX] * 6 + [None] * 2, dsc.RX) for v in p]
AT = {k: np.array([10 * i + b for i, v in enumerate(STREAM) if v is not None and (v == dsc.DX) == (k == "dx") for b in range(10)]) for k in ("dx", "rx")}
WORD = np.concatenate([dsc.character(v or 0) for v in STREAM])
SPAN = len(WORD)                                # 160
MAX_LOG10_P = -12.0
APART = 380                                     # bits between two calls' phasing: the shortest call has 33 characters more and 20 dots
READ = 10 * (2 * (dsc.FIRST + dsc.MAX_CONTENT + 6) + 5)      # bits read from the first of the phasing on
N_MAX = 10 + len(AT["rx"])
LOG10_P = np.array([[log10_ball(n, min(e, n)) - n * LOG10_2 for e in range(N_MAX + 1)] for n in range(N_MAX + 1)])


def phasing_log10_p(n: int, e: int) -> float:
    """log10 P(at most e of n judged bits of the phasing wrong at one place of random bits)."""
    return float(LOG10_P[n, e])


def search(X, fs: float) -> tuple:
    """(stretches, [calls of each stretch], places searched per stretch). A call: {t0, t1, n, e, dots, call (its soft bits' row in `soft`), ...}; and the soft bits (H, READ)."""
    a = nbfm.nbfm_rows(X, fs, min_s=0.04)
    out: list[list[dict]] = [[] for _ in range(len(a))]
    if not len(a):
        return a, out, np.zeros(0), None
    b = tone_bits(a, *TONES, BAUD)
    xp = xp_of(b.soft)
    R, K = b.soft.shape
    inside = xp.arange(K)[None, :] < xp.asarray(b.count)[:, None]
    lead = SPAN - 10
    places = np.bincount(b.stretch, np.maximum(b.count + lead, 0) * (b.count > 0), minlength=len(a)).astype(float)
    soft = xp.zeros((R, lead + K + READ), dtype=xp.float32)                  # nothing before the stretch and behind it
    soft[:, lead: lead + K] = xp.where(inside, b.soft, 0)
    hard = xp.sign(soft).astype(xp.int16)
    P = lead + K
    seen, wrong = {}, {}
    for k, at in AT.items():
        s, w = xp.zeros((R, P), dtype=xp.int16), xp.zeros((R, P), dtype=xp.int16)
        for i in at:
            v = hard[:, int(i): int(i) + P]
            s += v != 0
            w += v == (-1 if WORD[i] else 1)
        seen[k], wrong[k] = s, w
    n_dx = xp.minimum(seen["dx"], 10)
    e_dx = xp.minimum(-(-(n_dx * wrong["dx"]) // xp.maximum(seen["dx"], 1)), n_dx)
    n, e = n_dx + seen["rx"], e_dx + wrong["rx"]
    lp = xp.asarray(LOG10_P)[n, e]
    r, p = xp.nonzero(lp <= MAX_LOG10_P)
    if not int(r.shape[0]):
        return a, out, places, None
    clear = to_host(xp.abs(soft[r[:, None], p[:, None] + xp.arange(SPAN)[None, :]]).sum(axis=1))
    lp, n, e = (to_host(v[r, p]) for v in (lp, n, e))
    r, p = to_host(r).astype(np.int64), to_host(p).astype(np.int64)
    kept: list[tuple] = []
    last: dict[int, list] = {}
    for i in np.lexsort((-clear, lp)):                                      # the likeliest place first, among equals the phase with the clearest tones
        s, at = int(b.stretch[r[i]]), p[i] + (r[i] % PHASES) / PHASES
        if all(abs(at - o) > APART for o in last.setdefault(s, [])):
            last[s].append(at)
            kept.append((s, at, int(i)))
    kept.sort()
    begin = np.array([float(b.t0[r[i]]) + (p[i] - lead) / BAUD for *_, i in kept])          # of the first phasing bit
    read = tone_sequence(a, [s for s, *_ in kept], begin - DOTS / BAUD, DOTS + READ, *TONES, BAUD)
    before, read = to_host(xp.sign(read[:, :DOTS])), read[:, DOTS:]
    alt = np.where(np.arange(DOTS) % 2, 1, -1)
    for h, ((s, _, i), st) in enumerate(zip(kept, dsc.streams(read))):
        t = float(begin[h])
        c = dsc.read_call(st)
        nxt = next((float(b.t0[r[j]]) + (p[j] - lead - DOTS) / BAUD for s2, _, j in kept[h + 1: h + 2] if s2 == s), math.inf)
        t1 = t + 10 * c.places / BAUD if c.n else min(float(a.t1[s]), nxt)
        out[s].append({"k": h, "t0": max(t - DOTS / BAUD, float(a.t0[s])), "t1": min(t1, float(a.t1[s]) + 5e-3), "n": int(n[i]), "e": int(e[i]), "log10_p": float(lp[i]),
                       "dots": int(max((before[h] == alt).sum(), (before[h] == -alt).sum())), "whole": bool(c.n)})
    return a, out, places, read


class DscVerifier(Verifier):
    """Calls on marine VHF channel 70."""

    waveform_id = WAVEFORM_ID
    name = "Marine VHF digital selective calling (channel 70)"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "raster:25000:156525000"
    min_snr_db = 0.0
    min_duration_s = 0.05
    extra_try = True
    signature = ("the phasing sequence of a call (character 125 in six places, 111 down to 104 in eight, each of ten bits) in 1300 / 2100 Hz tones at 1200 bit/s on a narrowband FM carrier")
    false_alarm = ("V(n, e) / 2^n of the best call, n the bits of the RX phasing characters inside the stretch and of the DX character counted once (90 at most), times every bit place at 10 "
                   "phases, partial places included; one polarity, the standard's; a place needs 10^-12, further calls count for nothing")
    sources = ("Recommendation ITU-R M.493-16 Annex 1, 1.1-1.4, 3.2-3.4, Figure A1-1", "47 CFR 80.359(b), 80.373(f)")
    evidence_form = "events"
    extent = Extent(STANDARD, OCCUPIED_HZ, "Carson: 2 x (index 2.0 x 2.1 kHz + 2.1 kHz), M.493-16 1.3.2", BURST,
                    "from the 20-bit dot pattern to the second copy of the error-check character; to the carrier's end where that is not found")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 20.0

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
        ps = [e.log10_p for e in events if e.log10_p is not None]
        return min(0.0, math.log10(max(search.get("n", 1.0), 1.0)) + min(ps)) if ps else None

    def _many(self, X, fs, fcs):
        a, found, places, soft = search(X, fs)
        per, size = [[] for _ in fcs], np.zeros(len(fcs))
        for s, calls in enumerate(found):
            size[a.row[s]] += places[s]
            per[a.row[s]] += [(float(a.carrier[s]), g) for g in calls]
        return [self._result(fc, q, float(n), soft) for fc, q, n in zip(fcs, per, size)]

    def _result(self, fc, hits, places, soft):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no phasing sequence of a selective call" + ("" if places else " (no carrier)"), events=[], search=size, handoff={"_calls": [], "_soft": None})
        ev = [span_event(g["t0"], g["t1"], fc + f, OCCUPIED_HZ, "call", log10_p=g["log10_p"], stats={"bits": g["n"], "wrong": g["e"]}) for f, g in hits]
        pfa = self.bound_events(ev, size)
        meas = {"carrier_offset_hz": round(hits[0][0]), "calls": len(hits), "phasing_bits": [g["n"] for _, g in hits][:8], "phasing_wrong": [g["e"] for _, g in hits][:8],
                "dots_of_20": [g["dots"] for _, g in hits][:8], "with_an_end": sum(g["whole"] for _, g in hits)}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} phasing sequences of a selective call ({hits[0][1]['e']} of {hits[0][1]['n']} bits wrong) in 1300 / 2100 Hz tones at "
                           f"1200 bit/s, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_calls": [(f, g, e.log10_p) for (f, g), e in zip(hits, ev)], "_soft": soft}, events=ev, search=size)


VERIFIER = DscVerifier()
