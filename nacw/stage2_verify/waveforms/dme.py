"""DME (962-1213 MHz, 1 MHz channels), signature: pairs of equal shaped pulses at the spacing the channel plan gives this channel, on the channel's centre, at
irregular instants.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the measuring is nacw/core/dsp/pulse_pairs.py.

  spacings     12 us for the ground beacons of the X channels (962-1024, 1151-1213 MHz); in 1025-1150 MHz aircraft interrogate (12 us X, 36 us Y) and the beacons
               of the Y channels answer (30 us) (Rec. ITU-R M.2013 Table 1; 47 CFR 87.475(b)(6))
  the bound    k pairs at the wanted spacing where chance makes c of them: c^k / k!, times the spacings asked (1 or 3). c is what the same signal shows at all the other
               spacings of 8 to 60 us (at least one pair in them is assumed), so noise peaks and unrelated pulses, however many, are counted as they are. Two
               pairs of a quiet channel are worth 10^-3.1 to 10^-3.6, three 10^-5.3 to 10^-5.8.
  conditions   * ten times as many pairs as at the other spacings: the chance count takes those for evenly spread, and a sweep, or a train half lost in noise, does not
                 spread them evenly
               * silence 6 us before and after each pulse (a third of its power at most, in the median): a longer pulse breaks up into maxima
               * no third pulse one spacing further, for 70 % of the pairs; pulses not at multiples of the spacing (`train`: a spread-spectrum clock crosses the
                 channel every 28 to 36 us); six pairs and more not at one constant interval (a radar's double pulse), but for 1350 a second (a beacon that keys its
                 identification)
               * pulses 1.5 to 5.5 us wide in the median (3.5 +- 0.5 us, read from 10 dB on); their carrier within 60 kHz of the channel's centre in the median, and
                 60 kHz / sqrt(k) more for the reading; that carrier standing still within the pulse (a clock that sweeps through the channel leaves pulses, too)

Two pulses 12 us apart at irregular instants on a 1 MHz channel are all that DME has: there is no check, and VERIFIED is the ceiling. An emitter that is not
DME and sends just that would verify. Spacing and channel say who sends: an interrogator (5 to 150 pairs a second each) or a beacon (700 and more).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import pulse_pairs as pp
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier, poisson_bound

WAVEFORM_ID = "dme"
FIRST_HZ, LAST_HZ, STEP_HZ = 962e6, 1213e6, 1e6
AIR_HZ = (1025e6, 1150e6)
WIDTH_US = (1.5, 5.5)
CARRIER_HZ = 60e3
ALONE_MIN = 0.7
TRAIN_MAX, TRAIN_FEW = 0.35, 1.6     # the best of the intervals tried: 0.21 to 0.28 for hundreds of irregular pulses, up to 0.63 for eight; 0.95 and more for a train that is all there
TRAIN_DB = 9.5                      # pulses asked whether they make a train
BESIDE_MAX = 0.35
SWEEP_HZ, SWEEP_READ_HZ = 15e3, 200e3      # the carrier's move within a pulse: none in DME; the median over k pairs of 11 dB is read to within 200 kHz / sqrt(k) in 99 of 100 cases
STANDS_OUT = 10.0                   # the wanted spacing over the others: 100 and more for the transmitters here, 3 to 4 for sweeping clocks and trains half lost in noise
OCCUPIED_HZ = 0.5e6
LOG10_LEAST = -300.0                # a beacon's thousands of pairs: a smaller number says nothing more
KIND = {"air X": "interrogator (X channel)", "air Y": "interrogator (Y channel)", "ground X": "ground beacon (X channel)", "ground Y": "ground beacon (Y channel)"}


def plan(fc: float) -> dict[float, str]:
    """{pair spacing in us: who sends it} on the channel at fc."""
    if AIR_HZ[0] - 0.4e6 <= fc <= AIR_HZ[1] + 0.4e6:
        return {12.0: "air X", 30.0: "ground Y", 36.0: "air Y"}
    return {12.0: "ground X"}


def search(X, fs: float) -> list:
    """The shaped pulses of every row of X (B, N)."""
    return pp.shaped_pulses(X, fs)


def regular(t: np.ndarray) -> float | None:
    """The interval (s) at which most of the pairs follow each other, None when they come irregularly or too few did."""
    if len(t) < 6:
        return None
    d = np.diff(t)
    m = float(np.median(d))
    return m if np.mean(np.abs(d - m) < 1.5e-6) > 0.5 else None


def about(x: float) -> str:
    """A count as text, to three digits: of a beacon's thousands of pairs one or two lie on a threshold, on the one side with one engine and on the other with another."""
    return f"{x:.0f}" if x < 1000 else f"{round(x, -1):.0f}"


def train(t: np.ndarray, spacing_us: float) -> tuple[float, int]:
    """How far the pulses (t, s) belong to one train whose interval is near the spacing: over the distances of neighbours up to 30 intervals apart the share that is a whole
    number of intervals within a tenth, for the best interval within 3 %. About 0.25 for many irregular pulses, more by chance for few; 0 with fewer than 8. And how many distances there were. The two pulses of a pair are not asked. A clock that sweeps across
    the channel makes such a train, some of its pulses lost."""
    d = np.diff(t) * 1e6 / spacing_us
    d = d[(d > 1.5) & (d < 30.0)]
    if len(d) < 8:
        return 0.0, len(d)
    x = d[None, :] / np.linspace(0.97, 1.03, 121)[:, None]
    return float((np.abs(x - np.round(x)) < 0.1).mean(axis=1).max()), len(d)


class DmeVerifier(Verifier):
    """Pulse pairs of a DME channel."""

    waveform_id = WAVEFORM_ID
    name = "DME pulse pairs"
    bandwidth_hz = 1.2e6
    oversample = 2.5
    centre_rule = "raster:1e6:962e6:0.5e6"
    min_snr_db = 0.0
    min_duration_s = 0.02
    signature = "pairs of equal 3.5 us pulses 12, 30 or 36 us apart as the channel plan has it, on the 1 MHz channel's centre, at irregular instants"
    false_alarm = ("n c^k / k! for k pairs, c the pairs chance makes at one spacing, measured at all other spacings of 8 to 60 us (at least one assumed there), n the spacings asked "
                   "(1 or 3); pulse width, carrier and irregular arrival are conditions")
    sources = ("Rec. ITU-R M.2013 Annex 1, Table 1", "47 CFR 87.475(b)(6)", "ICAO Annex 10 Vol I 3.5 (via the catalogue)")
    evidence_form = "events"
    extent = Extent(STANDARD, 500e3, "3.5 us pulses (ICAO Annex 10 vol I, 3.5): 99 % of the power lies within 0.4 MHz",
                    BURST, "a pulse pair, half a pulse beyond both centres")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 8.0

    def centres(self, em, cand=None):
        return [f for f in super().centres(em, cand) if FIRST_HZ - 1 <= f <= LAST_HZ + 1]

    def bound_events(self, events, search):
        p = poisson_bound([e.log10_p for e in events], 1)
        return None if p is None else max(min(0.0, p + math.log10(search.get("spacings", 1))), LOG10_LEAST)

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
        want = plan(fc)
        best = None
        for s, q in pp.pairs(p, tuple(want)).items():
            k = len(q.i)
            lp = k * math.log10(q.chance) - math.lgamma(k + 1) / math.log(10) if k else 0.0
            if best is None or lp < best[0]:
                best = (lp, s, q)
        lp, s, q = best
        k = len(q.i)
        meas = {"pulses": len(p.t), "pairs": k, "spacing_us": s, "expected_by_chance": round(q.chance, 3)}
        size = {"n": 1, "spacings": len(want), "chance": q.chance}
        if not k:
            return self.result(None, evidence=f"no pulse pair among {len(p.t)} pulses", measurements=meas, events=[], search=size)
        two = np.r_[q.i, q.j]
        t = p.t[q.i]
        w, f, r, rate = float(np.median(p.width_us[two])), float(np.median(p.df[two])), regular(t), k / p.seconds
        # the carrier's place is only as sharp as the pulses are strong: 30 kHz for a pair at 10 dB
        slack = 60e3 / math.sqrt(k)
        who = want[s]
        meas.update(measured_spacing_us=round(float(np.median(q.lag_us)), 2), pulse_width_us=round(w, 1), carrier_offset_hz=round(f), pairs_per_s=round(rate, 1),
                    level_db=round(10 * math.log10(float(np.median(p.p[two]))), 1), sender=KIND[who], channel_mhz=round(fc / 1e6))
        bad = []
        if q.alone < ALONE_MIN:
            bad.append(f"{100 - 100 * q.alone:.0f} % of the pairs have a third pulse one spacing further")
        if not WIDTH_US[0] <= w <= WIDTH_US[1]:
            bad.append(f"pulses {w:.1f} us wide")
        if abs(f) > CARRIER_HZ + slack:
            bad.append(f"carrier {f / 1e3:+.0f} kHz off the channel")
        if k < STANDS_OUT * q.chance:
            bad.append(f"pairs at other spacings are too many ({k} against {q.chance:.0f})")
        beside = float(np.median(p.beside[two]))
        if beside > BESIDE_MAX:
            bad.append(f"power goes on beside the pulses ({100 * beside:.0f} %)")
        sweep = float(np.median(p.sweep[two]))
        if abs(sweep) > SWEEP_HZ + SWEEP_READ_HZ / math.sqrt(k):
            bad.append(f"the carrier moves by {sweep / 1e3:+.0f} kHz within a pulse")
        tr, nd = train(p.t[p.p >= 10 ** (TRAIN_DB / 10)], s)
        if tr > TRAIN_MAX + TRAIN_FEW / math.sqrt(max(nd, 1)):
            bad.append(f"{100 * tr:.0f} % of the pulses follow each other at multiples of the spacing")
        if r is not None and abs(1.0 / r - pp.IDENT_HZ) > 5.0:
            bad.append(f"pairs at a constant interval of {r * 1e6:.1f} us")
        text = f"{about(k)} pairs {meas['measured_spacing_us']} us apart ({q.chance:.2g} by chance), pulses {w:.1f} us, carrier {f / 1e3:+.0f} kHz from {fc / 1e6:.0f} MHz, {KIND[who]}, {about(rate)} pairs a second"
        if bad:
            return self.result(None, evidence="not DME: " + "; ".join(bad) + f" ({text})", measurements=meas, events=[], search=size)
        each = math.log10(q.chance)
        half = 0.5e-6 * pp.PULSE_US
        ev = [span_event(max(a - half, 0.0), b + half, fc + f, OCCUPIED_HZ, "pulse pair", log10_p=each) for a, b in zip(t, p.t[q.j])]
        pfa = self.bound_events(ev, size)
        return self.result(pfa, score=k, evidence=text + f", log10 Pfa {pfa:.1f}; no check exists", measurements=meas,
                           handoff={"pair_times_s": [float(x) for x in t], "seconds": p.seconds, "sender": who}, events=ev, search=size)


VERIFIER = DmeVerifier()
