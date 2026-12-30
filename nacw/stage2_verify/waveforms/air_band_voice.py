"""Air-band voice (118-137 MHz), signature: a steady carrier whose two sidebands mirror each other in 300-2500 Hz, with nothing beyond the voice
band and a level that rises and falls as speech does.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); the measuring is nacw/core/dsp/am.py:

  am_rows      the two strongest lines within 9 kHz of the 25 kHz channel's centre (aircraft are up to 20 ppm off, the transmitters of an offset-carrier
               site up to 8 kHz: 47 CFR 87.263(a)(2)), each brought to 0 Hz and divided by its own carrier; its keyed stretches of 0.3 s and more
  sidebands    in-phase and quadrature spectra of the modulation of each stretch
  _judge       the tests below; a stretch that passes them all is one event

What is tested, and what does not have it
-----------------------------------------
  * MIRRORED SIDEBANDS (the bound). Double-sideband modulation is real once the carrier's phase is taken out (47 CFR 87.137, A3E). Each 50 Hz band
    of 300-2500 Hz is one toss: is the in-phase power larger than the quadrature power? For white noise around a line it is a fair coin, exactly:
    noise and an UNMODULATED CARRIER OR CLOCK LINE give half of the tosses. So do other lines beside a line (a comb, noise that repeats), whose
    phases know nothing of the carrier's. NARROWBAND FM gives quadrature. The bound is the binomial tail of the tosses won, times the lines and
    stretches tried.
  * A STEADY CARRIER: within 3 dB of its median for 85 % of the stretch. Random data has no carrier, and narrowband noise in place of one stays so for
    46 % of the time (4-FSK, QPSK, VDL2, a slice of an FM BROADCAST SKIRT).
  * NOTHING BEYOND VOICE: the in-phase density at 3.8-5.3 kHz is 8 dB or more below that of the voice band (on-off keying, pulses).
  * SYLLABLES: of the blocks of 40 ms within 10 dB of the loud ones, the loud (90th percentile) stand 3.5 dB or more over the soft (20th). Data and
    tones keep one level, also when they are keyed on and off (SAME bursts on AM, on-off keying, pulse trains, ACARS).
  * NO MINIMUM-SHIFT KEYING of 1200 / 2400 Hz: the squared modulation has no steady lines at 2400 and 4800 Hz (ACARS, item of its own).
  * NO NAVIGATION AID: a VOR and a localizer may carry speech too (108 to 117.95 MHz, never here). A carrier with a VOR's swung 9960 Hz subcarrier or a localizer's 90 / 150 Hz pair is
    theirs (core.dsp.navaid.aid_on; asked only where all else passes).
  * 3 to 60 % rms modulation (47 CFR 87.141(a): at most 100 % on the peaks).

What it cannot tell apart: any other speech-like double-sideband AM on an air-band channel. Speech carries no check, so VERIFIED is the ceiling. A
transmission with less than 0.3 s in the window, one that nobody speaks into, and one whose carrier shares its channel with two stronger lines are missed.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import xp_of
from ...core.dsp import am, navaid
from ...core.events import span_event
from ...core.extent import FRAMES, STANDARD, Extent
from ..base import LOG10_2, Verifier

WAVEFORM_ID = "air_band_voice"

STEADY_MIN = 0.85
MIRROR_MIN_DB = 1.5                 # in-phase over quadrature power of the voice band
BEYOND_MAX_DB = -8.0
SYLLABLE_MIN_DB = 3.5
MSK_MAX_DB = 13.0
RMS_RANGE = (0.03, 0.6)
MIN_STRETCH_S = 0.3
MIN_LINE_DB = 9.0
BAND_HZ = 6e3                       # 6K00A3E
VOICE, BEYOND = (300.0, 2500.0), (3800.0, 5300.0)


def log10_half_tail(k: int, n: int) -> float:
    """log10 P(at least k of n fair tosses)."""
    return math.log10(sum(math.comb(n, j) for j in range(k, n + 1))) - n * LOG10_2 if n else 0.0


def measure(s: am.Sidebands, i: int, msk_db: float) -> dict:
    """The figures of one keyed stretch and, in `fails`, what speaks against voice."""
    v, h = (s.f >= VOICE[0]) & (s.f <= VOICE[1]), (s.f >= BEYOND[0]) & (s.f <= BEYOND[1])
    won, n = am.mirrored_bands(s, i, *VOICE)
    vi, vq, hi, hq = s.pi[i][v].mean(), s.pq[i][v].mean(), s.pi[i][h].mean(), s.pq[i][h].mean()
    ex = max(vi - vq, 1e-30)
    e = np.sort(s.ei[i])
    e = e[e > 0.1 * e[int(0.9 * len(e))]] if e[int(0.9 * len(e))] > 0 else e      # the blocks somebody speaks in: tones that are keyed on and off are all as loud
    m = {"won": won, "tossed": n, "log10_p": log10_half_tail(won, n), "mirror_db": 10 * math.log10(max(vi, 1e-30) / max(vq, 1e-30)),
         "beyond_db": 10 * math.log10(max((hi - hq) / ex, 1e-6)), "syllable_db": 10 * math.log10(max(e[int(0.9 * len(e))], 1e-30) / max(e[int(0.2 * len(e))], 1e-30)),
         "modulation_rms": math.sqrt(max(float(s.ei[i].mean() - s.eq[i].mean()), 0.0)), "steady": float(s.steady[i]), "msk_db": float(msk_db)}
    f = []
    if m["steady"] < STEADY_MIN:
        f.append(f"no steady carrier ({100 * m['steady']:.0f} % of the time within 3 dB)")
    if m["mirror_db"] < MIRROR_MIN_DB:
        f.append(f"sidebands do not mirror each other ({m['mirror_db']:.1f} dB in phase over quadrature)")
    if m["beyond_db"] > BEYOND_MAX_DB:
        f.append(f"modulation goes on beyond the voice band ({m['beyond_db']:.0f} dB)")
    if m["syllable_db"] < SYLLABLE_MIN_DB:
        f.append(f"level does not rise and fall ({m['syllable_db']:.1f} dB)")
    if m["msk_db"] > MSK_MAX_DB:
        f.append(f"1200 / 2400 Hz keying ({m['msk_db']:.0f} dB)")
    if not RMS_RANGE[0] <= m["modulation_rms"] <= RMS_RANGE[1]:
        f.append(f"{100 * m['modulation_rms']:.0f} % rms modulation")
    m["fails"] = f
    return m


def search(X, fs: float) -> tuple:
    """(carriers, their keyed stretches' sidebands, dB of the MSK lines per stretch) of every row of X (B, N)."""
    a = am.am_rows(X, fs, min_s=MIN_STRETCH_S, min_db=MIN_LINE_DB)
    s = am.sidebands(a)
    return a, s, am.data_tones_db(s)


class AirBandVoiceVerifier(Verifier):
    """Double-sideband AM speech on the 25 kHz channels of 118-137 MHz."""

    waveform_id = WAVEFORM_ID
    name = "Air-band AM voice"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "raster:25e3:118.0e6:12.6e3"
    min_snr_db = 0.0
    min_duration_s = 0.4
    extra_try = True                  # tried besides the ladder's four
    signature = ("steady carrier with mirrored sidebands (in phase, not in quadrature) in 300-2500 Hz, nothing beyond the voice band, level rising and falling "
                 "with the syllables, no 1200 / 2400 Hz keying")
    false_alarm = ("binomial tail of the 50 Hz audio bands whose in-phase power exceeds the quadrature power, a fair coin for noise around a line and for lines "
                   "beside a line, times lines and stretches tried; the other tests are conditions. Measured at 30 dB on 100 pieces each of FM voice, on-off keying, "
                   "pulse trains, FSK, PSK, combs, clocks and periodic noise: none passes")
    sources = ("47 CFR 87.137, 87.141, 87.263", "ICAO Annex 10 Vol III Part II ch 2 (via the catalogue)")
    evidence_form = "events"
    extent = Extent(STANDARD, 6e3, "emission designator 6K00A3E (47 CFR 87.137)", FRAMES, "the keyed carrier, measured to 10 ms", keyed=True)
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
        a, s, msk = search(X, fs)
        per = [[] for _ in fcs]
        for i, r in enumerate(s.carrier):
            per[int(a.row[r])].append((float(a.f0[r]), float(a.line_db[r]), float(s.t0[i]), float(s.t1[i]), measure(s, i, msk[i])))
        ask = [b for b, q in enumerate(per) if any(not e[4]["fails"] for e in q)]
        if ask:
            for b, aid in zip(ask, navaid.aid_on(X[xp_of(X).asarray(np.array(ask))], fs)):
                for e in per[b] if aid else ():
                    e[4]["fails"].append(f"the carrier is a {aid}'s: its navigation tones are on it")
        lines = np.bincount(a.row, minlength=len(fcs)) if len(a.row) else np.zeros(len(fcs), int)
        return [self._result(fc, q, int(n)) for fc, q, n in zip(fcs, per, lines)]

    def _result(self, fc, found, lines):
        good = [q for q in found if not q[4]["fails"]]
        size = {"n": max(len(found), 1)}
        ev = [span_event(t0, t1, fc + f, BAND_HZ, "transmission", log10_p=m["log10_p"], stats={"won": m["won"], "tossed": m["tossed"]}) for f, _, t0, t1, m in good]
        pfa = self.bound_events(ev, size)
        best = min(good or found, key=lambda q: q[4]["log10_p"], default=None)
        if best is None:
            return self.result(None, evidence=f"no carrier keyed for {MIN_STRETCH_S:g} s" + (f" ({lines} lines)" if lines else ""), events=[], search=size)
        f, db, t0, t1, m = best
        meas = {"channel_mhz": round(fc / 1e6, 4), "carrier_offset_hz": round(f), "line_db": round(db, 1), "stretches": len(good), "keyed_s": round(sum(q[3] - q[2] for q in good), 3),
                **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items() if k != "fails"}}
        text = (f"carrier {f:+.0f} Hz from {fc / 1e6:.3f} MHz, {t1 - t0:.2f} s: sidebands mirrored in {m['won']} of {m['tossed']} audio bands ({m['mirror_db']:.0f} dB), "
                f"syllables {m['syllable_db']:.0f} dB, {100 * m['modulation_rms']:.0f} % rms modulation")
        if not good:
            return self.result(None, evidence="not voice: " + "; ".join(m["fails"]) + f" ({text})", measurements=meas, events=[], search=size)
        return self.result(pfa, score=-(pfa or 0.0), evidence=text + f", log10 Pfa {pfa:.1f}; speech carries no check", measurements=meas,
                           handoff={"stretches": len(good)}, events=ev, search=size)


VERIFIER = AirBandVoiceVerifier()
