"""ATSC 3.0 television, signature: the bootstrap in front of every frame, or the cyclic prefix of the frame's body.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py), two paths:
  bootstrap   nacw.core.atsc3.bootstrap.search: symbol 0 of the bootstrap (A/321, major version 0, minor version 0) at every sample and 13 frequencies,
              symbols 1 to 3 at all their shifts; the signalled fields come with it. One bootstrap carries the bound. The spacing of several is
              measured and held against the signalled least time to the next frame: reported, not counted.
  body        only where no bootstrap is found (a frame lasts 0.05 to 5 s, a look may hold none): nacw.core.atsc3.body.search, the cyclic prefix at
              the 30 pairs of transform length and guard interval of A/322 at 6.912 MSps, held against the signal's own figure where no prefix can be. Nothing else in a television channel has symbols of
              1.185, 2.370 or 4.741 ms, so it verifies on its own; the evidence says which path it was.
Neither path is the check of a decoder: a station known by either is verified, never confirmed.

The search is paid for in the number: places, frequencies, shifts (10^14.8 for a second); pairs, grid starts, stretches. Bootstraps of a frame period
later are not multiplied in, because a signal that repeats would bring a chance match back with every period.
Not searched: minor versions 1 to 7 and major version 1 (none is on the air for television); channel widths other than 6 MHz.
Sources: ATSC A/321 and A/322 through gr-atsc3 and US patents of the standard's contributors (nacw/core/atsc3/tables.json).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.atsc3 import body, bootstrap as boot
from ...core.atsc3.preamble import structure
from ...core.atsc3.tables import BANDWIDTHS, CENTRE_RULE, CHANNEL_HZ, FFT_NAMES, FS, GUARDS, TV_CHANNELS_HZ, min_time_ms
from ...core.backend import xp_of
from ...core.events import span_event
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import Verifier

WAVEFORM_ID = "atsc3_tv"
MAX_WINDOW_S = 1.05
MIN_WINDOW_S = 0.004


def search(x, fs: float) -> list[dict]:
    """The bootstraps of every row of (B, N) (bootstrap.search); the demodulator calls it when no verifier ran."""
    return boot.search(x, fs)


def describe(found: list) -> dict:
    """What a row's bootstraps say together: the strongest one's fields in words, the period, whether it fits the signalled one."""
    best = min(found, key=lambda u: u.log10_p)
    f = best.fields
    span = min_time_ms(f["min_time_to_next"])
    out = {"bootstraps": len(found), "wake_up": f["wake_up"], "bandwidth": BANDWIDTHS[f["system_bandwidth"]], "bsr_coefficient": f["bsr_coefficient"],
           "sample_rate_msps": round(0.384 * (f["bsr_coefficient"] + 16), 3), "preamble_structure": f["preamble_structure"],
           "preamble": structure(f["preamble_structure"]).get("text", "undefined"), "min_time_to_next_ms": span[0] if span else None,
           "same_fields": sum(u.shifts == best.shifts for u in found), "cfo_hz": round(float(np.median([u.cfo_hz for u in found])), 1), "snr_db": round(best.snr_db, 1)}
    p = boot.period_of(found)
    if p is not None:
        out["frame_ms"] = round(p["period_s"] * 1e3, 4)
        out["on_grid"] = p["on_grid"]
        if span:
            out["fits_signalled_time"] = bool(span[0] - 0.05 <= out["frame_ms"] < span[1] + 0.05)
    return out


class Atsc3TvVerifier(Verifier):
    """The ATSC 3.0 bootstrap, or the cyclic prefix of the OFDM body, on a 6 MHz TV channel."""

    waveform_id = WAVEFORM_ID
    name = "ATSC 3.0 television (bootstrap, OFDM body)"
    bandwidth_hz = 6.0e6
    oversample = 1.1
    centre_rule = CENTRE_RULE
    min_snr_db = -20.0
    min_duration_s = MIN_WINDOW_S
    cost = 25.0
    occupied_hz = CHANNEL_HZ
    signature = ("four bootstrap symbols of 0.5 ms (Zadoff-Chu root 137 x pseudo-noise on 1498 carriers of 3 kHz, C-A-B / B-C-A repeats, cyclic shifts of 4 + 8 j "
                 "samples), or the cyclic prefix of OFDM symbols of 8192 / 16384 / 32768 samples at 6.912 MSps with guard intervals GI1 to GI12")
    false_alarm = ("bootstrap: P(sum of four unit exponentials > s) x independent places (4.5 million a second) x 8 frequency cells x 256^3 shifts, D = 2250 numbers a symbol, best bootstrap only; body: "
                   "the weaker of exp(-prefix coherence over that of the rest) and exp(-|sum r|^2 / sum |r|^2) over the symbols, x grid starts, x 30 pairs x "
                   "choice of stretches; each exponent is divided by what the same signal gives where no prefix can be (64 other distances, and the other starts at this one: 1 for "
                   "noise and a station, up to 30 for a signal that comes back), and stretches that hold the same signal count once")
    sources = ("ATSC A/321 (bootstrap), A/322 (guard intervals) via gr-atsc3", "US 10,158,518 (bootstrap sequence)")
    evidence_form = "events"          # one event per bootstrap (its chance at one place), or per stretch of the body
    extent = Extent(STANDARD, 5.83e6, "ATSC A/322: 6913 carriers of 843.75 Hz (8K, C_red_coeff 0)", STRETCH, "a station is on all the time")
    all_channels = True
    rows_native = True
    max_rows = 16
    row_bytes_factor = 12.0

    def centres(self, em, cand=None):
        """As atsc_tv: the TV channels the box covers by at least half a channel, nearest first."""
        lo, hi = em.fc - 0.5 * em.bw, em.fc + 0.5 * em.bw
        cov = [c for c in TV_CHANNELS_HZ if min(hi, c + 3e6) - max(lo, c - 3e6) >= 3e6]
        return sorted(cov, key=lambda c: abs(c - em.fc))

    def channel_summary(self, r):
        return {k: (r.measurements or {}).get(k) for k in ("path", "bootstraps", "snr_db", "frame_ms", "preamble")}

    def merge_search(self, searches):
        """The best single bootstrap (or body) carries the bound, so the places of several channels add up, not their logarithms."""
        return {k: float(np.logaddexp.reduce([s.get(k, 0.0) * math.log(10) for s in searches]) / math.log(10)) for k in ("log10_hyp", "log10_hyp_body")}

    def bound_events(self, events, search):
        """The better of the two paths, both choices paid for."""
        b = [e.log10_p for e in events if e.kind == "bootstrap" and e.log10_p is not None]
        o = [e.log10_p for e in events if e.kind == "OFDM body" and e.log10_p is not None]
        lp = []
        if b:
            lp.append(min(b) + float(search.get("log10_hyp", 0.0)))
        if o:
            by: dict = {}
            for e in events:                          # stretches multiply within a channel only
                if e.kind == "OFDM body" and e.log10_p is not None:
                    by[round(e.fc)] = by.get(round(e.fc), 0.0) + e.log10_p
            lp.append(min(by.values()) + float(search.get("log10_hyp_body", 0.0)))
        return min(0.0, min(lp) + math.log10(2.0)) if lp else None

    def verify_rows(self, X, fs, rows):
        nmax = int(MAX_WINDOW_S * fs)
        out = [None] * len(rows)
        groups: dict = {}
        for i, row in enumerate(rows):
            groups.setdefault(min(int(row.n_valid or len(X[i])), nmax), []).append(i)
        for n, ids in groups.items():
            xp = xp_of(X[ids[0]])
            for i, r in zip(ids, self._search(xp.stack([X[i][:n] for i in ids]), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._search(iq[None, : int(MAX_WINDOW_S * fs)], fs, [fc])[0]

    def _search(self, x, fs, fcs):
        found = search(x, fs)
        rest = [i for i, r in enumerate(found) if not r["found"]]
        bodies: dict = {}
        if rest:
            xp = xp_of(x)
            bodies = dict(zip(rest, body.search(x if len(rest) == len(fcs) else x[xp.asarray(np.array(rest))], fs)))
        return [self._result(found[i], bodies.get(i), fc) for i, fc in enumerate(fcs)]

    def _result(self, r, b, fc):
        size = {"log10_hyp": r["log10_hyp"], "log10_hyp_body": (b or {}).get("log10_hyp", 0.0)}
        if r["found"]:
            f = r["found"]
            ev = [span_event(u.t, u.t + boot.LENGTH_S, fc, boot.BAND_HZ, "bootstrap", log10_p=float(u.log10_p),
                             stats={"e": list(u.e), "shifts": list(u.shifts)}) for u in f]
            lp = self.bound_events(ev, size)
            m = {"path": "bootstrap", **describe(f), "log10_hypotheses": round(r["log10_hyp"], 2)}
            text = (f"{len(f)} bootstrap(s), {m['snr_db']:.1f} dB in 4.5 MHz, {m['bandwidth']}, preamble {m['preamble']}"
                    + (f", every {m['frame_ms']:.3f} ms (signalled: at least {m['min_time_to_next_ms']:g} ms)" if "frame_ms" in m and m["min_time_to_next_ms"] else "")
                    + f", log10 Pfa {lp:.1f}")
            return self.result(lp, score=float(max(sum(u.e) for u in f)), evidence=text, measurements=m, events=ev, search=size,
                               handoff={"bootstraps": [(u.t, u.cfo_hz, u.fields["preamble_structure"], u.log10_p) for u in f]})
        best = r["best"]
        m = {"path": "none", "bootstrap_log10": round(best.log10_p + r["log10_hyp"], 1) if best is not None else None}
        ev = []
        if b and b["log10_p"] < 0:
            ev = [span_event(t0, t1, fc, CHANNEL_HZ, "OFDM body", log10_p=p) for (t0, t1), p in zip(b["spans"], b["span_log10"])]
        lp = self.bound_events(ev, size) if ev else 0.0
        if ev:
            G = GUARDS[b["guard"] - 1]
            m.update({"path": "body", "fft": FFT_NAMES[b["fft"]], "guard": f"GI{b['guard']}_{G}", "coherence": round(b["coherence"], 3), "symbols": b["symbols"],
                      "cfo_hz": round(b["cfo_hz"], 1), "log10_noise": round(b["log10_noise"], 1), "log10_symbols": round(b["log10_symbols"], 1)})
            text = (f"no bootstrap in the cut; OFDM body: cyclic prefix of {FFT_NAMES[b['fft']]} symbols with GI{b['guard']}_{G} (coherence {b['coherence']:.3f} over "
                    f"{len(ev)} x {b['symbols']} symbols at {FS / 1e6:g} MSps), log10 Pfa {lp:.1f}")
        else:
            text = "no bootstrap and no OFDM body of ATSC 3.0"
        return self.result(lp, score=-lp, evidence=text, measurements=m, events=ev, search=size, handoff={"bootstraps": []})


VERIFIER = Atsc3TvVerifier()
