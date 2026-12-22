"""The last best guess (phase 11A): a box no stage and no rule labelled, by what the band is licensed for.

Of the open detections of the 44 wide looks that are real bursts, the largest group are transmissions of cellular TDD carriers without an
SS/PBCH block strong enough to verify (3.45 GHz service, CBRS): short bursts of a few resource blocks, which stage 1's record
(whole slots, tens of MHz) does not match. The band is licensed to that service alone (`band_exclusive`), so a burst there that
could be one of its transmissions is a best guess at it, and no more than that:

  * the box holds a burst: its power steps up by artefacts.STEADY_SIGMA standard deviations of noise and MIN_ON_DB when it begins, and
    stands MIN_SNR_DB above the band around it;
  * it lies inside the band of exactly one exclusive record that names waveforms and is not a continuous service;
  * its width and length are possible for the record (`fits`): a box wider than the service's widest carrier is not it.

The confidence is LOW, or HIGH when the burst repeats itself after one OFDM symbol of the record's numerology (the cyclic prefix:
`prefix_sigma` standard deviations of noise, PREFIX_SIGMA or more). It is never verified: no signature of the waveform was found.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..core.types import Level
from .artefacts import STEADY_SIGMA, sigma_of

HOW_BAND = "licensed band"
MIN_ON_DB, MIN_SNR_DB = 0.5, 1.5
LOW, HIGH = 0.4, 0.7
PREFIX_SIGMA = 6.0
NR_MIN_HZ, NR_MIN_S = 1.0e6, 25e-6          # a TDD NR carrier with little to send: a few resource blocks, single symbols (33 us)


def fits(e: dict, w: float, seconds: float, obw: float | None = None) -> bool:
    """Could a burst of this width and length be the record's? Loosely, a mask box being wider and longer than its burst."""
    bw, b = e.get("bandwidth_hz"), e.get("burst_s")
    obw = w if not obw else obw
    lo_w, lo_t = (0.5 * bw["min"], 0.4 * b["min"]) if bw and b else (0.5 * bw["min"] if bw else 0.0, 0.4 * b["min"] if b else 0.0)
    if e.get("temporal") == "tdd" and "nr_fr1_dl" in (e.get("waveforms") or []):
        lo_w, lo_t = min(lo_w, NR_MIN_HZ), min(lo_t, NR_MIN_S)
    return (not bw or lo_w <= max(w, obw) and min(w, obw) <= 1.3 * bw["max"]) and (not b or lo_t <= seconds <= 1.5 * b["max"] + 60e-6)


def exclusive_record(library: dict, lo: float, hi: float) -> dict | None:
    """The one record whose exclusive band holds the box and whose waveforms come in bursts; None when none or several do."""
    es = [e for e in library["entries"] if e.get("band_exclusive") and any(a <= lo and hi <= b for a, b in e["freq_ranges_hz"])]
    return es[0] if len(es) == 1 and es[0].get("waveforms") and es[0]["temporal"] != "continuous" else None


def prefix_sigma(y: np.ndarray, fs: float, scs_hz: float) -> float:
    """How strongly y repeats itself after one OFDM symbol (1 / scs_hz), in standard deviations of noise."""
    n = len(y)
    lag = fs / scs_hz
    k = int(math.floor(lag))
    if n < 2 * k + 64 or k < 8:
        return 0.0
    a, b = y[: n - k - 1], y[k: n - 1] * (1 - (lag - k)) + y[k + 1: n] * (lag - k)
    p = float(np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum()))
    return float(abs(np.vdot(a, b))) / p * math.sqrt(len(a)) if p > 0 else 0.0


def guess(e: dict, m: dict, w: float, seconds: float) -> bool:
    """Do the box's measurements (artefacts.measure_box) allow the guess (module docstring)?"""
    on, snr = float(m.get("on_db") or 0.0), float(m.get("snr_db") or 0.0)
    return on >= MIN_ON_DB and snr >= MIN_SNR_DB and sigma_of(on, w, seconds) >= STEADY_SIGMA and fits(e, w, seconds, float(m.get("obw_hz") or w))


def label_licensed(todo: list, measured: dict, iq, library: dict) -> int:
    """The open boxes [(list, index)] a licensed band explains take its record's label as a candidate. `measured`: id(region) ->
    measure_box. Returns how many."""
    n = 0
    for bs, i in todo:
        b = bs[i]
        r = b.region
        lo, hi, m = float(r.f_lo), float(r.f_hi), measured.get(id(r))
        e = exclusive_record(library, lo, hi)
        if e is None or not m or not guess(e, m, hi - lo, float(r.dur)):
            continue
        best, scs = 0.0, 0.0
        if hi - lo >= 2e6 and float(r.dur) >= 60e-6:
            y, fs, _ = iq.extract(0.5 * (lo + hi), hi - lo, 1.2, float(r.t0), float(r.t0 + r.dur))
            for s in ((e.get("descriptor") or {}).get("ofdm") or {}).get("scs_hz") or []:
                z = prefix_sigma(np.asarray(y), fs, float(s))
                if z > best:
                    best, scs = z, float(s)
        ofdm = best >= PREFIX_SIGMA
        why = (f"a burst ({float(m['on_db']):.1f} dB up) in a band licensed to this service alone"
               + (f"; repeats after a symbol of {scs / 1e3:g} kHz subcarriers ({best:.0f} sigma)" if ofdm else ""))
        bs[i] = replace(b, label="~" + e["label"], level=Level.CANDIDATE, entry=e["id"], how=HOW_BAND, waveform="", evidence=why,
                        confidence=HIGH if ofdm else LOW)
        n += 1
    return n
