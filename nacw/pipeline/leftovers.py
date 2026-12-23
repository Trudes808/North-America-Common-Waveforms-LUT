"""The last best guess (phase 11A): a box no stage and no rule labelled, by what the band is licensed for.

Of the open detections of the 44 wide looks that are real bursts, a large group are transmissions of cellular TDD carriers without an
SS/PBCH block strong enough to verify (C-band, CBRS): short bursts of a few resource blocks, which stage 1's record
(whole slots, tens of MHz) does not match. The band is licensed to that service alone (`band_exclusive`), so a burst there that
could be one of its transmissions is a best guess at it, and no more than that:

  * the box holds a burst: its power steps up by artefacts.STEADY_SIGMA standard deviations of noise and MIN_ON_DB when it begins, and
    stands MIN_SNR_DB above the band around it;
  * it lies inside the band of exactly one exclusive record that names waveforms and is not a continuous service;
  * its width and length are possible for the record (`fits`): a box wider than the service's widest carrier is not it.

The confidence is LOW, or HIGH when the burst repeats itself after one OFDM symbol of the record's numerology (the cyclic prefix:
`prefix_sigma` standard deviations of noise, PREFIX_SIGMA or more). It is never verified: no signature of the waveform was found.

A band that two services share has a record that names no waveforms and says so (`band_guess: burst`; phase 14N: 3450-3550 MHz, cellular or
radar). A burst there takes that record's label from the band and from being a burst, and from nothing else: LOW, no cyclic prefix measured.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..core.backend import on_gpu, to_host
from ..core.types import Level
from .artefacts import STEADY_SIGMA, sigma_of

HOW_BAND = "licensed band"
HOW_SHARED = "burst in a shared band"       # the record says which services share it, not which one this is
MIN_ON_DB, MIN_SNR_DB = 0.5, 1.5
LOW, HIGH = 0.4, 0.7
PREFIX_SIGMA = 5.0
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
    """The one record whose exclusive band holds the box and whose waveforms come in bursts, or that only guesses at bursts (`band_guess`);
    None when none or several do."""
    es = [e for e in library["entries"] if e.get("band_exclusive") and any(a <= lo and hi <= b for a, b in e["freq_ranges_hz"])]
    return es[0] if len(es) == 1 and (es[0].get("waveforms") or es[0].get("band_guess") == "burst") and es[0]["temporal"] != "continuous" else None


def prefix_sigma(y: np.ndarray, fs: float, scs_hz: float) -> float:
    """How strongly y repeats itself one OFDM symbol (1 / scs_hz) later, at the places a cyclic prefix of 7 % recurs: the best of the
    prefix's phases, in standard deviations of noise (of a complex sum: noise passes z with probability exp(-z^2) per phase)."""
    n, lag = len(y), fs / scs_hz
    k, cp = int(math.floor(lag)), int(round(0.07 * lag))
    if cp < 4 or n < 3 * (k + cp):
        return 0.0
    f = lag - k
    p = np.conj(y[: n - k - 1]) * (y[k: n - 1] * (1 - f) + y[k + 1: n] * f)
    run = np.concatenate([[0.0], np.cumsum(p)])
    run2 = np.concatenate([[0.0], np.cumsum(np.abs(p) ** 2)])
    period = lag * (1 + 0.0703)                                         # normal prefix: 144 of 2048 samples
    m = int((len(p) - cp) / period)
    at = np.round(np.arange(0, period, max(cp / 3.0, 1.0))[:, None] + period * np.arange(m)[None, :]).astype(int)
    at = np.minimum(at, len(p) - cp)
    tot = (run[at + cp] - run[at]).sum(axis=1)
    var = (run2[at + cp] - run2[at]).sum(axis=1)
    return float((np.abs(tot) / np.sqrt(np.maximum(var, 1e-30))).max())


@lru_cache(maxsize=1)
def _kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw complex64 y, int64 o, int64 n, int64 phase, int64 lag, float32 frac, int64 cp_, float64 period, float64 stride", "float64 z",
        """
        const long long np = n - lag - 1, m = (long long)((np - cp_) / period);
        double re = 0, im = 0, e = 0;
        for (long long j = 0; j < m; ++j) {
            long long at = (long long)rint(phase * stride + period * j);
            if (at > np - cp_) at = np - cp_;
            for (long long k = at; k < at + cp_; ++k) {
                const complex<float> a = y[o + k + lag], b = y[o + k + lag + 1], c = y[o + k];
                const complex<float> p = conj(c) * (a * (1.0f - frac) + b * frac);
                re += p.real(); im += p.imag(); e += (double)p.real() * p.real() + (double)p.imag() * p.imag();
            }
        }
        z = sqrt(re * re + im * im) / sqrt(e > 1e-30 ? e : 1e-30);
        """, "nacw_prefix_sigma")


def prefix_sigmas(ys: list, fs: list, scs_hz: float) -> list[float]:
    """prefix_sigma of many bursts at one spacing. On CuPy one kernel for all: every phase of every burst is one serial sum over its own samples, so
    a burst's figure does not depend on the others. NumPy: one after the other, the reference."""
    if not ys or not on_gpu(ys[0]):
        return [prefix_sigma(np.asarray(y), f, scs_hz) for y, f in zip(ys, fs)]
    import cupy as cp
    out, rows, at = [0.0] * len(ys), [], 0
    for i, (y, f) in enumerate(zip(ys, fs)):
        n, lag = len(y), f / scs_hz
        k, c = int(math.floor(lag)), int(round(0.07 * lag))
        if c >= 4 and n >= 3 * (k + c):
            stride = max(c / 3.0, 1.0)
            period = lag * (1 + 0.0703)
            rows += [(i, at, n, j, k, lag - k, c, period, stride) for j in range(int(math.ceil(period / stride)))]
        at += n
    if rows:
        c = list(zip(*rows))
        a = [cp.asarray(np.array(v, dtype=t)) for v, t in zip(c[1:], (np.int64, np.int64, np.int64, np.int64, np.float32, np.int64, np.float64, np.float64))]
        z = to_host(_kernel()(cp.concatenate(ys), *a))
        for i, v in zip(c[0], z.tolist()):
            out[i] = max(out[i], v)
    return out


def guess(e: dict, m: dict, w: float, seconds: float) -> bool:
    """Do the box's measurements (artefacts.measure_box) allow the guess (module docstring)?"""
    on, snr = float(m.get("on_db") or 0.0), float(m.get("snr_db") or 0.0)
    return on >= MIN_ON_DB and snr >= MIN_SNR_DB and sigma_of(on, w, seconds) >= STEADY_SIGMA and fits(e, w, seconds, float(m.get("obw_hz") or w))


def wants_prefix(e: dict, w: float, seconds: float) -> bool:
    """Is the cyclic prefix of a burst guessed at measured: the record names waveforms, and the burst is wide and long enough to show one."""
    return bool(e.get("waveforms")) and w >= 2e6 and seconds >= 60e-6


def spacings(e: dict) -> list[float]:
    return [float(s) for s in ((e.get("descriptor") or {}).get("ofdm") or {}).get("scs_hz") or []]


def best_prefix(z: list[tuple[float, float]]) -> tuple[float, float]:
    """(sigma, spacing) of the spacing whose prefix shows best, the first of equals; (0, 0) for none."""
    best, scs = 0.0, 0.0
    for v, s in z:
        if v > best:
            best, scs = v, s
    return best, scs


def named(e: dict, m: dict, prefix: tuple[float, float] = (0.0, 0.0)) -> dict:
    """The label of a burst (`guess`) in the band of record `e`: the fields of a box or of a ledger entry, the label without its mark."""
    if not e.get("waveforms"):                                         # two services share the band: nothing is measured to tell them apart
        return {"label": e["label"], "entry": e["id"], "how": HOW_SHARED, "confidence": LOW,
                "evidence": f"a burst ({float(m['on_db']):.1f} dB up); {e['name'][0].lower() + e['name'][1:]}"}
    ofdm = prefix[0] >= PREFIX_SIGMA
    why = (f"a burst ({float(m['on_db']):.1f} dB up) in a band licensed to this service alone"
           + (f"; repeats after a symbol of {prefix[1] / 1e3:g} kHz subcarriers ({prefix[0]:.0f} sigma)" if ofdm else ""))
    return {"label": e["label"], "entry": e["id"], "how": HOW_BAND, "confidence": HIGH if ofdm else LOW, "evidence": why}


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
        n += 1
        z = []
        if wants_prefix(e, hi - lo, float(r.dur)):
            y, fs, _ = iq.extract(0.5 * (lo + hi), hi - lo, 1.2, float(r.t0), float(r.t0 + r.dur))
            z = [(prefix_sigma(np.asarray(y), fs, s), s) for s in spacings(e)]
        x = named(e, m, best_prefix(z))
        bs[i] = replace(b, waveform="", level=Level.CANDIDATE, **{**x, "label": "~" + x["label"]})
    return n
