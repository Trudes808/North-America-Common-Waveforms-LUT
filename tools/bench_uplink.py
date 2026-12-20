"""Throughput of the uplink verifiers and demodulators (lte_ul, nr_ul): emissions per second, NumPy and CuPy.

    python tools/bench_uplink.py [--n 16] [--cupy]

One line per waveform and backend: the band of each test emission (its SYNTH case at 20 dB, 24 ms, the box plus
margins) is cut on the host once; then `verify_iq` (activity segments, CP timing, symbol grid, allocation hypotheses,
the DM-RS tests and the bound) and `demod_iq` from its handoff are timed per emission, and the batched LTE path
(`nacw.core.lte.uplink.pusch_transmissions` over all emissions at once, the LTE-M helper) separately. CuPy runs
only with --cupy (the GPU is shared: short runs).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from nacw.core import registry
from nacw.core.backend import free_pools
from nacw.core.lte import uplink as U
from nacw.core.lte import uplink_rx as rx
from nacw.synth.waveforms._base import emission


def _cases(wid: str, n: int):
    sy = registry.synth(wid)
    out = []
    for k in range(n):
        c = sy.case(np.random.default_rng(1000 + k), 20.0)
        em = emission(c)
        iq, fs, _, band = rx.cut(em, registry.verifier(wid).oversample)
        out.append((np.asarray(iq), fs, c.fc_hz, band))
    return out


def bench(wid: str, cases, xp_name: str) -> dict:
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    conv = (lambda a: a) if xp_name == "numpy" else __import__("cupy").asarray
    ver._verify_band(conv(cases[0][0]), cases[0][1], cases[0][2], cases[0][3])       # warm-up (plans, templates)
    tv = td = 0.0
    nv = 0
    for iq, fs, fc, band in cases:
        x = conv(iq)
        t0 = time.perf_counter()
        v = ver._verify_band(x, fs, fc, band)
        t1 = time.perf_counter()
        v.handoff.update({"fc_hz": fc, "fs_hz": fs})
        v.verified = True                                                            # time the handoff path
        dem.demod_iq(x, fs, fc, v)
        t2 = time.perf_counter()
        tv += t1 - t0
        td += t2 - t1
        nv += int(v.log10_pfa is not None and v.log10_pfa <= -4)
    return {"verify_per_s": len(cases) / tv, "demod_per_s": len(cases) / td, "verified": nv, "n": len(cases)}


def bench_batched(cases, xp_name: str) -> float:
    n = min(len(c[0]) for c in cases)
    fs = cases[0][1]
    same = [c for c in cases if c[1] == fs]
    batch = np.stack([c[0][:n] for c in same])
    if xp_name != "numpy":
        import cupy
        batch = cupy.asarray(batch)
    U.pusch_transmissions(batch[:2], fs, band_hz=0.8 * fs)
    t0 = time.perf_counter()
    U.pusch_transmissions(batch, fs, band_hz=0.8 * fs)
    return len(same) / (time.perf_counter() - t0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cupy", action="store_true")
    a = ap.parse_args()
    backends = ["numpy"] + (["cupy"] if a.cupy else [])
    print(f"{'waveform':8s} {'backend':7s} {'verify/s':>9s} {'demod/s':>9s} {'verified':>9s}  batched LTE (emissions/s)")
    for wid in ("lte_ul", "nr_ul"):
        cases = _cases(wid, a.n)
        for b in backends:
            r = bench(wid, cases, b)
            extra = f"{bench_batched(cases, b):9.1f}" if wid == "lte_ul" else ""
            print(f"{wid:8s} {b:7s} {r['verify_per_s']:9.1f} {r['demod_per_s']:9.1f} {r['verified']:4d}/{r['n']:<4d}  {extra}",
                  flush=True)
            if b == "cupy":
                free_pools()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
