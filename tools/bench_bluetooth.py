#!/usr/bin/env python3
"""Benchmark the Bluetooth stages (wave 2, W2-D): emissions per second verified and demodulated, NumPy and CuPy.

    python tools/bench_bluetooth.py                         # both waveforms, both backends, 0.2 s and 1 s emissions
    python tools/bench_bluetooth.py --only bluetooth_classic --no-gpu

One emission is one band cut the way the cascade cuts it (the verifier's bandwidth and oversampling, through
Emission.extract_cached), holding the synthetic frames of the waveform's test transmitter at 20 dB: 0.2 s (one test
case: 8-16 BR/EDR packets of one piconet, or ~15 advertising PDUs) and 1 s (five cases end to end, the length of a sweep
look). The cut is made once, outside the clock; stage 2 is `verify_iq` (front end, search, bound) and stage 3 is
`demod_iq` on the verifier's handoff (no second search). On CuPy the band is handed over as a device array; the
GPU times include the host-side parsing (hits, headers, CRCs) and are synchronised before the clock is read. Medians of
--repeats runs after one warm-up. The GPU is shared: check `nvidia-smi` first; pools are freed after every row.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nacw.core import registry  # noqa: E402
from nacw.core.backend import free_pools, gpu_available  # noqa: E402
from nacw.synth.waveforms._base import Case, emission  # noqa: E402


def cut(wid: str, seconds: float, seed: int = 0):
    """(iq, fs, fc) of one emission of `seconds`, built from consecutive test cases."""
    sy = registry.synth(wid)
    rng = np.random.default_rng(seed)
    parts, fc = [], None
    while sum(len(p) for p in parts) < seconds * sy.fs:
        c = sy.case(rng, 20.0)
        if fc is None:
            fc = c.fc_hz
        elif c.fc_hz != fc:
            continue
        parts.append(c.iq)
    iq = np.concatenate(parts)[: int(seconds * sy.fs)]
    c = Case(iq, sy.fs, fc, sy.bw_hz)
    ver = registry.verifier(wid)
    em = emission(c)
    f = ver.centres(em)[0]
    y, fs, _ = em.extract_cached(f, ver.bandwidth_hz, ver.oversample)
    return y, fs, f


def time_stage(fn, repeats: int, sync=None) -> float:
    fn()
    if sync:
        sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def bench(wid: str, seconds: float, backend: str, repeats: int) -> dict:
    y, fs, fc = cut(wid, seconds)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    sync = None
    if backend == "cupy":
        import cupy as cp
        y = cp.asarray(y)
        sync = cp.cuda.Device().synchronize
    state = {}

    def s2():
        r = ver.verify_iq(y, fs, fc)
        r.handoff.setdefault("fc_hz", fc)
        r.handoff.setdefault("fs_hz", fs)
        state["v"] = r

    def s3():
        state["d"] = dem.demod_iq(y, fs, fc, state["v"])

    t2 = time_stage(s2, repeats, sync)
    t3 = time_stage(s3, repeats, sync)
    v, d = state["v"], state["d"]
    if backend == "cupy":
        free_pools()
    return {"wid": wid, "seconds": seconds, "backend": backend, "t2": t2, "t3": t3, "verified": v.verified, "ok": d.ok,
            "packets": v.measurements.get("packets", v.measurements.get("link_packets")), "samples": int(y.shape[-1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["bluetooth_classic", "ble_beacons_trackers"])
    ap.add_argument("--seconds", nargs="*", type=float, default=[0.2, 1.0])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-cpu", action="store_true")
    a = ap.parse_args(argv)
    backends = ([] if a.no_cpu else ["numpy"]) + ([] if a.no_gpu or not gpu_available() else ["cupy"])
    print("| waveform | emission | backend | stage 2 ms | stage 3 ms | emissions/s verified | emissions/s demodulated | verified / ok |")
    print("|---|---|---|---|---|---|---|---|")
    for wid in a.only:
        for sec in a.seconds:
            for be in backends:
                r = bench(wid, sec, be, a.repeats)
                print(f"| {wid} | {sec:g} s ({r['samples']} samples, {r['packets']} packets) | {be} | {1e3 * r['t2']:.1f} | {1e3 * r['t3']:.1f} | "
                      f"{1 / r['t2']:.1f} | {1 / (r['t2'] + r['t3']):.1f} | {r['verified']} / {r['ok']} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
