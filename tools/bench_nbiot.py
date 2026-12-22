#!/usr/bin/env python3
"""Benchmark nbiot: batched stage 2 (verify_batch) and stage 3 (demod_batch), on NumPy and on CuPy.

    python tools/bench_nbiot.py                                   # NumPy, test-transmitter rows, batches 1 / 8 / 32
    python tools/bench_nbiot.py --backend cupy
    python tools/bench_nbiot.py --real --batches 1 4 8            # the OTA 700 MHz look's 746-756 MHz box (needs the data)

Rows: the test transmitter's anchors at --snr (0.45 s, the 2.2 MHz cut of a 200 kHz box at 3.84 MSps), or with --real
the verifier's cut of the 746-756 MHz LTE box of the OTA 700 MHz look (12 MHz at 15.625 MSps, 1 s), repeated. Reported
per batch size: emissions per second and seconds of signal per second (verify, demod, both), the median of --repeats
runs after one warm-up (CuPy: the device synchronised before the clock is read).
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

from nacw.core.backend import free_pools  # noqa: E402
from nacw.stage2_verify.waveforms import nbiot as s2  # noqa: E402
from nacw.stage3_demod.waveforms import nbiot as s3  # noqa: E402
from nacw.synth.waveforms._base import emission  # noqa: E402
from nacw.synth.waveforms.nbiot import SYNTH  # noqa: E402


def _sync(xp):
    if xp is not np:
        xp.cuda.Stream.null.synchronize()


def _time(fn, repeats: int, xp) -> float:
    fn()
    _sync(xp)
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        _sync(xp)
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def synth_rows(n_rows: int, snr: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    out, fs = [], None
    for _ in range(n_rows):
        em = emission(SYNTH.case(rng, snr))
        x, fs, _ = em.extract_cached(em.fc, s2.cut_width(em), 1.0)
        out.append(np.asarray(x))
    n = min(len(x) for x in out)
    return np.stack([x[:n] for x in out]).astype(np.complex64), fs, 755.5e6


def real_rows(n_rows: int):
    sys.path.insert(0, str(ROOT))
    from nacw.core.types import Emission
    from tests.test_wf_nbiot import LOOKS, _capture
    em = Emission(source=_capture(LOOKS[0]), f_lo=746.0e6, f_hi=756.0e6)
    x, fs, _ = em.extract_cached(em.fc, s2.cut_width(em), 1.0)
    x = np.asarray(x)[: int(fs)]
    return np.stack([x] * n_rows).astype(np.complex64), fs, em.fc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    xp = np
    if a.backend == "cupy":
        import cupy as xp
    X, fs, fc = real_rows(max(a.batches)) if a.real else synth_rows(max(a.batches), a.snr)
    sec = X.shape[1] / fs
    print(f"backend {a.backend}, {'real OTA 700 MHz box' if a.real else f'test anchors at {a.snr:g} dB'}, rows of "
          f"{sec:.3f} s at {fs / 1e6:.3f} MSps")
    print("| batch | verify s | verify emissions/s | verify signal-s/s | demod s | demod emissions/s | both signal-s/s | confirmed |")
    print("|---|---|---|---|---|---|---|---|")
    for B in a.batches:
        Xd = xp.asarray(X[:B])
        fcs = [fc] * B
        state = {}

        def ver():
            state["v"] = s2.VERIFIER.verify_batch(Xd, fs, fcs)

        def dem():
            state["d"] = s3.DEMODULATOR.demod_batch(Xd, fs, fcs, vers=state["v"])
        tv = _time(ver, a.repeats, xp)
        td = _time(dem, a.repeats, xp)
        conf = sum(1 for d in state["d"] if d.ok and d.integrity_bits >= 24)
        sig = B * sec
        print(f"| {B} | {tv:.3f} | {B / tv:.1f} | {sig / tv:.2f} | {td:.3f} | {B / td:.1f} | {sig / (tv + td):.2f} | {conf}/{B} |")
        state.clear()
        free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
