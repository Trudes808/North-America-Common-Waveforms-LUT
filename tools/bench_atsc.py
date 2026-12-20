#!/usr/bin/env python3
"""Benchmark atsc_tv: stage-2 verification and stage-3 decode, emissions per second and fraction of real time.

    python tools/bench_atsc.py --backend numpy [--batches 1 4 16] [--dur 0.1] [--repeats 3]
    python tools/bench_atsc.py --backend cupy  [--real]     # GPU (check nvidia-smi first: the GPU is shared)

Emissions are synthetic ATSC stations (nacw/synth/waveforms/atsc_tv.py) at 20 dB, `--dur` seconds each, at the
verifier's extraction rate (10.762 MSps = 1 sample per symbol). verify = the stage-2 front end (pilot, VSB matched
filter, segment sync and clock, symbol stream, field syncs) and search (fold modulo 313, PN511 sign test) on a batch
of B emissions in ONE call; decode = the stage-3 chain per emission (equaliser, trellis, de-interleaver, RS,
de-randomiser, TS / PSIP). Real time: an ATSC channel carries 10.762 Msym/s; `x real time` = seconds of channel
processed per second of compute (above 1 is faster than real time). `--real` adds one row on 1 s of the real
K32OJ-D look (581 MHz) when /srv/shared is reachable. GPU times are medians after one warm-up, device synchronised.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")      # a small solve with 20 BLAS threads on a loaded host took 0.6 s

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nacw.core.backend import free_pools  # noqa: E402
from nacw.stage2_verify.waveforms import atsc_tv as s2  # noqa: E402
from nacw.stage3_demod.waveforms import atsc_tv as s3  # noqa: E402
from nacw.synth.waveforms import atsc_tv as tx  # noqa: E402
from nacw.synth.waveforms._base import add_noise  # noqa: E402

REAL = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/n320_atsc_tv_uhf_upper_edgecut_565-585MHz_c575M_r20M_g55_ch1")


def _sync(xp):
    if xp is not np:
        xp.cuda.Stream.null.synchronize()


def _time(fn, repeats, xp):
    fn()
    _sync(xp)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync(xp)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def emissions(B: int, dur: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sy = tx.SYNTH
    rows = []
    n = int(dur * sy.fs)
    while len(rows) < B:
        x, _ = sy.frames(rng)
        reps = int(np.ceil(n / len(x)))
        x = np.tile(x, reps)[:n] if reps > 1 else x[:n]
        rows.append(add_noise(x, sy.fs, sy.bw_hz, 20.0, rng))
    return np.stack(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--dur", type=float, default=0.035, help="seconds per emission (one synth case is 35 ms)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    if a.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    fs = tx.SYNTH.fs
    print(f"| backend | B | window s | verify ms | verify emissions/s | verify x real time | decode ms / emission | decode x real time | RS packets ok |")
    print("|---|---|---|---|---|---|---|---|---|")
    for B in a.batches:
        X = xp.asarray(emissions(B, a.dur))
        tv = _time(lambda: s2.search(s2.front_end(X, fs)), a.repeats, xp)
        fe = s2.front_end(X, fs)
        rs = s2.search(fe)
        td = _time(lambda: [s3.decode_window(fe, r["field_phase"], r["parity0"], row=i) for i, r in enumerate(rs)], max(1, a.repeats // 2), xp)
        ok = sum(s3.decode_window(fe, r["field_phase"], r["parity0"], row=i)["n_ok"] for i, r in enumerate(rs))
        print(f"| {a.backend} | {B} | {a.dur:g} | {1e3 * tv:.1f} | {B / tv:.1f} | {B * a.dur / tv:.2f} | {1e3 * td / B:.1f} | "
              f"{B * a.dur / td:.2f} | {ok} |", flush=True)
        del X, fe
        free_pools()
    if a.real and REAL.exists():
        from nacw.core.capture import CaptureIQ
        meta = json.loads(next(REAL.glob("*.sigmf-meta")).read_text())
        g = meta["global"]
        cap = CaptureIQ(next(REAL.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"], meta["captures"][0]["core:frequency"])
        y, fsr, _ = cap.extract(581e6, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
        Y = xp.asarray(y)
        dur = len(y) / fsr
        tv = _time(lambda: s2.search(s2.front_end(Y, fsr)), max(1, a.repeats // 2), xp)
        fe = s2.front_end(Y, fsr)
        r = s2.search(fe)[0]
        td = _time(lambda: s3.decode_window(fe, r["field_phase"], r["parity0"]), 1, xp)
        w = s3.decode_window(fe, r["field_phase"], r["parity0"])
        print(f"| {a.backend} real K32OJ-D | 1 | {dur:.3f} | {1e3 * tv:.0f} | {1 / tv:.2f} | {dur / tv:.2f} | {1e3 * td:.0f} | {dur / td:.2f} | "
              f"{w['n_ok']}/{w['n_tried']} |", flush=True)
        free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
