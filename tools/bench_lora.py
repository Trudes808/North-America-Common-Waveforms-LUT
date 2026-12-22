#!/usr/bin/env python3
"""Benchmark lora_us915: batched stage 2 (verify_batch) and stage 3 (demod_batch), on NumPy and on CuPy.

    python tools/bench_lora.py                                   # NumPy, batches 1 / 8 / 32
    python tools/bench_lora.py --backend cupy --batches 1 8 32   # CuPy (other GPU users disturb the numbers)
    python tools/bench_lora.py --seconds 0.5 --repeats 3

Rows are the test transmitter's frames (SYNTH, random BW 62.5-500 kHz, SF 7-11) at --snr, cut as the verifier cuts a box
(500 kHz x 2.5 -> 2 MSps), trimmed or noise-padded to --seconds each and stacked (B, N). The verifier searches all 4
bandwidths x 8 spreading factors x 8 symbol-grid offsets of every row (the cost follows the seconds of signal, not the
packets); the demodulator decodes the packets the verifier handed over. Reported per batch size: emissions per second
and seconds of signal per second (verify, demod, both), the median of --repeats runs after one warm-up (on CuPy the
device is synchronised before the clock is read).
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
from nacw.stage2_verify.waveforms import lora_us915 as s2  # noqa: E402
from nacw.stage3_demod.waveforms import lora_us915 as s3  # noqa: E402
from nacw.synth.waveforms._base import emission, noise_only  # noqa: E402
from nacw.synth.waveforms.lora_us915 import SYNTH  # noqa: E402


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


def rows(n_rows: int, seconds: float, snr: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    out, fs = [], None
    for _ in range(n_rows):
        c = SYNTH.case(rng, snr)
        x, fs, _ = emission(c).extract_cached(c.fc_hz, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
        n = int(seconds * fs)
        x = np.asarray(x)
        if len(x) < n:
            lvl = np.sqrt(np.mean(np.abs(x[: max(1, int(0.005 * fs))]) ** 2))
            x = np.concatenate([x, (noise_only(n - len(x), rng) * lvl).astype(np.complex64)])
        out.append(x[:n])
    return np.stack(out).astype(np.complex64), fs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    a = ap.parse_args()
    if a.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    X, fs = rows(max(a.batches), a.seconds, a.snr)
    print(f"backend {a.backend}, SNR {a.snr:g} dB, rows of {a.seconds:g} s at {fs / 1e6:.2f} MSps")
    print("| batch | verify s | verify emissions/s | verify signal-s/s | demod s | demod emissions/s | both signal-s/s | confirmed |")
    print("|---|---|---|---|---|---|---|---|")
    for B in a.batches:
        Xd = xp.asarray(X[:B])
        fcs = [SYNTH.fc_hz] * B
        state = {}

        def ver():
            state["v"] = s2.VERIFIER.verify_batch(Xd, fs, fcs)

        def dem():
            state["d"] = s3.DEMODULATOR.demod_batch(Xd, fs, fcs, vers=state["v"])
        tv = _time(ver, a.repeats, xp)
        td = _time(dem, a.repeats, xp)
        conf = sum(1 for d in state["d"] if d.ok and d.integrity_bits >= 24)
        sig = B * a.seconds
        print(f"| {B} | {tv:.3f} | {B / tv:.1f} | {sig / tv:.2f} | {td:.3f} | {B / td:.1f} | {sig / (tv + td):.2f} | {conf}/{B} |")
        free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
