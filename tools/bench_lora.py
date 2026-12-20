#!/usr/bin/env python3
"""Benchmark lora_us915: stage-2 verification and stage-3 decode, emissions per second, and real-time factor.

    python tools/bench_lora.py                          # NumPy
    python tools/bench_lora.py --backend cupy           # CuPy (check nvidia-smi first: the GPU is shared)
    python tools/bench_lora.py --seconds 1.0 --repeats 3

Cases are the test transmitter's frames (SYNTH, 2 MSps) at --snr, padded with noise to --seconds, cut as the verifier cuts
a box (500 kHz x 2.5 -> 2 MSps here; 1.92 MSps from a 30.72 or 491.52 MSps recording). The verifier searches all
4 bandwidths x 8 spreading factors x 8 symbol-grid offsets of the whole cut (`s2.search`), so its cost grows with the
cut's length, not with the number of packets; the demodulator reads the packets the verifier handed over.

  verify   VERIFIER.verify_iq on the cut (one emission at a time; the hypotheses are batched inside)
  demod    DEMODULATOR.demod_iq with the verifier's result (frame sync, header, parity, CRC)

Times are the median of --repeats runs after one warm-up (on CuPy the device is synchronised before the clock is read).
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cases", type=int, default=4)
    a = ap.parse_args()
    if a.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    rng = np.random.default_rng(1)
    rows = []
    for k in range(a.cases):
        c = SYNTH.case(rng, a.snr)
        n = int(a.seconds * SYNTH.fs)
        x = c.iq[:n] if len(c.iq) >= n else np.concatenate([c.iq, noise_only(n - len(c.iq), rng) * np.sqrt(
            np.mean(np.abs(c.iq[: int(0.005 * SYNTH.fs)]) ** 2))])
        c.iq = x.astype(np.complex64)
        iq, fs, _ = emission(c).extract_cached(c.fc_hz, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
        iqd = xp.asarray(iq)
        state = {}

        def ver():
            state["v"] = s2.VERIFIER.verify_iq(iqd, fs, c.fc_hz)

        def dem():
            s3.DEMODULATOR.demod_iq(iqd, fs, c.fc_hz, state["v"])
        tv = _time(ver, a.repeats, xp)
        state["v"].handoff.setdefault("fc_hz", c.fc_hz)
        state["v"].handoff.setdefault("fs_hz", fs)
        td = _time(dem, a.repeats, xp)
        rows.append((c.truth["bw"], c.truth["sf"], len(iq) / fs, tv, td))
    print(f"backend {a.backend}, SNR {a.snr:g} dB, cut {a.seconds:g} s at {fs / 1e6:.2f} MSps")
    print("| BW kHz | SF | cut s | verify s | verify per s | x real time | demod s | demod per s |")
    print("|---|---|---|---|---|---|---|---|")
    for bw, sf, dur, tv, td in rows:
        print(f"| {bw / 1e3:g} | {sf} | {dur:.2f} | {tv:.3f} | {1 / tv:.1f} | {dur / tv:.2f} | {td:.4f} | {1 / td:.1f} |")
    free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
