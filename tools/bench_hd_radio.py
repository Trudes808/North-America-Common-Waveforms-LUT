#!/usr/bin/env python3
"""Benchmark hd_radio_fm (NRSC-5): stage-2 verification and stage-3 PIDS / SIS decode, emissions per second.

    python tools/bench_hd_radio.py                         # NumPy, batch 8, synthetic 0.75 s cases at 25 dB
    python tools/bench_hd_radio.py --backend cupy --batch 32
    python tools/bench_hd_radio.py --rate 781250 --snr 20  # cut at the rate a 50 MSps capture extract gives

Each case is SYNTH.case (mono FM host + MP1 sidebands, -20..-14 dBc, random carrier / timing offsets) resampled to
--rate (default 768000, what a 24.576 MSps capture extract gives: the Fourier resample to 744187.5 Sa/s is included).

  verify   the batched stage-2 path on (B, N): front_end over the first 0.35 s of every row (one FFT pair),
           cp_timing, ofdm_symbols, sync_scores for every shift x alignment x polarity x set, then the per-row
           decisions (best hypothesis, system control words, powers): `search(front_end(batch))`
  demod    stage 3 per emission from the verifier's handoff over the whole record: front end, OFDM grids,
           system control words, channel estimate per block, PIDS deinterleave + batched Viterbi + CRC + SIS
           (the decode runs on the host after the grids; one emission at a time, as the cascade calls it)

Times are the median of --repeats runs after one warm-up (the device synchronised before the clock is read on CuPy).
The GPU is shared on this machine: check nvidia-smi first; pools are freed at the end.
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
from nacw.stage2_verify.waveforms import hd_radio_fm as s2  # noqa: E402
from nacw.stage3_demod.waveforms import hd_radio_fm as s3  # noqa: E402
from nacw.synth.waveforms._base import resample_complex  # noqa: E402
from nacw.synth.waveforms.hd_radio_fm import SYNTH  # noqa: E402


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rate", type=float, default=768000.0)
    ap.add_argument("--snr", type=float, default=25.0)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    if a.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    rows, truths = [], []
    for i in range(a.batch):
        c = SYNTH.case(np.random.default_rng(100 + i), a.snr)
        rows.append(resample_complex(c.iq, c.fs, a.rate))
        truths.append(c.truth)
    n = min(len(r) for r in rows)
    host = np.stack([r[:n] for r in rows]).astype(np.complex64)
    batch = xp.asarray(host)
    dur = n / a.rate

    res = {}

    def verify():
        res["v"] = s2.search(s2.front_end(batch, a.rate))

    t_v = _time(verify, a.repeats, xp)
    outs = res["v"] if isinstance(res["v"], list) else [res["v"]]
    n_ver = sum(int(o.get("ok") and o["best"]["log10_pfa"] <= s2.VERIFY_MAX_LOG10_PFA) for o in outs)
    hand = []
    for o in outs:
        b = o["best"]
        hand.append({"t0": o["t0"], "cfo_hz": o["cfo_hz"], "shift": b["shift"], "align": b["align"], "flip": b["flip"],
                     "theta": b["theta"], "side_rate": [o["per_sideband"]["lower"]["rate"], o["per_sideband"]["upper"]["rate"]],
                     "psmi": o["psmi"]})

    def demod():
        res["d"] = [s3.decode_hd(batch[i], a.rate, hand[i]) for i in range(a.batch)]

    t_d = _time(demod, a.repeats, xp)
    n_conf = sum(int(d.ok and not d.weak and d.integrity_bits >= 24) for d in res["d"])
    n_id = sum(int(d.fields.get("call_sign") == t["call_sign"]) for d, t in zip(res["d"], truths))
    print(f"hd_radio_fm  backend={a.backend}  B={a.batch}  rate={a.rate:.0f}  record={dur:.2f} s  SNR={a.snr:g} dB")
    print(f"  verify  {t_v * 1e3:8.1f} ms / batch  {a.batch / t_v:8.1f} emissions/s  ({n_ver}/{a.batch} verified, "
          f"window {s2.VERIFY_WINDOW_S} s)")
    print(f"  demod   {t_d * 1e3:8.1f} ms / batch  {a.batch / t_d:8.1f} emissions/s  ({n_conf}/{a.batch} confirmed, "
          f"{n_id} call signs right, whole {dur:.2f} s record)")
    free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
