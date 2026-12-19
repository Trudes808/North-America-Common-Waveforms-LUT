"""Emissions per second of the W2-B downlink waveforms (nr_fr1_dl, lte_m), verified and demodulated, NumPy and CuPy.

    python tools/bench_cellular.py [--batch 16] [--reps 2] [--backends numpy cupy]

nr_fr1_dl runs batched: B synthetic 50 ms carriers (15.36 MSps, 10 MHz, both configurations) stacked into one (B, N)
array through the front end and the SSB search (stage 2) and the PBCH decode of every row (stage 3; the polar decoder
runs on the host below 256 codewords, nacw/core/nr/pbch.py). lte_m runs per emission (it is the lte_downlink verifier
and demodulator plus the PBCH-repetition test). The time is the median of `reps` runs after one warm-up.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacw.core.backend import free_pools  # noqa: E402
from nacw.core.capture import SnippetSource  # noqa: E402
from nacw.core.types import Emission  # noqa: E402
from nacw.stage2_verify.waveforms import lte_m as m2  # noqa: E402
from nacw.stage2_verify.waveforms import nr_fr1_dl as s2  # noqa: E402
from nacw.stage3_demod.waveforms import lte_m as m3  # noqa: E402
from nacw.stage3_demod.waveforms import nr_fr1_dl as s3  # noqa: E402
from nacw.synth.waveforms import lte_m as lsy  # noqa: E402
from nacw.synth.waveforms import nr_fr1_dl as nsy  # noqa: E402


def _sync(xp):
    if xp is not np:
        xp.cuda.Stream.null.synchronize()


def nr_batch(kind: str, B: int, xp) -> tuple[float, float, int, int]:
    rng = np.random.default_rng(1)
    cases = [nsy.SYNTH.case(rng, 15.0, kind=kind) for _ in range(B)]
    n = min(len(c.iq) for c in cases)
    X = xp.asarray(np.stack([c.iq[:n] for c in cases]))
    fc = cases[0].fc_hz
    t0 = time.perf_counter()
    fe = s2.front_end(X, nsy.FS, fc)
    res = s2.search(fe)
    _sync(xp)
    t1 = time.perf_counter()
    ok = sum(1 for r in res if r["cells"])
    outs = s3.decode_rows(fe, res)                                               # one LLR / polar batch for all rows
    conf = sum(int(len(o["group"]) >= s3.MIN_SSB_OK) for o in outs)
    _sync(xp)
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1, ok, conf


def lte_m_each(B: int, xp) -> tuple[float, float, int, int]:
    rng = np.random.default_rng(2)
    cases = [lsy.SYNTH.case(rng, 15.0) for _ in range(B)]
    tv = td = 0.0
    nv = nc = 0
    for c in cases:
        src = SnippetSource(c.iq, c.fs, c.fc_hz)
        em = Emission(source=src, f_lo=c.fc_hz - c.bw_hz / 2, f_hi=c.fc_hz + c.bw_hz / 2)
        if xp is not np:                               # put the cut band on the device before the stages
            key_iq = src.extract(c.fc_hz, m2.VERIFIER.bandwidth_hz, m2.VERIFIER.oversample)
            em.cache[("extract", float(c.fc_hz), float(m2.VERIFIER.bandwidth_hz), float(m2.VERIFIER.oversample), em.t0, em.t1)] = (
                xp.asarray(key_iq[0]), key_iq[1], key_iq[2])
        t0 = time.perf_counter()
        v = m2.VERIFIER.verify(em)
        _sync(xp)
        t1 = time.perf_counter()
        d = m3.DEMODULATOR.demod(em, v) if v.verified else None
        _sync(xp)
        t2 = time.perf_counter()
        tv += t1 - t0
        td += t2 - t1
        nv += int(v.verified)
        nc += int(d is not None and d.ok)
    return tv, td, nv, nc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--backends", nargs="*", default=["numpy", "cupy"])
    a = ap.parse_args()
    rows = []
    for be in a.backends:
        if be == "cupy":
            try:
                import cupy as xp
                xp.zeros(1)
            except Exception as ex:  # noqa: BLE001
                print(f"cupy unavailable: {ex}")
                continue
        else:
            xp = np
        for name, fn in (("nr_fr1_dl tdd30", lambda: nr_batch("tdd30", a.batch, xp)),
                         ("nr_fr1_dl fdd15", lambda: nr_batch("fdd15", a.batch, xp)),
                         ("lte_m", lambda: lte_m_each(max(a.batch // 2, 1), xp))):
            fn()                                                                  # warm-up
            runs = [fn() for _ in range(a.reps)]
            tv = statistics.median(r[0] for r in runs)
            td = statistics.median(r[1] for r in runs)
            B = a.batch if name.startswith("nr") else max(a.batch // 2, 1)
            rows.append((name, be, B, tv, td, runs[-1][2], runs[-1][3]))
            print(f"{name:16s} {be:6s} B {B:3d}: verify {B / tv:7.1f} em/s ({tv * 1e3:7.1f} ms), demod {B / max(td, 1e-9):7.1f} em/s "
                  f"({td * 1e3:7.1f} ms), verified {runs[-1][2]}/{B}, confirmed {runs[-1][3]}/{B}", flush=True)
            if xp is not np:
                free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
