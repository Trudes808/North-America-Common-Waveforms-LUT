#!/usr/bin/env python3
"""Benchmark noaa_weather_radio and eas_same_afsk: stage-2 verification and stage-3 decode, emissions per second.

    python tools/bench_same.py                          # NumPy, batch 8
    python tools/bench_same.py --backend cupy --batch 32
    python tools/bench_same.py --only noaa_weather_radio --repeats 5

Cases are the test transmitters' (SYNTH.case at --snr): noaa_weather_radio 0.8 s of NBFM voice / WAT at 50 kHz,
eas_same_afsk 5 s of three SAME headers on an AM carrier at 50 kHz (the band cut the verifier makes of a box).

  noaa verify   the batched stage-2 path on (B, N): `s2.search(s2.front_end(batch))` (channel filter, discriminator,
                12.5 kHz audio, envelope pair test, voice band, symbol-rate lines, WAT track, SAME burst search),
                then the per-row decision
  noaa demod    stage 3 of every emission from its verifier handoff (WAT fields, SAME copies, vote, grammar): host
                parsing, one emission at a time as the cascade calls it
  eas verify    the batched stage-2 path: `s2.search(s2.front_end(batch))` (FM discriminator + AM envelope rows of
                every emission, burst finder, one AFSK burst per row of afsk_demod, sync search), per-row bounds
  eas demod     stage 3 of every emission from the batched search (`s3.decode_search`): copies, 2-of-3 vote, grammar

Times are the median of --repeats runs after one warm-up (on CuPy the device is synchronised before the clock is
read). The GPU is shared on this machine: check nvidia-smi first; pools are freed at the end.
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
from nacw.stage2_verify.waveforms import eas_same_afsk as eas2  # noqa: E402
from nacw.stage2_verify.waveforms import noaa_weather_radio as nwr2  # noqa: E402
from nacw.stage3_demod.waveforms import eas_same_afsk as eas3  # noqa: E402
from nacw.stage3_demod.waveforms import noaa_weather_radio as nwr3  # noqa: E402
from nacw.synth.waveforms._base import emission  # noqa: E402
from nacw.synth.waveforms.eas_same_afsk import SYNTH as EAS_SYNTH  # noqa: E402
from nacw.synth.waveforms.noaa_weather_radio import SYNTH as NWR_SYNTH  # noqa: E402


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


def _cuts(sy, ver, B: int, snr: float, seed: int):
    """B band cuts (as the verifier extracts them) of B synthetic cases, trimmed to a common length."""
    rng = np.random.default_rng(seed)
    cuts = []
    for _ in range(B):
        em = emission(sy.case(rng, snr))
        fc = ver.centres(em)[0] if ver.centre_rule != "box" else em.fc
        iq, fs, _ = em.extract_cached(fc, ver.bandwidth_hz, ver.oversample)
        cuts.append(iq)
    n = min(len(c) for c in cuts)
    return np.stack([c[:n] for c in cuts]).astype(np.complex64), fs


def bench_noaa(xp, B: int, snr: float, repeats: int) -> list[str]:
    X, fs = _cuts(NWR_SYNTH, nwr2.VERIFIER, B, snr, 1)
    Xd = xp.asarray(X)
    state = {}

    def verify():
        fe = nwr2.front_end(Xd, fs)
        r = nwr2.search(fe)
        state["fe"], state["r"] = fe, r
        return [nwr2.decide(r, i)[0] for i in range(B)]

    tv = _time(verify, repeats, xp)
    n_ver = sum(verify())

    # demod alone: precompute the handoffs, time only stage 3
    hand = []
    for i in range(B):
        fe1 = nwr2.front_end(Xd[i], fs)
        hand.append({"_front_end": fe1, "_search": nwr2.search(fe1)})
    td = _time(lambda: [nwr3.decode_nwr(None, fs, NWR_SYNTH.fc_hz, h) for h in hand], repeats, xp)
    dur = X.shape[1] / fs
    return [f"noaa_weather_radio verify  B={B:4d}  {X.shape[1] / 1e3:.0f}k samples ({dur:.2f} s at {fs / 1e3:.1f} kHz)  "
            f"{tv * 1e3:8.1f} ms  {B / tv:8.1f} emissions/s  ({n_ver}/{B} verified at {snr:g} dB)",
            f"noaa_weather_radio demod   B={B:4d}  per emission from the handoff                  "
            f"{td * 1e3:8.1f} ms  {B / td:8.1f} emissions/s"]


def bench_eas(xp, B: int, snr: float, repeats: int) -> list[str]:
    X, fs = _cuts(EAS_SYNTH, eas2.VERIFIER, B, snr, 2)
    Xd = xp.asarray(X)
    state = {}

    def verify():
        fe = eas2.front_end(Xd, fs)
        ss = eas2.search(fe)
        state["fe"], state["ss"] = fe, ss
        return [eas2.VERIFIER.result_of(fe, ss, b, "narrow").verified for b in range(B)]

    tv = _time(verify, repeats, xp)
    n_ver = sum(verify())
    fe, ss = state["fe"], state["ss"]

    def demod():
        return [eas3.decode_search(fe, ss, b) for b in range(B)]

    td = _time(demod, repeats, xp)
    n_conf = sum(d.ok and not d.weak and d.integrity_bits >= 24 for d in demod())
    dur = X.shape[1] / fs
    return [f"eas_same_afsk      verify  B={B:4d}  {X.shape[1] / 1e3:.0f}k samples ({dur:.2f} s at {fs / 1e3:.1f} kHz)  "
            f"{tv * 1e3:8.1f} ms  {B / tv:8.1f} emissions/s  ({n_ver}/{B} verified at {snr:g} dB)",
            f"eas_same_afsk      demod   B={B:4d}  from the batched search (vote, grammar)        "
            f"{td * 1e3:8.1f} ms  {B / td:8.1f} emissions/s  ({n_conf}/{B} confirmed)"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, choices=("noaa_weather_radio", "eas_same_afsk"))
    a = ap.parse_args()
    if a.backend == "cupy":
        import cupy as xp
    else:
        xp = np
    print(f"backend {a.backend}, batch {a.batch}, SNR {a.snr:g} dB, median of {a.repeats}")
    try:
        if not a.only or "noaa_weather_radio" in a.only:
            for line in bench_noaa(xp, a.batch, a.snr, a.repeats):
                print(line, flush=True)
        if not a.only or "eas_same_afsk" in a.only:
            for line in bench_eas(xp, a.batch, a.snr, a.repeats):
                print(line, flush=True)
    finally:
        free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
