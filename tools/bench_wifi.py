"""Throughput of the Wi-Fi verifiers and demodulators (wave 2, W2-A), NumPy and CuPy.

    python tools/bench_wifi.py [--n 16] [--backends numpy cupy] [--real]

Per waveform id: emissions per second through `verify_iq` and through `demod_iq` (with the verifier's handoff), on
its own test transmitter's cases (20 MSps, 10-12 ms, 4-8 PPDUs each); each emission starts with empty caches, so
the shared front end is counted in every verifier. Then the batched front end alone: E emissions stacked as rows
of one `ppdu.front_end` call (PPDUs per second). With --real, one second of the OTA channel 36 capture (20 MSps,
121 PPDUs) through the non-HT verifier and demodulator. One line per (waveform, backend).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacw.core import registry  # noqa: E402
from nacw.core.wifi import ofdm_verify, ppdu  # noqa: E402

IDS = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be",
       "wifi_80211b_dsss", "wifi_direct_nan", "wifi_awdl_apple")
CH36 = Path("/srv/shared/Datasets/ARGUS/OOD_captures/OTA/n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0/"
            "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0.sigmf-data")


def _sync(xp):
    if xp is not np:
        xp.cuda.Device().synchronize()


def bench_id(wid: str, n: int, xp) -> tuple:
    sy, ver, dem = registry.synth(wid), registry.verifier(wid), registry.demodulator(wid)
    cases = [sy.case(np.random.default_rng(100 + i), 20.0) for i in range(n)]
    arrs = [xp.asarray(c.iq) for c in cases]
    # warm-up (kernels, FFT plans)
    v = ver.verify_iq(arrs[0], cases[0].fs, cases[0].fc_hz)
    v.handoff.setdefault("fc_hz", cases[0].fc_hz)
    v.handoff.setdefault("fs_hz", cases[0].fs)
    dem.demod_iq(arrs[0], cases[0].fs, cases[0].fc_hz, v)
    ofdm_verify.clear_cache()
    tv = td = 0.0
    n_ver = n_ok = 0
    for c, a in zip(cases, arrs):
        ofdm_verify.clear_cache()
        _sync(xp)
        t = time.perf_counter()
        v = ver.verify_iq(a, c.fs, c.fc_hz)
        _sync(xp)
        tv += time.perf_counter() - t
        v.handoff.setdefault("fc_hz", c.fc_hz)
        v.handoff.setdefault("fs_hz", c.fs)
        t = time.perf_counter()
        d = dem.demod_iq(a, c.fs, c.fc_hz, v)
        _sync(xp)
        td += time.perf_counter() - t
        n_ver += int(v.verified)
        n_ok += int(d.ok)
    return n / tv, n / td, n_ver, n_ok, len(cases[0].iq) / cases[0].fs


def bench_batch(n: int, xp) -> tuple:
    sy = registry.synth("wifi_ht_80211n")
    cases = [sy.case(np.random.default_rng(200 + i), 20.0) for i in range(n)]
    L = max(len(c.iq) for c in cases)
    X = np.zeros((n, L), np.complex64)
    for i, c in enumerate(cases):
        X[i, : len(c.iq)] = c.iq
    Xd = xp.asarray(X)
    ppdu.front_end(Xd[:2], 20e6)
    _sync(xp)
    t = time.perf_counter()
    fe = ppdu.front_end(Xd, 20e6)
    _sync(xp)
    dt = time.perf_counter() - t
    return n / dt, fe.n / dt, fe.n


def bench_real(xp) -> tuple:
    from nacw.core.capture import read_iq
    x = xp.asarray(read_iq(CH36, "ci16_le", 0, 20_000_000).astype(np.complex64))
    ver, dem = registry.verifier("wifi_ofdm_80211ag"), registry.demodulator("wifi_ofdm_80211ag")
    ofdm_verify.clear_cache()
    _sync(xp)
    t = time.perf_counter()
    v = ver.verify_iq(x, 20e6, 5180e6)
    _sync(xp)
    tv = time.perf_counter() - t
    v.handoff.update(fc_hz=5180e6, fs_hz=20e6)
    t = time.perf_counter()
    d = dem.demod_iq(x, 20e6, 5180e6, v)
    _sync(xp)
    return tv, time.perf_counter() - t, v.measurements.get("ppdus"), d.fields.get("mpdus_fcs_ok")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--backends", nargs="*", default=["numpy", "cupy"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    print("| waveform | backend | verify emissions/s | demod emissions/s | verified | confirmed-level ok | emission |")
    print("|---|---|---|---|---|---|---|")
    for b in a.backends:
        if b == "cupy":
            import cupy as xp
        else:
            xp = np
        for wid in IDS:
            if a.only and wid not in a.only:
                continue
            rv, rd, nv, nk, dur = bench_id(wid, a.n, xp)
            print(f"| {wid} | {b} | {rv:.1f} | {rd:.1f} | {nv}/{a.n} | {nk}/{a.n} | {dur * 1e3:.1f} ms at 20 MSps |", flush=True)
        re_, rp, npp = bench_batch(a.n, xp)
        print(f"| front end, {a.n} emissions as rows of one call | {b} | {re_:.1f} | - | {npp} PPDUs, {rp:.0f} PPDUs/s | - | 10 ms |", flush=True)
        if a.real and CH36.exists():
            tv, td, npp, nok = bench_real(xp)
            print(f"| wifi_ofdm_80211ag, 1 s real band (ch 36) | {b} | {1 / tv:.2f} | {1 / td:.2f} | {npp} PPDUs | {nok} MPDUs FCS ok | 1 s at 20 MSps |", flush=True)
        if b == "cupy":
            from nacw.core.backend import free_pools
            ofdm_verify.clear_cache()
            free_pools()
    return 0


if __name__ == "__main__":
    sys.exit(main())
