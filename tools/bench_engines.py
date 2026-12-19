#!/usr/bin/env python3
"""Benchmark the receiver engines (phase 3e): CuPy (GPU) against NumPy (CPU) for batches of frames.

    python tools/bench_engines.py                      # B = 64 and 256, every engine
    python tools/bench_engines.py --batches 64 --only wifi_ofdm polar_pbch
    python tools/bench_engines.py --no-cpu             # GPU column only

Each row times one complete engine call on a whole batch of synthetic frames (the inputs are built by the test
helpers in tests/engines, so they are realistic: multipath, carrier and clock offsets, noise):

  wifi_ofdm     Wi-Fi 20 MHz PPDU, preamble + L-SIG + 19 data symbols: Schmidl-Cox, LTF timing / CFO, LS channel,
                equalise, pilot phase tracking, 16-QAM decisions (dsp/ofdm_rx)
  lte_subframe  LTE 1.4 MHz subframe at 1.92 MSps: CP timing, PSS search (3 roots x 5 integer CFOs), CRS channel,
                QPSK decisions (dsp/ofdm_rx)
  nr_ssb        NR 30 kHz SSB at 7.68 MSps: CP timing, PSS, SSS (1008), DM-RS i_SSB search, PBCH QPSK (dsp/ofdm_rx)
  dsss_80211b   802.11b 1 Mbit/s PPDU (~1 ms at 22 MSps): Barker despreading, SFD, PLCP header + CRC (dsp/dsss)
  vsb_atsc      ATSC 1.0, 28 segments (~2.2 ms at 12.5 MSps) with a field sync: pilot, matched filter, segment and
                field sync (dsp/vsb)
  afsk_same     SAME AFSK burst, 0.5 s of audio at 24 kHz (dsp/afsk)
  qam_demap     max-log soft demapping of 4096 64-QAM symbols per frame (dsp/qam)
  polar_pbch    NR PBCH polar SC-list decode, L = 8, 864 LLRs per frame (fec/polar)
  bcc_wifi      802.11 BCC encode of a 1500-octet PSDU and the 64-QAM 3/4 deinterleave + depuncture (fec/convcode)
  gold_crs      LTE CRS values of 20 slots x 2 symbols at 100 RB for B cells (seq.gold / seq.lte)

GPU times are the median of --repeats runs after one warm-up, with the device synchronised before the clock is read;
NumPy runs --cpu-repeats times (median). The GPU is shared on this machine: check
`nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv` first. Peak device memory stays near 1 GB at
B = 256; pools are freed after every engine.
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
sys.path.insert(0, str(ROOT / "tests" / "engines"))

from nacw.core.backend import free_pools, gpu_available  # noqa: E402
from nacw.core.dsp import afsk, dsss, qam, vsb  # noqa: E402
from nacw.core.fec import convcode, polar  # noqa: E402
from nacw.core.seq import lte  # noqa: E402


def _tile(x8: np.ndarray, B: int) -> np.ndarray:
    reps = -(-B // x8.shape[0])
    return np.ascontiguousarray(np.concatenate([x8] * reps)[:B])


# ------------------------------------------------------------------------------------------------- the engines
def case_wifi_ofdm(B):
    import test_ofdm_rx_chains as ch
    y = ch.wifi_scene(B, 19, 25.0, seed=7)[0]
    return y, lambda x: ch.wifi_rx(x, 19), "PPDU 20 sym"


def case_lte_subframe(B):
    import test_ofdm_rx_chains as ch
    return ch.lte_scene(B, 25.0, seed=7)[0], ch.lte_rx, "subframe"


def case_nr_ssb(B):
    import test_ofdm_rx_chains as ch
    return ch.nr_scene(B, 25.0, seed=7)[0], ch.nr_rx, "SSB"


def case_dsss_80211b(B):
    import test_dsss as td
    rng = np.random.default_rng(0)
    fs = 22e6
    cases = [("long", 0x0A, 800, 100.0 + 37 * i, 20.0, 30e3) for i in range(8)]
    x8, _ = td.make_ppdu_rows(fs, cases, rng)
    return _tile(x8, B), (lambda x: dsss.rx_80211b(x, fs, max_payload_us=800)), f"{x8.shape[1] / fs * 1e3:.2f} ms"


def case_vsb_atsc(B):
    import test_vsb as tv
    rng = np.random.default_rng(0)
    fs = 12.5e6
    rows = [tv.make_capture(fs, rng, parity=i % 2, offset=100 + 50 * i, field_at=3 + i)[0] for i in range(8)]
    n = min(r.size for r in rows)
    x8 = np.stack([r[:n] for r in rows])
    return _tile(x8, B), (lambda x: vsb.vsb_front_end(x, fs)), f"{n / fs * 1e3:.2f} ms"


def case_afsk_same(B):
    fs, baud = 24e3, 1 / 1.92e-3
    mark, space = 4 * baud, 3 * baud
    rng = np.random.default_rng(0)
    n = int(0.5 * fs)
    bits = rng.integers(0, 2, (8, int(0.5 * baud) + 2))
    t = np.arange(n) / fs
    idx = np.minimum((t * baud).astype(int), bits.shape[1] - 1)
    f = np.where(bits[:, idx] == 1, mark, space)
    ph = 2 * np.pi * np.cumsum(f, axis=1) / fs
    x8 = (np.sin(ph) + 0.3 * rng.standard_normal((8, n))).astype(np.float32)
    return _tile(x8, B), (lambda x: afsk.afsk_demod(x, fs, mark, space, baud)), "0.5 s"


def case_qam_demap(B):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, (8, 4096 * 6), dtype=np.uint8)
    y = np.asarray(qam.map_bits(bits, "64qam", "ieee80211"))
    y = (y + 0.05 * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))).astype(np.complex64)
    return _tile(y, B), (lambda x: qam.demap_soft(x, "64qam", "ieee80211", noise_var=0.005)), "4096 sym"


def case_polar_pbch(B):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, (8, 32), dtype=np.uint8)
    c = np.asarray(polar.encode_pbch(a)).astype(np.float32)
    sigma2 = 10 ** (-(-3.0) / 10)
    llr = (2 * ((1 - 2 * c) + np.sqrt(sigma2) * rng.standard_normal(c.shape)) / sigma2).astype(np.float32)
    return _tile(llr, B), (lambda x: polar.decode_pbch(x, L=8)), "864 LLR"


def case_bcc_wifi(B):
    rng = np.random.default_rng(0)
    n_bits = 16 + 8 * 1500 + 6
    n_dbps = 216
    n_sym = -(-n_bits // n_dbps)
    bits = rng.integers(0, 2, (8, n_sym * n_dbps), dtype=np.uint8)
    llr = rng.standard_normal((8, n_sym * 288)).astype(np.float32)
    x8 = (bits, llr)

    def fn(x):
        b, l = x
        convcode.bcc_encode(b)
        return convcode.wifi_coded_llr(l, 288, 6, "3/4")
    return x8, fn, "1500 octets"


def case_gold_crs(B):
    pci = np.arange(B) % 504

    def fn(x):
        xp = sys.modules["cupy"] if x == "gpu" else None
        out = []
        for ns_ in range(20):
            for l in (0, 4):
                out.append(lte.crs(pci, ns_, l, 100, xp=xp)[0])
        return out
    return None, fn, "40 CRS symbols"


CASES = {"wifi_ofdm": case_wifi_ofdm, "lte_subframe": case_lte_subframe, "nr_ssb": case_nr_ssb,
         "dsss_80211b": case_dsss_80211b, "vsb_atsc": case_vsb_atsc, "afsk_same": case_afsk_same,
         "qam_demap": case_qam_demap, "polar_pbch": case_polar_pbch, "bcc_wifi": case_bcc_wifi,
         "gold_crs": case_gold_crs}


# ------------------------------------------------------------------------------------------------- timing
def _to_dev(x, cp):
    if x is None:
        return "gpu"
    if isinstance(x, tuple):
        return tuple(cp.asarray(v) for v in x)
    return cp.asarray(x)


def _batch(x, B):
    if x is None:
        return None
    if isinstance(x, tuple):
        return tuple(_tile(v, B) for v in x)
    return x if x.shape[0] == B else _tile(x, B)


def _time(fn, x, repeats, sync=None):
    fn(x)                                            # warm-up: plans, kernels, cached tables
    if sync:
        sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, nargs="*", default=[64, 256])
    ap.add_argument("--only", nargs="*", default=None, choices=list(CASES))
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--cpu-repeats", type=int, default=3)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args(argv)
    use_gpu = gpu_available() and not a.no_gpu
    cp = None
    if use_gpu:
        import cupy as cp
    names = a.only or list(CASES)
    print(f"{'engine':14s} {'frame':>18s} {'B':>5s} {'NumPy ms':>10s} {'CuPy ms':>9s} {'speed-up':>9s} {'pool MiB':>9s}")
    for name in names:
        for B in a.batches:
            x, fn, frame = CASES[name](B)
            x = _batch(x, B)
            t_np = _time(fn, x, a.cpu_repeats) if not a.no_cpu else float("nan")
            t_cp, pool = float("nan"), float("nan")
            if use_gpu:
                xd = _to_dev(x, cp)
                t_cp = _time(fn, xd, a.repeats, sync=cp.cuda.Device().synchronize)
                pool = cp.get_default_memory_pool().total_bytes() / 2 ** 20
                del xd
                free_pools()
            sp = t_np / t_cp if np.isfinite(t_np) and np.isfinite(t_cp) else float("nan")
            sps = f"{sp:.1f}x" if sp < 10 else f"{sp:.0f}x"
            print(f"{name:14s} {frame:>18s} {B:5d} {t_np:10.1f} {t_cp:9.2f} {sps:>9s} {pool:9.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
