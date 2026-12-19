#!/usr/bin/env python3
"""Benchmark the batched DSP primitives: CuPy (GPU) against NumPy (CPU), with the legacy single-track functions
as the CPU baseline where they exist.

    python tools/bench_dsp.py                       # full grid: B = 64, 256, 1024 x N = 16384, 65536, 262144
    python tools/bench_dsp.py --quick               # B = 64 x N = 16384, 65536
    python tools/bench_dsp.py --only psd_welch detect_bursts --batches 256 --lengths 65536
    python tools/bench_dsp.py --extras-only         # GF(2) frame checks and the channelizer

Every cell times the whole batch; batches whose working set would exceed --budget-gb are processed in pieces
(that is what a caller has to do too). GPU times are the median of --repeats runs after one warm-up, with the
device synchronised before the clock is read. NumPy runs once (three times below 2^22 samples) and only up to
--cpu-max-samples samples per batch. The legacy column runs the legacy function row by row on --legacy-rows rows
and scales linearly to B (the legacy code is a per-row loop, so the scaling is exact up to cache effects); it is
skipped when the legacy modules cannot be imported (they are moving into the package).

Check that no other compute job is on the GPU first: nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nacw.core.backend import HAVE_CUPY, gpu_available  # noqa: E402
from nacw.core.dsp import bursts, correlate, cyclo, filters, fm, ofdm, resample, spectral, sync  # noqa: E402

try:  # the legacy single-track functions (repository root today; absent after the move)
    import decode_waveforms as _dw  # noqa: E402
    import measure_descriptors as _md  # noqa: E402
    from scipy import ndimage as _ndi  # noqa: E402
    HAVE_LEGACY = True
except Exception:  # noqa: BLE001
    HAVE_LEGACY = False

FS = 1e6


# ------------------------------------------------------------------------------------------------ inputs
def make_inputs(B: int, N: int, seed: int = 0) -> dict:
    """Host inputs for one grid cell: noise with bursty narrowband emissions (so burst detection, lines and the
    CP metric have something to find)."""
    rng = np.random.default_rng(seed)
    x = ((rng.standard_normal((B, N), dtype=np.float32) + 1j * rng.standard_normal((B, N), dtype=np.float32)) * np.float32(0.7071)).astype(np.complex64)
    n = np.arange(N, dtype=np.float32)
    env = np.zeros((B, N), dtype=np.float32)
    L = max(N // 64, 32)
    for k in range(0, N - L, 3 * L):                        # bursts of L samples every 3L, random strength
        env[:, k: k + L] = rng.uniform(3, 30, (B, 1)).astype(np.float32)
    x += (env * np.exp(1j * (2 * np.pi * 0.05 * n))[None, :]).astype(np.complex64)
    p = (np.abs(x) ** 2).astype(np.float32)
    bits = (rng.random((B, N)) < 0.5).astype(np.uint8)
    soft = rng.standard_normal((B, N)).astype(np.float32)
    return {"x": x, "p": p, "bits": bits, "soft": soft}


# ------------------------------------------------------------------------------------------------ cases
def _fft(d):
    from nacw.core.dsp._util import fft_of
    return fft_of(d["x"]).fft(d["x"], axis=-1)


TAPS = filters.lowpass_taps(97, 0.1, 1.0)
TEMPLATES = (np.random.default_rng(1).standard_normal((16, 256)) + 1j * np.random.default_rng(2).standard_normal((16, 256))).astype(np.complex64)
P25 = np.array([3, 3, 3, 3, 3, -3, 3, 3, -3, -3, 3, 3, -3, -3, -3, -3, 3, -3, 3, -3, -3, -3, -3, -3], dtype=np.float32)
PAT32 = np.random.default_rng(3).integers(0, 2, 32).astype(np.uint8)
BURST_KW = dict(smooth_s=8e-6, merge_gap_s=20e-6, min_len_s=10e-6, min_len_samples=4, peak_margin_db=7.0)


def _xp_arr(d, key, xp):
    return d[key] if xp is np else xp.asarray(d[key])


# name -> (function of (inputs on the backend, xp), legacy per-row function or None, bytes of work space per
#          input sample, input keys)
def cases():
    c = {}
    c["fft"] = (lambda d, xp: _fft(d), None, 32, ("x",))
    c["psd_welch"] = (lambda d, xp: spectral.psd_welch(d["x"], FS, db=True),
                      (lambda r: _md._welch(r["x"], FS)) if HAVE_LEGACY else None, 48, ("x",))
    c["find_lines"] = (lambda d, xp: spectral.find_lines(d["f"], d["P"], 0.0, FS / 2, max_lines=6),
                       (lambda r: _md._lines(r["f"], r["P"], 0.0, FS / 2, max_lines=6)) if HAVE_LEGACY else None, 64, ("x",))
    c["fir_filter_97"] = (lambda d, xp: filters.fir_filter(d["x"], TAPS if xp is np else xp.asarray(TAPS)),
                          (lambda r: _dw.lowpass(r["x"], 1.0, 0.1)) if HAVE_LEGACY else None, 64, ("x",))
    c["smooth_box_80"] = (lambda d, xp: filters.smooth_box(d["p"], 80),
                          (lambda r: _ndi.uniform_filter1d(r["p"], 80, mode="nearest")) if HAVE_LEGACY else None, 32, ("p",))
    c["mix"] = (lambda d, xp: resample.mix(d["x"], 1234.5, FS), None, 40, ("x",))
    c["resample_poly_x0.25"] = (lambda d, xp: resample.resample_to(d["x"], FS, FS / 4, method="poly"),
                                (lambda r: _dw.resample(r["x"], FS, FS / 4)) if HAVE_LEGACY else None, 48, ("x",))
    c["fft_resample_x0.25"] = (lambda d, xp: resample.fft_resample(d["x"], d["x"].shape[-1] // 4), None, 48, ("x",))
    c["inst_freq"] = (lambda d, xp: fm.inst_freq(d["x"], FS, same_length=True),
                      (lambda r: _dw.inst_freq(r["x"], FS)) if HAVE_LEGACY else None, 24, ("x",))
    c["detect_bursts"] = (lambda d, xp: bursts.detect_bursts(d["p"], FS, 1.0, **BURST_KW),
                          (lambda r: _md.detect_bursts(r["p"], FS, 1.0, t_offset=0.0, **BURST_KW)) if HAVE_LEGACY else None, 64, ("p",))
    c["timing_stats"] = (lambda d, xp: bursts.timing_stats(d["bursts"]),
                         (lambda r: _md.timing_stats(r["blist"])) if HAVE_LEGACY else None, 64, ("p",))
    c["find_segments"] = (lambda d, xp: bursts.find_segments(d["x"], FS, 4e-6, 10e-6, gap_s=10e-6),
                          (lambda r: _dw.find_bursts(r["x"], FS, 4e-6, 10e-6, gap_s=10e-6)) if HAVE_LEGACY else None, 64, ("x",))
    c["xcorr_bank_16x256"] = (lambda d, xp: correlate.xcorr_bank(d["x"], TEMPLATES if xp is np else xp.asarray(TEMPLATES)), None, 200, ("x",))
    c["soft_pattern_24"] = (lambda d, xp: correlate.soft_pattern_search(d["soft"], P25 if xp is np else xp.asarray(P25)),
                            (lambda r: _dw._sync_corr(r["soft"].astype(np.float64), P25.astype(np.float64))) if HAVE_LEGACY else None, 48, ("soft",))
    c["hard_pattern_32"] = (lambda d, xp: correlate.hard_pattern_search(d["bits"], PAT32 if xp is np else xp.asarray(PAT32), 2),
                            (lambda r: _dw.find_pattern(r["bits"], PAT32, 2)) if HAVE_LEGACY else None, 48, ("bits",))
    c["carrier_offset"] = (lambda d, xp: sync.carrier_offset_psd_centroid(d["x"], FS),
                           (lambda r: _dw.carrier_offset(r["x"], FS)) if HAVE_LEGACY else None, 48, ("x",))
    c["slice_bits_sps8"] = (lambda d, xp: sync.slice_bits(d["soft"], 8, 3, 0),
                            (lambda r: _dw.slice_bits(r["soft"], 8, 3, 0, 1 << 30)) if HAVE_LEGACY else None, 16, ("soft",))
    c["cp_autocorr"] = (lambda d, xp: ofdm.cp_autocorr(d["x"], FS, 200e3),
                        (lambda r: _md.ofdm_cp(r["x"], FS, 200e3)) if HAVE_LEGACY else None, 96, ("x",))
    c["rate_spectra"] = (lambda d, xp: cyclo.rate_spectra(d["x"], FS, 200e3),
                         (lambda r: _md.rate_lines(r["x"], FS, 200e3)) if HAVE_LEGACY else None, 96, ("x",))
    c["finst_rate"] = (lambda d, xp: cyclo.finst_rate_spectrum(d["x"], FS, 200e3),
                       (lambda r: _md.finst_features(r["x"], FS, 200e3, None)) if HAVE_LEGACY else None, 96, ("x",))
    return c


# ------------------------------------------------------------------------------------------------ timing
def _sync(xp):
    if xp is not np:
        xp.cuda.Device().synchronize()


def _prepare(name, host, xp, keys=("x", "p", "bits", "soft")):
    """Backend inputs for a case (only the arrays it uses are moved to the device)."""
    d = {k: (v if xp is np else xp.asarray(v)) for k, v in host.items() if k in keys}
    if name == "find_lines":
        d["f"], d["P"] = spectral.psd_welch(d["x"], FS, db=True)
    if name == "timing_stats":
        d["bursts"] = bursts.detect_bursts(d["p"], FS, 1.0, **BURST_KW)
    return d


def _run_chunked(fn, d, xp, rows_per_piece: int):
    B = next(v.shape[0] for v in d.values() if hasattr(v, "shape") and v.ndim >= 1 and not isinstance(v, bursts.Bursts))
    if rows_per_piece >= B:
        return fn(d, xp)
    out = None
    for i in range(0, B, rows_per_piece):
        piece = {k: (v[i: i + rows_per_piece] if hasattr(v, "ndim") and v.ndim == 2 else v) for k, v in d.items()}
        if "bursts" in d:
            piece["bursts"] = _slice_bursts(d["bursts"], i, rows_per_piece)
        out = fn(piece, xp)
    return out


def _slice_bursts(b, i, n):
    import dataclasses
    kw = {}
    for f in dataclasses.fields(b):
        v = getattr(b, f.name)
        kw[f.name] = v[i: i + n] if hasattr(v, "ndim") and v.ndim >= 1 else v
    return bursts.Bursts(**kw)


def time_backend(name, fn, host, xp, factor, budget, repeats, keys):
    B, N = host["x"].shape
    rows = max(1, int(budget // max(N * factor, 1)))
    d = _prepare(name, host, xp, keys)
    _sync(xp)
    if xp is not np:
        _run_chunked(fn, d, xp, rows)                       # warm-up: plans, kernels
        _sync(xp)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _run_chunked(fn, d, xp, rows)
        _sync(xp)
        ts.append(time.perf_counter() - t0)
    del d
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()
    return statistics.median(ts) * 1e3, rows


def time_legacy(name, legacy, host, n_rows):
    B = host["x"].shape[0]
    k = min(B, n_rows)
    rows = []
    for i in range(k):
        r = {key: host[key][i] for key in ("x", "p", "bits", "soft")}
        if name == "find_lines":
            r["f"], r["P"] = _md._welch(r["x"], FS)
        if name == "timing_stats":
            r["blist"] = _md.detect_bursts(r["p"], FS, 1.0, t_offset=0.0, **BURST_KW)[0]
        rows.append(r)
    t0 = time.perf_counter()
    for r in rows:
        legacy(r)
    return (time.perf_counter() - t0) / k * B * 1e3


def extras(use_gpu: bool, repeats: int, cpu: bool) -> None:
    """GF(2) frame checks and the channelizer, which do not fit the (B, N) grid."""
    from nacw.core import channelizer as chz
    from nacw.core.fec import gf2
    rng = np.random.default_rng(5)
    print("\n| extra | size | GPU ms | NumPy ms | legacy ms | GPU vs NumPy | GPU vs legacy |")
    print("|---|---|---:|---:|---:|---:|---:|")
    backends = ([("cp", __import__("cupy"))] if use_gpu else []) + ([("np", np)] if cpu else [])

    def timed(fn, xp, reps):
        fn()
        _sync(xp)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            _sync(xp)
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts) * 1e3

    def row(name, size, res, leg=None):
        g, c = res.get("cp"), res.get("np")
        r = lambda v: f"{v:.2f}x" if v < 1 else (f"{v:.1f}x" if v < 10 else f"{v:.0f}x")  # noqa: E731
        f = lambda v: "-" if v is None else (f"{v:.2f}" if v < 100 else f"{v:.0f}")  # noqa: E731
        print(f"| {name} | {size} | {f(g)} | {f(c)} | {f(leg)} | {r(c / g) if g and c else '-'} | {r(leg / g) if g and leg else '-'} |", flush=True)

    # CRC-24 (Mode S) of 10^6 frames of 112 bits, and BCH(63,16) syndromes of 10^6 P25 NIDs
    frames = rng.integers(0, 2, (1_000_000, 112)).astype(np.uint8)
    nids = rng.integers(0, 2, (1_000_000, 63)).astype(np.uint8)
    for name, data, fn in (("crc_batch CRC-24 Mode S", frames, lambda b: gf2.crc_batch(b, 0x1FFF409, 24)),
                           ("poly_remainder BCH(63,16)", nids, lambda b: gf2.poly_remainder_batch(b, 0xCD930BDD3B2B, 47))):
        res = {}
        for tag, xp in backends:
            d = data if xp is np else xp.asarray(data)
            res[tag] = timed(lambda: fn(d), xp, repeats if xp is not np else 1)
            del d
        leg = None
        if HAVE_LEGACY and cpu:
            k = 2000
            t0 = time.perf_counter()
            for i in range(k):
                (_dw.poly_remainder(data[i], 0x1FFF409, 24) if data is frames else _dw.poly_remainder(data[i], 0xCD930BDD3B2B, 47))
            leg = (time.perf_counter() - t0) / k * len(data) * 1e3
        row(name, f"{len(data)} x {data.shape[1]} bits", res, leg)
    del frames, nids
    # channelizer: 128 bands (25 kHz .. 5 MHz) out of 0.25 s at 50 MSps held in memory
    rate, n = 50e6, int(0.25 * 50e6)
    cap = ((rng.standard_normal(n, dtype=np.float32) + 1j * rng.standard_normal(n, dtype=np.float32)) * np.float32(0.7)).astype(np.complex64)
    bws = np.geomspace(25e3, 5e6, 128)
    fcs = rng.uniform(-20e6, 20e6, 128)
    reqs = [(float(f), float(b)) for f, b in zip(fcs, bws)]
    res = {}
    for tag, xp in backends:
        src = cap if xp is np else xp.asarray(cap)
        def go():
            ch = chz.Channelizer.from_array(src, rate, 0.0, xp=xp, cache_bytes=1 << 30)
            return ch.extract_many(reqs)
        res[tag] = timed(go, xp, max(1, repeats // 2) if xp is not np else 1)
        del src
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
    leg = None
    if HAVE_LEGACY and cpu:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cap.sigmf-data"
            cap.tofile(path)
            ciq = _md.CaptureIQ(path, "cf32_le", rate, 0.0)
            t0 = time.perf_counter()
            for f, b in reqs:
                ciq.extract(f, b)
            leg = (time.perf_counter() - t0) * 1e3
    row("Channelizer.extract_many 128 bands", "0.25 s at 50 MSps (12.5 M samples)", res, leg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, nargs="*", default=[64, 256, 1024])
    ap.add_argument("--lengths", type=int, nargs="*", default=[16384, 65536, 262144])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--budget-gb", type=float, default=2.0, help="working set per piece (device memory stays below ~4x this)")
    ap.add_argument("--cpu-max-samples", type=float, default=float(1 << 26))
    ap.add_argument("--legacy-rows", type=int, default=4)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--extras", action="store_true", help="also time the GF(2) checks and the channelizer")
    ap.add_argument("--extras-only", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.batches, a.lengths = [64], [16384, 65536]
    use_gpu = HAVE_CUPY and gpu_available() and not a.no_gpu
    if use_gpu:
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=8 << 30)
        dev = cp.cuda.Device()
        print(f"# GPU: {cp.cuda.runtime.getDeviceProperties(dev.id)['name'].decode()}, CuPy {cp.__version__}")
    print(f"# NumPy {np.__version__}; legacy baseline {'on' if HAVE_LEGACY else 'not importable'}; budget {a.budget_gb} GB per piece")
    budget = a.budget_gb * (1 << 30)
    if a.extras_only:
        extras(use_gpu, a.repeats, not a.no_cpu)
        return 0
    cs = cases()
    names = [n for n in cs if a.only is None or n in a.only]
    rows_out = []
    print("| primitive | B x N | GPU ms | NumPy ms | legacy ms (per row x B) | GPU vs NumPy | GPU vs legacy |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for B in a.batches:
        for N in a.lengths:
            host = make_inputs(B, N)
            for name in names:
                fn, legacy, factor, keys = cs[name]
                keys = tuple(keys) + (("p",) if name == "timing_stats" else ())
                g = c_ = lg = None
                with warnings.catch_warnings(record=True) as wlist:
                    warnings.simplefilter("always")
                    if use_gpu:
                        g, _ = time_backend(name, fn, host, cp, factor, budget, a.repeats, keys)
                    if not a.no_cpu and B * N <= a.cpu_max_samples:
                        c_, _ = time_backend(name, fn, host, np, factor, budget, 3 if B * N < (1 << 22) else 1, keys)
                    if legacy is not None and not a.no_cpu:
                        lg = time_legacy(name, legacy, host, a.legacy_rows)
                    msgs = sorted({str(w.message)[:90] for w in wlist if "nvmath" in str(w.message) or "cuFFT" in str(w.message)})
                fmt = lambda v: "-" if v is None else (f"{v:.2f}" if v < 100 else f"{v:.0f}")  # noqa: E731
                ratio = lambda r: f"{r:.2f}x" if r < 1 else (f"{r:.1f}x" if r < 10 else f"{r:.0f}x")  # noqa: E731
                sp_c = ratio(c_ / g) if (g and c_) else "-"
                sp_l = ratio(lg / g) if (g and lg) else "-"
                line = f"| {name} | {B} x {N} | {fmt(g)} | {fmt(c_)} | {fmt(lg)} | {sp_c} | {sp_l} |"
                print(line, flush=True)
                for m in msgs:
                    print(f"<!-- warning in {name} {B}x{N}: {m} -->", flush=True)
                rows_out.append((name, B, N, g, c_, lg))
            del host
    if a.extras:
        extras(use_gpu, a.repeats, not a.no_cpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
