"""The batched SDW measurement (stage1_lut.measure_batch.measure_tracks) against the legacy measure_track, field by
field, on the 17 synthetic measurement cases (tests/test_measure_synthetic.py), plus batch invariance, engine
selection and the channelizer-backed CaptureIQ.

Every case is measured both ways from the same capture and track. Expected: the same pass / fail of the case's
checks, and every SDW field within its class tolerance (tests/_sdw_compare.py) except the known exceedances in
KNOWN (case, SNR, backend, field prefix), each with its cause. 20 dB on NumPy is in the fast set; 30 and 12 dB and
the CuPy runs are `slow` (CuPy also `gpu`).

    python -m pytest tests/test_measure_batch.py [-m "slow or gpu"]
    python -m tests.test_measure_batch --snr 20 30 12 --backends numpy cupy --out report.md   # the field table
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nacw.core.backend import gpu_available
from nacw.core.capture import CaptureIQ
from nacw.stage1_lut import measure_batch as mb
from nacw.stage1_lut.measure import measure_track
from nacw.synth import modulators as sm

from tests import test_measure_synthetic as T
from tests._sdw_compare import compare

# Known exceedances of the class tolerance: (case, snr, backend or "*", field-path prefix) -> cause.
KNOWN = {
    ("*", "*", "*", "fine.bursts"): "burst mean / peak level rounded to 0.1 dB from a float64 (batch) vs float32 (legacy) mean",
    ("*", "*", "*", "fine.n"): "the fine scale (unsmoothed below 15 MSps, 5 samples at 50 MSps) moves by one burst at the "
                               "threshold: Channelizer.extract_many differs from the legacy extract by up to 4e-7 "
                               "(multi-row inverse FFT) and, on CuPy, the smoothing kernel by one float32 ulp in ~1e-6 "
                               "of the samples",
    ("*", "*", "*", "fine."): "follows from a fine-scale burst count changed by one (counts of interval peaks, on-time)",
    ("*", "*", "*", "packet.on_s"): "one burst edge moved by a sample (same input differences); the sum moves by 1e-6",
    ("*", "*", "*", "coarse.on_s"): "one burst edge moved by a sample (same input differences); the sum moves by 1e-6",
    ("*", "*", "cupy", "mod.dev_"): "CuPy: per-run discriminator smoothing differs from ndimage in the last float32 bit",
}


def known(case: str, snr: float, backend: str, path: str) -> str | None:
    for (c, s, b, pre), why in KNOWN.items():
        if c in ("*", case) and s in ("*", snr) and b in ("*", backend) and path.startswith(pre):
            return why
    return None


def run_cases(snr: float, backend: str, out_dir: Path, names=None, seed: int = 1) -> dict:
    """{case: {"legacy", "batch", "diffs", "unexplained", "same_checks"}} with the seeding of test_measure_synthetic."""
    xp = np
    if backend == "cupy":
        import cupy as xp
    rng = np.random.default_rng(seed)
    sm.set_seed(seed)
    res = {}
    for name in names or list(T.CASES):
        truth, track, cap, info = T.make_case(name, snr, out_dir, rng)
        old = measure_track(track, cap)
        new = mb.measure_tracks([track], CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend=backend), xp=xp, fallback=False)[track.tid]
        o = json.loads(json.dumps(old, default=_plain))
        n = json.loads(json.dumps(new, default=_plain))
        diffs = compare(o, n)
        unexplained = [d for d in diffs if known(name, snr, backend, d[0]) is None]
        res[name] = {"legacy": o, "batch": n, "diffs": diffs, "unexplained": unexplained,
                     "same_checks": T.check(name, truth, old) == T.check(name, truth, new)}
    return res


def _plain(v):
    if hasattr(v, "item"):
        return v.item()
    return str(v)


@pytest.mark.parametrize("snr,backend", [
    pytest.param(20.0, "numpy", id="20dB-numpy"),
    pytest.param(30.0, "numpy", id="30dB-numpy", marks=pytest.mark.slow),
    pytest.param(12.0, "numpy", id="12dB-numpy", marks=pytest.mark.slow),
    pytest.param(20.0, "cupy", id="20dB-cupy", marks=pytest.mark.gpu),
    pytest.param(30.0, "cupy", id="30dB-cupy", marks=[pytest.mark.gpu, pytest.mark.slow]),
    pytest.param(12.0, "cupy", id="12dB-cupy", marks=[pytest.mark.gpu, pytest.mark.slow]),
])
def test_batch_measurement_matches_legacy(snr, backend, tmp_path):
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    res = run_cases(snr, backend, tmp_path)
    assert all(r["same_checks"] for r in res.values()), [k for k, r in res.items() if not r["same_checks"]]
    bad = {k: r["unexplained"][:5] for k, r in res.items() if r["unexplained"]}
    assert not bad, bad


def test_batch_of_several_tracks_equals_one_at_a_time(tmp_path):
    """Three tracks of one capture measured together give the dicts they give alone (rows of a batch are
    independent; the shared work is per batch, not across rows)."""
    rng = np.random.default_rng(5)
    sm.set_seed(5)
    _, t1, cap, _ = T.make_case("nbfm", 20.0, tmp_path, rng)
    tracks = []
    for k, df in enumerate((0.0, 200e3, -300e3)):
        t = T.make_track(cap.rate, cap.fc, t1.f_lo + df, t1.f_hi + df, 0.6, None)
        t.tid = k
        tracks.append(t)
    ciq = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend="numpy")
    together = mb.measure_tracks(tracks, ciq, xp=np, fallback=False)
    for t in tracks:
        alone = mb.measure_tracks([t], ciq, xp=np, fallback=False)[t.tid]
        a = json.loads(json.dumps(alone, default=_plain))
        b = json.loads(json.dumps(together[t.tid], default=_plain))
        assert compare(a, b) == [], t.tid


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("case", ["ble", "nbfm"])
def test_windows_match_measure_track_on_a_window_source(case, backend, tmp_path):
    """measure_windows (the live loop's batched stage 1): every track measured on its own window of the recording gives
    what measure_track gives on WindowSource(recording, w0, w1), within the SDW tolerances (and the known exceedances of
    the whole-capture comparison); windows of equal decimation and length share a batch, and per-row window starts keep
    every row's times local to its own window."""
    from nacw.core.tracks import Region, build_tracks
    from nacw.pipeline.scheduler import WindowSource
    xp = np
    if backend == "cupy":
        if not gpu_available():
            pytest.skip("no GPU")
        import cupy as xp
    rng = np.random.default_rng(7)
    sm.set_seed(7)
    _, t1, cap, _ = T.make_case(case, 20.0, tmp_path, rng)
    leg = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc)
    ch = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend=backend).channelizer(xp)
    geo = T.frame_geometry(cap.rate, 1024)
    items = []
    for w0, w1 in ((0.0123, 0.0623), (0.2011, 0.2511), (0.3, 0.38)):
        # two detector boxes inside the window, in window time (the regions the live loop builds)
        regs = [Region("synth", t1.f_lo, t1.f_hi, a, d, 0, cap.rate, cap.fc, geo["bin_hz"], geo["row_s"], geo["frame_s"])
                for a, d in ((0.002, 0.006), (0.5 * (w1 - w0), 0.01))]
        items.append((build_tracks(regs, 1)[0], w0, w1))
    got = mb.measure_windows(items, ch)
    for (t, w0, w1), new in zip(items, got):
        old = measure_track(t, WindowSource(leg, w0, w1))
        a = json.loads(json.dumps(old, default=_plain))
        b = json.loads(json.dumps(new, default=_plain))
        bad = [d for d in compare(a, b) if known(case, 20.0, backend, d[0]) is None]
        assert bad == [], (w0, bad[:5])
        assert b["t0_s"] == a["t0_s"] and b["n_samples"] == a["n_samples"]
    one = mb.measure_windows(items[1:2], ch)[0]                      # alone or in a batch: the same dict
    assert compare(json.loads(json.dumps(one, default=_plain)), json.loads(json.dumps(got[1], default=_plain))) == []


def test_engine_selection(monkeypatch):
    monkeypatch.delenv("NACW_MEASURE", raising=False)
    assert mb.current_engine() == "batch"
    monkeypatch.setenv("NACW_MEASURE", "legacy")
    assert mb.current_engine() == "legacy"
    assert mb.extract_backend() is None
    with mb.engine("batch"):
        assert mb.current_engine() == "batch"
        assert mb.extract_backend() in ("numpy", "cupy")
        with mb.engine(None):
            assert mb.current_engine() == "batch"
    assert mb.current_engine() == "legacy"
    monkeypatch.setenv("NACW_MEASURE", "fast")
    with pytest.raises(ValueError):
        mb.current_engine()
    with pytest.raises(ValueError):
        with mb.engine("gpu"):
            pass


def test_cli_measure_flags():
    from nacw import cli
    import argparse as ap
    p = ap.ArgumentParser()
    sub = p.add_subparsers(dest="command")
    cli.add_classify(sub)
    cli.add_measure(sub)
    assert p.parse_args(["classify", "x", "--measure", "legacy"]).measure == "legacy"
    assert p.parse_args(["measure", "x", "--measure", "batch"]).measure == "batch"
    assert p.parse_args(["classify", "x"]).measure is None
    with pytest.raises(SystemExit):
        p.parse_args(["classify", "x", "--measure", "gpu"])


def test_captureiq_channelizer_backend(tmp_path):
    rng = np.random.default_rng(9)
    sm.set_seed(9)
    _, track, cap, _ = T.make_case("fm", 20.0, tmp_path, rng)
    leg = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc)
    ch = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend="numpy")
    for ov in (2.5, 1.15):
        y0, f0, t0 = leg.extract(track.fc, track.bw, ov)
        y1, f1, t1 = ch.extract(track.fc, track.bw, ov)
        assert isinstance(y1, np.ndarray) and y1.dtype == np.complex64
        assert (f0, t0, len(y0)) == (f1, t1, len(y1))
        assert np.max(np.abs(y0 - y1)) <= 1e-5 * np.max(np.abs(y0))
    assert ch.channelizer() is ch.channelizer()
    with pytest.raises(ValueError):
        CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend="opencl")


@pytest.mark.gpu
def test_captureiq_cupy_backend_returns_host_arrays(tmp_path):
    if not gpu_available():
        pytest.skip("no GPU")
    rng = np.random.default_rng(9)
    sm.set_seed(9)
    _, track, cap, _ = T.make_case("fm", 20.0, tmp_path, rng)
    leg = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc)
    g = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend="cupy")
    y0, _, _ = leg.extract(track.fc, track.bw)
    y1, _, _ = g.extract(track.fc, track.bw)
    assert isinstance(y1, np.ndarray) and np.max(np.abs(y0 - y1)) <= 1e-5 * np.max(np.abs(y0))
    yd, _, _ = g.extract_device(track.fc, track.bw)
    assert not isinstance(yd, np.ndarray)
    g.free()


# ------------------------------------------------------------------------------------------------ report
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", nargs="*", type=float, default=[20.0, 30.0, 12.0])
    ap.add_argument("--backends", nargs="*", default=["numpy"] + (["cupy"] if gpu_available() else []))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="Markdown report")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    L = ["| SNR | backend | cases | same checks | identical dicts | fields outside class tolerance (known / unexplained) |", "|---|---|---:|---:|---:|---|"]
    detail = []
    allres = {}
    for snr in a.snr:
        for be in a.backends:
            with tempfile.TemporaryDirectory(prefix="nacw_mb_") as d:
                res = run_cases(snr, be, Path(d), a.only)
            allres[f"{snr:g}/{be}"] = {k: {"diffs": v["diffs"], "same_checks": v["same_checks"]} for k, v in res.items()}
            n_id = sum(1 for r in res.values() if not r["diffs"])
            n_kn = sum(len(r["diffs"]) - len(r["unexplained"]) for r in res.values())
            n_un = sum(len(r["unexplained"]) for r in res.values())
            L.append(f"| {snr:g} dB | {be} | {len(res)} | {sum(r['same_checks'] for r in res.values())} | {n_id} | {n_kn} / {n_un} |")
            for name, r in res.items():
                for p, cls, o, n in r["diffs"]:
                    detail.append(f"| {snr:g} | {be} | {name} | {p} | {cls} | {str(o)[:40]} | {str(n)[:40]} | {known(name, snr, be, p) or '**unexplained**'} |")
            print(L[-1], flush=True)
    L += ["", "| SNR | backend | case | field | class | legacy | batch | cause |", "|---|---|---|---|---|---|---|---|"] + detail
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    if a.json:
        Path(a.json).write_text(json.dumps(allres, indent=0, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())


def test_fallbacks_are_counted_and_strict_mode_raises(tmp_path, monkeypatch):
    """A batch that raises is measured with measure_track and counted (FALLBACKS); strict mode re-raises at both
    sites. The end-to-end tests and tools/bench_stage1.py rely on this count being 0."""
    rng = np.random.default_rng(5)
    sm.set_seed(5)
    _, t1, cap, _ = T.make_case("nbfm", 20.0, tmp_path, rng)
    ciq = CaptureIQ(cap.path, cap.dtype, cap.rate, cap.fc, backend="numpy")

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.delenv("NACW_MEASURE_STRICT", raising=False)
    monkeypatch.setattr(mb, "_measure_batch", boom)
    mb.reset_fallbacks()
    out = mb.measure_tracks([t1], ciq, xp=np)
    assert out[t1.tid]["measured"] and mb.fallback_count() == 1 and mb.FALLBACKS["tracks"] == 1
    assert "RuntimeError: injected" in mb.FALLBACKS["events"][0]["error"]
    with mb.strict():
        with pytest.raises(RuntimeError):
            mb.measure_tracks([t1], ciq, xp=np)
    monkeypatch.setenv("NACW_MEASURE_STRICT", "1")
    with pytest.raises(RuntimeError):
        mb.measure_tracks([t1], ciq, xp=np)
    monkeypatch.delenv("NACW_MEASURE_STRICT")
    # a failure outside the batches (measure_all's own fallback)
    monkeypatch.setattr(mb, "measure_tracks", boom)
    mb.reset_fallbacks()
    with mb.engine("batch"):
        res = mb.measure_all([t1], ciq, stem="cap")
    assert res[t1.tid]["measured"] and mb.fallback_count() == 1 and mb.FALLBACKS["events"][0]["site"] == "measure_all"
    with mb.engine("batch"), mb.strict():
        with pytest.raises(RuntimeError):
            mb.measure_all([t1], ciq)
    mb.reset_fallbacks()
    assert mb.fallback_count() == 0 and mb.FALLBACKS["events"] == []
