"""File mode over the whole of a long recording (phase 11A: pipeline.windows): what comes after the first pass is found, placed and
paid for, and a recording that fits one pass is not touched."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import DemodResult, Level, VerifyResult
from nacw.pipeline import cascade
from nacw.pipeline import windows as wd
from nacw.synth.waveforms._base import resample_complex

FS, FC, SECONDS = 8e6, 2426.0e6, 0.5
FRAME, BIN = 0.02, 48.8e3
FIRST = int(0.13 * FS)                 # samples the first pass analyses in these tests: 6.5 frames


@pytest.fixture(scope="module")
def library():
    return load_library()


def region(f_lo, f_hi, t0, dur):
    return Region("scene", f_lo, f_hi, t0, dur, int((t0 + 0.5 * dur) // FRAME), FS, FC, BIN, FRAME / 512, FRAME)


def recording(tmp_path, starts, amp=0.3):
    """Bluetooth LE advertising packets at these times in white noise; (path, one box per packet)."""
    rng = np.random.default_rng(4)
    n = int(SECONDS * FS)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01 * math.sqrt(0.5)).astype(np.complex64)
    sy = registry.synth("bluetooth_le")
    boxes = []
    for t in starts:
        y, _ = sy.frames(rng)
        y = resample_complex(np.asarray(y, np.complex64), sy.fs, FS)
        on = np.flatnonzero(np.abs(y) > 0.3 * np.abs(y).max())
        a, b = int(on[0]), int(on[0]) + int(min(on[-1] - on[0], 0.004 * FS))
        s = int(t * FS)
        x[s: s + b - a] += amp * y[a:b] / np.abs(y).max()
        boxes.append(region(FC - 0.75e6, FC + 0.75e6, t, (b - a) / FS))
    p = tmp_path / "scene.sigmf-data"
    x.astype(np.complex64).tofile(p)
    return p, boxes


def classify(p, boxes, library, monkeypatch, first=FIRST, **kw):
    monkeypatch.setattr(CaptureIQ.__init__, "__defaults__", (first, None, None))
    k = int(SECONDS / FRAME)
    cap = {"regions": boxes, "n_frames": k, "data_path": p, "dtype": "cf32_le", "rate": FS, "fc": FC, "observed": [(i * FRAME, (i + 1) * FRAME) for i in range(k)]}
    _, rows, _, _ = cascade.run_capture("scene", cap, library, 0.10, quiet=True, attempt_decode=True, artefacts=False, **kw)
    return rows, cap, [b for r in rows for b in r["_boxes"]]


STARTS = (0.021, 0.071, 0.205, 0.301, 0.305, 0.449)


def test_packets_after_the_first_pass_are_confirmed_in_place(tmp_path, library, monkeypatch):
    p, boxes = recording(tmp_path, STARTS)
    _, cap, cut = classify(p, boxes, library, monkeypatch, whole=False)
    late = lambda bs: [b for b in bs if b.region.t0 > FIRST / FS]  # noqa: E731
    assert "windows" not in cap and len(late(cut)) == 4 and all(b.level <= Level.CANDIDATE for b in late(cut))       # before: no evidence
    rows, cap, out = classify(p, boxes, library, monkeypatch)
    assert cap["windows"] >= 3 and len(out) == len(STARTS)
    assert sum(b.waveform == "bluetooth_le" and b.level >= Level.VERIFIED for b in late(out)) == 4
    assert max(r["_class"].level for r in rows) >= Level.VERIFIED
    # every event lies where its packet was sent, in the recording's time
    pool = cap["box_stats"]["_ctx"]["pool"]
    ts = [e.t0 for it in pool.items if it.waveform == "bluetooth_le" and it.d is not None for e in it.d.events or []]
    assert ts and all(min(abs(t - s) for s in STARTS) < 1e-3 for t in ts)
    assert all(it.looks == cap["windows"] for it in pool.items)


def test_a_box_of_noise_in_a_later_window_gets_nothing(tmp_path, library, monkeypatch):
    p, boxes = recording(tmp_path, STARTS[:3])
    noise = [region(FC - 0.75e6, FC + 0.75e6, t, 0.0004) for t in (0.161, 0.262, 0.4)]
    _, _, out = classify(p, boxes + noise, library, monkeypatch, box_estimates=False)
    at = {b.region.t0: b for b in out}
    assert all(at[r.t0].level == Level.DETECTED and at[r.t0].label == "signal" for r in noise)


def test_a_recording_that_fits_one_pass_has_no_windows(tmp_path, library, monkeypatch):
    p, boxes = recording(tmp_path, STARTS)
    n = int(SECONDS * FS)
    rows, cap, out = classify(p, boxes, library, monkeypatch, first=n)
    assert "windows" not in cap and all(it.looks == 1 for it in cap["box_stats"]["_ctx"]["pool"].items)
    assert wd.plan(boxes, None, FS, n, n, n) == []


def test_plan_holds_every_later_box_once_and_whole():
    fs, frame, n = 491.52e6, 1 / 46.875, 491_520_000
    cap = 64 << 20
    regs = [Region("c", 1e9, 1.001e9, k * frame + 0.003, 0.012, k, fs, 1e9, 480e3, 2e-6, frame) for k in range(46)]
    obs = [(k * frame, (k + 1) * frame) for k in range(46)]
    ws = wd.plan(regs, obs, fs, n, cap, cap)
    assert all(w.count <= cap and w.start + w.count <= n for w in ws) and 6 <= len(ws) <= 8
    for r in regs:
        held = [w for w in ws if w.holds(r)]
        assert len(held) == (0 if (r.frame + 1) * frame <= cap / fs else 1)
        for w in held:
            assert w.start / fs <= r.t0 - 0.9 * wd.PAD_S and r.t0 + r.dur + 0.9 * wd.PAD_S <= (w.start + w.count) / fs
    # one long interval (annotations of a whole file) is cut as well; frames without a box are not read
    assert sum(len([1 for r in regs if w.holds(r)]) for w in wd.plan(regs, [(0.0, 46 * frame)], fs, n, cap, cap)) >= 40
    assert len(wd.plan(regs[-2:], obs, fs, n, cap, cap)) == 1


def test_more_windows_cost_evidence():
    """A bound that only just verifies in one window does not when eight were searched; 26 bits no longer confirm."""
    from nacw.pipeline.confidence import ladder
    v = VerifyResult("bluetooth_le", True, True, log10_pfa=-4.5)
    d = DemodResult("bluetooth_le", True, True, integrity_bits=26.0)
    assert ladder(0.0, v, None)[0] == Level.VERIFIED and ladder(0.0, None, d)[0] == Level.CONFIRMED
    assert wd.pay(v, d, 1) == (v, d)
    v8, d8 = wd.pay(v, d, 8)
    assert not v8.verified and v8.log10_pfa == pytest.approx(-4.5 + math.log10(8)) and d8.integrity_bits == pytest.approx(23.0)
    assert ladder(0.5, v8, None)[0] == Level.CANDIDATE and ladder(0.0, None, d8)[0] == Level.VERIFIED


def test_which_window_speaks_for_a_track():
    D, C, V = Level.DETECTED, Level.CANDIDATE, Level.VERIFIED
    assert wd.choose([(C, 0.9, "A", 0.0, True), (D, 0.0, "signal", 0.01, True)]) == 1            # the first pass saw none of its boxes
    assert wd.choose([(C, 0.9, "A", 0.01, True), (V, 0.97, "B", 0.01, True), (V, 0.99, "B", 0.01, True)]) == 2
    assert wd.choose([(C, 0.9, "A", 0.01, True), (C, 0.6, "B", 0.02, True), (C, 0.7, "B", 0.02, True)]) == 2   # most airtime
    assert wd.choose([(D, 0.0, "signal", 0.0, False)]) == 0


def test_a_window_is_the_recording_from_there_on(tmp_path):
    p, _ = recording(tmp_path, (0.1,))
    for backend in (None, "numpy"):
        whole = CaptureIQ(p, "cf32_le", FS, FC, backend=backend)
        w = whole.window(int(0.2 * FS), int(0.1 * FS))
        assert w.duration == pytest.approx(0.1) and np.array_equal(w.read(0, 100), whole.read(int(0.2 * FS), 100))
        y, fs, t0 = w.extract(FC, 1e6, 2.0, 0.02, 0.05)
        z, _, _ = whole.extract(FC, 1e6, 2.0, 0.22, 0.25)
        k = len(y) // 4
        assert t0 == pytest.approx(0.02) and np.allclose(np.abs(np.vdot(y[k:-k], z[k:-k])), np.linalg.norm(y[k:-k]) * np.linalg.norm(z[k:-k]), rtol=1e-3)
