"""tools/audit_gpu_stages.py (phase 8A): the measuring harness itself. The host-side pieces run everywhere; the CUDA
driver counters and the conversion hooks are `gpu` tests (they check counts against operations whose transfers and
launches are known, and that every patch is removed afterwards)."""
from __future__ import annotations

import numpy as np
import pytest

from tools import audit_gpu_stages as A


def _case(n=4096, fs=1e6, fc=100e6):
    rng = np.random.default_rng(1)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    from nacw.synth.waveforms._base import Case
    return Case(iq, fs, fc, 200e3, {}, 0.0)


def test_cached_source_serves_copies_and_counts_signal():
    from nacw.core.capture import SnippetSource
    c = _case()
    src = A.CachedSource(SnippetSource(c.iq, c.fs, c.fc_hz), device=False)
    y1, fs1, t1 = src.extract(c.fc_hz, 200e3, 2.0)
    y1[:] = 0                                          # a stage editing its input in place
    y2, fs2, t2 = src.extract(c.fc_hz, 200e3, 2.0)
    assert fs1 == fs2 and t1 == t2 and np.any(y2 != 0)
    assert src.signal_s() == pytest.approx(len(y2) / fs2)
    src.reset_served()
    assert src.signal_s() == 0.0


def test_compare_names_every_difference():
    h = {"v": {"attempted": True, "verified": True, "log10_pfa": -5.0, "n_events": 3, "error": ""},
         "d": {"attempted": True, "ok": True, "weak": False, "integrity_bits": 30.0, "n_ok": 2, "n_tried": 9, "n_events": 2,
               "payload": "clear", "error": ""}, "level": "confirmed"}
    g = {"v": dict(h["v"], log10_pfa=-5.04), "d": dict(h["d"]), "level": "confirmed"}
    c = A.compare(h, g)
    assert c["same"] and c["d_log10_pfa"] == pytest.approx(-0.04)
    g = {"v": dict(h["v"], verified=False, log10_pfa=-3.9, n_events=2), "d": None, "level": "candidate"}
    c = A.compare(h, g)
    assert not c["same"]
    assert any(d.startswith("v.verified") for d in c["diffs"]) and any(d.startswith("v.n_events") for d in c["diffs"])
    assert "demod ran on one side only" in c["diffs"] and "level confirmed -> candidate" in c["diffs"]


def test_clear_result_caches_empties_the_band_search_memos():
    from nacw.stage2_verify.waveforms import bluetooth_classic as bc
    src = A.CachedSource(_case_source(), device=False)
    bc._RECENT.put(src, ("k",), "result")
    assert bc._RECENT.get(src, ("k",)) == "result"
    A.clear_result_caches()
    assert bc._RECENT.get(src, ("k",)) is None


def _case_source():
    from nacw.core.capture import SnippetSource
    c = _case()
    return SnippetSource(c.iq, c.fs, c.fc_hz)


def test_host_way_runs_a_waveform_and_times_it():
    from nacw.core import registry
    wid = "dect"
    name, case = A.synth_cases(wid, ["20a"], 1, noise=False)[0]
    out = A.Meter(reps=1, count=False).way(wid, A.emission_factory(case, False), device=False)
    assert out["result"]["level"] in ("verified", "confirmed")
    assert out["verify_s"] > 0 and out["repeat_same"] and not out["exceptions"]
    assert out["signal_s"] > 0 and registry.verifier(wid).__dict__.get("verify_iq") is None    # the recorder is removed


def test_exception_recorder_keeps_the_cause_and_restores():
    class S:
        waveform_id = "x"

        def verify_iq(self, iq):
            raise TypeError("Implicit conversion to a NumPy array is not allowed")
    s = S()
    with A.exception_recorder([(s, "verify_iq")]) as rec:
        with pytest.raises(TypeError):
            s.verify_iq(None)
    assert rec and rec[0]["type"] == "TypeError" and "Implicit" in rec[0]["msg"]
    assert "verify_iq" not in s.__dict__


@pytest.mark.gpu
def test_cupti_counts_launches_and_copies():
    import cupy as cp
    c = A.Cupti()
    if not c.ok:
        pytest.skip(f"CUPTI unavailable: {c.error}")
    x = cp.arange(1000, dtype=cp.float32)
    (x + 1).get()
    cp.cuda.Device().synchronize()
    c.start()
    y = x + 1                                          # one elementwise kernel
    h = y.get()                                        # one device-to-host copy of 4000 bytes
    f = float(y[3])                                    # one more (4 bytes)
    z = cp.asarray(np.ones(10))                        # one host-to-device copy (80 bytes)
    cp.cuda.Device().synchronize()
    r = c.stop()
    c.close()
    assert h[3] == f == 4.0 and z.shape == (10,)
    assert r["counts"].get("launch") == 1
    assert r["counts"].get("d2h") == 2 and r["bytes"].get("d2h") == 4004
    assert r["counts"].get("h2d") == 1 and r["bytes"].get("h2d") == 80
    assert any("test_audit_gpu_stages" not in s for s in r["sites"]["d2h"])     # sites name nacw frames or say outside


@pytest.mark.gpu
def test_conversion_hooks_count_and_restore():
    import cupy as cp
    before = {n: cp.ndarray.__dict__.get(n) for n in A.ConversionHooks.NAMES}
    x = cp.arange(5, dtype=cp.float32)
    hooks = A.ConversionHooks()
    with hooks.installed():
        x.get()
        float(x[1])
        int(x[2])
        bool(x[3] > 1)
        cp.asnumpy(x)
    s = hooks.summary()
    assert s["counts"] == {"get": 2, "float": 1, "int": 1, "bool": 1}
    assert {n: cp.ndarray.__dict__.get(n) for n in A.ConversionHooks.NAMES} == before


@pytest.mark.gpu
def test_device_ladder_patch_is_scoped_and_removed():
    from nacw.core.capture import CaptureIQ
    from nacw.pipeline import cascade
    saved = (CaptureIQ.extract, cascade.apply_ladder, cascade.add_box_labels)
    with A.device_ladder(True):
        assert CaptureIQ.extract is not saved[0]
    assert (CaptureIQ.extract, cascade.apply_ladder, cascade.add_box_labels) == saved
