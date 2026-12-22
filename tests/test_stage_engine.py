"""The stage-2/3 engine switch (phase 8P, nacw/core/stage_engine.py): host (NumPy, the reference) or device (the CuPy
backend's own arrays), and the caches keyed so a host result never answers the device engine.

    python -m pytest -q tests/test_stage_engine.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.backend import gpu_available, on_gpu
from nacw.core.capture import CaptureIQ, SnippetSource
from nacw.core.memo import source_memo
from nacw.core.types import Emission
from nacw.pipeline import cascade

RATE = 2e6
FC_CAP = 98.0e6


@pytest.fixture(scope="module")
def fm_recording(tmp_path_factory):
    """An FM test transmission (the fm_broadcast synth case at 25 dB) 300 kHz above the centre of a 2 MSps recording."""
    from nacw.synth.waveforms._base import resample_complex
    case = registry.synth("fm_broadcast").case(np.random.default_rng(3), 25.0)
    x = resample_complex(case.iq.astype(np.complex64), case.fs, RATE)
    x = (x * np.exp(2j * np.pi * 300e3 * np.arange(len(x)) / RATE)).astype(np.complex64)
    path = tmp_path_factory.mktemp("engine") / "fm.sigmf-data"
    x.tofile(path)
    return path


def _cap(path, backend):
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    return CaptureIQ(path, "cf32_le", RATE, FC_CAP, backend=backend)


def test_engine_selection(monkeypatch):
    monkeypatch.delenv("NACW_STAGES", raising=False)
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    assert stage_engine.current_engine() == "host"                 # NumPy backend: host by default
    monkeypatch.setenv("NACW_STAGES", "device")
    assert stage_engine.current_engine() == "device"
    with stage_engine.engine("host"):
        assert stage_engine.current_engine() == "host"
        with stage_engine.engine(None):
            assert stage_engine.current_engine() == "host"
    assert stage_engine.current_engine() == "device"
    monkeypatch.setenv("NACW_STAGES", "gpu")
    with pytest.raises(ValueError):
        stage_engine.current_engine()
    with pytest.raises(ValueError):
        with stage_engine.engine("gpu"):
            pass


@pytest.mark.gpu
def test_default_is_device_with_cupy(monkeypatch):
    monkeypatch.delenv("NACW_STAGES", raising=False)
    monkeypatch.setenv("NACW_BACKEND", "cupy")
    assert stage_engine.current_engine() == "device"


def test_scope_and_array_kind():
    assert not stage_engine.in_scope() and not stage_engine.device_arrays()
    with stage_engine.engine("device"):
        assert stage_engine.array_kind() == "device" and not stage_engine.device_arrays()
        with stage_engine.stage_scope():
            assert stage_engine.device_arrays()
            with stage_engine.stage_scope():
                assert stage_engine.device_arrays()
            assert stage_engine.device_arrays()
        assert not stage_engine.in_scope()
    with stage_engine.engine("host"), stage_engine.stage_scope():
        assert stage_engine.in_scope() and not stage_engine.device_arrays() and stage_engine.array_kind() == "host"


@pytest.mark.parametrize("backend", [None, "numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_capture_serves_device_arrays_only_inside_a_device_scope(fm_recording, backend):
    cap = _cap(fm_recording, backend)
    ref, fs, ts = cap.extract(FC_CAP + 300e3, 200e3, 2.0)
    assert isinstance(ref, np.ndarray)                               # outside a stage call: always NumPy
    with stage_engine.engine("host"), stage_engine.stage_scope():
        y, _, _ = cap.extract(FC_CAP + 300e3, 200e3, 2.0)
        assert isinstance(y, np.ndarray) and np.array_equal(y, ref)
    with stage_engine.engine("device"), stage_engine.stage_scope():
        y, fs2, ts2 = cap.extract(FC_CAP + 300e3, 200e3, 2.0)
        assert on_gpu(y) == (backend == "cupy") and (fs2, ts2) == (fs, ts)
        from nacw.core.backend import to_host
        assert np.array_equal(to_host(y), ref)                       # the same values, without the copy
        w = cap.whole()                                              # the whole-recording reader follows the same rule
        yw, _, _ = w.extract(FC_CAP + 300e3, 200e3, 2.0)
        assert on_gpu(yw) == (backend == "cupy")
    y, _, _ = cap.extract(FC_CAP + 300e3, 200e3, 2.0)
    assert isinstance(y, np.ndarray)


@pytest.mark.gpu
def test_snippet_uploads_its_cut_on_the_device_engine(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "cupy")
    x = (np.random.default_rng(0).standard_normal(20000) + 0j).astype(np.complex64)
    src = SnippetSource(x, 1e6, 0.0)
    ref = src.extract(0.0, 100e3, 2.0)[0]
    with stage_engine.engine("device"), stage_engine.stage_scope():
        y = src.extract(0.0, 100e3, 2.0)[0]
    assert on_gpu(y) and np.array_equal(y.get(), ref)
    with stage_engine.engine("host"), stage_engine.stage_scope():
        assert isinstance(src.extract(0.0, 100e3, 2.0)[0], np.ndarray)


def test_cached_cuts_and_memos_are_keyed_by_engine(fm_recording):
    cap = _cap(fm_recording, "numpy")
    em = Emission(source=cap, f_lo=FC_CAP + 200e3, f_hi=FC_CAP + 400e3)
    with stage_engine.engine("host"), stage_engine.stage_scope():
        a = em.extract_cached(FC_CAP + 300e3, 200e3, 2.0)
        assert em.extract_cached(FC_CAP + 300e3, 200e3, 2.0) is a     # cached
        m_host = source_memo(cap, "x")
        m_host.put("k", 1)
    with stage_engine.engine("device"), stage_engine.stage_scope():
        b = em.extract_cached(FC_CAP + 300e3, 200e3, 2.0)
        assert b is not a                                            # never the host engine's cut
        assert source_memo(cap, "x").get("k") is None                # never the host engine's memo
    assert len([k for k in em.cache if k[0] == "extract"]) == 2
    assert {k[-1] for k in em.cache} == {"host", "device"}
    with stage_engine.engine("host"):
        assert source_memo(cap, "x").get("k") == 1


@pytest.mark.gpu
def test_run_stages_hands_the_stages_device_cuts(fm_recording, monkeypatch):
    """cascade.run_stages on the device engine: every cut the stages made is a CuPy array, and the result equals the
    host engine's (labels, levels, counts, integrity; log10 Pfa within 0.1)."""
    monkeypatch.setenv("NACW_BACKEND", "cupy")
    out = {}
    for eng in ("host", "device"):
        cap = _cap(fm_recording, "cupy")
        em = Emission(source=cap, f_lo=FC_CAP + 200e3, f_hi=FC_CAP + 400e3)
        with stage_engine.engine(eng):
            v, d = cascade.run_stages("fm_broadcast", em)
        cuts = [val[0] for k, val in em.cache.items() if isinstance(k, tuple) and k and k[0] == "extract"]
        assert cuts and all(on_gpu(y) == (eng == "device") for y in cuts)
        out[eng] = (v, d)
    (vh, dh), (vd, dd) = out["host"], out["device"]
    assert vh.verified and dh is not None and dh.ok                  # the case verifies and confirms (RDS)
    assert vh.verified == vd.verified and len(vh.events or []) == len(vd.events or [])
    assert abs((vh.log10_pfa or 0.0) - (vd.log10_pfa or 0.0)) <= 0.1
    assert (dh is None) == (dd is None)
    if dh is not None:
        assert (dh.ok, dh.weak, dh.n_ok, dh.n_tried, dh.payload) == (dd.ok, dd.weak, dd.n_ok, dd.n_tried, dd.payload)
        assert round(dh.integrity_bits, 1) == round(dd.integrity_bits, 1)
