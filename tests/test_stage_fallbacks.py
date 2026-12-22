"""No silent fallback in stages 2 and 3 (phase 8P item 3, nacw/core/stage_engine.py): every exception that leaves a
verify_iq / demod_iq is counted, a device call that raises is re-run once on host arrays, an "error ..." result made
outside them is counted by cascade.run_stages (and re-run on the host engine when the device engine made it), and strict
mode stops the run.

    python -m pytest -q tests/test_stage_fallbacks.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.backend import on_gpu
from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, VerifyResult
from nacw.pipeline import cascade
from nacw.stage2_verify.base import Verifier
from nacw.stage3_demod.base import Demodulator


class _Toy(Verifier):
    """Verifies when the cut's mean power is above 0; raises on the arrays named in `fail` ("device", "host")."""

    waveform_id = "toy"
    bandwidth_hz = 100e3
    oversample = 2.0
    evidence_form = "window"
    fail: tuple = ()

    def verify_iq(self, iq, fs, fc):
        if ("device" if on_gpu(iq) else "host") in self.fail:
            raise RuntimeError("toy failure")
        p = float(np.mean(np.abs(np.asarray(iq.get() if on_gpu(iq) else iq)) ** 2))
        return self.result(-10.0 if p > 0 else None, evidence=f"power {p:.3f}")


class _ToyChild(_Toy):
    """A subclass whose verify_iq calls its parent's: one guarded call."""

    def verify_iq(self, iq, fs, fc):
        return super().verify_iq(iq, fs, fc)


class _ToyDemod(Demodulator):
    waveform_id = "toy"
    bandwidth_hz = 100e3
    oversample = 2.0

    def demod_iq(self, iq, fs, fc, ver=None):
        raise ValueError("toy demod failure")


def _em():
    x = (np.random.default_rng(0).standard_normal(50000) + 1j).astype(np.complex64)
    return Emission(source=SnippetSource(x, 1e6, 0.0), f_lo=-50e3, f_hi=50e3)


@pytest.fixture(autouse=True)
def _reset():
    stage_engine.reset_fallbacks()
    yield
    stage_engine.reset_fallbacks()


def test_every_registered_stage_is_guarded():
    for w in registry.available("verify"):
        assert getattr(type(registry.verifier(w)).verify_iq, "_stage_guarded", False), w
    for w in registry.available("demod"):
        assert getattr(type(registry.demodulator(w)).demod_iq, "_stage_guarded", False), w


def test_host_failure_is_counted_and_handled_as_before():
    ver = _Toy()
    ver.fail = ("host",)
    with stage_engine.engine("host"), stage_engine.stage_scope():
        r = ver.verify(_em())
    assert r.attempted and not r.verified and r.evidence.startswith("error RuntimeError")      # the base class's result
    assert stage_engine.fallback_count() == 1
    ev = stage_engine.fallback_events()[0]
    assert (ev["site"], ev["waveform"], ev["rows"], ev["engine"], ev["rerun"]) == ("verify_iq", "toy", 1, "host", "")
    assert "toy failure" in ev["error"]
    stage_engine.reset_fallbacks()
    assert stage_engine.fallback_count() == 0 and stage_engine.fallback_events() == []


def test_a_nested_call_counts_once():
    ver = _ToyChild()
    ver.fail = ("host",)
    with stage_engine.engine("host"), stage_engine.stage_scope():
        ver.verify(_em())
    assert stage_engine.fallback_count() == 1


def test_no_failure_no_count():
    with stage_engine.engine("host"), stage_engine.stage_scope():
        r = _Toy().verify(_em())
    assert r.verified and stage_engine.fallback_count() == 0


def test_strict_mode_stops_the_run(monkeypatch):
    ver = _Toy()
    ver.fail = ("host",)
    with stage_engine.strict(), pytest.raises(stage_engine.StageFailure):
        ver.verify(_em())                                        # through the base class's `except Exception`
    monkeypatch.setenv("NACW_STAGE_STRICT", "1")
    assert stage_engine.strict_mode()
    with pytest.raises(stage_engine.StageFailure):
        ver.verify(_em())
    with stage_engine.strict(False):
        assert ver.verify(_em()).evidence.startswith("error")


@pytest.mark.gpu
def test_a_device_failure_is_rerun_on_the_host(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "cupy")
    ver = _Toy()
    ver.fail = ("device",)
    with stage_engine.engine("device"), stage_engine.stage_scope():
        r = ver.verify(_em())
    assert r.verified and r.evidence.startswith("power")        # the host re-run's result
    assert stage_engine.fallback_count() == 1
    ev = stage_engine.fallback_events()[0]
    assert (ev["site"], ev["engine"], ev["rerun"]) == ("verify_iq", "device", "host ok")
    stage_engine.reset_fallbacks()
    ver.fail = ("device", "host")
    with stage_engine.engine("device"), stage_engine.stage_scope():
        r = ver.verify(_em())
    assert r.evidence.startswith("error") and stage_engine.fallback_events()[0]["rerun"].startswith("host failed")


class _OwnLoop(_Toy):
    """A waveform whose own verify loop makes an error result outside verify_iq (as LTE-M's search does)."""

    def verify(self, em, cand=None):
        from nacw.core.stage_engine import current_engine
        if current_engine() in self.fail:
            return VerifyResult(self.waveform_id, attempted=True, evidence="error KeyError: 'x'")
        return super().verify(em, cand)


def _registered(monkeypatch, ver, dem=None):
    monkeypatch.setattr(registry, "verifier", lambda w: ver if w == "toy" else None)
    monkeypatch.setattr(registry, "demodulator", lambda w: dem if w == "toy" else None)


def test_run_stages_counts_an_error_result_made_outside_verify_iq(monkeypatch):
    ver = _OwnLoop()
    ver.fail = ("host",)
    _registered(monkeypatch, ver)
    with stage_engine.engine("host"):
        v, d = cascade.run_stages("toy", _em())
    assert v.evidence.startswith("error") and stage_engine.fallback_count() == 1
    assert stage_engine.fallback_events()[0]["site"] == "error result"


def test_run_stages_counts_a_demodulator_failure_once(monkeypatch):
    _registered(monkeypatch, _Toy(), _ToyDemod())
    with stage_engine.engine("host"):
        v, d = cascade.run_stages("toy", _em())
    assert v.verified and d.evidence.startswith("error ValueError")
    assert stage_engine.fallback_count() == 1 and stage_engine.fallback_events()[0]["site"] == "demod_iq"


@pytest.mark.gpu
def test_run_stages_reruns_a_device_error_result_on_the_host(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "cupy")
    ver = _OwnLoop()
    ver.fail = ("device",)
    _registered(monkeypatch, ver)
    with stage_engine.engine("device"):
        v, d = cascade.run_stages("toy", _em())
    assert v.verified                                           # the host engine's result for this emission
    ev = stage_engine.fallback_events()
    assert len(ev) == 1 and (ev[0]["site"], ev[0]["rerun"]) == ("error result", "host ok")
