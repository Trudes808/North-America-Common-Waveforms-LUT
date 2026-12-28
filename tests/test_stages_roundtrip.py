"""Round trip of every waveform's verifier and demodulator on its own synthetic frames (the decode test extended).

For each waveform with a SYNTH test transmitter, at 10 / 15 / 20 / 30 dB with a random carrier offset and a random
start delay (fractional-sample part included): the verifier must verify from SYNTH.verify_min_snr_db up, the
cascade must reach CONFIRMED from SYNTH.confirm_min_snr_db up (when SYNTH.confirm_expected), the identity fields
must be recovered (SYNTH.check) and a confirmation must carry at least 24 integrity bits. The demodulator must use
the verifier's handoff (its stage-2 `search` is not called again) and still decode on its own without it.

    python -m pytest tests/test_stages_roundtrip.py [-k dmr]
"""
from __future__ import annotations

import importlib
import zlib

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS
from nacw.synth.waveforms._base import emission

from tests._stages import WAVEFORMS, run_stages, shows

SNRS = (10.0, 15.0, 20.0, 30.0)


def _rng(wid: str, snr: float) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(wid.encode()) + int(snr))


@pytest.mark.parametrize("snr", SNRS)
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_round_trip(wid, snr):
    sy = registry.synth(wid)
    case = sy.case(_rng(wid, snr), snr)
    v, d, level, conf = run_stages(wid, case)
    if snr >= sy.verify_min_snr_db:
        assert v is not None and v.verified, f"{wid} @ {snr} dB not verified: {v.evidence if v else 'no verifier'}"
        assert v.log10_pfa is not None and v.log10_pfa <= -4
    if level == Level.CONFIRMED:
        assert d.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS and d.ok and not d.weak
        assert sy.check(case.truth, d), f"{wid} @ {snr} dB confirmed but the fields differ: {d.fields}"
        assert d.payload.value != "not_attempted" and d.depth in ("D2", "D3", "D4")
    if sy.confirm_expected and snr >= sy.confirm_min_snr_db:
        assert level == Level.CONFIRMED, f"{wid} @ {snr} dB: {level.name}, {d.evidence if d else ''} ({d.integrity_bits if d else 0:.1f} bits)"
    if not sy.confirm_expected:
        assert level <= Level.VERIFIED


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_demodulator_uses_the_handoff_and_works_alone(wid, monkeypatch):
    sy = registry.synth(wid)
    case = sy.case(np.random.default_rng(11), 25.0)
    s2 = importlib.import_module(f"nacw.stage2_verify.waveforms.{wid}")
    em = emission(case)
    v = registry.verifier(wid).verify(em)
    assert shows(wid, v), v.evidence
    calls = []
    real = s2.search
    monkeypatch.setattr(s2, "search", lambda *a, **k: calls.append(1) or real(*a, **k))
    d = registry.demodulator(wid).demod(em, v)
    assert calls == [], f"{wid}: the demodulator searched again after the verifier ran"
    monkeypatch.setattr(s2, "search", real)
    alone = registry.demodulator(wid).demod(emission(case), None)
    assert alone.ok == d.ok and (not d.ok or sy.check(case.truth, alone))


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_verifier_and_demodulator_describe_themselves(wid):
    v, d = registry.verifier(wid), registry.demodulator(wid)
    assert v.waveform_id == wid and d.waveform_id == wid
    assert v.signature and v.false_alarm and v.sources and v.name
    assert (v.bandwidth_hz, v.oversample) == (d.bandwidth_hz, d.oversample), "verifier and demodulator must cut the same band"
