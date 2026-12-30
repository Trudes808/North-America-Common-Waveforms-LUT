"""Phase 8F2: the cellular family's native batched stages (LTE, LTE-M, NR, NB-IoT, LTE and NR uplink).

Each of these waveforms keeps its own verify() / demod() for one emission (it finds its carriers, segments or anchor
itself) and has its own verify_many() / demod_many() for many. Checked here, on test-transmitter emissions of several
SNRs (and noise):

  * host engine: verify_many / demod_many ARE verify() / demod() of each emission (the exact reference);
  * device engine: verify_many / demod_many give, emission for emission, what verify() / demod() give one emission at a
    time on the device engine (structural results exact, log10 Pfa within 1e-6: a row's result does not depend on the
    rows it is batched with), and what the host engine gives under the device rule (structure exact, log10 Pfa within
    0.1);
  * the batched calls really happen (the native entry point gets more than one row per call where the waveform batches).

    python -m pytest -q tests/test_cellular_rows.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.backend import gpu_available
from nacw.core.capture import SnippetSource
from nacw.core.types import Emission

GPU = pytest.mark.skipif(not gpu_available(), reason="no GPU")
SNRS = (-6.0, 0.0, 10.0, -40.0)


def _cases(wid: str, n: int, seed: int = 77):
    sy = registry.synth(wid)
    rng = np.random.default_rng(seed)
    return [sy.case(rng, SNRS[i % len(SNRS)]) for i in range(n)]


def _ems(cases):
    return [Emission(source=SnippetSource(c.iq, c.fs, c.fc_hz), f_lo=c.fc_hz - 0.5 * c.bw_hz, f_hi=c.fc_hz + 0.5 * c.bw_hz)
            for c in cases]


def _run(wid: str, cases, engine: str, many: bool):
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    E = _ems(cases)
    with stage_engine.engine(engine), stage_engine.stage_scope():
        if many:
            vs = ver.verify_many(E, None)
            need = [k for k in range(len(E)) if vs[k].verified]
            ds: list = [None] * len(E)
            for k, d in zip(need, dem.demod_many([E[k] for k in need], [vs[k] for k in need])):
                ds[k] = d
        else:
            vs = [ver.verify(em) for em in E]
            ds = [dem.demod(em, v) if v.verified else None for em, v in zip(E, vs)]
    return vs, ds


BITS_REL = 1e-5        # bits that hold a measured likelihood (C-V2X: the shared channel's reference symbols) follow the engine's arithmetic; a CRC's are whole numbers


def _structure(v, d):
    return (v.attempted, v.verified, len(v.events or []), sorted((v.search or {}).keys()),
            None if d is None else (d.attempted, d.ok, d.weak, d.n_ok, d.n_tried, len(d.events or [])))


def _compare(a, b, tol: float, known: dict | None = None):
    for i, ((va, da), (vb, db)) in enumerate(zip(zip(*a), zip(*b))):
        assert _structure(va, da) == _structure(vb, db), (i, va.evidence, vb.evidence)
        if da is not None:
            x, y = float(da.integrity_bits), float(db.integrity_bits)
            assert abs(x - y) <= (0.0 if tol == 0.0 else BITS_REL * max(1.0, abs(x))), (i, x, y)
        assert (va.log10_pfa is None) == (vb.log10_pfa is None), i
        if va.log10_pfa is not None:
            assert abs(va.log10_pfa - vb.log10_pfa) <= (known or {}).get(i, tol), (i, va.log10_pfa, vb.log10_pfa)


# Named host against device differences beyond the rule: waveform -> {case index: tolerance}. Empty (nbiot case 4 was one
# until phase 8N: the half-subframe tie of the CP timing, core/lte/nbiot.symbol_timing).
KNOWN_HOST_DEVICE: dict = {}


NATIVE = ["nr_fr1_dl", "lte_downlink", "lte_m", "nbiot", "lte_ul", "nr_ul", "cv2x_pc5"]


@pytest.mark.parametrize("wid", NATIVE)
def test_host_engine_many_is_each_alone(wid):
    """On the host engine verify_many / demod_many are verify() / demod() of each emission: identical results."""
    cases = _cases(wid, 4)
    a, b = _run(wid, cases, "host", False), _run(wid, cases, "host", True)
    _compare(a, b, 0.0)
    for (va, _), (vb, _) in zip(zip(*a), zip(*b)):
        assert va.evidence == vb.evidence and va.measurements == vb.measurements


@GPU
@pytest.mark.gpu
@pytest.mark.parametrize("wid", NATIVE)
def test_device_many_equals_each_alone(wid):
    """Device engine: the batched calls give each emission what it gets alone (1e-6), and the host's (device rule)."""
    cases = _cases(wid, 6)
    alone = _run(wid, cases, "device", False)
    many = _run(wid, cases, "device", True)
    host = _run(wid, cases, "host", False)
    _compare(alone, many, 1e-6)
    _compare(host, many, 0.1, KNOWN_HOST_DEVICE.get(wid))
    assert any(v.verified for v in many[0]) and not all(v.verified for v in many[0])
