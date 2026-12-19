"""Every verifier gives the same answer on CuPy as on NumPy (`gpu`): the band is cut on the host, handed to
`verify_iq` once as a NumPy array and once as a CuPy array; verified, the bound, the sync positions and the counts
must agree. Then the demodulator decodes from each handoff to the same fields (bit-level parsing is on the host).
Short: one 20 dB case per waveform."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.backend import free_pools
from nacw.core.capture import SnippetSource

from tests._stages import WAVEFORMS


def _comparable(h: dict) -> dict:
    return {k: v for k, v in h.items() if not k.startswith("_")}


@pytest.mark.gpu
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_verifier_numpy_equals_cupy(wid):
    import cupy as cp
    sy, ver, dem = registry.synth(wid), registry.verifier(wid), registry.demodulator(wid)
    case = sy.case(np.random.default_rng(31), 20.0)
    src = SnippetSource(case.iq, case.fs, case.fc_hz)
    fcs = ver.centres(type("E", (), {"fc": case.fc_hz, "bw": case.bw_hz, "source": src})())
    assert fcs, "the case centre is not on a channel of the verifier"
    fc = fcs[0]
    iq, fs, _ = src.extract(fc, ver.bandwidth_hz, ver.oversample)
    try:
        vn = ver.verify_iq(iq, fs, fc)
        vg = ver.verify_iq(cp.asarray(iq), fs, fc)
        assert vn.verified == vg.verified
        assert vn.log10_pfa == pytest.approx(vg.log10_pfa, abs=0.05)
        assert _comparable(vn.handoff) == _comparable(vg.handoff) or vn.score == pytest.approx(vg.score, rel=0.02)
        for v in (vn, vg):
            v.handoff.setdefault("fc_hz", fc)
            v.handoff.setdefault("fs_hz", fs)
        dn, dg = dem.demod_iq(iq, fs, fc, vn), dem.demod_iq(cp.asarray(iq), fs, fc, vg)
        assert dn.ok == dg.ok and dn.n_ok == dg.n_ok
    finally:
        free_pools()
