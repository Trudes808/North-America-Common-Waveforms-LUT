"""Speed changes of phase 7S that must not change a result: each faster path against the path it replaces.

  * scipy_welch_twosided (the batched replica of scipy.signal.welch used by the LTE carrier search) is bit for bit
    scipy.signal.welch(x, fs, nperseg, return_onesided=False) on complex records of every shape the search makes;
  * the per-recording memo of the LTE verifier and demodulator (nacw.core.memo): a second call on the same emission
    returns what a fresh call returns, LTE-M through it returns what it returned without the memo, and editing a copy
    handed out (the cascade drops the in-process handoff after stage 3) does not touch the remembered result.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.signal as sps

from nacw.core.dsp.spectral import scipy_welch_twosided
from nacw.core.memo import copy_result, source_memo
from nacw.core.types import Emission


@pytest.mark.parametrize("n,nseg", [(2 ** 16, 128), (100003, 256), (70001, 64), (5000, 4096), (300, 256), (257, 256), (100, 256)])
def test_batched_welch_is_scipy_welch_bit_for_bit(n, nseg):
    rng = np.random.default_rng(n)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 7.0 + 0.4 - 0.2j).astype(np.complex64)
    f0, p0 = sps.welch(x, fs=1.92e6, nperseg=nseg, return_onesided=False)
    f1, p1 = scipy_welch_twosided(x, 1.92e6, nseg)
    assert p0.dtype == p1.dtype and np.array_equal(f0, f1) and np.array_equal(p0, p1)


def _strip(r):
    """The fields of a stage result that reach a report (no in-process handoff, no run time)."""
    return (r.attempted, getattr(r, "verified", getattr(r, "ok", None)), r.log10_pfa if hasattr(r, "log10_pfa") else r.integrity_bits,
            r.evidence, sorted((k, str(v)) for k, v in r.measurements.items()) if hasattr(r, "measurements") else sorted(r.fields),
            [(e.t0, e.t1, e.f_lo, e.f_hi, e.log10_p, e.bits) for e in (r.events or [])])


def test_lte_memo_returns_what_a_fresh_call_returns():
    from nacw.core import registry
    from nacw.synth.waveforms._base import emission
    case = registry.synth("lte_downlink").case(np.random.default_rng(4001), 15.0)
    ver, dem = registry.verifier("lte_downlink"), registry.demodulator("lte_downlink")
    em = emission(case)
    v1 = ver.verify(em)
    d1 = dem.demod(em, v1)
    assert v1.verified and "_memo" in v1.handoff
    del v1.handoff["_front_end"]                                   # what the cascade does after stage 3
    em2 = Emission(source=em.source, f_lo=em.f_lo, f_hi=em.f_hi, t0=em.t0, t1=em.t1, snr_db=em.snr_db)
    v2 = ver.verify(em2)                                          # from the memo
    d2 = dem.demod(em2, v2)
    assert "_front_end" in v2.handoff and _strip(v1) == _strip(v2) and _strip(d1) == _strip(d2)
    assert source_memo(em.source, "lte_downlink/verify").hits >= 1
    fresh = Emission(source=emission(case).source, f_lo=em.f_lo, f_hi=em.f_hi, t0=em.t0, t1=em.t1, snr_db=em.snr_db)
    v3 = ver.verify(fresh)                                        # another source object: computed again
    assert source_memo(fresh.source, "lte_downlink/verify").misses == 1 and _strip(v3) == _strip(v1)
    # LTE-M through the memo: the same as on a source the memo has not seen
    lm = registry.verifier("lte_m")
    a = lm.verify(Emission(source=em.source, f_lo=em.f_lo, f_hi=em.f_hi, snr_db=em.snr_db))
    b = lm.verify(Emission(source=emission(case).source, f_lo=em.f_lo, f_hi=em.f_hi, snr_db=em.snr_db))
    assert _strip(a) == _strip(b)


def test_copy_result_isolates_the_containers():
    from nacw.core.types import Event, VerifyResult
    r = VerifyResult("x", attempted=True, verified=True, handoff={"_a": 1, "fc_hz": 2.0}, events=[Event(0.0, 1.0, 0.0, 1.0)])
    c = copy_result(r, seconds=0.5)
    del c.handoff["_a"]
    c.events[0].t0 = 5.0
    assert r.handoff == {"_a": 1, "fc_hz": 2.0} and r.events[0].t0 == 0.0 and c.seconds == 0.5 and r.seconds == 0.0
