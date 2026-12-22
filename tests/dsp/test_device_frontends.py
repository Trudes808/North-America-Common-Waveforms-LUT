"""Phase 8S, item 3: the shared burst and FSK front ends on the device without per-call read-backs.

Every function changed here keeps its NumPy results bit for bit (host tests against the NumPy code it replaced, or
against SciPy's own call); the device results equal the host's (integer outputs exactly) and the device reads back
only what the docstrings say (CUPTI counts, tools/audit_gpu_stages.Cupti)."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.dsp import segments as S


@pytest.fixture(scope="module")
def cupti():
    from tools.audit_gpu_stages import Cupti
    c = Cupti()
    if not c.ok:
        pytest.skip(f"CUPTI unavailable: {c.error}")
    yield c
    c.close()


def counted(cupti, fn, *a, **k):
    import cupy as cp
    cp.cuda.Device().synchronize()
    cupti.start()
    out = fn(*a, **k)
    cp.cuda.Device().synchronize()
    return out, cupti.stop()["counts"]


def _masks():
    rng = np.random.default_rng(20)
    out = []
    for B, N, p in [(1, 1000, 0.3), (5, 20000, 0.01), (7, 500, 0.9), (3, 64, 0.0), (4, 100, 1.0)]:
        m = rng.random((B, N)) < p
        if 0 < p < 1:
            m = np.convolve(m.reshape(-1).astype(float), np.ones(5), "same").reshape(B, N) > 0
        out.append((m, rng.standard_normal((B, N)).astype(np.float32)))
    return out


# ------------------------------------------------------------------------------------------------ segments
@pytest.mark.gpu
@pytest.mark.parametrize("case", range(5))
def test_segments_device_equal_host(cp, case):
    m, x = _masks()[case]
    B, N = m.shape
    rh, rd = S.runs(m), S.runs(cp.asarray(m))
    for f in ("row", "start", "end", "count"):
        assert np.array_equal(getattr(rh, f), getattr(rd, f).get()), f
    assert np.array_equal(S.run_labels(rh.row, rh.start, rh.end, (B, N)), S.run_labels(rd.row, rd.start, rd.end, (B, N)).get())
    assert np.array_equal(S.runs_to_mask(rh.row, rh.start, rh.end, (B, N)), S.runs_to_mask(rd.row, rd.start, rd.end, (B, N)).get())
    for k in (None, 3):
        a, b = S.pad_ragged(rh.start, rh.row, rh.count, k=k), S.pad_ragged(rd.start, rd.row, rd.count, k=k)
        assert np.array_equal(a[0], b[0].get()) and np.array_equal(a[1], b[1].get())
        a, b = S.compact(x, m, k=k), S.compact(cp.asarray(x), cp.asarray(m), k=k)
        assert np.array_equal(a[0], b[0].get()) and np.array_equal(a[1], b[1].get())


@pytest.mark.gpu
def test_segments_device_read_backs(cp, cupti):
    """runs: one read (the nonzero's size; was 4); run_labels, runs_to_mask, pad_ragged(k=), compact(k=): none (were
    4, 2, 3, 5); pad_ragged / compact with k=None: one (the width)."""
    m, x = _masks()[1]
    md, xd = cp.asarray(m), cp.asarray(x)
    r = S.runs(md)
    B, N = m.shape
    calls = {"runs": (lambda: S.runs(md), 1), "run_labels": (lambda: S.run_labels(r.row, r.start, r.end, (B, N)), 0),
             "runs_to_mask": (lambda: S.runs_to_mask(r.row, r.start, r.end, (B, N)), 0),
             "pad_ragged k": (lambda: S.pad_ragged(r.start, r.row, r.count, k=4), 0),
             "pad_ragged": (lambda: S.pad_ragged(r.start, r.row, r.count), 1),
             "compact k": (lambda: S.compact(xd, md, k=4), 0), "compact": (lambda: S.compact(xd, md), 1)}
    for name, (fn, want) in calls.items():
        fn()
        _, c = counted(cupti, fn)
        assert c.get("d2h", 0) == want, (name, c)
