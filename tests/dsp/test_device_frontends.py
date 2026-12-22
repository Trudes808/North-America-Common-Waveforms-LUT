"""Phase 8S, item 3: the shared burst and FSK front ends on the device without per-call read-backs.

Every function changed here keeps its NumPy results bit for bit (host tests against the NumPy code it replaced, or
against SciPy's own call); the device results equal the host's (integer outputs exactly) and the device reads back
only what the docstrings say (CUPTI counts, tools/audit_gpu_stages.Cupti)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.signal as sps

from nacw.core.dsp import segments as S
from nacw.core.dsp.resample import rational, resample_to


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


# ------------------------------------------------------------------------------------------------ resample
RATES = [(2.4e6, 48e3), (1e6, 1.2e6), (30.72e6, 4e6), (744187.5, 48000.0), (12.5e6, 8e6)]


@pytest.mark.parametrize("fi,fo", RATES)
@pytest.mark.parametrize("dt", [np.float32, np.complex64, np.float64])
def test_resample_poly_host_bit_equal_to_scipy(fi, fo, dt):
    """The filter designed once and passed as `window` gives SciPy's resample_poly result bit for bit."""
    rng = np.random.default_rng(21)
    x = rng.standard_normal((3, 20000)).astype(dt)
    if np.dtype(dt).kind == "c":
        x = (x + 1j * rng.standard_normal((3, 20000))).astype(dt)
    up, dn = rational(fi, fo)
    ref = sps.resample_poly(x, up, dn, axis=-1).astype(np.complex64 if np.iscomplexobj(x) else np.float32)
    y, fs = resample_to(x, fi, fo, method="poly")
    assert np.array_equal(y, ref) and fs == fi * up / dn


@pytest.mark.gpu
@pytest.mark.parametrize("fi,fo", RATES)
def test_resample_poly_device_same_taps_no_read_back(cp, cupti, fi, fo):
    rng = np.random.default_rng(22)
    x = rng.standard_normal((3, 20000)).astype(np.float32)
    h, _ = resample_to(x, fi, fo, method="poly")
    xd = cp.asarray(x)
    resample_to(xd, fi, fo, method="poly")
    (d, _), c = counted(cupti, resample_to, xd, fi, fo, method="poly")
    np.testing.assert_allclose(d.get(), h, rtol=0, atol=1e-5 * float(np.abs(h).max()))
    assert c.get("d2h", 0) == 0 and c.get("h2d", 0) == 0          # was 4 reads (cupyx redesigned the filter)


# ------------------------------------------------------------------------------------------------ burst segments
def _bursty(seed: int, B: int, N: int):
    rng = np.random.default_rng(seed)
    y = ((rng.standard_normal((B, N)) + 1j * rng.standard_normal((B, N))) * 0.1).astype(np.complex64)
    for b in range(B):
        for _ in range(int(rng.integers(0, 8))):
            a0, L = int(rng.integers(0, N)), int(rng.integers(5, 3000))
            y[b, a0:a0 + L] *= rng.uniform(1, 40)
    return y


@pytest.mark.gpu
@pytest.mark.parametrize("seed", range(12))
def test_find_segments_device_equal_host(cp, seed):
    from nacw.core.dsp.bursts import find_segments
    from nacw.core.dsp.hysteresis import find_segments_hysteresis
    rng = np.random.default_rng(100 + seed)
    y = _bursty(seed, int(rng.integers(1, 6)), int(rng.integers(2000, 30000)))
    if seed % 5 == 0:
        y[0] = 1.0                                            # a row on all the time: one whole-record segment
    gap = [0.0, 2e-6, 20e-6, 200e-6][seed % 4]
    ml = [10e-6, 40e-6, 500e-6][seed % 3]
    ms = [None, 2, 5][seed % 3]
    for fn, kw in ((find_segments, dict(margin_db=8.0)), (find_segments_hysteresis, dict(high_db=8.0, low_db=3.0))):
        h = fn(y, 1e6, 4e-6, ml, gap_s=gap, max_segments=ms, **kw)
        d = fn(cp.asarray(y), 1e6, 4e-6, ml, gap_s=gap, max_segments=ms, **kw)
        for u, v in zip(h, d):
            assert np.array_equal(u, v.get()), fn.__name__


@pytest.mark.gpu
def test_find_segments_device_read_backs(cp, cupti):
    """find_segments: 1 read with max_segments (the runs' size; was 13), 2 without (was 15); the hysteresis variant
    2 / 3 (was 16 / 18)."""
    from nacw.core.dsp.bursts import find_segments
    from nacw.core.dsp.hysteresis import find_segments_hysteresis
    yd = cp.asarray(_bursty(3, 4, 20000))
    for fn, kw, want in ((find_segments, dict(margin_db=8.0), (2, 1)),
                         (find_segments_hysteresis, dict(high_db=8.0, low_db=3.0), (3, 2))):
        for ms, w in zip((None, 4), want):
            fn(yd, 1e6, 4e-6, 40e-6, gap_s=2e-6, max_segments=ms, **kw)
            _, c = counted(cupti, fn, yd, 1e6, 4e-6, 40e-6, gap_s=2e-6, max_segments=ms, **kw)
            assert c.get("d2h", 0) == w, (fn.__name__, ms, c)


# ------------------------------------------------------------------------------------------------ FSK / paging front ends
def test_lowpass_taps_cached_equal_firwin():
    from nacw.core.dsp.filters import lowpass_taps
    h = lowpass_taps(97, 20e3, 48e3 * 4)
    assert np.array_equal(h, sps.firwin(97, 20e3, fs=48e3 * 4, window="hamming").astype(np.float32))
    h[0] = 99.0                                            # the host gets a copy: the cache is not touched
    assert lowpass_taps(97, 20e3, 48e3 * 4)[0] != 99.0


@pytest.mark.gpu
def test_lowpass_taps_device_no_upload(cp, cupti):
    from nacw.core.dsp.filters import lowpass_taps
    lowpass_taps(201, 14e3, 200e3, xp=cp)
    d, c = counted(cupti, lowpass_taps, 201, 14e3, 200e3, xp=cp)
    assert c.get("h2d", 0) == 0 and np.array_equal(d.get(), lowpass_taps(201, 14e3, 200e3))


@pytest.mark.gpu
def test_segments_mask_and_hit_table_device(cp, cupti):
    from nacw.core.dsp.fsk import hit_table
    from nacw.core.dsp.sync import segments_mask
    st = np.array([[3, 50, -1], [0, -1, -1]])
    en = np.array([[10, 70, -1], [5, -1, -1]])
    cnt = np.array([2, 1])
    h = segments_mask(st, en, cnt, 100)
    args = (cp.asarray(st), cp.asarray(en), cp.asarray(cnt), 100)
    segments_mask(*args)
    d, c = counted(cupti, segments_mask, *args)
    assert np.array_equal(h, d.get()) and c.get("d2h", 0) == 0            # was 2 reads (boolean indexing)
    rng = np.random.default_rng(23)
    hit = rng.random((3, 2, 50)) < 0.05
    nerr = rng.integers(0, 4, (3, 2, 50)).astype(np.int16)
    (ih, eh), (idv, edv) = hit_table(hit, nerr), hit_table(cp.asarray(hit), cp.asarray(nerr))
    assert all(np.array_equal(a, b) for a, b in zip(ih, np.nonzero(hit))) and np.array_equal(eh, nerr[hit])
    assert all(np.array_equal(a, b) for a, b in zip(ih, idv)) and np.array_equal(eh, edv)
    hd, nd = cp.asarray(hit), cp.asarray(nerr)
    _, c = counted(cupti, hit_table, hd, nd)
    assert c.get("d2h", 0) == 2                                           # the count and one packed table


@pytest.mark.gpu
@pytest.mark.parametrize("wid", ["pocsag", "flex"])
def test_paging_front_end_device_equals_host(cp, wid):
    """The per-burst DC (8th / 92nd percentile midpoint) by one segmented percentile on the device: the same DC as the
    host's per-burst np.percentile."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    from nacw.core.dsp.paging_fe import paging_front_end
    sy, ver = registry.synth(wid), registry.verifier(wid)
    case = sy.case(np.random.default_rng(24), 20.0)
    src = SnippetSource(case.iq, case.fs, case.fc_hz)
    em = type("E", (), {"fc": case.fc_hz, "bw": case.bw_hz, "source": src})()
    y, f, _ = src.extract(ver.centres(em)[0], ver.bandwidth_hz, ver.oversample)
    h = paging_front_end(np.asarray(y, np.complex64), f)
    d = paging_front_end(cp.asarray(np.asarray(y, np.complex64)), f)
    assert np.array_equal(h.start, d.start) and np.array_equal(h.end, d.end)
    np.testing.assert_allclose(d.dc, h.dc, rtol=0, atol=1e-3 * max(1.0, float(np.abs(h.dc).max())))
