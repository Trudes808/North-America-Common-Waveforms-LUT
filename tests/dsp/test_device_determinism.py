"""Phase 8S, item 1: the two backends agree by construction (nacw/core/dsp/_util.fft_len where a length sets a grid, ragged.bincount_sum,
dsss.fold_phase / _fold_sums / _prefix_max), and the device results do not change from call to call.

Host tests pin that the host path is exactly what it was (the FFT length rule is SciPy's, `bincount_sum` is
`np.bincount`, the host fold is the old code). GPU tests check the device against the host on identical input, and
count the device's read-backs (CUPTI, tools/audit_gpu_stages.Cupti)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.fft as sf

from nacw.core.dsp import dsss, ragged, vsb
from nacw.core.dsp._util import fft_len


# ------------------------------------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def cupti():
    """A CUPTI counter (one subscriber per process), or skip."""
    from tools.audit_gpu_stages import Cupti
    c = Cupti()
    if not c.ok:
        pytest.skip(f"CUPTI unavailable: {c.error}")
    yield c
    c.close()


def counted(cupti, fn, *a, **k):
    """(result, counts) of one call with the device synchronised around it: counts of d2h, h2d, launch."""
    import cupy as cp
    cp.cuda.Device().synchronize()
    cupti.start()
    out = fn(*a, **k)
    cp.cuda.Device().synchronize()
    r = cupti.stop()
    return out, r["counts"]


def _fold_host_reference(p, P, G):
    """The pre-8S host fold: the (W,) bin table and np.bincount per row."""
    W = p.shape[1]
    n = np.arange(W, dtype=np.float64)
    bins = np.minimum(np.floor(np.mod(n / P, 1.0) * G).astype(np.int64), G - 1)
    return np.stack([np.bincount(bins, weights=r, minlength=G) for r in p]), np.bincount(bins, minlength=G)


FOLD_CASES = [(1, 20000, 37.3, 4), (3, 100003, 1664.123456, 1), (2, 50000, 20.0 * 11 / 11.0003, 4),
              (1, 4096, 2.5, 4), (2, 30000, 7.0001, 2), (1, 300000, 10.0 / 3.0, 4), (2, 1000, 1.5, 1)]


# ------------------------------------------------------------------------------------------------ host
@pytest.mark.parametrize("n", [1, 7, 1000, 39051, 156563, 378725, 1328125, 3990000])
def test_fft_len_is_scipys_rule(n):
    assert fft_len(n) == sf.next_fast_len(n)
    assert fft_len(n, real=True) == sf.next_fast_len(n, real=True)


def test_bincount_sum_host_is_numpy():
    rng = np.random.default_rng(3)
    k = rng.integers(0, 50, 1000)
    w = rng.standard_normal(1000).astype(np.float32)
    assert np.array_equal(ragged.bincount_sum(k, w, 64), np.bincount(k, weights=w, minlength=64))


@pytest.mark.parametrize("B,W,P,fr", FOLD_CASES)
def test_fold_phase_host_unchanged(B, W, P, fr):
    rng = np.random.default_rng(4)
    p = (rng.standard_normal((B, W)) ** 2).astype(np.float32)
    G = max(2, int(round(P * fr)))
    sums, cnt = _fold_host_reference(p, P, G)
    prof = np.where(cnt[None, :] > 0, sums / np.maximum(cnt, 1.0)[None, :], 0).astype(np.float32)
    g = np.argmax(prof, axis=1)
    phase, pmr, _ = dsss.fold_phase(p, P, fold_res=fr)
    rows = np.arange(B)
    pk = prof[rows, g]
    assert np.array_equal(pmr, (pk / np.maximum(prof.sum(axis=1) / float((cnt > 0).sum()), 1e-30)).astype(np.float32))
    assert np.all((phase >= 0) & (phase < P))


def test_prefix_max_host():
    rng = np.random.default_rng(5)
    v = rng.integers(-3, 50, (4, 77))
    ref = v.copy()
    for j in range(1, v.shape[1]):
        ref[:, j] = np.maximum(ref[:, j], ref[:, j - 1])
    assert np.array_equal(dsss._prefix_max(v), ref)


# ------------------------------------------------------------------------------------------------ device
@pytest.mark.gpu
def test_pilot_search_grid_is_the_hosts(cp):
    """ATSC's pilot periodogram: N = 1 328 125 pads to 1 330 560 on SciPy and 1 333 584 with CuPy's own rule; with the
    shared rule the device measures on the host's grid (the coarse frequency and pilot SNR agree to rounding), and the
    test is sensitive: CuPy's rule moves them by more than the tolerance."""
    rng = np.random.default_rng(6)
    fs, N = 12.5e6, 1_328_125
    f0 = -vsb.CHANNEL_HZ / 2 + vsb.PILOT_FROM_EDGE_HZ + 1234.567
    n = np.arange(N)
    x = (0.3 * np.exp(2j * np.pi * f0 / fs * n) + (rng.standard_normal(N) + 1j * rng.standard_normal(N))).astype(np.complex64)
    h = vsb.pilot_search(x, fs)
    d = vsb.pilot_search(cp.asarray(x), fs)
    assert abs(float(d.coarse_hz.get()) - float(h.coarse_hz)) < 1e-3
    assert abs(float(d.snr_db.get()) - float(h.snr_db)) < 0.01
    import cupyx.scipy.fft as cf
    orig = vsb.fft_len
    try:
        vsb.fft_len = lambda m, real=False: int(cf.next_fast_len(int(m)))
        d2 = vsb.pilot_search(cp.asarray(x), fs)
    finally:
        vsb.fft_len = orig
    assert abs(float(d2.coarse_hz.get()) - float(h.coarse_hz)) > 1e-3 or \
        abs(float(d2.snr_db.get()) - float(h.snr_db)) > 0.01


@pytest.mark.gpu
def test_bincount_sum_device_bit_equal_and_repeatable(cp):
    rng = np.random.default_rng(7)
    for n, nb in [(1000, 7), (200000, 5000), (50, 1)]:
        k = rng.integers(0, nb, n)
        w = (rng.standard_normal(n) * 10.0 ** rng.integers(-6, 6, n)).astype(np.float32)
        h = np.bincount(k, weights=w, minlength=nb)
        d1 = ragged.bincount_sum(cp.asarray(k), cp.asarray(w), nb)
        d2 = ragged.bincount_sum(cp.asarray(k), cp.asarray(w), nb)
        assert np.array_equal(d1.get(), h)            # NumPy's order of addition: bit-equal
        assert np.array_equal(d1.get(), d2.get())


@pytest.mark.gpu
@pytest.mark.parametrize("B,W,P,fr", FOLD_CASES)
def test_fold_device_equals_host_and_repeats(cp, B, W, P, fr):
    rng = np.random.default_rng(8)
    p = (rng.standard_normal((B, W)) ** 2 * 10.0 ** rng.integers(-3, 3, (B, W))).astype(np.float32)
    G = max(2, int(round(P * fr)))
    hs, hc = _fold_host_reference(p, P, G)
    ds, dc = dsss._fold_sums(cp.asarray(p), P, G)
    assert np.array_equal(dc.get(), np.broadcast_to(hc.astype(np.float64), (B, G)))     # exactly the host's bins
    np.testing.assert_allclose(ds.get(), hs, rtol=1e-14, atol=0)
    h = dsss.fold_phase(p, P, fold_res=fr)
    d1 = dsss.fold_phase(cp.asarray(p), P, fold_res=fr)
    d2 = dsss.fold_phase(cp.asarray(p), P, fold_res=fr)
    assert np.array_equal(d1[0].get(), h[0])                                           # the phase
    np.testing.assert_allclose(d1[1].get(), h[1], rtol=1e-5)
    for a, b in zip(d1, d2):
        assert np.array_equal(a.get(), b.get())


@pytest.mark.gpu
def test_fold_phase_device_reads_nothing_back(cp, cupti):
    """The device fold builds no host table, uploads nothing and reads nothing back (it used to build a (W,) table on
    the host and upload it: 172 MB per ATSC 1 s window)."""
    rng = np.random.default_rng(9)
    p = cp.asarray((rng.standard_normal((2, 200000)) ** 2).astype(np.float32))
    dsss.fold_phase(p, 1664.123, fold_res=1)
    _, c = counted(cupti, dsss.fold_phase, p, 1664.123, fold_res=1)
    assert c.get("d2h", 0) == 0 and c.get("h2d", 0) == 0


@pytest.mark.gpu
def test_prefix_max_device_one_launch(cp, cupti):
    rng = np.random.default_rng(10)
    v = rng.integers(-3, 500, (5, 300))
    vf = rng.standard_normal((3, 40))
    vf[1, 7] = np.nan
    assert np.array_equal(dsss._prefix_max(cp.asarray(v)).get(), np.maximum.accumulate(v, axis=1))
    assert np.array_equal(dsss._prefix_max(cp.asarray(vf)).get(), np.maximum.accumulate(vf, axis=1), equal_nan=True)
    vd = cp.asarray(v)
    dsss._prefix_max(vd)
    _, c = counted(cupti, dsss._prefix_max, vd)
    assert c.get("launch", 0) <= 2 and c.get("d2h", 0) == 0


@pytest.mark.gpu
def test_despread_device_repeatable(cp):
    """The 802.11b despreader (fold of a fractional period through `_fold_sums`, then tracking) gives the same result
    on every call."""
    rng = np.random.default_rng(11)
    fs = 20e6
    t = dsss.code_template(dsss.barker11(), dsss.BARKER_CHIP_RATE, fs)
    sym = np.sign(rng.standard_normal(400))
    x = np.zeros(int(400 * t.period) + 64, dtype=np.complex64)
    for m, s in enumerate(sym):
        i0 = int(round(m * t.period))
        x[i0: i0 + t.taps.size] += s * t.taps
    x += (0.3 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))).astype(np.complex64)
    a = dsss.despread(cp.asarray(x), t)
    b = dsss.despread(cp.asarray(x), t)
    for f in ("symbols", "count", "times", "period", "pmr", "snr_db", "phase"):
        assert np.array_equal(getattr(a, f).get(), getattr(b, f).get(), equal_nan=True), f
    h = dsss.despread(x, t)
    assert int(a.count.get()) == int(h.count)
    np.testing.assert_allclose(float(a.phase.get()), float(h.phase), atol=1e-3)


# ------------------------------------------------------------------------------------------------ tied sorts
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_pss_candidates_ties_in_index_order(backend):
    """core/nr/ssb.pss_candidates sorts the pre-detection statistic with kind="stable": exact zeros (symbols past the
    data) tie, and NumPy's default sort orders ties differently from CuPy's (stable) one above 16 entries."""
    from types import SimpleNamespace

    from nacw.core.nr import ssb
    xp = np
    if backend == "cupy":
        import cupy as xp
    q = xp.zeros((2, 10, 3, 64), dtype=xp.float32)
    q[0, 2, 1, 5] = 1.0
    c = ssb.pss_candidates(SimpleNamespace(Y=q), k_max=8, q=q)
    sym = c.sym.get() if hasattr(c.sym, "get") else c.sym
    nid = c.nid2.get() if hasattr(c.nid2, "get") else c.nid2
    flat = sym * 3 + nid
    assert flat[0] == 2 * 3 + 1
    assert list(flat[1:8]) == [i for i in range(21) if i != 7][:7]
    assert list(flat[8:16]) == list(range(8))


# ------------------------------------------------------------------------------------------------ ATSC tables
@pytest.mark.gpu
def test_vsb_front_end_tables_uploaded_once(cp, cupti):
    """pilot_search's Hann window, the matched filter's bin tables and the comb statistics' half mask: on the device
    they are made once per length (or computed there) and the second call uploads nothing (a 1 s window uploaded
    about 830 MB per front end with the fold tables before phase 8S)."""
    rng = np.random.default_rng(30)
    fs, N = 10.762237762237763e6, 400_000
    x = cp.asarray((rng.standard_normal(N) + 1j * rng.standard_normal(N)).astype(np.complex64))
    for fn in (lambda: vsb.pilot_search(x, fs), lambda: vsb.vsb_matched_filter(x, fs)):
        fn()
        _, c = counted(cupti, fn)
        assert c.get("h2d", 0) == 0, c
    y, fs2 = vsb.vsb_matched_filter(x, fs)
    vsb.segment_sync(y, fs2)
    _, c = counted(cupti, vsb.segment_sync, y, fs2)
    assert c.get("h2d", 0) <= 2 and c.get("d2h", 0) == 0, c            # the 64 comb offsets (two small uploads)
    h = vsb.segment_sync(y.get(), fs2)
    d = vsb.segment_sync(y, fs2)
    assert d.n_segments == h.n_segments
    np.testing.assert_allclose(float(d.start.get()), float(h.start), atol=1e-3)
