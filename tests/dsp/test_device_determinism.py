"""Phase 8S, item 1: the two backends agree by construction (nacw/core/dsp/_util.fft_len, ragged.bincount_sum,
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
@pytest.mark.gpu
@pytest.mark.gpu
@pytest.mark.gpu