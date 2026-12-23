"""nacw/core/dsp/box_spectra.py (phase 12G): the definitions on NumPy, the device against them, and that a row does not depend on its batch."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.backend import to_host
from nacw.core.capture import CaptureIQ
from nacw.core.dsp import box_spectra as bs

RATE, N = 50e6, 3_000_000
PIECES = [(0, 300), (1000, 4096), (5000, 4095), (77_777, 8191), (100_000, 262_144), (400_001, 1_100_000), (N - 700, 700), (12_345, 100_000)]


@pytest.fixture(scope="module", params=("ci16_le", "cf32_le"))
def recording(request, tmp_path_factory):
    r = np.random.default_rng(5)
    x = 300 * (r.standard_normal(N) + 1j * r.standard_normal(N)) + 2000 * np.exp(2j * np.pi * 0.1234567 * np.arange(N))
    p = tmp_path_factory.mktemp("bs") / "x.sigmf-data"
    if request.param == "ci16_le":
        np.stack([x.real, x.imag], axis=1).round().astype("<i2").tofile(p)
    else:
        x.astype(np.complex64).tofile(p)
    return p, request.param


def cap(recording, backend=None):
    return CaptureIQ(recording[0], recording[1], RATE, 1e9, backend=backend)


def test_piece_spectra_are_the_averaged_periodograms(recording):
    iq, nfft = cap(recording), 1 << 16
    P = bs.piece_spectra(iq, *zip(*PIECES), nfft, 4, np)
    for (s, n), p in zip(PIECES, P):
        k, m = (1, n) if n <= nfft else (min(4, n // nfft), nfft)
        w = np.hanning(m).astype(np.float32)
        ref = np.zeros(nfft)
        for a in np.linspace(s, s + n - m, k).astype(int):
            ref += np.abs(np.fft.fft((iq.read(a, m) * w).astype(complex), nfft)) ** 2
        np.testing.assert_allclose(p, np.fft.fftshift(ref) / k / float((w.astype(float) ** 2).sum()), rtol=1e-3, atol=1e-6 * ref.max())
        assert float((w.astype(float) ** 2).sum()) == pytest.approx(bs.WINDOW_ENERGY * (m - 1), rel=1e-6)


def ranges(J, width, n=200, seed=1):
    r = np.random.default_rng(seed)
    a = r.integers(0, width, n)
    b = np.minimum(a + r.integers(0, width, n), width)
    b[:3] = a[:3]                                                               # empty ranges
    return r.integers(0, J, n), a, b


def test_low_percentile_is_numpys():
    r = np.random.default_rng(2)
    n = np.array([1, 2, 37, 100, 0])
    q = np.full((5, 100), np.inf)
    for v, k in zip(q, n):
        v[:k] = r.exponential(size=k)
    want = [np.percentile(v[:k], 20) if k else 0.0 for v, k in zip(q, n)]
    np.testing.assert_allclose(bs.low_percentile(q, n, 20), want, rtol=1e-14)


# ------------------------------------------------------------------------------------------------ device
@pytest.mark.gpu
def test_device_spectra_equal_the_hosts_and_do_not_depend_on_the_batch(cp, recording):
    host, dev = cap(recording), cap(recording, "cupy")
    for nfft in (4096, 1 << 16, 1 << 18):
        s, n = zip(*PIECES)
        P = bs.piece_spectra(dev, s, n, nfft, 4, cp)
        H = bs.piece_spectra(host, s, n, nfft, 4, np)
        assert P.dtype == cp.float64
        assert np.max(np.abs(to_host(P) - H) / H.max(axis=1, keepdims=True)) < 2e-6
        many = bs.piece_spectra(dev, s * 5, n * 5, nfft, 4, cp)                   # 40 pieces at once, and each alone
        for i in range(len(many)):
            assert bool((many[i] == P[i % len(s)]).all())
        for i, (a, m) in enumerate(PIECES):
            assert bool((bs.piece_spectra(dev, [a], [m], nfft, 4, cp)[0] == P[i]).all()), (nfft, i)


@pytest.mark.gpu
def test_device_sums_equal_the_hosts_and_do_not_depend_on_the_batch(cp):
    r = np.random.default_rng(3)
    H = r.exponential(size=(6, 4096)) * 10 ** r.uniform(-3, 3, (6, 1))
    P = cp.asarray(H)
    row, a, b = ranges(6, 4096)
    np.testing.assert_allclose(to_host(bs.range_sum(P, row, a, b)), bs.range_sum(H, row, a, b), rtol=1e-12)
    one = [float(bs.range_sum(P, [i], [j], [k])[0]) for i, j, k in zip(row, a, b)]
    assert to_host(bs.range_sum(P, row, a, b)).tolist() == one
    lo, cnt = [0, 5, 100, 17], [40, 1, 0, 57]
    qh, qd = bs.block_means(H, [0, 1, 5, 3], lo, cnt, 7), bs.block_means(P, [0, 1, 5, 3], lo, cnt, 7)
    np.testing.assert_allclose(to_host(qd), qh, rtol=1e-12)
    np.testing.assert_allclose(to_host(bs.low_percentile(qd, cnt, 20)), bs.low_percentile(qh, cnt, 20), rtol=1e-12)
    keep = b > a
    row, a, b = row[keep], a[keep], b[keep]
    floor = np.median(H, axis=1)[row]
    for x, y in zip(bs.excess(P, row, a, b, cp.asarray(floor)), bs.excess(H, row, a, b, floor)):
        np.testing.assert_allclose(to_host(x), y, rtol=1e-9)
    # nothing above the floor
    assert float(bs.excess(P, [0], [10], [20], cp.asarray([1e9]))[0][0]) == bs.excess(H, [0], [10], [20], [1e9])[0][0] == 0.0
