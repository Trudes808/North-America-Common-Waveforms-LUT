"""segments, peaks, filters, resample and fm against SciPy / NumPy and the frozen legacy outputs; CuPy == NumPy."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi
import scipy.signal as sps

import _signals as S
from _helpers import check_input, ref, rel_err
from nacw.core.dsp import filters, fm, peaks, resample, segments


# ------------------------------------------------------------------------------------------------ segments
def _rand_mask(rng, B, N, p):
    m = rng.random((B, N)) < p
    m[0] = False                      # a row with no runs
    m[1] = True                       # a row that is one run
    return m


def test_runs_and_reductions_numpy():
    rng = np.random.default_rng(1)
    m = _rand_mask(rng, 5, 777, 0.6)
    x = rng.random((5, 777)).astype(np.float32)
    r = segments.runs(m)
    assert list(r.count) == [int(np.sum(np.diff(np.r_[0, row.astype(int), 0]) == 1)) for row in m]
    assert np.array_equal(segments.runs_to_mask(r.row, r.start, r.end, m.shape), m)
    ref_med = np.array([np.median(x[b, a:e]) for b, a, e in zip(r.row, r.start, r.end)], np.float32)
    assert np.array_equal(segments.segment_median(x, r.row, r.start, r.end), ref_med)
    assert np.array_equal(segments.segment_max(x, r.row, r.start, r.end), [x[b, a:e].max() for b, a, e in zip(r.row, r.start, r.end)])
    assert np.array_equal(segments.segment_min(x, r.row, r.start, r.end), [x[b, a:e].min() for b, a, e in zip(r.row, r.start, r.end)])
    s = segments.segment_sum(x, r.row, r.start, r.end)
    assert np.allclose(s, [x[b, a:e].astype(np.float64).sum() for b, a, e in zip(r.row, r.start, r.end)], rtol=1e-12)
    pad, cnt = segments.pad_ragged(r.start, r.row, r.count)
    for b in range(5):
        assert list(pad[b, : cnt[b]]) == list(r.start[r.row == b])
    y, n = segments.compact(x, m)
    for b in range(5):
        assert np.array_equal(y[b, : n[b]], x[b][m[b]])


def test_segment_median_negative_values():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 400)).astype(np.float32)
    m = rng.random((3, 400)) < 0.8
    r = segments.runs(m)
    ref_med = np.array([np.median(x[b, a:e]) for b, a, e in zip(r.row, r.start, r.end)], np.float32)
    assert np.array_equal(segments.segment_median(x, r.row, r.start, r.end), ref_med)


@pytest.mark.gpu
def test_segments_gpu_equal_numpy(cp):
    rng = np.random.default_rng(3)
    m = _rand_mask(rng, 6, 5000, 0.7)
    x = rng.random((6, 5000)).astype(np.float32)
    rn, rg = segments.runs(m), segments.runs(cp.asarray(m))
    for a in ("row", "start", "end", "count"):
        assert np.array_equal(getattr(rn, a), cp.asnumpy(getattr(rg, a)))
    xg = cp.asarray(x)
    for fn in (segments.segment_median, segments.segment_max, segments.segment_min):
        assert np.array_equal(fn(x, rn.row, rn.start, rn.end), cp.asnumpy(fn(xg, rg.row, rg.start, rg.end)))
    assert np.allclose(segments.segment_sum(x, rn.row, rn.start, rn.end), cp.asnumpy(segments.segment_sum(xg, rg.row, rg.start, rg.end)))
    y, n = segments.compact(x, m)
    yg, ng = segments.compact(xg, cp.asarray(m))
    assert np.array_equal(y, cp.asnumpy(yg)) and np.array_equal(n, cp.asnumpy(ng))


# ------------------------------------------------------------------------------------------------ peaks
@pytest.mark.parametrize("seed", range(6))
def test_find_peaks_matches_scipy(seed):
    """Continuous-valued rows (no exact ties): identical to scipy.signal.find_peaks per row, with per-row valid
    lengths, for height, distance and prominence."""
    rng = np.random.default_rng(seed)
    B, N = 6, int(rng.integers(50, 3000))
    x = rng.standard_normal((B, N)).cumsum(axis=1) * 0.1 + rng.standard_normal((B, N))
    nv = rng.integers(0, N + 1, B)
    nv[0] = N
    for kw in (dict(), dict(height=1.0), dict(height=0.5, distance=int(rng.integers(2, 60))),
               dict(distance=int(rng.integers(2, 200)), prominence=float(rng.uniform(0.2, 2))), dict(prominence=1.0)):
        m = peaks.find_peaks(x, n_valid=nv, **kw)
        for b in range(B):
            want, _ = sps.find_peaks(x[b, : nv[b]], **kw)
            assert np.array_equal(np.flatnonzero(m[b]), want), (kw, b)


def test_find_peaks_plateaus_match_scipy():
    rng = np.random.default_rng(7)
    for _ in range(50):
        x = np.round(rng.standard_normal((4, int(rng.integers(3, 300)))) * 2)
        for kw in (dict(), dict(height=1.0), dict(prominence=1.5)):
            m = peaks.find_peaks(x, **kw)
            for b in range(4):
                assert np.array_equal(np.flatnonzero(m[b]), sps.find_peaks(x[b], **kw)[0])


def test_prominences_match_scipy():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((3, 800))
    m, prom = peaks.find_peaks(x, return_prominence=True)
    for b in range(3):
        p = sps.find_peaks(x[b])[0]
        assert np.allclose(prom[b, p], sps.peak_prominences(x[b], p)[0])


def test_select_greedy_matches_sequential():
    rng = np.random.default_rng(9)
    v = rng.random((5, 300))
    valid = rng.random((5, 300)) < 0.3
    idx, cnt = peaks.select_greedy(v, valid, 6, sep=7.0)
    for b in range(5):
        cand = np.flatnonzero(valid[b])
        out = []
        for i in cand[np.argsort(-v[b, cand], kind="stable")]:
            if any(abs(i - o) < 7 for o in out):
                continue
            out.append(i)
            if len(out) == 6:
                break
        assert list(idx[b, : cnt[b]]) == out


@pytest.mark.gpu
def test_peaks_gpu_equal_numpy(cp):
    rng = np.random.default_rng(10)
    x = rng.standard_normal((8, 4000)).cumsum(axis=1) * 0.05 + rng.standard_normal((8, 4000))
    xg = cp.asarray(x)
    for kw in (dict(height=1.0, distance=25), dict(prominence=1.5), dict(distance=300)):
        assert np.array_equal(peaks.find_peaks(x, **kw), cp.asnumpy(peaks.find_peaks(xg, **kw)))
    i, c = peaks.select_greedy(x, x > 1, 5, sep=10)
    ig, cg = peaks.select_greedy(xg, xg > 1, 5, sep=10)
    assert np.array_equal(i, cp.asnumpy(ig)) and np.array_equal(c, cp.asnumpy(cg))


# ------------------------------------------------------------------------------------------------ filters
@pytest.mark.parametrize("method", ["auto", "fft"])
def test_fir_filter_equals_np_convolve(method):
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((4, 5000)) + 1j * rng.standard_normal((4, 5000))).astype(np.complex64)
    h = filters.lowpass_taps(97, 0.1, 1.0)
    y = filters.fir_filter(x, h, method=method)
    for b in range(4):
        assert rel_err(y[b], np.convolve(x[b], h, "same")) < 2e-6
    xr = x.real.copy()
    for mode in ("same", "full", "valid"):
        y = filters.fir_filter(xr, h, mode, method=method)
        for b in range(4):
            assert rel_err(y[b], np.convolve(xr[b], h, mode)) < 2e-6
    # per-row taps and a batch split into pieces
    hb = np.stack([filters.lowpass_taps(97, c, 1.0) for c in (0.05, 0.1, 0.2, 0.3)])
    y = filters.fir_filter(x, hb, method=method, max_bytes=1)
    for b in range(4):
        assert rel_err(y[b], np.convolve(x[b], hb[b], "same")) < 2e-6
    # taps longer than the row
    assert rel_err(filters.fir_filter(xr[:, :50], h), np.stack([np.convolve(r, h, "same") for r in xr[:, :50]])) < 2e-6


def test_fir_filter_legacy_lowpass():
    """decode_waveforms.lowpass == fir_filter with firwin taps (frozen legacy outputs)."""
    R = ref("decode")
    y, fs, _ = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)
    check_input(y, R["fsk__fp"])
    for key, (cut, taps) in (("lowpass_10k", (10e3, 97)), ("lowpass_65", (30e3, 65))):
        got = filters.fir_filter(y, filters.lowpass_taps(taps, cut, fs))
        assert rel_err(got, R[key]) < 2e-6, key


def test_taps():
    h = filters.rrc_taps(0.35, 8, 10)
    assert h.shape == (161,) and abs(float(np.sum(h.astype(np.float64) ** 2)) - 1) < 1e-6
    # an RRC pulse convolved with itself is a Nyquist pulse: zero at every other symbol instant
    rc = np.convolve(h.astype(np.float64), h.astype(np.float64))
    c = len(rc) // 2
    assert abs(rc[c] - 1) < 1e-3 and np.max(np.abs(rc[c + 8: c + 8 * 8: 8])) < 2e-3
    g = filters.gaussian_taps(0.5, 8)
    assert abs(float(g.sum()) - 1) < 1e-6 and int(np.argmax(g)) == 32
    np.testing.assert_allclose(filters.lowpass_taps(65, 2.6e6, 8e6), sps.firwin(65, 2.6e6, fs=8e6), rtol=1e-6)


@pytest.mark.parametrize("w", [1, 2, 3, 4, 7, 80, 161])
def test_smooth_box_matches_ndimage_and_convolve(w):
    rng = np.random.default_rng(12)
    p = (rng.random((3, 3000)) * 100).astype(np.float32)
    got = filters.smooth_box(p, w)
    want = np.stack([ndi.uniform_filter1d(r, w, mode="nearest") for r in p])
    assert np.max(np.abs(got - want)) <= 2e-5 * np.max(np.abs(want))
    got_c = filters.smooth_box(p, w, mode="constant")
    want_c = np.stack([np.convolve(r, np.ones(w, np.float32) / w, mode="same") for r in p])
    assert np.max(np.abs(got_c - want_c)) <= 2e-5 * np.max(np.abs(want_c))


def test_smooth_box_long_row_no_cancellation():
    """Noise-level samples (1.0) after 2^22 samples of a 60 dB emission (1e6): a float32 running sum has an ulp
    of 0.5e6 there and returns garbage; the float64 sum keeps 1e-4 relative accuracy."""
    x = np.full((1, 1 << 22), 1e6, dtype=np.float32)
    x[0, -1000:] = 1.0
    y = filters.smooth_box(x, 16)
    assert np.allclose(y[0, -500:], 1.0, rtol=1e-4)
    c32 = np.cumsum(x[0], dtype=np.float32)
    assert not np.allclose((c32[-1] - c32[-17]) / 16, 1.0, rtol=1e-2)      # what float32 would have given


def test_moving_sum():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((3, 500))
    for w in (1, 5, 64):
        got = filters.moving_sum(x, w)
        assert np.allclose(got, np.stack([np.convolve(r, np.ones(w), "valid") for r in x]))
    got = filters.moving_sum(x, np.array([4, 9, 16]))
    for b, w in enumerate((4, 9, 16)):
        want = np.convolve(x[b], np.ones(w), "valid")
        assert np.allclose(got[b, : len(want)], want) and np.all(got[b, len(want):] == 0)


@pytest.mark.gpu
def test_filters_gpu_equal_numpy(cp):
    rng = np.random.default_rng(14)
    x = (rng.standard_normal((5, 20000)) + 1j * rng.standard_normal((5, 20000))).astype(np.complex64)
    h = filters.lowpass_taps(97, 0.1, 1.0)
    for method in ("auto", "fft"):
        assert rel_err(cp.asnumpy(filters.fir_filter(cp.asarray(x), cp.asarray(h), method=method)), filters.fir_filter(x, h)) < 2e-6
    p = (np.abs(x) ** 2).astype(np.float32)
    for mode in ("nearest", "constant"):
        assert rel_err(cp.asnumpy(filters.smooth_box(cp.asarray(p), 37, mode)), filters.smooth_box(p, 37, mode)) < 1e-6
    assert np.allclose(cp.asnumpy(filters.moving_sum(cp.asarray(p), 9)), filters.moving_sum(p, 9))


# ------------------------------------------------------------------------------------------------ resample
def test_mix_matches_direct_exponential():
    rng = np.random.default_rng(15)
    x = (rng.standard_normal((3, 10000)) + 1j * rng.standard_normal((3, 10000))).astype(np.complex64)
    f = np.array([1234.5, -20e3, 0.0])
    y = resample.mix(x, f, 1e5, phase0=np.array([0.0, 1.0, -2.0]))
    n = np.arange(10000)
    for b, ph in enumerate((0.0, 1.0, -2.0)):
        want = x[b] * np.exp(1j * (2 * np.pi * f[b] / 1e5 * n + ph))
        assert rel_err(y[b], want) < 2e-6


def test_mix_long_row_keeps_phase():
    """Phase stays accurate at the end of a 2^24-sample row (float64 cycle count)."""
    n = 1 << 24
    x = np.ones((1, n), dtype=np.complex64)
    y = resample.mix(x, 1234.567, 1e6)
    k = n - 1
    want = np.exp(2j * np.pi * ((1234.567 / 1e6 * k) % 1.0))
    assert abs(complex(y[0, -1]) - want) < 1e-5


def test_fft_resample_matches_scipy():
    rng = np.random.default_rng(16)
    x = (rng.standard_normal((3, 1000)) + 1j * rng.standard_normal((3, 1000))).astype(np.complex64)
    for n_out in (500, 999, 1000, 1001, 1600, 333):
        y = resample.fft_resample(x, n_out)
        for b in range(3):
            assert rel_err(y[b], sps.resample(x[b].astype(np.complex128), n_out)) < 3e-6, n_out
        yr = resample.fft_resample(x.real.copy(), n_out)
        for b in range(3):
            assert rel_err(yr[b], sps.resample(x[b].real.astype(np.float64), n_out)) < 3e-6, n_out


def test_resample_to_poly_is_legacy_and_fft_is_band_limited_exact():
    R = ref("decode")
    y, fs, _ = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)
    for tag, fs_out in (("48k", 48e3), ("100k", 100e3)):
        got, fa = resample.resample_to(y, fs, fs_out, method="poly")
        assert fa == float(R[f"resample_{tag}__fs"])
        assert rel_err(got, R[f"resample_{tag}"]) < 2e-6
    same, fa = resample.resample_to(y, fs, fs)
    assert same is y and fa == fs
    # Fourier path: exact rate bookkeeping, and exact on a periodic band-limited tone
    n = 4800
    t = np.arange(n)
    tone = np.exp(2j * np.pi * 37 * t / n).astype(np.complex64)[None, :]
    got, fa = resample.resample_to(tone, 48e3, 8e3)
    assert got.shape[-1] == 800 and fa == 8e3
    assert rel_err(got[0], np.exp(2j * np.pi * 37 * np.arange(800) / 800)) < 1e-5


def test_decimate_fir_equals_filter_then_stride():
    rng = np.random.default_rng(17)
    x = (rng.standard_normal((4, 3001)) + 1j * rng.standard_normal((4, 3001))).astype(np.complex64)
    for L, q in ((65, 4), (64, 3), (97, 8), (7, 2)):
        h = filters.lowpass_taps(L, 0.4 / q, 1.0) if L % 2 else sps.firwin(L, 0.4 / q).astype(np.float32)
        got = resample.decimate_fir(x, q, h)
        want = filters.fir_filter(x, h)[:, ::q]
        assert got.shape == want.shape
        assert rel_err(got, want) < 3e-6, (L, q)


@pytest.mark.gpu
def test_resample_gpu_equal_numpy(cp):
    rng = np.random.default_rng(18)
    x = (rng.standard_normal((4, 6000)) + 1j * rng.standard_normal((4, 6000))).astype(np.complex64)
    xg = cp.asarray(x)
    assert rel_err(cp.asnumpy(resample.mix(xg, 1e3, 1e5, 0.3)), resample.mix(x, 1e3, 1e5, 0.3)) < 1e-6
    for n_out in (1000, 7001):
        assert rel_err(cp.asnumpy(resample.fft_resample(xg, n_out)), resample.fft_resample(x, n_out)) < 3e-6
    a, fa = resample.resample_to(xg, 384e3, 48e3, method="poly")
    b, fb = resample.resample_to(x, 384e3, 48e3, method="poly")
    assert fa == fb and rel_err(cp.asnumpy(a), b) < 3e-6
    h = filters.lowpass_taps(65, 0.1, 1.0)
    assert rel_err(cp.asnumpy(resample.decimate_fir(xg, 4, cp.asarray(h))), resample.decimate_fir(x, 4, h)) < 3e-6


# ------------------------------------------------------------------------------------------------ fm
def test_inst_freq_is_legacy():
    R = ref("decode")
    y, fs, _ = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)
    assert np.array_equal(fm.inst_freq(y, fs, same_length=True), R["inst_freq"])
    batch = np.stack([y, y[::-1].copy()])
    # a 2-D batch goes through NumPy's other SIMD loops: equal to float32 round-off (last-sample FMA differences)
    assert rel_err(fm.inst_freq(batch, fs, same_length=True)[0], R["inst_freq"]) < 1e-6
    got = fm.inst_freq(batch, fs)                         # measurement form: angle * (fs / 2 pi), N - 1 samples
    assert got.shape == (2, y.shape[0] - 1)
    a = np.angle(y[1:] * np.conj(y[:-1])).astype(np.float32) * (fs / (2 * np.pi))
    assert np.array_equal(fm.inst_freq(y, fs), a)
    assert rel_err(got[0], a) < 1e-6


def test_fm_demod_and_envelope():
    fs = 48e3
    n = np.arange(48000)
    x = np.exp(1j * 2 * np.pi * 3e3 / fs * n).astype(np.complex64)
    d = fm.fm_demod(x[None], fs, deviation=3e3)
    assert np.allclose(d, 1.0, atol=1e-4)
    d2 = fm.fm_demod(x[None], fs, deviation=3e3, deemph_s=75e-6)
    assert abs(float(d2[0, -1]) - 1.0) < 1e-3
    a = fm.am_envelope((2 * x)[None])
    assert np.allclose(a, 2.0, atol=1e-5)
    assert np.allclose(fm.power((2 * x)[None]), 4.0, atol=1e-4)


@pytest.mark.gpu
def test_fm_gpu_equal_numpy(cp):
    y, fs, _ = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)
    b = np.stack([y, y * 0.5])
    bg = cp.asarray(b)
    assert np.allclose(cp.asnumpy(fm.inst_freq(bg, fs)), fm.inst_freq(b, fs), atol=1e-2)
    assert rel_err(cp.asnumpy(fm.fm_demod(bg, fs, 5e3, 75e-6)), fm.fm_demod(b, fs, 5e3, 75e-6)) < 1e-5


# ------------------------------------------------------------------------------------------------ row percentiles
def test_row_percentiles_numpy_is_np_percentile():
    rng = np.random.default_rng(19)
    x = rng.random((5, 1001)).astype(np.float32)
    for q, got in zip((0, 10, 20, 50, 99.5, 99.9, 100), segments.row_percentiles(x, (0, 10, 20, 50, 99.5, 99.9, 100))):
        assert np.array_equal(got, np.percentile(x, q, axis=1))
        assert np.array_equal(got, [np.percentile(r, q) for r in x])          # the legacy scalar call


@pytest.mark.gpu
def test_row_percentiles_gpu_exact(cp):
    rng = np.random.default_rng(20)
    for dt in (np.float32, np.float64):
        x = (rng.standard_normal((6, 4097)) * 10).astype(dt)
        x[0] = 3.0                                                              # ties
        qs = (0, 10, 20, 50, 99.5, 99.9, 100)
        for q, got in zip(qs, segments.row_percentiles(cp.asarray(x), qs)):
            assert np.array_equal(cp.asnumpy(got), np.percentile(x, q, axis=1)), (dt, q)
