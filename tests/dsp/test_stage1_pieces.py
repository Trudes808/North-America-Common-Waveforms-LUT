"""The batched stage-1 pieces (ragged, burst_scales, intervals, envelope, finst, peaks_gpu) against NumPy / SciPy
references and the legacy single-track functions of nacw.stage1_lut.measure; CuPy against NumPy."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

import _signals as S
from _helpers import js, ref
from nacw.core.dsp import burst_scales, bursts as bu, envelope, finst, intervals, peaks, ragged
from nacw.core.dsp.segments import runs, segment_median
from nacw.stage1_lut import measure as L

RNG = np.random.default_rng(20261219)


def _host(a):
    try:
        import cupy
        return cupy.asnumpy(a)
    except Exception:  # noqa: BLE001
        return np.asarray(a)


# ------------------------------------------------------------------------------------------------ ragged
def _ragged_data():
    x = (RNG.standard_normal((7, 6000)) ** 2).astype(np.float32)
    x[3] = 1.0                                     # all ties
    x[4, ::2] = 7.0                                # half ties
    m = RNG.random((7, 6000)) < 0.7
    m[2] = False
    m[5] = True
    return x, m


@pytest.mark.parametrize("q", [0, 5, 10, 30, 50, 90, 99, 99.5, 99.9, 100])
def test_segment_and_row_percentiles_equal_numpy(q):
    x, m = _ragged_data()
    r = runs(m)
    got = ragged.segment_percentile(x, r.row, r.start, r.end, q)
    want = np.array([np.percentile(x[a, s:e], q) for a, s, e in zip(r.row, r.start, r.end)], dtype=np.float32)
    assert np.array_equal(got, want)
    s, n = ragged.sort_masked(x, m)
    got = ragged.ragged_percentile(s, n, q)
    want = np.array([np.percentile(x[i][m[i]], q) if m[i].any() else np.nan for i in range(len(x))], dtype=np.float32)
    assert np.array_equal(got, want, equal_nan=True)
    got = ragged.top_percentiles(x, m, (q,))[0]
    assert np.array_equal(got, want, equal_nan=True)


def test_medians_equal_numpy():
    x, m = _ragged_data()
    s, n = ragged.sort_masked(x, m)
    want = np.array([np.median(x[i][m[i]]) if m[i].any() else np.nan for i in range(len(x))], dtype=np.float32)
    assert np.array_equal(ragged.ragged_median(s, n), want, equal_nan=True)
    r = runs(m)
    assert np.array_equal(ragged.segment_median_fast(x, r.row, r.start, r.end), segment_median(x, r.row, r.start, r.end), equal_nan=True)
    v64 = RNG.standard_normal((5, 300))
    n64 = np.array([0, 1, 2, 77, 300])
    s64 = np.sort(np.where(np.arange(300)[None] < n64[:, None], v64, np.inf), axis=1)
    want = np.array([np.median(v64[i, :n64[i]]) if n64[i] else np.nan for i in range(5)])
    assert np.array_equal(ragged.ragged_median(s64, n64), want, equal_nan=True)


def test_histogram_bins_equal_numpy_histogram():
    v = (RNG.standard_normal((4, 3000)) * 1000).astype(np.float32)
    lims = [max(round(float(np.percentile(np.abs(r), 99)), 1) * 1.3, 1.0) for r in v]
    edges = np.stack([np.linspace(-lim, lim, 82, dtype=np.float32) for lim in lims])
    X = np.where(np.abs(v) <= np.float32(lims)[:, None], v, np.float32(np.inf))
    first, last = (-np.array(lims)).astype(np.float32), np.array(lims, dtype=np.float32)
    idx = ragged.histogram_bins(X, first, last, edges, 81, denom=np.array(lims) * 2)
    want = np.stack([np.histogram(r[np.abs(r) <= lim], bins=81, range=(-lim, lim))[0] for r, lim in zip(v, lims)])
    assert np.array_equal(ragged.bincount_rows(idx, 81), want)
    # autodetected range, float32 index arithmetic (the chirp-slope histogram)
    w = (RNG.standard_normal((5, 500)) * 1e6 + 3e6).astype(np.float32)
    lo, hi = w.min(axis=1), w.max(axis=1)
    e = np.stack([np.histogram_bin_edges(r, bins=48) for r in w])
    idx = ragged.histogram_bins(w, lo, hi, e, 48, denom=hi - lo, f32_index=True)
    assert np.array_equal(ragged.bincount_rows(idx, 48), np.stack([np.histogram(r, bins=48)[0] for r in w]))
    for size in (3, 5):
        assert np.array_equal(ragged.uniform_reflect(want, size),
                              np.stack([ndimage.uniform_filter1d(r.astype(np.float32), size) for r in want]))


def test_segmented_searchsorted_equals_numpy():
    vals = np.sort(RNG.random(50))
    off, cnt = np.array([0, 10, 10, 30]), np.array([10, 0, 20, 20])
    for i in range(4):
        vals[off[i]: off[i] + cnt[i]].sort()
    q, qs = RNG.random(40), RNG.integers(0, 4, 40)
    for side in ("left", "right"):
        want = [np.searchsorted(vals[off[s]: off[s] + cnt[s]], v, side) for v, s in zip(q, qs)]
        assert np.array_equal(ragged.segmented_searchsorted(vals, off, cnt, q, qs, side), want)


# ------------------------------------------------------------------------------------------------ burst scales
R = ref("bursts")
ROWS, NAMES, FS = S.burst_rows(21)
PSETS = js(R["psets"])


@pytest.mark.parametrize("tag,nl", [("n1", 1.0), ("n0", 0.0)])
def test_burst_scales_equal_legacy(tag, nl):
    """All five parameter sets in one call (shared smoothing and run stages) give the frozen legacy bursts."""
    out = burst_scales.detect_burst_scales(ROWS, FS, nl, PSETS, t_offset=0.0125, masks=tuple(PSETS))
    assert out.stats["run_stages"] < len(PSETS)                # packet and frame share their run stage
    for pname in PSETS:
        if tag == "n0" and pname not in ("coarse", "nopeak"):
            continue
        b = out[pname]
        for i, nm in enumerate(NAMES):
            key = f"{nm}__{pname}__{tag}"
            got = np.array(b.row(i)).reshape(-1, 4)
            assert np.array_equal(got, R[key + "__bursts"]), key
            assert float(b.duty[i]) == pytest.approx(float(R[key + "__duty"]), abs=1e-12)
            assert float(b.thr_db[i]) == pytest.approx(float(R[key + "__thr"]), abs=1e-9)


def test_burst_scales_duty_without_mask_and_flat_tables():
    a = burst_scales.detect_burst_scales(ROWS, FS, 1.0, PSETS, masks=tuple(PSETS))
    b = burst_scales.detect_burst_scales(ROWS, FS, 1.0, PSETS, masks=())
    for p in PSETS:
        assert np.array_equal(a[p].duty, b[p].duty)
        row, st, du, _, _ = a[p].flat
        for i in range(len(ROWS)):
            n = int(a[p].count[i])
            assert np.array_equal(st[row == i], a[p].start_s[i, :n]) and np.array_equal(du[row == i], a[p].dur_s[i, :n])


@pytest.mark.parametrize("w", [2, 3, 5, 8, 64, 200])
def test_smooth_nearest_is_ndimage(w):
    x = (RNG.standard_normal((3, 20001)) ** 2 * 1e6).astype(np.float32)
    assert np.array_equal(burst_scales.smooth_nearest(x, w), ndimage.uniform_filter1d(x, w, axis=1, mode="nearest"))


def test_timing_stats_legacy_ties_reproduce_all_frozen_dicts():
    exact = total = 0
    for pname in PSETS:
        for tag, nl in (("n1", 1.0), ("n0", 0.0)):
            if tag == "n0" and pname not in ("coarse", "nopeak"):
                continue
            b = bu.detect_bursts(ROWS, FS, nl, t_offset=0.0125, **PSETS[pname])
            ts = bu.timing_stats(b, max_lag=0.05 if pname == "fine" else 0.5, tie="legacy")
            for i, nm in enumerate(NAMES):
                total += 1
                exact += ts.row(i) == js(R[f"{nm}__{pname}__{tag}__timing"])
    assert exact == total == 49


# ------------------------------------------------------------------------------------------------ intervals
def test_bursts_in_equals_legacy():
    B, K = 6, 40
    st = np.sort(RNG.random((B, K)), axis=1)
    du = RNG.random((B, K)) * 0.02
    cnt = np.array([0, 5, 40, 17, 1, 40])
    ivs = []
    for b in range(B):
        a = np.sort(RNG.random(8))
        iv = L._region_intervals(type("T", (), {"regions": [type("R", (), {"t0": x, "dur": 0.01})() for x in a]})(), 0.002)
        ivs.append(iv)
    iv_row = np.concatenate([np.full(len(iv), b) for b, iv in enumerate(ivs)])
    lo = np.concatenate([iv[:, 0] for iv in ivs])
    hi = np.concatenate([iv[:, 1] for iv in ivs])
    keep = intervals.bursts_in(st, du, cnt, iv_row, lo, hi, B)
    for b in range(B):
        bl = [[st[b, k], du[b, k]] for k in range(cnt[b])]
        want = L._bursts_in(bl, ivs[b])
        got = [[st[b, k], du[b, k]] for k in range(K) if keep[b, k]]
        assert got == want
        rows = np.full(cnt[b], b)
        flat = intervals.bursts_in_flat(rows, st[b, :cnt[b]], du[b, :cnt[b]], iv_row, lo, hi, B)
        assert [[st[b, k], du[b, k]] for k in range(cnt[b]) if flat[k]] == want


# ------------------------------------------------------------------------------------------------ envelope / finst
def _bursty_fsk(seed: int, fs=1e6, n=400_000, rs=9600.0, dev=4e3, snr_db=15.0):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, int(n / fs * rs) + 2)
    f = np.repeat(np.where(bits > 0, dev, -dev), int(fs / rs) + 1)[:n]
    y = np.exp(1j * 2 * np.pi * np.cumsum(f) / fs).astype(np.complex64)
    on = np.zeros(n, bool)
    for s0 in range(5000, n - 30000, 47000):
        on[s0: s0 + 21000] = True
    y = np.where(on, y, 0).astype(np.complex64)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * np.float32(10 ** (-snr_db / 20) / math.sqrt(2))
    return (y + noise).astype(np.complex64), on


def test_envelope_periods_equal_legacy():
    y, on = _bursty_fsk(1)
    p = (np.abs(y) ** 2).astype(np.float32)
    want = L.envelope_periods(on, 1e6, p)
    per, h, n = envelope.envelope_periods(on[None], 1e6, p[None])
    got = [[round(float(per[0, k]), 7), round(float(h[0, k]), 3)] for k in range(int(n[0]))]
    assert got == want and len(want) >= 2


def test_envelope_stats_and_moments_match_legacy():
    y, on = _bursty_fsk(2)
    a, p = np.abs(y).astype(np.float32), (np.abs(y) ** 2).astype(np.float32)
    n0 = float(np.median(p[~on]))
    want = L.envelope_stats(y, 1e6, on, n0)
    st = envelope.envelope_stats(a[None], p[None], on[None], np.array([n0]))
    assert int(st["n"][0]) == want["n_bursts_stats"]
    assert round(float(st["cv"][0]), 4) == pytest.approx(want["env_cv_tight"], abs=1.1e-4)
    assert round(float(st["papr_db"][0]), 2) == pytest.approx(want["papr_burst_db"], abs=0.011)
    assert round(float(10 * math.log10(st["rho_median"][0])), 1) == want["snr_tight_db"]
    mf = L.modulation_features(y, 1e6, 12.5e3, on, n0 / 1e6)
    mm = envelope.modulation_moments(a[None], p[None], on[None])
    assert round(float(mm["env_cv"][0]), 4) == pytest.approx(mf["env_cv"], abs=1.1e-4)
    assert round(float(mm["papr_db"][0]), 2) == pytest.approx(mf["papr_db"], abs=0.011)


def test_gap_depth_and_on_cv_equal_legacy():
    env = ROWS[S.burst_rows(21)[1].index("pairs")] if "pairs" in NAMES else ROWS[0]
    fb, _, _, _ = L.detect_bursts(env, FS, 1.0, 0.1e-6, 0.2e-6, 0.2e-6, 0.0, min_margin_db=8.0, min_len_samples=2, peak_margin_db=11.0)
    want = L._gap_depth(env, FS, fb, 0.0, noise_lin=1.0)
    st = np.array([[b[0] for b in fb]])
    du = np.array([[b[1] for b in fb]])
    d, ab, nd, na = envelope.gap_depth(env[None], FS, st, du, np.array([len(fb)]), np.array([0.0]), np.array([1.0]))
    assert (round(float(d[0]), 1), round(float(ab[0]), 1)) == want
    cv, n = envelope.on_cv(env[None], FS, st, du, np.array([len(fb)]), np.array([0.0]))
    assert round(float(cv[0]), 3) == L._on_cv(env, FS, fb, 0.0)


def test_finst_features_match_legacy():
    y, on = _bursty_fsk(3)
    want = L.finst_features(y, 1e6, 12.5e3, on)
    fx = finst.finst_features(y[None], 1e6, np.array([12.5e3]), on[None])
    assert bool(fx["measured"][0]) and want["measured"]
    for k, w in (("dev_std", "dev_std_hz"), ("p90", "dev_p90_hz"), ("p99", "dev_p99_hz")):
        assert round(float(fx[k][0]), 1) == pytest.approx(want[w], rel=1e-5, abs=0.11), k
    edges, pk = finst.level_histogram(fx["fsm"], fx["inrun"], [max(want["dev_p99_hz"] * 1.3, 1.0)])
    lv = finst.levels_row(edges[0], pk[0])
    assert lv["n_levels"] == want["n_levels"]
    if "dev_levels_hz" in want:
        assert lv["dev_levels_hz"] == pytest.approx(want["dev_levels_hz"], rel=1e-4)
    lines = [[float(fx["lines"].freq[0, k]), float(np.round(fx["lines"].snr_db[0, k], 1))] for k in range(int(fx["lines"].count[0]))]
    assert lines == want.get("finst_lines", [])
    if "chirp_rate_hz_s" in want:
        assert float(fx["chirp_rate"][0]) == pytest.approx(want["chirp_rate_hz_s"], rel=1e-3)
        assert round(float(fx["chirp_consistency"][0]), 3) == want["chirp_consistency"]


# ------------------------------------------------------------------------------------------------ GPU
@pytest.mark.gpu
def test_gpu_pieces_equal_numpy(cp):
    x, m = _ragged_data()
    X, M = cp.asarray(x), cp.asarray(m)
    for q in (10, 50, 99.5, 99.9):
        s, n = ragged.sort_masked(x, m)
        assert np.array_equal(_host(ragged.top_percentiles(X, M, (q,))[0]), ragged.ragged_percentile(s, n, q), equal_nan=True)
    r, rg = runs(m), runs(M)
    assert np.array_equal(_host(ragged.segment_median_fast(X, rg.row, rg.start, rg.end)), segment_median(x, r.row, r.start, r.end), equal_nan=True)
    big = (RNG.standard_normal((4, 300000)) ** 2).astype(np.float32)
    mb = RNG.random(big.shape) < 0.999
    rb, rgb = runs(mb), runs(cp.asarray(mb))
    assert np.array_equal(_host(ragged.segment_median_fast(cp.asarray(big), rgb.row, rgb.start, rgb.end)),
                          segment_median(big, rb.row, rb.start, rb.end), equal_nan=True)


@pytest.mark.gpu
def test_gpu_peaks_and_greedy_equal_numpy(cp):
    x = RNG.integers(0, 6, (9, 3000)).astype(np.float64)          # many ties and plateaus
    for d in (2, 4, 7):
        a = peaks.find_peaks(x, height=2.0, distance=d)
        b = _host(peaks.find_peaks(cp.asarray(x), height=2.0, distance=d))
        assert np.array_equal(a, b)
    a, pa = peaks.find_peaks(x, prominence=1.5, return_prominence=True)
    b, pb = peaks.find_peaks(cp.asarray(x), prominence=1.5, return_prominence=True)
    assert np.array_equal(a, _host(b)) and np.array_equal(pa, _host(pb), equal_nan=True)
    valid = RNG.random(x.shape) < 0.3
    coord = np.cumsum(RNG.random(x.shape), axis=1)
    for tie in ("first", "last"):
        ia, na = peaks.select_greedy(x, valid, 6, coord=coord, sep=2.5, tie=tie)
        ib, nb = peaks.select_greedy(cp.asarray(x), cp.asarray(valid), 6, coord=cp.asarray(coord), sep=2.5, tie=tie)
        assert np.array_equal(ia, _host(ib)) and np.array_equal(na, _host(nb))
    from nacw.core.dsp.spectral import baseline
    P = (RNG.standard_normal((5, 7777)) * 3 - 40).astype(np.float32)
    assert np.array_equal(baseline(P, 25), _host(baseline(cp.asarray(P), 25)))


@pytest.mark.gpu
def test_gpu_burst_scales_and_finst_match_numpy(cp):
    out = burst_scales.detect_burst_scales(cp.asarray(ROWS), FS, 1.0, PSETS, t_offset=0.0125)
    for pname in PSETS:
        for i, nm in enumerate(NAMES):
            assert np.array_equal(np.array(out[pname].row(i)).reshape(-1, 4), R[f"{nm}__{pname}__n1__bursts"]), (pname, nm)
    y, on = _bursty_fsk(4)
    a = finst.finst_features(y[None], 1e6, np.array([12.5e3]), on[None])
    b = finst.finst_features(cp.asarray(y[None]), 1e6, cp.asarray(np.array([12.5e3])), cp.asarray(on[None]))
    for k in ("dev_std", "p90", "p99", "chirp_rate"):
        assert float(_host(b[k])[0]) == pytest.approx(float(a[k][0]), rel=1e-4, nan_ok=True), k
    assert int(_host(b["lines"].count)[0]) == int(a["lines"].count[0])
