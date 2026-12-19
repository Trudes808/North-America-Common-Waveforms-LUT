"""bursts.py against the frozen legacy detect_bursts / timing_stats / find_bursts outputs; batch == rows; CuPy == NumPy."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import _signals as S
from _helpers import check_input, js, ref
from nacw.core.dsp import bursts as bu

R = ref("bursts")
ROWS, NAMES, FS = S.burst_rows(21)
PSETS = js(R["psets"])
CASES = [(p, tag, nl) for p in PSETS for tag, nl in (("n1", 1.0), ("n0", 0.0)) if tag == "n1" or p in ("coarse", "nopeak")]
T_OFF = 0.0125


def test_inputs_are_the_frozen_ones():
    for i, r in enumerate(ROWS):
        check_input(r, R["fp"][i])


def _mask(runs, n):
    m = np.zeros(n, dtype=bool)
    for a, b in runs:
        m[a:b] = True
    return m


@pytest.mark.parametrize("pname,tag,nl", CASES, ids=[f"{p}-{t}" for p, t, _ in CASES])
def test_detect_bursts_equals_legacy(pname, tag, nl):
    """Whole batch (all seven signals as rows) against the legacy single-track lists: same count, same rounded
    starts and durations (so within one sample), same 0.1 dB levels, duty, threshold and burst mask."""
    b = bu.detect_bursts(ROWS, FS, nl, t_offset=T_OFF, **PSETS[pname])
    for i, nm in enumerate(NAMES):
        key = f"{nm}__{pname}__{tag}"
        want = R[key + "__bursts"]
        got = np.array(b.row(i)).reshape(-1, 4)
        assert got.shape == want.shape, key
        if len(want):
            assert np.all(np.abs(got[:, :2] - want[:, :2]) * FS <= 1.0 + 1e-6), key       # within one sample
            assert np.array_equal(got[:, :2], want[:, :2]), key                            # in fact identical
            assert np.array_equal(got[:, 2:], want[:, 2:]), key
        assert float(b.duty[i]) == pytest.approx(float(R[key + "__duty"]), abs=1e-12)
        assert float(b.thr_db[i]) == pytest.approx(float(R[key + "__thr"]), abs=1e-9)
        assert np.array_equal(b.on[i], _mask(R[key + "__mask_runs"], ROWS.shape[1])), key


def test_reference_covers_the_required_cases():
    """No bursts, one continuous emission, 0.5 us pulses, and merged gaps are all in the frozen set."""
    assert len(R["noise__coarse__n1__bursts"]) == 0
    c = R["continuous__coarse__n1__bursts"]
    assert len(c) == 1 and c[0, 1] == pytest.approx(ROWS.shape[1] / FS, abs=1e-7)
    p = R["pulses__fine__n1__bursts"]
    assert len(p) > 900 and np.median(p[:, 1]) == pytest.approx(0.5e-6, abs=1e-7)
    # packets have 3 us dips: the fine scale splits them, the coarse scale (6 us merge gap) does not
    assert len(R["packets__fine__n1__bursts"]) > len(R["packets__coarse__n1__bursts"])


def test_batch_equals_single_rows_and_chunks():
    kw = PSETS["coarse"]
    nl = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])            # given and percentile noise in one batch
    toff = np.linspace(0, 1, 7)
    b = bu.detect_bursts(ROWS, FS, nl, t_offset=toff, **kw)
    bc = bu.detect_bursts(ROWS, FS, nl, t_offset=toff, max_samples=ROWS.shape[1] * 2, **kw)   # 2-row chunks
    for i in range(len(ROWS)):
        s = bu.detect_bursts(ROWS[i], FS, float(nl[i]), t_offset=float(toff[i]), **kw)
        assert s.row(0) if s.start_s.ndim == 2 else True
        single = bu.detect_bursts(ROWS[i:i + 1], FS, float(nl[i]), t_offset=float(toff[i]), **kw)
        assert b.row(i) == single.row(0) == bc.row(i)
        assert np.array_equal(b.on[i], single.on[0])
    # 1-D input keeps 1-D shapes
    one = bu.detect_bursts(ROWS[2], FS, 1.0, **kw)
    assert one.count.shape == () and one.on.shape == ROWS[2].shape


def test_leading_batch_axes_and_fixed_k():
    kw = PSETS["fine"]
    b2 = bu.detect_bursts(ROWS[:6].reshape(2, 3, -1), FS, 1.0, **kw)
    b1 = bu.detect_bursts(ROWS[:6], FS, 1.0, **kw)
    assert b2.count.shape == (2, 3) and np.array_equal(b2.count.reshape(-1), b1.count)
    assert np.array_equal(b2.a.reshape(6, -1), b1.a)
    bk = bu.detect_bursts(ROWS, FS, 1.0, max_bursts=10, **kw)
    assert bk.a.shape == (7, 10) and int(bk.count.max()) == 10
    assert np.array_equal(bk.a[2], b1.a[2, :10])


def _hist(values, lo, hi, per_decade=60):
    v = values[(values > lo) & (values < hi)]
    edges = np.logspace(np.log10(lo), np.log10(hi), int(per_decade * np.log10(hi / lo)) + 1)
    return v, edges, np.histogram(v, bins=edges)[0]


def _valid_greedy(peaks, values, lo, hi, n_ref, min_count=3, min_share=0.03, max_peaks=6):
    """True when `peaks` is what the legacy `_log_hist_peaks` loop returns for SOME order among bins of equal
    count (the legacy order there is NumPy's unspecified argsort order)."""
    v, edges, h = _hist(np.asarray(values, dtype=np.float64), lo, hi)
    if len(v) < min_count:
        return peaks == []
    need = max(min_count, int(min_share * n_ref))
    avail = h >= need
    for pk in peaks:
        if not avail.any() or pk["count"] != h[avail].max():
            return False
        hit = None
        for i in np.flatnonzero(avail & (h == pk["count"])):
            sel = (v >= edges[max(i - 1, 0)]) & (v < edges[min(i + 2, len(edges) - 1)])
            val = float(np.median(v[sel])) if np.any(sel) else float(edges[i])
            if val == pk["value"]:
                hit = i
                break
        if hit is None or abs(pk["share"] - round(pk["count"] / max(n_ref, 1), 3)) > 1e-9:
            return False
        avail[max(hit - 2, 0): hit + 3] = False
    return len(peaks) == max_peaks or not avail.any()


def _timing_inputs(bl):
    """The legacy timing_stats intermediate value arrays, from a legacy burst list."""
    b = np.asarray(bl, dtype=np.float64).reshape(-1, 4)
    st, du = b[:, 0], b[:, 1]
    n = len(st)
    d1 = st[1:] - st[:-1]
    multi = np.concatenate([st[k:] - st[:-k] for k in range(1, min(30, n))]) if n >= 2 else np.zeros(0)
    gaps = st[1:] - (st + du)[:-1]
    return st, du, d1, multi, gaps[gaps > 0]


def _classes(du):
    order = np.argsort(du, kind="stable")
    cls = np.zeros(len(du), dtype=int)
    c0, ref_ = 0, du[order[0]]
    for i in order:
        if du[i] > 1.3 * ref_:
            c0 += 1
            ref_ = du[i]
        cls[i] = c0
    return cls


def _check_timing(d, bl, max_lag):
    """Every histogram-peak list of a timing dict `d` is a valid legacy outcome for the burst list `bl`."""
    st, du, d1, multi, gaps = _timing_inputs(bl)
    n = len(st)
    if n < 3:
        return True
    ok = _valid_greedy(d["pri"], d1, 2e-7, max_lag, n)
    ok &= _valid_greedy(d["pri_multi"], multi, 2e-7, max_lag, len(multi), min_share=0.02)
    ok &= _valid_greedy(d["gap"], gaps, 2e-7, max_lag, n)
    cls = _classes(du)
    per_class = {}
    for c in np.unique(cls):
        s_c = st[cls == c]
        if len(s_c) >= 4:
            per_class[(float(np.median(du[cls == c])), len(s_c))] = np.concatenate([s_c[k:] - s_c[:-k] for k in range(1, min(8, len(s_c)))])
    counts = [p["count"] for p in d["pri_by_dur"]]
    ok &= counts == sorted(counts, reverse=True)
    for key, dd in per_class.items():
        mine = [{k: p[k] for k in ("value", "count", "share")} for p in d["pri_by_dur"] if (p["dur"], p["n"]) == key]
        if len(d["pri_by_dur"]) < 8:          # nothing truncated: the class's peaks must be a complete greedy outcome
            ok &= _valid_greedy(mine, dd, 1e-4, max_lag, key[1], min_share=0.3, max_peaks=2)
    return bool(ok)


@pytest.mark.parametrize("pname,tag,nl", CASES, ids=[f"{p}-{t}" for p, t, _ in CASES])
def test_timing_stats_equals_legacy(pname, tag, nl):
    """Equal to the legacy dict, or (where bins tie in count) a different but equally valid outcome of the legacy
    greedy peak picking over the identical histogram; both versions are checked for validity."""
    max_lag = 0.05 if pname == "fine" else 0.5
    b = bu.detect_bursts(ROWS, FS, nl, t_offset=T_OFF, **PSETS[pname])
    ts = bu.timing_stats(b, max_lag=max_lag)
    for i, nm in enumerate(NAMES):
        key = f"{nm}__{pname}__{tag}"
        want = js(R[key + "__timing"])
        got = ts.row(i)
        if got == want:
            continue
        assert {k: v for k, v in got.items() if not isinstance(v, list)} == {k: v for k, v in want.items() if not isinstance(v, list)}
        bl = R[key + "__bursts"]
        assert _check_timing(want, bl, max_lag), (key, "legacy output not reproducible by the checker")
        assert _check_timing(got, bl, max_lag), (key, got)


def test_timing_stats_exact_count():
    """The documented deviation is small: at least 36 of the 49 legacy timing dicts are reproduced exactly."""
    exact = 0
    for pname, tag, nl in CASES:
        b = bu.detect_bursts(ROWS, FS, nl, t_offset=T_OFF, **PSETS[pname])
        ts = bu.timing_stats(b, max_lag=0.05 if pname == "fine" else 0.5)
        exact += sum(ts.row(i) == js(R[f"{nm}__{pname}__{tag}__timing"]) for i, nm in enumerate(NAMES))
    assert exact >= 36


def test_timing_stats_batch_equals_rows():
    b = bu.detect_bursts(ROWS, FS, 1.0, **PSETS["coarse"])
    ts = bu.timing_stats(b)
    for i in range(len(ROWS)):
        one = bu.detect_bursts(ROWS[i:i + 1], FS, 1.0, **PSETS["coarse"])
        assert bu.timing_stats(one).row(0) == ts.row(i)


def _fb_input(k):
    if k.startswith("rows_"):
        return np.sqrt(ROWS[NAMES.index(k[5:])]).astype(np.float32), FS
    if k.startswith("fsk"):
        y, fs, _ = S.fsk_burst_train(31)
        return y, fs
    if k == "tones":
        return S.tones_in_noise(11)
    return S.ofdm_signal(41, gap_every=4)


@pytest.mark.parametrize("k", js(R["fb_names"]))
def test_find_segments_equals_legacy_find_bursts(k):
    y, fs = _fb_input(k)
    check_input(y, R[f"fb__{k}__fp"])
    a, e, c = bu.find_segments(y, fs, **js(R[f"fb__{k}__kw"]))
    got = np.stack([a[: int(c)], e[: int(c)]], axis=1)
    assert np.array_equal(got, R[f"fb__{k}__segs"])


def test_find_segments_batch():
    env = np.sqrt(ROWS).astype(np.float32)
    a, e, c = bu.find_segments(env, FS, 1e-6, 2e-6, gap_s=5e-6)
    for i in range(len(ROWS)):
        ai, ei, ci = bu.find_segments(env[i], FS, 1e-6, 2e-6, gap_s=5e-6)
        assert int(c[i]) == int(ci) and np.array_equal(a[i, : int(ci)], ai[: int(ci)]) and np.array_equal(e[i, : int(ci)], ei[: int(ci)])
    assert int(c[NAMES.index("noise")]) == 1 and int(e[NAMES.index("noise"), 0]) == ROWS.shape[1]       # whole-record fallback


@pytest.mark.gpu
@pytest.mark.parametrize("pname", ["fine", "coarse", "packet", "frame"])
def test_bursts_gpu_equal_numpy(cp, pname):
    kw = PSETS[pname]
    nl = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    b = bu.detect_bursts(ROWS, FS, nl, t_offset=T_OFF, **kw)
    g = bu.detect_bursts(cp.asarray(ROWS), FS, cp.asarray(nl), t_offset=T_OFF, **kw)
    assert np.array_equal(cp.asnumpy(g.a), b.a) and np.array_equal(cp.asnumpy(g.b), b.b)
    assert np.array_equal(cp.asnumpy(g.on), b.on) and np.array_equal(cp.asnumpy(g.count), b.count)
    assert np.nanmax(np.abs(cp.asnumpy(g.mean_db) - b.mean_db)) < 1e-5
    assert np.max(np.abs(cp.asnumpy(g.thr_db) - b.thr_db)) < 1e-5            # float32 log10 / pow ulps
    ts, tg = bu.timing_stats(b), bu.timing_stats(g)
    for i in range(len(ROWS)):
        assert ts.row(i) == tg.row(i)
    env = np.sqrt(ROWS).astype(np.float32)
    for x, y in zip(bu.find_segments(env, FS, 1e-6, 2e-6, gap_s=5e-6), bu.find_segments(cp.asarray(env), FS, 1e-6, 2e-6, gap_s=5e-6)):
        assert np.array_equal(x, cp.asnumpy(y))
