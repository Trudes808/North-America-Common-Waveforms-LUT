"""Phase 8S, item 2: a row of a batched call gives the result of calling on that row alone.

The criterion. Structural results (verified, event / symbol / burst counts, bit positions, agreement counts) equal
exactly; floating-point results within 1e-6 (log10 Pfa absolute) or the stated relative bound. A batch is not
bit-equal to single rows on either backend even when the algorithm is row-local: SciPy's pocketfft computes several
real transforms at once in SIMD lanes with other rounding than one transform alone (aarch64, SciPy 1.18), and cuFFT's
batched r2c plans round differently from single ones at some lengths (61 191; measured in phase 8S). What the
criterion catches is a row's result depending on the batch: the shortest row's symbol count (HD Radio, 120 -> 119
symbols, log10 Pfa moved by 2.1), the largest start setting the grid (NR), a pooled noise floor (LTE uplink), the
call's longest burst setting the drift's block count (SAME, a bit count moved by one, 1.1e-3 in log10 Pfa).

Entry points (tools/audit_gpu_stages.BATCH, the adapters the audit measured) whose fix needs a file this package does
not own are marked xfail(strict=True) with the package that owns the fix: the mark must be removed when it lands.
The shared-layer pieces those fixes need are tested here directly (same.search(rows_per_group=),
nrsc5.ofdm_symbols(per_row=True) + sync_scores(n_sym=), afsk_demod(groups=))."""
from __future__ import annotations

import numpy as np
import pytest

import tools.audit_gpu_stages as A

BACKENDS = [pytest.param("numpy", id="numpy"), pytest.param("cupy", id="cupy", marks=pytest.mark.gpu)]
TOL_LOG10 = 1e-6


def _on(X, backend):
    if backend == "cupy":
        import cupy as cp
        return cp.asarray(X)
    return X


def _to(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _same_row(a: dict, b: dict) -> list[str]:
    diffs = []
    for k in sorted(set(a) | set(b)):
        if k.startswith("_"):
            continue
        u, v = a.get(k), b.get(k)
        if k == "log10_pfa" and isinstance(u, float) and isinstance(v, float):
            if abs(u - v) > TOL_LOG10:
                diffs.append(f"{k} {u} != {v}")
        elif u != v:
            diffs.append(f"{k} {u} != {v}")
    return diffs


ENTRY = [
    ("atsc_tv", 8, None),
    ("noaa_weather_radio", 8, None),
    ("wifi_ofdm_80211ag", 8, None),
    ("eas_same_afsk", 32, "F3: eas_same_afsk.search must call same.search(fe.audio, fe.fs_audio, rows_per_group=<host rows per "
                          "emission>) (and noaa_weather_radio's same.search likewise); the shared layer is ready (test below)"),
    ("hd_radio_fm", 8, "F3: hd_radio_fm.search must take ofdm_symbols(..., per_row=True) and sync_scores(Y, SHIFTS, n_sym=n_rows), "
                       "report each row's own n_sym, use Y[b, :n_rows[b]] and st.n[b] in _set_best / _search_row"),
    ("nr_fr1_dl", 8, "F2: core/nr/ssb.nr_grid sets every row's symbol count from the largest timing start "
                     "(int(to_host(st).max()), ssb.py:228): count per row and mask, as nrsc5.ofdm_symbols(per_row=True)"),
    ("lte_ul", 8, "F2: core/lte: front_end pools the noise floor over all rows (uplink_rx.py:406-409), _rayleigh keys its "
                  "magnitudes by chunk start and row count (uplink_rx.py:135, 562), pusch_transmissions passes "
                  "max_segments * E (uplink.py:507): per-row floor, row-keyed magnitudes, per-row segment cap"),
]


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("wid,B,owner", [pytest.param(w, b, o, id=w) for w, b, o in ENTRY])
def test_entry_point_rows_equal_rows_alone(wid, B, owner, backend, request):
    if owner:
        request.applymarker(pytest.mark.xfail(strict=True, reason=owner))
    fn, how, _ = A.BATCH[wid]
    X, fs, fc, _ = A.batch_rows(wid, B, "3", how)
    Xb = _on(X, backend)
    batch = fn(Xb, fs, fc)
    diffs = []
    for b in range(B):
        one = fn(Xb[b:b + 1], fs, fc)[0]
        d = _same_row(batch[b], one)
        if d:
            diffs.append(f"row {b}: " + "; ".join(d))
    assert not diffs, "\n".join(diffs)


# ------------------------------------------------------------------------------------------------ the shared layer
@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
def test_same_search_rows_per_group_equals_each_emission_alone(backend):
    """32 EAS test emissions in one same.search with rows_per_group: every emission's bursts as in its own call (at
    B = 32 without it one emission's bit count moves by one: the drift's block count came from the batch's longest
    burst)."""
    from nacw.core.dsp import same
    from nacw.stage2_verify.waveforms import eas_same_afsk as s2
    E = 32
    X, fs, _, _ = A.batch_rows("eas_same_afsk", E, "3", "verifier")
    Xb = _on(X, backend)
    fe = s2.front_end(Xb, fs, "narrow")
    H = int(fe.audio.shape[0]) // E
    ss = same.search(fe.audio, fe.fs_audio, rows_per_group=H)
    for e in range(E):
        fe1 = s2.front_end(Xb[e:e + 1], fs, "narrow")
        s1 = same.search(fe1.audio, fe1.fs_audio)
        sel = np.flatnonzero(ss.bursts.row // H == e)
        assert np.array_equal(ss.bursts.start[sel], s1.bursts.start)
        for f in ("count_host", "kind", "pos", "n_err"):
            assert np.array_equal(getattr(ss, f)[sel], getattr(s1, f)), (e, f)
        np.testing.assert_allclose(ss.baud[sel], s1.baud, rtol=1e-9)
        np.testing.assert_allclose(ss.eye[sel], s1.eye, rtol=1e-5)
        soft, soft1 = _to(ss.soft)[sel], _to(s1.soft)
        np.testing.assert_allclose(soft[:, : soft1.shape[1]], soft1, atol=1e-5)
        assert not np.any(soft[:, soft1.shape[1]:])


@pytest.mark.parametrize("backend", BACKENDS)
def test_afsk_groups_bit_equal_to_each_group_alone(backend):
    """afsk_demod(groups=): rows of a group demodulated exactly as the group alone, at its own width (synthetic AFSK
    bursts, every float compared bit for bit: the inputs are the same arrays, so the libraries' batching is not
    involved)."""
    from nacw.core.dsp import afsk, same
    rng = np.random.default_rng(12)
    fs = 12000.0
    lens = np.array([11316, 11301, 10803, 12691, 7000, 12000])
    g = np.array([0, 0, 0, 1, 2, 2])
    x = np.zeros((lens.size, lens.max()), np.float32)
    for i, L in enumerate(lens):
        t = np.arange(L) / fs
        bits = rng.integers(0, 2, int(L * same.BAUD / fs) + 2)
        f = np.where(bits[(t * same.BAUD).astype(int)] == 1, same.MARK_HZ, same.SPACE_HZ)
        x[i, :L] = np.cos(2 * np.pi * np.cumsum(f) / fs) + 0.3 * rng.standard_normal(L)
    a = afsk.afsk_demod(_on(x, backend), fs, same.MARK_HZ, same.SPACE_HZ, same.BAUD, n_valid=_on(lens, backend),
                        balance=True, groups=_on(g, backend))
    for k in np.unique(g):
        r = np.flatnonzero(g == k)
        w = int(lens[r].max())
        a1 = afsk.afsk_demod(_on(np.ascontiguousarray(x[r, :w]), backend), fs, same.MARK_HZ, same.SPACE_HZ, same.BAUD,
                             n_valid=_on(lens[r], backend), balance=True)
        nb = _to(a1.soft).shape[1]
        for f in ("count", "phase", "sps", "baud", "eye"):
            assert np.array_equal(_to(getattr(a, f))[r], _to(getattr(a1, f))), (k, f)
        assert np.array_equal(_to(a.soft)[r][:, :nb], _to(a1.soft))
        assert not np.any(_to(a.soft)[r][:, nb:])


def test_afsk_default_unchanged_on_the_host():
    """groups=None is today's computation: equal to a group id shared by every row, and to the width of the call."""
    from nacw.core.dsp import afsk, same
    rng = np.random.default_rng(13)
    x = rng.standard_normal((3, 9000)).astype(np.float32)
    nv = np.array([9000, 8000, 6500])
    a = afsk.afsk_demod(x, 12000.0, same.MARK_HZ, same.SPACE_HZ, same.BAUD, n_valid=nv, balance=True)
    b = afsk.afsk_demod(x, 12000.0, same.MARK_HZ, same.SPACE_HZ, same.BAUD, n_valid=nv, balance=True,
                        groups=np.zeros(3, np.int64))
    for u, v in zip(a, b):
        assert np.array_equal(u, v, equal_nan=True)


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
def test_nrsc5_per_row_symbols_and_scores_equal_each_row_alone(backend):
    """HD Radio's shared layer: ofdm_symbols(per_row=True) keeps every row's own symbol count (two of these 8 rows
    have 120 symbols; the default gives every row the shortest row's 119) and sync_scores(n_sym=) scores each row on
    its own symbols: agreements and check counts equal the row alone exactly, theta to rounding."""
    from nacw.core.dsp import nrsc5 as N
    from nacw.stage2_verify.waveforms import hd_radio_fm as s2
    X, fs, _, _ = A.batch_rows("hd_radio_fm", 8, "3", "verifier")
    Xb = _on(X, backend)
    fe = s2.front_end(Xb, fs)
    tm = N.cp_timing(fe.z, fe.n_valid)
    Y, nr = N.ofdm_symbols(fe.z, tm.t0, tm.cfo_hz, n_valid=fe.n_valid, per_row=True)
    st = N.sync_scores(Y, s2.SHIFTS, n_sym=nr)
    assert len(set(nr.tolist())) > 1                       # the case that moved: rows of different lengths
    for b in range(8):
        fe1 = s2.front_end(Xb[b:b + 1], fs)
        tm1 = N.cp_timing(fe1.z, fe1.n_valid)
        Y1 = N.ofdm_symbols(fe1.z, tm1.t0, tm1.cfo_hz, n_valid=fe1.n_valid)
        st1 = N.sync_scores(Y1, s2.SHIFTS)
        assert int(Y1.shape[1]) == int(nr[b])
        y1, yb = _to(Y1)[0], _to(Y)[b]
        np.testing.assert_allclose(yb[: nr[b]], y1, rtol=0, atol=1e-4 * float(np.abs(y1).max()))
        assert not np.any(yb[nr[b]:])
        assert np.array_equal(st.agree[b], st1.agree[0]) and np.array_equal(st.n[b], st1.n)
        np.testing.assert_allclose(st.theta[b], st1.theta[0], atol=1e-5)


def test_nrsc5_default_unchanged():
    """Without per_row / n_sym the grids and scores are today's (shortest row's count, (32, 3) check counts)."""
    from nacw.core.dsp import nrsc5 as N
    rng = np.random.default_rng(14)
    z = (rng.standard_normal((3, 60000)) + 1j * rng.standard_normal((3, 60000))).astype(np.complex64)
    t0 = np.array([5, 900, 2100])
    Y = N.ofdm_symbols(z, t0, np.zeros(3), n_valid=59000)
    assert Y.shape[1] == int(np.min((59000 - t0) // N.NSYM))
    Yp, nr = N.ofdm_symbols(z, t0, np.zeros(3), n_valid=59000, per_row=True)
    assert np.array_equal(nr, (59000 - t0) // N.NSYM)
    # equal to rounding: pocketfft groups the (row, symbol) transforms into SIMD lanes by the array's shape
    np.testing.assert_allclose(Yp[:, : Y.shape[1]], Y, rtol=0, atol=1e-4 * float(np.abs(Y).max()))
    st = N.sync_scores(Y, np.array([0, 1]))
    assert st.n.shape == (N.BLKSZ, 3) and st.n_sym == Y.shape[1]


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.xfail(strict=True, reason="F4: ppdu.front_end returns n_phy (the N of the OFDM bound's term A), n_tested and "
                                       "n_candidates as batch totals (host ints); they must be counted per row (E,)")
def test_wifi_front_end_counts_per_row(backend):
    from nacw.core.wifi import ppdu
    X, fs, _, _ = A.batch_rows("wifi_ofdm_80211ag", 4, "3", "verifier")
    Xb = _on(X, backend)
    fe = ppdu.front_end(Xb, fs)
    per_row = getattr(fe, "n_phy_rows", None)
    assert per_row is not None
    assert [int(v) for v in _to(per_row)] == [int(ppdu.front_end(Xb[b:b + 1], fs).n_phy) for b in range(4)]
