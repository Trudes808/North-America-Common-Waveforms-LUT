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
    ("eas_same_afsk", 32, None),         # phase 8F3: same.search(rows_per_group=) per emission (NOAA likewise)
    ("hd_radio_fm", 8, None),            # phase 8F3: search takes every row's own OFDM symbols (per_row=True, n_sym=)
    ("nr_fr1_dl", 8, None),               # phase 8F2: nr_grid / cp_cfo / pss_candidates count per row
    ("lte_ul", 8, None),                  # phase 8F2: pusch_transmissions searches every row as an emission of its own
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
def test_wifi_front_end_counts_per_row(backend):
    """Phase 8F4: ppdu.front_end counts per row (plateaus examined, synchronised, passing the L-LTF tests: the N of the
    OFDM bound's term A, PPDUs kept), and each row of a batch split off (Ppdus.split) is the row alone: its counts, its
    PPDUs and every per-PPDU field on the host (floats to 1e-6 relative)."""
    from nacw.core.wifi import ppdu
    from nacw.core.wifi.ppdu import _host_fields
    X, fs, _, _ = A.batch_rows("wifi_ofdm_80211ag", 4, "3", "verifier")
    Xb = _on(X, backend)
    fe = ppdu.front_end(Xb, fs)
    alone = [ppdu.front_end(Xb[b:b + 1], fs) for b in range(4)]
    assert [int(v) for v in fe.n_phy_rows] == [a.n_phy for a in alone]
    assert [int(v) for v in fe.n_tested_rows] == [a.n_tested for a in alone]
    assert [int(v) for v in fe.n_candidates_rows] == [a.n_candidates for a in alone]
    assert sum(a.n for a in alone) == fe.n and fe.n > 0
    for p, a in zip(fe.split(), alone):
        assert (p.n, p.n_candidates, p.n_tested, p.n_phy, p.n_positions) == (a.n, a.n_candidates, a.n_tested, a.n_phy, a.n_positions)
        for name, _ in _host_fields(a):
            u, v = (p.host(name), a.host(name)) if "." not in name else (p.hval(*name.split(".")), a.hval(*name.split(".")))
            if np.issubdtype(u.dtype, np.floating):
                np.testing.assert_allclose(u, v, rtol=1e-6, atol=1e-6, err_msg=name)
            else:
                assert np.array_equal(u, v), name


# ------------------------------------------------------------------------------------------------ phase 8F1: Bluetooth
BLUETOOTH = ("bluetooth_le", "ble_beacons_trackers", "bluetooth_le_data", "bluetooth_classic")


def _bt_cuts(wid: str, n: int = 6, seed: int = 81):
    """n test-transmitter cases of `wid` cut as its verifier cuts them, every third one noise in effect, rows of two
    lengths (full and 70 %), and the last row a copy of the first (one cut twice in a call): [(iq, fs, fc)]."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    sy, ver = registry.synth(wid), registry.verifier(wid)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n - 1):
        c = sy.case(rng, 20.0 if i % 3 != 2 else -30.0)
        y, fs, _ = SnippetSource(c.iq, c.fs, c.fc_hz).extract(c.fc_hz, ver.bandwidth_hz, ver.oversample)
        if i % 2:
            y = y[: int(0.7 * len(y))]
        out.append((y, fs, c.fc_hz))
    return out + [out[0]]


def _evs(evs):
    out = []
    for e in evs or []:
        st = {k: (v if not hasattr(v, "__dataclass_fields__") else {f: getattr(v, f) for f in v.__dataclass_fields__})
              for k, v in e.stats.items()}
        out.append((e.kind, round(e.t0, 9), round(e.t1, 9), round(e.f_lo, 3), round(e.f_hi, 3), e.log10_p, e.bits, e.group, st))
    return out


def _floats_close(a, b, path=""):
    """Structural equality with floats to 1e-6 relative (the AA / sync deviations are float32 means of the row's own
    symbols; the criterion of this file)."""
    if isinstance(a, float) and isinstance(b, float):
        assert abs(a - b) <= 1e-6 * max(1.0, abs(a)), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            _floats_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (u, v) in enumerate(zip(a, b)):
            _floats_close(u, v, f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("wid", BLUETOOTH)
def test_bluetooth_rows_equal_rows_alone(wid, backend):
    """Phase 8F1: a Bluetooth waveform's native verify_rows and demod_rows over rows of two lengths (one cut twice) give
    each row what verify_iq / demod_iq give on that row alone, on the same backend: verified, events (times, bands,
    terms, the hit / packet numbers they carry), the search sizes, measurements, the demodulator's checks, bits and
    fields; log10 Pfa to 1e-6. The rows of one call are batched per length, so a row's thresholds, symbol count and
    windows are its own."""
    from nacw.core import registry
    from nacw.core.types import StageRow
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    assert ver.rows_native and dem.rows_native
    cuts = _bt_cuts(wid)
    fs = cuts[0][1]
    X = [_on(y, backend) for y, _, _ in cuts]
    rows = [StageRow(em=None, fc=fc, n_valid=len(y)) for y, _, fc in cuts]
    got = ver.verify_rows(X, fs, rows)
    alone = [ver.verify_iq(x, fs, fc) for x, (_, _, fc) in zip(X, cuts)]
    assert any(r.verified for r in alone) and not all(r.verified for r in alone)
    for r, a in zip(got, alone):
        assert (r.verified, r.attempted, r.score, r.evidence.split("log10 Pfa")[0]) == (a.verified, a.attempted, a.score, a.evidence.split("log10 Pfa")[0])
        assert (r.log10_pfa is None) == (a.log10_pfa is None)
        if a.log10_pfa is not None:
            assert abs(r.log10_pfa - a.log10_pfa) <= TOL_LOG10
        _floats_close(_evs(r.events), _evs(a.events), "events")
        _floats_close(r.search, a.search, "search")
        _floats_close(r.measurements, a.measurements, "measurements")
    for r in alone:
        r.handoff.setdefault("fs_hz", fs)
    for r, (_, _, fc) in zip(alone, cuts):
        r.handoff.setdefault("fc_hz", fc)
    drows = [StageRow(em=None, fc=fc, n_valid=len(y), ver=v) for (y, _, fc), v in zip(cuts, alone)]
    dg = dem.demod_rows(X, fs, drows)
    for d, x, (_, _, fc), v in zip(dg, X, cuts, alone):
        a = dem.demod_iq(x, fs, fc, v)
        assert (d.ok, d.weak, d.n_ok, d.n_tried, d.payload, d.depth, d.variant) == (a.ok, a.weak, a.n_ok, a.n_tried, a.payload, a.depth, a.variant)
        assert abs(d.integrity_bits - a.integrity_bits) <= 1e-6
        _floats_close(d.fields, a.fields, "fields")
        _floats_close(_evs(d.events), _evs(a.events), "demod events")
    assert any(d.ok for d in dg)


# ------------------------------------------------------------------------------------------------ phase 8F3: broadcast
# the broadcast waveforms whose verify_rows / demod_rows are native (the family's commits add theirs here)
BROADCAST_NATIVE = ("hd_radio_fm", "fm_broadcast", "noaa_weather_radio", "eas_same_afsk")
BROADCAST_NATIVE_DEMOD = ("hd_radio_fm",)


def _bc_cuts(wid: str, n: int = 6, seed: int = 83, short: float = 0.7):
    """n test-transmitter cases of `wid` cut as its verifier cuts them, every third one noise in effect, rows of two
    lengths (full and `short`), the last row a copy of the first (one cut twice in a call): [(iq, fs, fc)]."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    sy, ver = registry.synth(wid), registry.verifier(wid)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n - 1):
        c = sy.case(rng, 25.0 if i % 3 != 2 else -30.0)
        src = SnippetSource(c.iq, c.fs, c.fc_hz)
        fc = ver.centres(type("E", (), {"fc": c.fc_hz, "bw": c.bw_hz, "source": src})())[0]
        y, fs, _ = src.extract(fc, ver.bandwidth_hz, ver.oversample)
        if i % 2:
            y = y[: int(short * len(y))]
        out.append((y, fs, fc))
    return out + [out[0]]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("wid", BROADCAST_NATIVE)
def test_broadcast_rows_equal_rows_alone(wid, backend):
    """Phase 8F3: a broadcast waveform's native verify_rows and demod_rows over rows of two lengths (one cut twice) give
    each row what verify_iq / demod_iq give on that row alone, on the same backend: verified, events, the search sizes,
    measurements and evidence (to the bound), the demodulator's checks, bits, fields and events; log10 Pfa to 1e-6."""
    from nacw.core import registry
    from nacw.core.types import StageRow
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    assert ver.rows_native
    cuts = _bc_cuts(wid)
    fs = cuts[0][1]
    X = [_on(y, backend) for y, _, _ in cuts]
    rows = [StageRow(em=None, fc=fc, n_valid=len(y)) for y, _, fc in cuts]
    got = ver.verify_rows(X, fs, rows)
    alone = [ver.verify_iq(x, fs, fc) for x, (_, _, fc) in zip(X, cuts)]
    assert any(r.verified for r in alone) and not all(r.verified for r in alone)
    for r, a in zip(got, alone):
        assert (r.verified, r.attempted, r.evidence.split("log10 Pfa")[0]) == (a.verified, a.attempted, a.evidence.split("log10 Pfa")[0])
        assert (r.log10_pfa is None) == (a.log10_pfa is None)
        if a.log10_pfa is not None:
            assert abs(r.log10_pfa - a.log10_pfa) <= TOL_LOG10
            assert abs(r.score - a.score) <= 1e-6 * max(1.0, abs(a.score))
        _floats_close(_evs(r.events), _evs(a.events), "events")
        _floats_close(r.search, a.search, "search")
        _floats_close(r.measurements, a.measurements, "measurements")
    for r, (_, _, fc) in zip(alone + got, cuts + cuts):
        r.handoff.setdefault("fs_hz", fs)
        r.handoff.setdefault("fc_hz", fc)
    # stage 3 on the batch's own verify results (their handoffs name rows of the batched front ends, as in the pipeline)
    drows = [StageRow(em=None, fc=fc, n_valid=len(y), ver=v) for (y, _, fc), v in zip(cuts, got)]
    assert dem.rows_native == (wid in BROADCAST_NATIVE_DEMOD)
    dg = dem.demod_rows(X, fs, drows)
    for d, x, (_, _, fc), v in zip(dg, X, cuts, alone):
        a = dem.demod_iq(x, fs, fc, v)
        assert (d.ok, d.weak, d.n_ok, d.n_tried, d.payload, d.depth, d.variant, d.evidence) == \
               (a.ok, a.weak, a.n_ok, a.n_tried, a.payload, a.depth, a.variant, a.evidence)
        assert abs(d.integrity_bits - a.integrity_bits) <= 1e-6
        _floats_close(d.fields, a.fields, "fields")
        _floats_close(_evs(d.events), _evs(a.events), "demod events")
    if registry.synth(wid).confirm_min_snr_db < 90:      # (NOAA's test signal carries no SAME: it never confirms)
        assert any(d.ok for d in dg)


# ------------------------------------------------------------------------------------------------ phase 8F4: Wi-Fi
WIFI_FE = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be",
           "wifi_direct_nan", "wifi_awdl_apple")


def _wifi_cases(wid: str, n: int = 6, seed: int = 84):
    """n test-transmitter cases of `wid` (every third noise in effect), the odd ones cut to 70 % (rows of two lengths)."""
    from nacw.core import registry
    sy = registry.synth(wid)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = sy.case(rng, 20.0 if i % 3 != 2 else -30.0)
        if i % 2:
            c.iq = c.iq[: int(0.7 * len(c.iq))]
        out.append(c)
    return out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("wid", WIFI_FE)
def test_wifi_rows_equal_rows_alone(wid, backend):
    """Phase 8F4: a Wi-Fi verifier's native verify_rows over rows of two lengths (one cut twice) gives each row what
    verify_iq gives on that row alone (verified, events, search sizes, measurements; log10 Pfa to 1e-6); the
    demodulator's result on each row's verify result equals demod_iq on the row alone."""
    from nacw.core import registry, stage_engine
    from nacw.core.capture import SnippetSource
    from nacw.core.types import StageRow
    from nacw.core.wifi import ofdm_verify
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    assert ver.rows_native
    cuts = []
    for c in _wifi_cases(wid):
        fc = ver.centres(type("E", (), {"fc": c.fc_hz, "bw": c.bw_hz, "source": None})())[0]
        y, fs, _ = SnippetSource(c.iq, c.fs, c.fc_hz).extract(fc, ver.bandwidth_hz, ver.oversample)
        cuts.append((y, fs, fc))
    cuts.append(cuts[0])
    fs = cuts[0][1]
    X = [_on(y, backend) for y, _, _ in cuts]
    rows = [StageRow(em=None, fc=fc, n_valid=len(y)) for y, _, fc in cuts]
    with stage_engine.engine("device" if backend == "cupy" else "host"):
        ofdm_verify.clear_cache()
        got = ver.verify_rows(X, fs, rows)
        ofdm_verify.clear_cache()
        alone = [ver.verify_iq(x, fs, fc) for x, (_, _, fc) in zip(X, cuts)]
    assert any(r.verified for r in alone) and not all(r.verified for r in alone)
    for r, a in zip(got, alone):
        assert (r.verified, r.attempted, r.score, r.evidence) == (a.verified, a.attempted, a.score, a.evidence)
        assert (r.log10_pfa is None) == (a.log10_pfa is None)
        if a.log10_pfa is not None:
            assert abs(r.log10_pfa - a.log10_pfa) <= TOL_LOG10
        _floats_close(_evs(r.events), _evs(a.events), "events")
        _floats_close(r.search, a.search, "search")
        _floats_close(r.measurements, a.measurements, "measurements")
    for r, a, (_, _, fc) in zip(got, alone, cuts):
        for v in (r, a):
            v.handoff.setdefault("fs_hz", fs)
            v.handoff.setdefault("fc_hz", fc)
    drows = [StageRow(em=None, fc=fc, n_valid=len(y), ver=v) for (y, _, fc), v in zip(cuts, got)]
    dg = dem.demod_rows(X, fs, drows)
    for d, x, (_, _, fc), a in zip(dg, X, cuts, alone):
        b = dem.demod_iq(x, fs, fc, a)
        assert (d.ok, d.weak, d.n_ok, d.n_tried, d.payload, d.depth, d.variant, d.evidence) == \
               (b.ok, b.weak, b.n_ok, b.n_tried, b.payload, b.depth, b.variant, b.evidence)
        assert abs(d.integrity_bits - b.integrity_bits) <= 1e-6
        _floats_close(d.fields, b.fields, "fields")
        _floats_close(_evs(d.events), _evs(b.events), "demod events")
    assert any(d.ok for d in dg)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wifi_verify_many_equals_verify_per_emission(backend):
    """Phase 8F4: verify_many over many emissions (every Wi-Fi verifier's rows of one pass batched on the device engine)
    equals verify() on each emission alone, for an all-channels generation verifier and a first-verified one."""
    from nacw.core import registry, stage_engine
    from nacw.core.wifi import ofdm_verify
    from nacw.synth.waveforms._base import emission
    for wid in ("wifi_ofdm_80211ag", "wifi_awdl_apple"):
        ver = registry.verifier(wid)
        cases = _wifi_cases(wid, n=5, seed=85)
        with stage_engine.engine("device" if backend == "cupy" else "host"), stage_engine.stage_scope():
            ems = [emission(c) for c in cases]
            ofdm_verify.clear_cache()
            many = ver.verify_many(ems)
            ofdm_verify.clear_cache()
            one = [ver.verify(emission(c)) for c in cases]
        assert any(r.verified for r in one)
        for r, a in zip(many, one):
            assert (r.verified, r.attempted, r.score, r.evidence) == (a.verified, a.attempted, a.score, a.evidence)
            assert (r.log10_pfa is None) == (a.log10_pfa is None)
            if a.log10_pfa is not None:
                assert abs(r.log10_pfa - a.log10_pfa) <= TOL_LOG10
            _floats_close(_evs(r.events), _evs(a.events), "events")
            _floats_close(r.search, a.search, "search")
