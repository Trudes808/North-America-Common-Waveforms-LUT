"""The device kernels of stage 1 (phase 13S: order_stats, row_gpu, seg_gpu, welch_gpu, the channelizer's device path) against NumPy, and that a row's or a
track's result does not depend on what else is in its batch: bit for bit, alone and among others."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.signal import find_peaks as scipy_peaks

from nacw.core.backend import to_host
from nacw.core.capture import CaptureIQ, Piece
from nacw.core.channelizer import CHUNK, HOP, Channelizer
from nacw.core.dsp import cyclo, envelope, finst, fm, intervals, ofdm, peaks, ragged, segments, spectral

pytestmark = pytest.mark.gpu
FS = 20e6


def rows(B=4, N=300_000, seed=1):
    """B unlike rows: noise with bursts of a two-level frequency modulation, one of them on all the time; and their masks."""
    r = np.random.default_rng(seed)
    y = 50 * (r.standard_normal((B, N)) + 1j * r.standard_normal((B, N)))
    on = np.zeros((B, N), dtype=bool)
    for b in range(B):
        w = N if b == 1 else 9000 + 7000 * b
        for s in range(500 * b, N, 2 * w + 1):
            on[b, s: s + w] = True
        ph = 0.05 * b * np.arange(N) + np.cumsum(np.repeat(r.integers(0, 2, N // 16 + 1) * 2 - 1, 16)[:N]) * 0.11
        y[b] += 1000 * on[b] * np.exp(1j * ph)
    return y.astype(np.complex64), on


def leaves(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(x, f"{path}.{k}")
    elif isinstance(v, (tuple, list)):
        for k, x in enumerate(v):
            yield from leaves(x, f"{path}.{k}")
    elif isinstance(v, cyclo.Lines):
        yield from leaves((v.freq, v.snr_db, v.count), path)
    elif isinstance(v, ofdm.OfdmCP):
        yield from leaves((v.measured, v.peaks, v.tu_s, v.ts_s, v.cp_snr_db), path)
    elif v is not None:
        yield path, to_host(v)


def test_ranks_by_counting_are_those_of_a_sort(cp):
    from nacw.core.dsp.order_stats import select_ranks
    r = np.random.default_rng(2)
    x = r.standard_normal((5, 200_003)).astype(np.float32)
    x[1] = 1.0                                                                   # all equal
    x[2, ::2] = -7.0
    x[3] *= np.float32(1e-40)                                                    # denormal
    m = r.random(x.shape) < 0.3
    m[4] = False
    m[4, 77] = True
    lens = np.array([200_003, 70_000, 65_536, 131_073, 500])
    for mask, ln in ((None, None), (m, None), (m, lens), (None, lens)):
        want_rank = np.array([[0, 1, 5000, 10 ** 9]] * 5)
        v, n = select_ranks(cp.asarray(x), None if mask is None else cp.asarray(mask), lambda n: want_rank, ln)
        for b in range(5):
            s = x[b, : None if ln is None else ln[b]]
            s = np.sort(s if mask is None else s[mask[b, : len(s)]])
            assert int(n[b]) == len(s)
            assert np.array_equal(to_host(v[b]), s[np.clip(want_rank[b], 0, len(s) - 1)])


def test_first_columns_hold_the_limit(cp):
    from nacw.core.dsp.row_gpu import first_columns
    on = np.random.default_rng(3).random((5, 400_000)) < np.array([0.5, 0.01, 1.0, 0.0, 0.9])[:, None]
    for limit in (1, 70_000, 199_000, 360_123, 1 << 21):
        c = np.cumsum(on, axis=1)
        want = [int(np.searchsorted(q, limit)) + 1 if q[-1] >= limit and limit < 400_000 else 400_000 for q in c]
        assert first_columns(cp.asarray(on), limit).tolist() == want


def test_segment_reductions_and_compaction(cp):
    from nacw.core.dsp import seg_gpu
    r = np.random.default_rng(4)
    B, N = 3, 500_000
    x = r.standard_normal((B, N)).astype(np.float32)
    row = np.array([0, 0, 1, 2, 2, 2])
    s = np.array([10, 200_000, 0, 5, 5, 499_999])
    e = np.array([150_010, 200_001, N, 5, 70_000, N])                           # one of a single sample, one empty, one over the whole row
    d = [cp.asarray(v) for v in (x, row, s, e)]
    np.testing.assert_allclose(to_host(segments.segment_sum(*d)), [x[a, b:c].astype(float).sum() for a, b, c in zip(row, s, e)], rtol=1e-12, atol=1e-12)
    assert np.array_equal(to_host(segments.segment_max(*d)), [x[a, b:c].max(initial=-np.inf) for a, b, c in zip(row, s, e)])
    keep = e > s
    med = [np.median(x[a, b:c]) for a, b, c in zip(row[keep], s[keep], e[keep])]
    d = [d[0], *(cp.asarray(v[keep]) for v in (row, s, e))]
    assert np.array_equal(to_host(ragged.segment_median_fast(*d)), np.float32(med))
    assert np.array_equal(to_host(segments.segment_median(*d)), np.float32(med))
    m = r.random((B, N)) < np.array([0.2, 0.0, 1.0])[:, None]
    for z in (x, x.astype(np.complex64) * 1j, x.astype(np.float64)):
        y, n = seg_gpu.compact_rows(cp.asarray(z), cp.asarray(m), None, -1)
        y0, n0 = segments.compact(z, m, fill=-1)
        assert np.array_equal(to_host(y), y0) and np.array_equal(to_host(n), n0)
    y, n = seg_gpu.compact_rows(cp.asarray(x), cp.asarray(m), 1000, 0)
    assert np.array_equal(to_host(y), segments.compact(x, m, 1000)[0]) and to_host(n).tolist() == [1000, 0, 1000]


def test_runs_and_resampled_masks(cp):
    m = np.random.default_rng(5).random((4, 10_001)) < 0.5
    m[1], m[2] = True, False
    a, b = segments.runs(m), segments.runs(cp.asarray(m))
    for k in ("row", "start", "end", "count"):
        assert np.array_equal(getattr(a, k), to_host(getattr(b, k)))
    assert np.array_equal(to_host(intervals.resample_mask(cp.asarray(m), 20_002, 0.5)), intervals.resample_mask(m, 20_002, 0.5))


def test_local_maxima_are_scipys(cp):
    r = np.random.default_rng(6)
    x = r.integers(0, 4, (6, 3000)).astype(np.float64)                          # many flat tops
    x[5] = 2.0
    nv = np.array([3000, 2999, 17, 2, 3000, 3000])
    for dt in (np.float32, np.float64):
        got = to_host(peaks.find_peaks(cp.asarray(x.astype(dt)), height=2.0, n_valid=cp.asarray(nv)))
        for b in range(6):
            assert np.array_equal(np.flatnonzero(got[b]), scipy_peaks(x[b, : nv[b]], height=2.0)[0])


@pytest.mark.parametrize("N", [5000, 70_001, 1 << 20])
def test_spectra_of_derived_signals_equal_those_of_the_arrays(cp, N):
    y, on = rows(3, N)
    yd, od = cp.asarray(y), cp.asarray(on)
    for source in spectral.SOURCES:
        for gate in (None, od):
            _, P = spectral.psd_welch(yd, FS, db=True, source=source, on=gate)
            _, Q = spectral.psd_welch(spectral.derived(yd, source, gate), FS, db=True)
            assert bool((P == Q).all()), (source, gate is None)
            _, H = spectral.psd_welch(y, FS, db=True, source=source, on=None if gate is None else on)
            top = H.max(axis=1, keepdims=True)
            assert np.max(np.abs(to_host(P) - H)[H > top - 60]) < 0.01
    d = cp.abs(yd[:, : N // 3])
    full = cp.concatenate([d, cp.zeros((3, N - N // 3), dtype=cp.float32)], axis=1)
    assert bool((spectral.psd_welch(d, FS, length=N)[1] == spectral.psd_welch(full, FS)[1]).all())
    big = y * np.float32(3e17)                                                   # |X|^2 past the largest float32
    np.testing.assert_allclose(to_host(spectral.psd_welch(cp.asarray(big), FS)[1]), spectral.psd_welch(big, FS)[1], rtol=1e-2, atol=1e-4 * spectral.psd_welch(big, FS)[1].max())


def test_a_row_does_not_depend_on_its_batch(cp):
    y, on = rows(5, 300_000)
    bw = np.array([2e6, 5e6, 3e6, 7e6, 4e6])

    def all_of(ids):
        i = cp.asarray(ids)
        Y, o, b = cp.asarray(y)[i], cp.asarray(on)[i], cp.asarray(bw)[i]
        p = fm.power(Y)
        o1 = cp.where(cp.count_nonzero(o, axis=1)[:, None] < 128, True, o)
        mm = envelope.modulation_moments(Y, p, o, max_n=100_000)
        fx = finst.finst_features(Y, FS, b, o1, max_on=100_000)
        return dict(leaves({
            "psd": spectral.psd_welch(Y, FS, db=True)[1], "short": spectral.psd_welch(Y, FS, nperseg=256, db=True)[1], "rates": cyclo.rate_spectra(Y, FS, b, on=o),
            "am": fm.am_env_lines(Y, FS), "top": ragged.top_percentiles(p, o, (90, 99, 99.9)), "moments": {k: mm[k] for k in ("env_cv", "env_kurt", "papr_db", "n")},
            "envelope": envelope.envelope_stats(Y, p, o1, cp.full(len(ids), 5000.0)), "finst": {k: v for k, v in fx.items() if k not in ("fsm", "inrun")},
            "ofdm": ofdm.cp_autocorr(Y, FS, b)}))
    many = all_of([0, 1, 2, 3, 4, 2, 2, 0, 1, 3, 4])
    for r in range(5):
        for k, v in all_of([r]).items():
            assert np.array_equal(v[0], many[k][r], equal_nan=v.dtype.kind == "f"), (r, k)


# ------------------------------------------------------------------------------------------------ the channelizer
@pytest.fixture(scope="module", params=("ci16_le", "cf32_le"))
def recording(request, tmp_path_factory):
    n = 11 * HOP + 12_345
    r = np.random.default_rng(7)
    x = 200 * (r.standard_normal(n) + 1j * r.standard_normal(n))
    for k, f in enumerate((0.11, -0.2, 0.31, 0.02, -0.41)):                     # bursts of two-level FSK on five channels
        g = np.zeros(n)
        for s in range(100_000 * (k + 1), n, 700_000 + 50_000 * k):
            g[s: s + 300_000] = 1
        ph = 2 * np.pi * f * np.arange(n) + np.cumsum(np.repeat(r.integers(0, 2, n // 100 + 1) * 2 - 1, 100)[:n]) * 0.02
        x += 2000 * g * np.exp(1j * ph)
    p = tmp_path_factory.mktemp("s1") / "x.sigmf-data"
    if request.param == "ci16_le":
        np.stack([x.real, x.imag], axis=1).round().clip(-32768, 32767).astype("<i2").tofile(p)
    else:
        x.astype(np.complex64).tofile(p)
    return p, request.param


RATE, FC = 50e6, 1e9
REQ = [(FC + 5.5e6, 1e6), (FC - 10e6, 1e6, 2.5, 0.01, 0.13), (FC + 15.5e6, 3e6, 1.15), (FC, 30e6), (FC + 1e6, 1e6), (FC - 20e6, 100e3, 2.5, 0.03, 0.031), (FC, 1e6, 2.5, 9.0, 9.1)]


def test_bands_do_not_depend_on_the_batch_or_the_cache(cp, recording):
    path, dt = recording
    ch = Channelizer.from_file(path, dt, RATE, FC, xp=cp)
    many = ch.extract_many(REQ)
    assert ch.stats["chunk_ffts"] == ch.n_chunks == 12 and ch.stats["iffts"] < 12
    host = Channelizer.from_file(path, dt, RATE, FC, xp=np).extract_many(REQ)
    small = Channelizer.from_file(path, dt, RATE, FC, xp=cp, cache_bytes=3 * CHUNK * 8, max_batch_bytes=1)
    mem = Channelizer.from_array(np.fromfile(path, "<i2" if dt == "ci16_le" else "<f4").astype(np.float32).view(np.complex64), RATE, FC, xp=cp)
    for (y, fs, ts), (h, fh, th), (z, _, _), (a, _, _), r in zip(many, host, small.extract_many(REQ), mem.extract_many(REQ), REQ):
        assert (fs, ts, len(y)) == (fh, th, len(h))
        assert np.max(np.abs(to_host(y) - h), initial=0.0) <= 2e-6 * max(np.max(np.abs(h), initial=0.0), 1e-30)
        assert bool((y == z).all()) and bool((y == a).all())
        assert bool((y == Channelizer.from_file(path, dt, RATE, FC, xp=cp).extract(*r)[0]).all())
    assert len(small._ffts) <= 3


def test_a_track_does_not_depend_on_its_batch(cp, recording):
    from nacw.stage1_lut import measure_batch as mb
    from tests.test_measure_synthetic import make_track
    path, dt = recording
    cap = CaptureIQ(path, dt, RATE, FC, backend="cupy")
    tracks = []
    for k, (f, bw) in enumerate(((5.5e6, 0.8e6), (-10e6, 0.7e6), (15.5e6, 0.9e6), (1e6, 0.8e6), (-20.5e6, 1e6), (7e6, 9e6), (0.0, 30e6), (3e6, 0.8e6))):
        t = make_track(RATE, FC, FC + f - bw / 2, FC + f + bw / 2, cap.duration, None)
        t.tid = k
        tracks.append(t)

    def plain(s):
        return json.dumps({k: v for k, v in s.items() if k != "seconds"}, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    with mb.strict():
        whole = mb.measure_tracks(tracks, cap)
        small = mb.measure_tracks(tracks, cap, max_batch_samples=1)
        for t in tracks:
            alone = plain(mb.measure_tracks([t], CaptureIQ(path, dt, RATE, FC, backend="cupy"))[t.tid])
            assert plain(whole[t.tid]) == alone == plain(small[t.tid]), t.tid
    assert sum(s["measured"] for s in whole.values()) == 8 and mb.fallback_count() == 0


def test_band_score_spectrum_on_the_device(cp, recording):
    path, dt = recording
    for start, count, nfft in ((0, 1 << 20, 1 << 14), (12_345, 300_000, 1 << 18), (5_000_000, 100_000, 512)):
        h, d = (Piece(path, dt, start, count, RATE, FC, device=v).psd(nfft) for v in (False, True))
        assert np.array_equal(h.f, d.f) and h.between(FC - 1e6, FC + 2e6) == d.between(FC - 1e6, FC + 2e6)
        a, b = h.values(0, nfft), d.values(0, nfft)
        assert np.max(np.abs(a - b)[a > np.median(a) - 20]) < 1e-3 and abs(h.floor() - d.floor()) < 1e-3
