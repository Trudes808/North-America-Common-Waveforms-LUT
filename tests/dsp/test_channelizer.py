"""Channelizer against the frozen legacy `CaptureIQ.extract` outputs (tests/data/dsp_ref_channelizer.npz).

The capture is regenerated from its seed, written as ci16_le and cf32_le, and every request of
`_signals.CHANNEL_REQUESTS` is compared with the legacy samples stored at a set of positions (head, tail and
both sides of every chunk boundary), plus length, rate, start time, sum and energy of the whole output.
"""
from __future__ import annotations

import numpy as np
import pytest

import _signals as S
from _helpers import check_input, ref

from nacw.core.backend import to_host
from nacw.core.channelizer import CHUNK, Channelizer, decimation
from nacw.core.types import OutOfSpan

DTYPES = ("ci16_le", "cf32_le")
NP_TOL = 2e-6       # max |y - legacy| / max |y| on NumPy (measured: 0, bit-exact; margin for batched FFTs)
GPU_TOL = 1e-4      # the spec's bound for CuPy (measured: <= 1.2e-6, cuFFT against pocketfft)


@pytest.fixture(scope="module")
def capture():
    x = S.capture_iq(81)
    check_input(x, ref("channelizer")["fp"])
    return x


@pytest.fixture(scope="module")
def files(capture, tmp_path_factory):
    d = tmp_path_factory.mktemp("chan")
    out = {}
    for dt in DTYPES:
        p = d / f"cap_{dt}.sigmf-data"
        S.write_capture(capture, p, dt)
        out[dt] = p
    return out


def _requests():
    return [(S.CAP_FC + df, bw, ov, t0, t1) for df, bw, ov, t0, t1 in S.CHANNEL_REQUESTS]


def _compare(y, fs, ts, dtype, i):
    r = ref("channelizer")
    key = f"{dtype}__{i}"
    y = to_host(y)
    assert len(y) == int(r[key + "__n"])
    assert fs == float(r[key + "__fs"])
    assert ts == float(r[key + "__ts"])
    val = r[key + "__val"]
    scale = max(float(np.max(np.abs(y))), 1e-30)
    err = float(np.max(np.abs(y[r[key + "__idx"]] - val))) / scale
    e_ref = float(r[key + "__energy"])
    y = y.astype(np.complex128)          # a single-precision sum over 3 million samples is off by 1e-4 with one BLAS thread
    rel_energy = abs(float(np.vdot(y, y).real) - e_ref) / max(e_ref, 1e-30)
    rel_sum = abs(complex(y.sum()) - complex(r[key + "__sum"])) / max(np.sqrt(e_ref * len(y)), 1e-30)
    return err, rel_energy, rel_sum


# ----------------------------------------------------------------------------------------------- NumPy
@pytest.mark.parametrize("dtype", DTYPES)
def test_extract_matches_legacy_numpy(files, dtype):
    ch = Channelizer.from_file(files[dtype], dtype, S.CAP_RATE, S.CAP_FC, xp=np)
    for i, req in enumerate(_requests()):
        y, fs, ts = ch.extract(*req)
        assert y.dtype == np.complex64
        err, rel_e, rel_s = _compare(y, fs, ts, dtype, i)
        assert err <= NP_TOL, (i, err)
        assert rel_e <= 1e-5 and rel_s <= 1e-5, (i, rel_e, rel_s)
    # every request after the first reused the three chunk spectra
    assert ch.stats["chunk_ffts"] == 3


@pytest.mark.parametrize("dtype", DTYPES)
def test_extract_many_equals_single_numpy(files, dtype):
    reqs = _requests()
    many = Channelizer.from_file(files[dtype], dtype, S.CAP_RATE, S.CAP_FC, xp=np).extract_many(reqs)
    single = Channelizer.from_file(files[dtype], dtype, S.CAP_RATE, S.CAP_FC, xp=np)
    for (y, fs, ts), req in zip(many, reqs):
        y1, fs1, ts1 = single.extract(*req)
        assert (fs, ts, len(y)) == (fs1, ts1, len(y1))
        assert np.max(np.abs(y - y1), initial=0.0) <= 1e-6 * max(float(np.max(np.abs(y1), initial=0.0)), 1e-30)


def test_requests_with_equal_q_share_one_inverse_fft(files):
    reqs = _requests()
    extra = (S.CAP_FC + 0.5e6, 200e3, 2.5, 0.0, None)                  # same q as request 0, same window
    assert decimation(S.CAP_RATE, reqs[0][1], reqs[0][2]) == decimation(S.CAP_RATE, extra[1], extra[2]) == 32
    ch = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np)
    ch.extract_many([reqs[0], extra])
    assert ch.stats["iffts"] == 3 and ch.stats["ifft_rows"] == 6      # one batched inverse FFT per chunk
    assert ch.stats["chunk_ffts"] == 3
    ch2 = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np)
    for r in (reqs[0], extra):
        ch2.extract(*r)
    assert ch2.stats["iffts"] == 6 and ch2.stats["chunk_ffts"] == 3 and ch2.stats["cache_hits"] == 3
    # equal q, different time windows (requests 1 and 6, q = 64): they share the chunks both need
    assert decimation(S.CAP_RATE, reqs[1][1], reqs[1][2]) == decimation(S.CAP_RATE, reqs[6][1], reqs[6][2]) == 64
    ch3 = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np)
    ch3.extract_many([reqs[1], reqs[6]])
    assert ch3.stats["iffts"] == 3 and ch3.stats["ifft_rows"] == 5    # chunk 0: request 1 only; chunks 1, 2: both


def test_small_batches_and_small_cache_give_the_same_samples(files):
    reqs = _requests()
    ref_out = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np).extract_many(reqs)
    ch = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np,
                               max_batch_bytes=1, cache_bytes=1)
    out = ch.extract_many(reqs + reqs[:3])
    assert ch.stats["iffts"] == ch.stats["ifft_rows"]                   # one row per inverse FFT
    for (y, _, _), (y0, _, _) in zip(out, ref_out + ref_out[:3]):
        assert np.max(np.abs(y - y0), initial=0.0) <= 1e-6 * max(float(np.max(np.abs(y0), initial=0.0)), 1e-30)


def test_array_source_equals_file(capture, files):
    reqs = _requests()
    a = Channelizer.from_array(capture, S.CAP_RATE, S.CAP_FC, xp=np).extract_many(reqs)
    f = Channelizer.from_file(files["cf32_le"], "cf32_le", S.CAP_RATE, S.CAP_FC, xp=np).extract_many(reqs)
    for (y, fs, ts), (y1, fs1, ts1) in zip(a, f):
        assert (fs, ts) == (fs1, ts1)
        np.testing.assert_array_equal(y, y1)


def test_iqsource_and_strict(files):
    from nacw.core.types import IQSource
    ch = Channelizer.from_file(files["ci16_le"], "ci16_le", S.CAP_RATE, S.CAP_FC, xp=np)
    assert isinstance(ch, IQSource)
    assert ch.duration == pytest.approx(S.CAP_N / S.CAP_RATE)
    edge = (S.CAP_FC + 9.6e6, 1.0e6)                                     # runs over the band edge
    y, _, _ = ch.extract(*edge)                                          # legacy: wraps around
    assert len(y) > 0
    with pytest.raises(OutOfSpan):
        ch.extract(*edge, strict=True)
    with pytest.raises(OutOfSpan):
        ch.extract(S.CAP_FC, 1e5, 2.5, 1.0, None, strict=True)          # starts after the end
    with pytest.raises(ValueError):
        Channelizer.from_file(files["ci16_le"], "ci12", S.CAP_RATE, S.CAP_FC)


def test_sigmf_constructor(files, tmp_path):
    import json
    meta = files["cf32_le"].with_suffix(".sigmf-meta")
    meta.write_text(json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": S.CAP_RATE},
                                "captures": [{"core:sample_start": 0, "core:frequency": S.CAP_FC}]}))
    ch = Channelizer.from_sigmf(meta, xp=np)
    assert (ch.rate, ch.fc, ch.n) == (S.CAP_RATE, S.CAP_FC, S.CAP_N)
    y, fs, ts = ch.extract(S.CAP_FC + 1.234e6, 200e3)
    err, _, _ = _compare(y, fs, ts, "cf32_le", 0)
    assert err <= NP_TOL


# ----------------------------------------------------------------------------------------------- CuPy
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_extract_matches_legacy_cupy(cp, files, dtype):
    ch = Channelizer.from_file(files[dtype], dtype, S.CAP_RATE, S.CAP_FC, xp=cp)
    out = ch.extract_many(_requests())
    cpu = Channelizer.from_file(files[dtype], dtype, S.CAP_RATE, S.CAP_FC, xp=np).extract_many(_requests())
    for i, ((y, fs, ts), (y0, _, _)) in enumerate(zip(out, cpu)):
        assert isinstance(y, cp.ndarray) and y.dtype == cp.complex64
        err, rel_e, rel_s = _compare(y, fs, ts, dtype, i)
        assert err <= GPU_TOL, (i, err)
        assert rel_e <= 1e-4 and rel_s <= 1e-4, (i, rel_e, rel_s)
        yh = to_host(y)
        assert np.max(np.abs(yh - y0), initial=0.0) <= GPU_TOL * max(float(np.max(np.abs(y0), initial=0.0)), 1e-30)
    assert ch.stats["chunk_ffts"] == 3
    # only the raw chunks crossed to the device: 3 chunks of at most CHUNK samples
    per = 4 if dtype == "ci16_le" else 8
    assert ch.stats["h2d_bytes"] <= 3 * CHUNK * per
    ch.free()


@pytest.mark.gpu
def test_extract_many_equals_single_cupy(cp, files):
    reqs = _requests()
    many = Channelizer.from_file(files["ci16_le"], "ci16_le", S.CAP_RATE, S.CAP_FC, xp=cp).extract_many(reqs)
    single = Channelizer.from_file(files["ci16_le"], "ci16_le", S.CAP_RATE, S.CAP_FC, xp=cp)
    for (y, fs, ts), req in zip(many, reqs):
        y1, fs1, ts1 = single.extract(*req)
        assert (fs, ts, len(y)) == (fs1, ts1, len(y1))
        d = float(cp.max(cp.abs(y - y1))) if len(y) else 0.0
        assert d <= 1e-6 * max(float(cp.max(cp.abs(y1))) if len(y1) else 0.0, 1e-30)


@pytest.mark.gpu
def test_device_array_source_no_transfer(cp, capture):
    xd = cp.asarray(capture)
    ch = Channelizer.from_array(xd, S.CAP_RATE, S.CAP_FC)
    assert ch.xp is cp
    out = ch.extract_many(_requests())
    assert ch.stats["h2d_bytes"] == 0
    for i, (y, fs, ts) in enumerate(out):
        err, _, _ = _compare(y, fs, ts, "cf32_le", i)
        assert err <= GPU_TOL, (i, err)


# ----------------------------------------------------------------------------------------------- the seam for other sources
def _made_up(xp, x, run=None):
    """A channelizer whose only knowledge of the samples x is its override of make_spectra: it has no recording, and reading one raises."""
    from nacw.core.channelizer import GUARD, HOP, fft_row

    class MadeUp(Channelizer):
        if run is not None:
            chunk_run = run
        asked: list = []

        def make_spectra(self, k, n):
            self.asked.append((k, n))
            out = []
            for j in range(k, k + n):
                buf = np.zeros(CHUNK, np.complex64)
                a, b = max(j * HOP - GUARD, 0), min(j * HOP - GUARD + CHUNK, len(x))
                buf[a - (j * HOP - GUARD): b - (j * HOP - GUARD)] = x[a:b]
                out.append(fft_row(xp.asarray(buf), xp))
            return out

        def _nothing_to_read(self, *a, **k):
            raise AssertionError("an extraction path went around make_spectra")
        _read = _raw_device = _transform = _transform_device = _nothing_to_read

    ch = MadeUp(np.zeros(0, np.complex64), S.CAP_RATE, S.CAP_FC, 1, xp=xp, cache_bytes=8 * CHUNK * 8)
    ch.asked = []
    ch.n = ch.n_total = len(x)
    ch.n_chunks = -(-len(x) // HOP)
    return ch


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_every_path_takes_its_spectra_from_the_seam(backend, capture):
    """A subclass that overrides make_spectra is asked by every way a spectrum or a band is read, single and batched, on both backends."""
    from nacw.core import stage_engine
    from nacw.core.capture import CaptureIQ, prefetch_cuts
    from nacw.core.types import Emission
    from nacw.pipeline.live_emitters import LiveSpectrum
    xp = np
    if backend == "cupy":
        import cupy as xp
    ref = Channelizer.from_array(capture, S.CAP_RATE, S.CAP_FC, xp=xp)
    same = lambda a, b: len(a) == len(b) and np.array_equal(to_host(a), to_host(b))  # noqa: E731
    reqs = _requests()
    for run in (None, 1):
        fresh = lambda: _made_up(xp, capture, run)  # noqa: E731
        ch = fresh()
        for (y, fs, ts), (z, fz, tz) in zip(ch.extract_many(reqs), ref.extract_many(reqs)):
            assert (fs, ts) == (fz, tz) and same(y, z)
        assert sorted(k + j for k, n in ch.asked for j in range(n)) == [0, 1, 2] and ch.stats["chunk_ffts"] == 3
        if run == 1:
            assert all(n == 1 for _, n in ch.asked)
        for read in (lambda c: c.extract(*reqs[0])[0], lambda c: c.chunk_fft(1), lambda c: c.chunk_ffts([2, 0])[1], lambda c: LiveSpectrum(c, 0.0, c.duration).P):
            ch = fresh()
            assert same(read(ch), read(ref)) and ch.asked

        class Source(CaptureIQ):                                              # as integrations.argus.stream.SnippetStream: a capture without a file
            def __init__(self):
                self.backend, self.rate, self.fc, self.n, self._ch = backend, S.CAP_RATE, S.CAP_FC, len(capture), fresh()

            def channelizer(self, xp=None):
                return self._ch

            def whole(self):
                return self
        for read in (lambda s: s.extract(*reqs[0]), lambda s: s.extract_device(*reqs[0])):
            src = Source()
            assert same(read(src)[0], ref.extract(*reqs[0])[0]) and src._ch.asked
        src = Source()
        em = Emission(src, reqs[0][0] - 0.5 * reqs[0][1], reqs[0][0] + 0.5 * reqs[0][1])
        with stage_engine.engine("device"), stage_engine.stage_scope():
            n = prefetch_cuts([(em, reqs[0][0], reqs[0][1], 2.5)])
        assert n == (1 if backend == "cupy" else 0) and bool(src._ch.asked) == bool(n)


def test_the_cache_is_not_a_subclass_s_to_override():
    """What broke when extraction began to ask for many chunks at once: a source that overrode chunk_fft. It is refused when the class is made."""
    for name in ("chunk_fft", "chunk_ffts"):
        with pytest.raises(TypeError, match="make_spectra"):
            type("Old", (Channelizer,), {name: lambda self, k: None})


def test_making_one_chunk_may_make_another(capture):
    """A source may read a later chunk while it makes one (the snippet stream learns its floor so): that chunk is then made once, and is a cache hit when its
    turn comes."""
    ch = _made_up(np, capture, 1)
    make = ch.make_spectra
    ch.make_spectra = lambda k, n: (ch.chunk_fft(2), make(k, n))[1] if k == 0 else make(k, n)
    ch.chunk_ffts([0, 1, 2])
    assert ch.asked == [(2, 1), (0, 1), (1, 1)] and ch.stats["chunk_ffts"] == 3 and ch.stats["cache_hits"] == 1
