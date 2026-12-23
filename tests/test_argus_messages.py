"""The mirror of ARGUS's snippet message (nacw.integrations.argus.messages) and the reader of its sink's files (sink)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core.backend import to_host
from nacw.integrations.argus.messages import SignalSnippet, SnippetBatchMessage, UnsupportedCodec, batch_of, decode_payload
from nacw.integrations.argus.sink import NotReady, read_file, read_folder, tuned_centre
from tests._argus import encode, noise, snip, time_only, write_sink

FS, FC = 20e6, 2440e6


def one(iq, **kw) -> SignalSnippet:
    return SignalSnippet(1, 0, len(iq), FS, FS, FC, len(iq), iq, [], **kw)


def test_host_samples_are_used_in_place():
    x = noise(np.random.default_rng(1), 1000)
    assert np.shares_memory(one(x).samples(), x)
    y = one(x.view(np.float32).copy())                    # interleaved I, Q, as ARGUS stores it
    y.n_iq = 1000
    np.testing.assert_array_equal(y.samples(), x)
    with pytest.raises(TypeError):
        one(np.zeros(10, np.int16)).samples()


@pytest.mark.gpu
def test_device_samples_are_used_in_place_by_array_and_by_pointer():
    import cupy as cp
    x = cp.asarray(noise(np.random.default_rng(1), 1000))

    class Foreign:                                         # anything that says where its memory is
        __cuda_array_interface__ = x.__cuda_array_interface__
    for a in (x, Foreign(), int(x.data.ptr)):
        s = one(np.zeros(1000))
        s.device_iq, s.n_iq = a, 1000
        y = s.samples()
        assert y.data.ptr == x.data.ptr and y.dtype == cp.complex64 and len(y) == 1000


@pytest.mark.gpu
def test_the_owner_lives_as_long_as_the_samples():
    import gc
    import weakref

    import cupy as cp

    class Owner:
        pass
    x, o = cp.ones(16, cp.complex64), Owner()
    w = weakref.ref(o)
    y = one(np.zeros(16)).samples()
    s = SignalSnippet(1, 0, 16, FS, FS, FC, 16, int(x.data.ptr), [], owner=o)
    y = s.samples()
    del s, o
    gc.collect()
    assert w() is not None and complex(y.sum()) == 16
    del y
    gc.collect()
    assert w() is None


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("codec,snr", [("sc16", 80), ("bfp12", 55), ("bfp8", 35)])
def test_the_application_s_codecs_are_decoded_where_the_bytes_are(codec, snr, backend):
    x = noise(np.random.default_rng(2), 1003, 0.02)
    raw, scale = encode(codec, x)
    if backend == "cupy":
        import cupy as cp
        raw = cp.asarray(raw)
    s = SignalSnippet(1, 0, len(x), FS, FS, FC, len(x), None, [], codec=codec, comp_bytes=len(raw), device_comp=raw, comp_scale=scale, comp_block=64)
    y = s.samples()
    assert type(y) is type(raw) and y.dtype == np.complex64 and len(y) == len(x)
    err = np.mean(np.abs(to_host(y) - x) ** 2)
    assert 10 * np.log10(np.mean(np.abs(x) ** 2) / err) > snr


def test_another_codec_is_refused_by_name():
    with pytest.raises(UnsupportedCodec, match="zfp"):
        decode_payload("zfp16", np.zeros(10, np.uint8), 1)
    with pytest.raises(ValueError, match="announced"):
        decode_payload("sc16", np.zeros(10, np.uint8), 100)


def test_a_batch_may_be_dicts():
    b = batch_of({"frame_number": 7, "channel": 1, "snippets": [{"frame_number": 7, "orig_sample_start": 5, "orig_sample_count": 10, "orig_sample_rate_hz": FS,
                  "sample_rate_hz": FS / 2, "center_freq_hz": FC, "n_iq": 5, "device_iq": np.zeros(5, np.complex64), "annotations": [(FC - 1, FC + 1)]}]})
    assert isinstance(b, SnippetBatchMessage) and b.frame_number == 7
    s = b.snippets[0]
    assert s.decimation == 2 and s.annotations[0].freq_upper_hz == FC + 1 and s.annotations[0].label == "UNLABELED"


# ------------------------------------------------------------------------------------------------ the sink's files
def scene():
    rng = np.random.default_rng(3)
    x = noise(rng, 1 << 18)
    return [snip(x, FS, FC, FC + 1e6, FC + 1.7e6, 100, 100_001, 3), snip(x, FS, FC, FC - 5e6, FC - 2e6, 5000, 50_000, 3)], \
        time_only(x, FS, FC, [(FC + 1e6, FC + 2e6), (FC - 5e6, FC - 2e6)], 100, 100_000, 3)


def same(a: SignalSnippet, b: SignalSnippet) -> None:
    for k in ("frame_number", "orig_sample_start", "orig_sample_count", "orig_sample_rate_hz", "center_freq_hz", "n_iq", "decimation"):
        assert getattr(a, k) == pytest.approx(getattr(b, k)), k
    assert a.sample_rate_hz == pytest.approx(b.sample_rate_hz)
    assert [(x.freq_lower_hz, x.freq_upper_hz) for x in a.annotations] == [(x.freq_lower_hz, x.freq_upper_hz) for x in b.annotations]


@pytest.mark.parametrize("layout", ["per_signal", "container", "pack", "compressed"])
def test_every_layout_of_the_sink_reads_back(tmp_path, layout):
    freq, full = scene()
    snips = {"per_signal": freq[:1], "pack": [full], "container": freq, "compressed": freq}[layout]
    if layout == "compressed":
        for s, c in zip(snips, ("bfp12", "")):             # a compressed pack may hold plain members
            if c:
                raw, s.comp_scale = encode(c, s.device_iq)
                s.codec, s.device_comp, s.comp_bytes, s.comp_block = c, raw, len(raw), 64
    want = [np.asarray(s.samples()) for s in snips]
    name = write_sink(tmp_path, snips, "container" if layout == "compressed" else layout)
    got = read_file(tmp_path / f"{name}.sigmf-meta")
    assert len(got) == len(snips)
    for a, b, x in zip(got, snips, want):
        same(a, b)
        np.testing.assert_array_equal(a.samples(), x)
    assert [s.ref for s in got] == [(name, sum(len(q.annotations) for q in snips[:i])) for i in range(len(snips))]


def test_a_file_still_being_written_is_not_ready(tmp_path):
    freq, _ = scene()
    name = write_sink(tmp_path, freq, "container")
    meta, data = tmp_path / f"{name}.sigmf-meta", tmp_path / f"{name}.sigmf-data"
    text, raw = meta.read_text(), data.read_bytes()
    meta.write_text(text[: len(text) // 2])
    with pytest.raises(NotReady):
        read_file(meta)
    meta.write_text(text)
    data.write_bytes(raw[:-8])
    with pytest.raises(NotReady):
        read_file(meta)
    data.unlink()                                          # write_iq: false
    assert [s.device_iq for s in read_file(meta)] == [None, None]


def test_the_tuned_centre_comes_from_the_preprocessor_s_copy_of_the_metadata(tmp_path):
    freq, _ = scene()
    write_sink(tmp_path / "snippets", freq, "container")
    assert tuned_centre(tmp_path / "snippets") is None
    (tmp_path / "cap.source.sigmf-meta").write_text(json.dumps({"captures": [{"core:frequency": FC}]}))
    assert tuned_centre(tmp_path / "snippets") == FC
    assert all(s.band_center_hz == FC for s in read_folder(tmp_path / "snippets"))
