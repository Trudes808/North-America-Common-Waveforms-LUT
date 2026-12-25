"""The wide stream put together from snippets (nacw.integrations.argus.stream) and the model of ARGUS's snipper (snipper).

The last test (`data`) compares with ARGUS itself: its recorded snippets against the wide recordings they were cut from."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core.backend import to_host
from nacw.core.capture import CaptureIQ
from nacw.core.channelizer import CHUNK, Channelizer
from nacw.integrations.argus.snipper import Fir, SnipperConfig, ddc
from nacw.integrations.argus.stream import PTS, Snip, SnippetStream
from tests._argus import noise, snip, time_only
from tests._helpers import SHARED_OOD

FS, FC = 20e6, 2440e6
BACKENDS = ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)]


def tone_burst(rng, n, f, power=1.0, width=200e3):
    """Band-limited noise around f: a signal whose every sample matters."""
    X = np.fft.fft(noise(rng, n))
    X[np.abs(np.fft.fftfreq(n, 1 / FS)) > 0.5 * width] = 0
    y = np.fft.ifft(X)
    y *= np.sqrt(power / np.mean(np.abs(y) ** 2))
    return (y * np.exp(2j * np.pi * f / FS * np.arange(n))).astype(np.complex64)


def add(st, snips):
    xp = st.channelizer().xp
    return st.add([(s.orig_sample_start, xp.asarray(s.device_iq), s.sample_rate_hz, s.center_freq_hz, [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations], i)
                   for i, s in enumerate(snips)])


def like(a, b) -> float:
    a, b = to_host(a), to_host(b)
    return abs(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


def test_the_low_pass_model_is_the_filter():
    for taps in (129, 1001):
        f = Fir(0.02 * FS, FS, taps)
        h, x = f.coefficients().astype(float), np.linspace(-0.5, 0.499, 400)
        want = np.array([np.sum(h * np.cos(2 * np.pi * v * (np.arange(taps) - taps // 2))) for v in x])
        assert np.abs(f.gain(x) - want).max() < 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_snippets_go_back_to_their_place_in_time_and_frequency(backend):
    """Three consecutive cuts of one emitter (frame edges) read back as the emitter: band, time, phase and level."""
    rng = np.random.default_rng(1)
    n = 3 << 20
    x = tone_burst(rng, n, 4.3e6, 1.0, 2.0e6) + noise(rng, n, 1e-3)
    ref = Channelizer.from_array(x, FS, FC, xp=np)
    st = SnippetStream(FS, FC, backend=backend)
    edges = [100_000, 1_200_000, 2_100_001, 3_000_000]
    for a, b in zip(edges[:-1], edges[1:]):
        used = add(st, [snip(x, FS, FC, FC + 3.1e6, FC + 5.5e6, a, b - a)])
        assert used == [1.0]
    for t0, t1 in ((0.01, 0.05), (0.05, 0.12), (0.02, 0.14)):
        y, fs, ts = st.extract(FC + 4.3e6, 1.5e6, 2.0, t0, t1)
        z, fs2, ts2 = ref.extract(FC + 4.3e6, 1.5e6, 2.0, t0, t1)
        y, z = to_host(y), to_host(z)
        assert (fs, ts, len(y)) == (fs2, ts2, len(z))
        assert like(y, z) > 0.999 and abs(np.vdot(z, y) / np.vdot(z, z).real - 1.0) < 0.01


@pytest.mark.parametrize("backend", BACKENDS)
def test_time_only_snippets_are_the_band_itself(backend):
    rng = np.random.default_rng(2)
    x = noise(rng, 1 << 21)
    st = SnippetStream(FS, FC, backend=backend)
    add(st, [time_only(x, FS, FC, [(FC - 1e6, FC + 1e6)], 50_000, 1_500_000)])
    ref = Channelizer.from_array(x, FS, FC, xp=np)
    y, _, _ = st.extract(FC - 7e6, 1e6, 2.0, 0.01, 0.07)
    z, _, _ = ref.extract(FC - 7e6, 1e6, 2.0, 0.01, 0.07)
    assert like(y, z) > 0.9999


@pytest.mark.parametrize("backend", BACKENDS)
def test_what_was_not_delivered_is_noise_at_the_floor_and_never_zero(backend):
    """Beside, before and after a snippet: noise as strong as the snippets' own floor (1.5 dB), Gaussian, without a pattern that repeats."""
    rng = np.random.default_rng(3)
    n = 4 << 20
    x = tone_burst(rng, n, -5e6, 0.5, 200e3) + noise(rng, n, 0.01)
    st = SnippetStream(FS, FC, backend=backend)
    add(st, [snip(x, FS, FC, FC - 5.75e6, FC - 4.25e6, 1 << 20, 1 << 20)])
    want = 0.01
    for f, t0, t1 in ((FC + 3e6, 0.0, 0.2), (FC - 5e6, 0.0, 0.05), (FC - 5e6, 0.11, 0.2)):
        y = to_host(st.extract(f, 1e6, 1.0, t0, t1)[0])
        p = np.mean(np.abs(y) ** 2) * (FS / 1.25e6)
        assert abs(10 * np.log10(p / want)) < 1.5
        assert np.mean(np.abs(y) < 1e-3 * np.sqrt(np.mean(np.abs(y) ** 2))) < 1e-3
        assert np.mean(np.abs(y) ** 4) / np.mean(np.abs(y) ** 2) ** 2 == pytest.approx(2.0, abs=0.15)
        half = len(y) // 2
        assert np.abs(np.fft.ifft(np.fft.fft(y[:half]) * np.conj(np.fft.fft(y[half: 2 * half])))).max() < 0.05 * np.sum(np.abs(y[:half]) ** 2)


def test_a_neighbour_that_folds_in_is_not_read_at_the_wrong_frequency():
    """A strong emitter 450 kHz beside a narrow box folds into its snippet (129 taps at 20 MSps let it through). With a box of its own it
    is known to be there, and the frequencies it lands on are not used."""
    rng = np.random.default_rng(4)
    n = 1 << 20
    strong = tone_burst(rng, n, 2.45e6, 100.0, 50e3)
    x = strong + noise(rng, n, 1e-3)
    weak, near = (FC + 1.9e6, FC + 2.1e6), (FC + 2.3e6, FC + 2.5e6)
    s = [snip(x, FS, FC, *b, 0, n) for b in (weak, near)]
    r = s[0].sample_rate_hz
    lands = FC + 2.45e6 - round((2.45e6 - 2.0e6) / r) * r                # where the image of the strong one lies in the weak box's snippet
    assert weak[0] < lands < weak[1]
    P = lambda st, f: float(np.mean(np.abs(to_host(st.extract(f, 40e3, 1.0, 0.0, n / FS)[0])) ** 2))              # noqa: E731
    keep, drop = SnippetStream(FS, FC, backend="numpy", fold_db=60.0), SnippetStream(FS, FC, backend="numpy")
    assert add(keep, s) == [1.0, 1.0]
    used = add(drop, s)
    assert used[0] < 0.9 and used[1] == 1.0
    empty = P(keep, FC + 2.05e6)
    assert P(keep, lands) > 30.0 * empty and P(drop, lands) < 0.1 * P(keep, lands)        # its image, and noise in its place
    assert P(drop, FC + 2.45e6) == pytest.approx(P(keep, FC + 2.45e6), rel=0.01)
    alone = SnippetStream(FS, FC, backend="numpy")
    assert add(alone, s[:1]) == [1.0]                                  # nothing else detected there: the box keeps its samples


def test_overlapping_boxes_count_once():
    rng = np.random.default_rng(5)
    n = 1 << 20
    x = tone_burst(rng, n, 1e6, 1.0, 3e6)
    st = SnippetStream(FS, FC, backend="numpy")
    used = add(st, [snip(x, FS, FC, FC - 1e6, FC + 3e6, 0, n), snip(x, FS, FC, FC + 0.5e6, FC + 1.5e6, 1000, n - 5000)])
    assert used[0] == 1.0 and used[1] < 0.05
    y, _, _ = st.extract(FC + 1e6, 0.8e6, 1.0, 0.0, n / FS)
    z, _, _ = Channelizer.from_array(x, FS, FC, xp=np).extract(FC + 1e6, 0.8e6, 1.0, 0.0, n / FS)
    assert np.mean(np.abs(y) ** 2) == pytest.approx(np.mean(np.abs(z) ** 2), rel=0.02)


def test_a_chunk_read_before_its_snippets_came_is_made_again():
    rng = np.random.default_rng(6)
    n = 1 << 20
    x = tone_burst(rng, n, 0.0, 1.0, 1e6)
    st = SnippetStream(FS, FC, backend="numpy")
    add(st, [snip(x, FS, FC, FC - 1e6, FC + 1e6, 0, n // 2)])
    before = st.extract(FC, 1e6, 2.0, 0.55 * n / FS, 0.95 * n / FS)[0]
    add(st, [snip(x, FS, FC, FC - 1e6, FC + 1e6, n // 2, n // 2)])
    after = st.extract(FC, 1e6, 2.0, 0.55 * n / FS, 0.95 * n / FS)[0]
    z = Channelizer.from_array(x, FS, FC, xp=np).extract(FC, 1e6, 2.0, 0.55 * n / FS, 0.95 * n / FS)[0]
    assert like(before, z) < 0.1 and like(after, z) > 0.99


def test_buffers_are_let_go_by_age_and_by_size_and_said_to_be():
    gone = []
    st = SnippetStream(FS, FC, backend="numpy", hold_s=0.1, on_release=gone.append)
    for k in range(6):
        st.add([(k * 1_000_000, np.zeros(1000, np.complex64), FS / 1000, FC, [(FC - 8e3, FC + 8e3)], f"s{k}")])
    assert gone == ["s0", "s1", "s2"] and len(st.snips) == 3 and st.held_s == pytest.approx(0.15)
    st = SnippetStream(FS, FC, backend="numpy", hold_s=100.0, hold_bytes=20_000, on_release=gone.append)
    for k in range(4):
        st.add([(k * 1_000_000, np.zeros(1000, np.complex64), FS / 1000, FC, [(FC - 8e3, FC + 8e3)], f"b{k}")])
    assert gone[3:] == ["b0", "b1"] and st.held_bytes == 16_000
    st.release_all()
    assert gone[5:] == ["b2", "b3"] and st.held_bytes == 0


def test_it_is_a_recording_to_the_loop():
    st = SnippetStream(FS, FC, backend="numpy")
    assert isinstance(st, CaptureIQ) and st.whole() is st and st.channelizer() is st.channelizer(np)
    assert st.duration > 1e6


@pytest.mark.gpu
def test_numpy_and_cupy_agree():
    rng = np.random.default_rng(7)
    n = 1 << 21
    x = tone_burst(rng, n, 4e6, 1.0, 1e6) + noise(rng, n, 0.01)
    snips = [snip(x, FS, FC, FC + 3.3e6, FC + 4.7e6, 0, n), snip(x, FS, FC, FC - 3e6, FC - 2.9e6, 5000, n // 3), snip(x, FS, FC, FC - 8e6, FC + 1e6, n // 2, n // 4)]
    out = {}
    for be in ("numpy", "cupy"):
        st = SnippetStream(FS, FC, backend=be)
        add(st, snips)
        out[be] = [to_host(st.extract(FC + 4e6, 1e6, 2.0, 0.0, 0.1)[0]), st.channelizer().floor]
    assert like(out["numpy"][0], out["cupy"][0]) > 0.999                                 # (the noise in the gaps is each backend's own)
    assert out["cupy"][1] == pytest.approx(out["numpy"][1], rel=0.05)


@pytest.mark.data
@pytest.mark.parametrize("name", ["n320_wifi_2g4_2387-2487MHz_c2437M_r100M_g50_ch0", "n320_fm_broadcast_73-123MHz_c98M_r50M_g40_ch1"])
def test_the_model_reproduces_the_recorded_snippets(name):
    """`ddc` on the wide recording gives the samples ARGUS's sink wrote, and the stream made of those samples gives the recording back."""
    wide = SHARED_OOD / "lut_sweep_2026-11-10" / name / f"{name}.sigmf-data"
    folder = SHARED_OOD / "lut_sweep_2026-11-10_preprocessed_m12s" / name / name / "snippets"
    if not wide.exists() or not folder.is_dir():
        pytest.skip("recordings not here")
    j = json.loads(wide.with_suffix(".sigmf-meta").read_text())
    rate, fc = float(j["global"]["core:sample_rate"]), float(j["captures"][0]["core:frequency"])
    from nacw.integrations.argus.sink import read_file
    mm = np.memmap(wide, dtype="<i2", mode="r")
    metas = sorted(folder.glob("*.sigmf-meta"))
    worst = 1.0
    for m in metas[:: max(1, len(metas) // 25)]:
        s = read_file(m, fc)[0]
        raw = np.array(mm[2 * s.orig_sample_start: 2 * (s.orig_sample_start + s.orig_sample_count)]).astype(np.float32) / 32768
        a = s.annotations[0]
        y, q = ddc(raw.view(np.complex64), s.center_freq_hz - fc, rate, a.freq_upper_hz - a.freq_lower_hz, SnipperConfig())
        assert q == s.decimation and len(y) == s.n_iq
        worst = min(worst, like(y, s.device_iq))
    assert worst > 0.9999


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_box_too_wide_to_be_decimated_covers_its_own_band_only(backend):
    """A box of 60 % of the band is cut at the full rate (decimation 1) but low-passed all the same: what lies beside it comes from the others."""
    rng = np.random.default_rng(8)
    n = 1 << 20
    x = tone_burst(rng, n, -3e6, 1.0, 11e6) + tone_burst(rng, n, 8e6, 1.0, 1e6) + noise(rng, n, 1e-3)
    st = SnippetStream(FS, FC, backend=backend)
    s = [snip(x, FS, FC, FC - 9e6, FC + 3e6, 0, n), snip(x, FS, FC, FC + 7e6, FC + 9e6, 0, n)]
    assert s[0].decimation == 1 and add(st, s) == [1.0, 1.0]
    ref = Channelizer.from_array(x, FS, FC, xp=np)
    for f, w in ((-3e6, 9e6), (8e6, 0.9e6)):
        y, z = to_host(st.extract(FC + f, w, 1.0, 0.0, n / FS)[0]), ref.extract(FC + f, w, 1.0, 0.0, n / FS)[0]
        assert like(y, z) > 0.995 and np.vdot(y, y).real == pytest.approx(np.vdot(z, z).real, rel=0.02)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_mixers_rounding_makes_no_second_signal(backend):
    """Phase 19L: late in a wide snippet the mixer's float32 phase moves in steps of 1/4 rad and a strong tone has images 28 dB down, MHz away. The stream undoes the steps; for an ARGUS
    without them (mixer_float32 False) it undoes nothing."""
    n = 1 << 22
    x = np.exp(2j * np.pi * -4e6 / FS * np.arange(n)).astype(np.complex64)

    def images_db(cut: SnipperConfig, read: SnipperConfig) -> float:
        st = SnippetStream(FS, FC, backend=backend, snipper=read)
        s = snip(x, FS, FC, FC - 9e6, FC + 3e6, 0, n, cfg=cut)
        assert s.decimation == 1
        add(st, [s])
        y = to_host(st.extract(FC - 3e6, 11e6, 1.0, 0.8 * n / FS, 0.95 * n / FS)[0])
        X, f = np.abs(np.fft.fft(y * np.hanning(len(y)))), np.fft.fftfreq(len(y))
        return 20 * np.log10(X[np.abs(f - f[X.argmax()]) > 0.02].max() / X.max())
    old, new = SnipperConfig(), SnipperConfig(mixer_float32=False)
    assert images_db(old, new) > -35 and images_db(old, old) < -50 and images_db(new, new) < -50


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_times_of_the_boxes_in_a_time_only_snippet(backend):
    from nacw.integrations.argus.on_times import on_times
    rng = np.random.default_rng(9)
    n, F = 400 * 1024, 1024
    x = noise(rng, n, 1e-2)
    for f, a, b in ((2e6, 50, 70), (2e6, 200, 260), (-4e6, 100, 130)):
        x[a * F: b * F] += tone_burst(rng, (b - a) * F, f, 1.0, 1e6)
    x += tone_burst(rng, n, 8e6, 1.0, 1e6)
    for a in range(0, 400, 50):                            # a TDD carrier, on 37 of 50 rows
        x[a * F: (a + 37) * F] += tone_burst(rng, 37 * F, -8e6, 1.0, 1e6)
    y = tone_burst(rng, n, -2e6, 1.0, 1e6)                 # an OFDM carrier: every third row 10 dB down, never off
    y[(np.arange(n) // F) % 3 != 0] *= 0.3
    x += y
    if backend == "cupy":
        import cupy as cp
        x = cp.asarray(x)
    e = lambda f: ((f - 0.6e6) / FS, (f + 0.6e6) / FS)                                                   # noqa: E731
    got = on_times(x, [e(2e6), e(-4e6), e(2e6), e(8e6), e(5e6), e(-8e6), e(-2e6)], F)
    assert [(a // F, b // F) for a, b in got] == [(50, 70), (100, 130), (200, 260), (0, 400), (0, 400), (0, 387), (0, 400)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_cut_s_spectrum_does_not_depend_on_its_batch(backend):
    """A long cut with few bins beside a short one with many (phase 18I: the transform was sized by each cut alone, and the long one's spectrum came out wrong)."""
    rng, D = np.random.default_rng(2), 40
    st = SnippetStream(FS, FC, backend=backend)
    xp = st._ch.xp
    cuts = []
    for n, nb, nu in ((60000 // D * 16, 1000, 0.1), (1000, 23000, -0.2)):
        s = Snip(5000, xp.asarray(noise(rng, n)), D, nu, 0.5 * nb / CHUNK, nu - 0.5 * nb / CHUNK, nu + 0.5 * nb / CHUNK, np.ones(PTS), None, None)
        cuts.append((s, 0, n, int(np.ceil((nu - s.half) * CHUNK)), nb, np.ones(PTS, bool)))
    L = max(1 << int(np.ceil(np.log2(j[2] + j[4]))) for j in cuts)
    assert max(j[2] for j in cuts) + max(j[4] for j in cuts) > L                      # together they do not fit where each fits alone

    def spectra(js):
        (_, v), _ = st._ch._czt(js, L, 0, False)
        return np.asarray(v.get() if xp is not np else v).reshape(-1, max(j[4] for j in js))
    both = spectra(cuts)
    for r, j in enumerate(cuts):
        alone = spectra([j])[0]
        assert np.sum(np.abs(both[r, : j[4]] - alone) ** 2) < 1e-6 * np.sum(np.abs(alone) ** 2)
        # ... and it is the spectrum: the transform written out at a few of its bins
        k = np.array([0, j[4] // 3, j[4] - 1])
        x, t = np.asarray(j[0].iq.get() if xp is not np else j[0].iq), np.arange(j[2]) * D
        want = D * (x[None, :] * np.exp(2j * np.pi * (j[0].nu * t[None, :] - (j[3] + k)[:, None] / CHUNK * (j[0].s0 + t)[None, :]))).sum(axis=1)
        assert np.allclose(alone[k], want, rtol=1e-2, atol=1e-2 * np.abs(want).max())
