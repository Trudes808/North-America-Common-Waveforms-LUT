"""A stage whose signature needs more signal than the analysed part of a recording holds (phase 6G, item 3).

CaptureIQ analyses at most MAX_SAMPLES of a recording (64 Mi samples: 0.137 s of a 491.52 MSps second). The NWR verifier
needs 0.2 s (`min_duration_s`), and the real 162.400 MHz station of the X410 VHF look verifies only from about 0.5 s
of its voice, so the file pipeline never verified it: the verifier skipped every cut (and said "box centre not on a
channel"). An emission over the whole recording now gets such a band cut from the whole recording
(`CaptureIQ.whole()`, `Emission.extract_cached(min_s=...)`); a window given explicitly is never extended, and a stage
without a minimum duration keeps the analysed part.

    python -m pytest -q tests/test_long_signatures.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.backend import gpu_available
from nacw.core.capture import CaptureIQ
from nacw.core.types import Emission
from nacw.pipeline import cascade
from nacw.stage2_verify.waveforms import noaa_weather_radio as s2
from nacw.stage3_demod.waveforms import noaa_weather_radio as s3
from nacw.synth.waveforms._base import add_noise, resample_complex
from nacw.synth.waveforms.noaa_weather_radio import nwr_audio

RATE = 1e6                     # the test recording: 1 s at 1 MSps, the NWR channel 200 kHz above its centre
DUR = 1.0
CH = s2.NWR_CHANNELS_HZ[0]     # 162.400 MHz
FC_CAP = CH - 200e3
ANALYSED = 150_000             # the reader's max_samples: 0.15 s, shorter than the verifier's 0.2 s

BACKENDS = [pytest.param(None, id="legacy"), pytest.param("numpy", id="numpy"),
            pytest.param("cupy", id="cupy", marks=pytest.mark.gpu)]


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """NBFM voice on 162.400 MHz at 25 dB over 16 kHz, 1 s, written as cf32_le."""
    rng = np.random.default_rng(61)
    fs_a = 50e3
    dev, _ = nwr_audio(rng, fs_a, DUR, "voice")
    x = np.exp(2j * np.pi * np.cumsum(dev) / fs_a).astype(np.complex64)
    x = resample_complex(x, fs_a, RATE)[: int(DUR * RATE)]
    x = (x * np.exp(2j * np.pi * (CH - FC_CAP) * np.arange(len(x)) / RATE)).astype(np.complex64)
    x = add_noise(x, RATE, 16e3, 25.0, rng).astype(np.complex64)
    path = tmp_path_factory.mktemp("long") / "nwr.sigmf-data"
    x.tofile(path)
    return path


def _reader(path, backend, max_samples=ANALYSED):
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    return CaptureIQ(path, "cf32_le", RATE, FC_CAP, max_samples=max_samples, backend=backend)


def _box(cap, t1=None):
    return Emission(source=cap, f_lo=CH - 6e3, f_hi=CH + 6e3, t1=t1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_whole_reads_past_the_analysed_part(recording, backend):
    cap = _reader(recording, backend)
    assert cap.duration == pytest.approx(ANALYSED / RATE)
    w = cap.whole()
    assert w is not cap and w.n == w.n_total == int(DUR * RATE) and w.backend == backend
    assert cap.whole() is w                                     # created once
    full = _reader(recording, backend, max_samples=10 ** 8)
    assert full.whole() is full                                 # nothing beyond the analysed part
    y_short, fs, _ = cap.extract(CH, 25e3, 2.0)
    y_long, fs2, _ = w.extract(CH, 25e3, 2.0)
    assert fs2 == fs and len(y_short) == int(ANALYSED / RATE * fs) and len(y_long) == int(DUR * fs)
    # the same band: equal up to the brick-wall filter's leakage of the samples past the analysed end (zero in the short cut)
    np.testing.assert_allclose(y_long[: len(y_short) // 2], y_short[: len(y_short) // 2], rtol=0, atol=2e-2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_nwr_verifies_from_the_whole_recording(recording, backend):
    """The pipeline's call (cascade.run_stages on a whole-recording emission): verified on the whole second, and the
    demodulator decodes the same cut. Before the fix the verifier skipped."""
    cap = _reader(recording, backend)
    em = _box(cap)
    v, d = cascade.run_stages("noaa_weather_radio", em)
    assert v.attempted and v.verified, v.evidence
    assert v.events and v.events[0].t1 - v.events[0].t0 == pytest.approx(DUR, abs=0.01)
    key = next(k for k in em.cache if k[0] == "extract")
    y, fs, _ = em.cache[key]
    assert len(y) == pytest.approx(DUR * fs, abs=2)
    assert d is not None and d.attempted


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_explicit_window_is_not_extended(recording, backend):
    """A window given explicitly (a live detection) stays as asked: too short is a skip that says so."""
    cap = _reader(recording, backend)
    v = s2.VERIFIER.verify(_box(cap, t1=0.1))
    assert not v.attempted and "a cut of 0.100 s, the signature needs 0.2 s" in v.evidence, v.evidence
    assert not s3.DEMODULATOR.demod(_box(cap, t1=0.1), None).ok


def test_a_stage_without_a_minimum_keeps_the_analysed_part(recording):
    cap = _reader(recording, "numpy")
    em = _box(cap)
    y, fs, _ = em.extract_cached(CH, 25e3, 2.0)
    assert len(y) == int(ANALYSED / RATE * fs)
    y, fs, _ = em.extract_cached(CH, 25e3, 2.0, min_s=0.1)          # the analysed part is long enough: unchanged
    assert len(y) == int(ANALYSED / RATE * fs)
    y, fs, _ = em.extract_cached(CH, 25e3, 2.0, min_s=0.5)          # needs more: the whole recording, same key
    assert len(y) == int(DUR * fs)
    assert len(em.extract_cached(CH, 25e3, 2.0)[0]) == int(DUR * fs)


@pytest.mark.data
@pytest.mark.slow
def test_x410_vhf_nwr_station_verifies_through_the_pipeline_reader():
    """The X410 VHF look (491.52 MSps, 1 s): with the pipeline's own reader (default max_samples, 0.137 s analysed) the
    162.400 MHz station verifies as a split sub-channel's emission does; 162.475 MHz (noise) does not."""
    import json
    from pathlib import Path

    from nacw.stage1_lut.measure_batch import extract_backend
    from tests._helpers import ood_roots
    rel = "x410_491_2026-11-16/x410_atsc_tv_vhf_high_4.24-495.76MHz_c250M_r491p52M_g40_ch0"
    d = next((Path(r) / rel for r in ood_roots() if (Path(r) / rel).is_dir()), None)
    if d is None:
        pytest.skip(f"{rel} not found")
    meta = json.load(open(next(d.glob("*.sigmf-meta"))))
    g = meta["global"]
    cap = CaptureIQ(next(d.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"], meta["captures"][0]["core:frequency"],
                    backend=extract_backend())
    assert cap.duration < s2.VERIFIER.min_duration_s
    for ch, want in ((162.400e6, True), (162.475e6, False)):
        v, _ = cascade.run_stages("noaa_weather_radio", Emission(source=cap, f_lo=ch - 6e3, f_hi=ch + 6e3))
        assert v.attempted and v.verified == want, (ch, v.evidence)
