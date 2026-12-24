"""Whose programme does an FM channel carry (nacw.pipeline.fm_programme), and what the live loop makes of it (phase 11L review)."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.backend import gpu_available
from nacw.pipeline.fm_programme import programme_correlation, verdict
from nacw.pipeline.emitters import fm_peak
from nacw.pipeline.live_emitters import NAMED_SLACK_DB, Band, LiveCover, Spot
from nacw.pipeline.scheduler import LiveClassifier, WindowSource

FS = 384e3


def station(rng, n, fs=FS, dev=60e3):
    """An FM channel at fs with a noise programme of its own (300 Hz to 8 kHz), unit power."""
    B = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    B[(f < 300) | (f > 8e3)] = 0
    a = np.fft.irfft(B, n)
    return np.exp(2j * np.pi * np.cumsum(0.3 * dev * a / a.std()) / fs).astype(np.complex64)


def noise(rng, n, p):
    return (np.sqrt(p / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


@pytest.mark.parametrize("dur", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("xp", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_a_leaked_programme_is_told_from_an_independent_one(dur, xp):
    """Row 0 the strong station; row 1 its programme 20 dB down in noise, as a skirt carries it; row 2 a weak station of its own."""
    if xp == "cupy":
        if not gpu_available():
            pytest.skip("no GPU")
        import cupy as np_
    else:
        np_ = np
    rng = np.random.default_rng(4)
    n = int(dur * FS)
    s = station(rng, n)
    X = np_.asarray(np.stack([s, 0.1 * s + noise(rng, n, 0.005), 0.1 * station(rng, n) + noise(rng, n, 0.005)]))
    leak, own, itself = programme_correlation(X, FS, [(1, 0), (2, 0), (0, 0)])
    assert itself == pytest.approx(1.0, abs=1e-3)
    assert verdict(leak, dur, False) == "same" and verdict(own, dur, False) == "own"


def test_between_the_limits_a_longer_window_decides():
    assert verdict(0.15, 0.25, False) == "unclear" and verdict(0.15, 0.25, True) == "own"
    assert verdict(0.21, 0.25, False) == "unclear" and verdict(0.21, 0.25, True) == "same"
    assert verdict(0.15, 1.0, False) == "same" and verdict(0.04, 1.0, False) == "own"
    assert programme_correlation(np.zeros((2, 10), np.complex64), FS, []) == []


class Em:
    def __init__(self, fc):
        self.fc, self.waveform = fc, "fm_broadcast"


@pytest.mark.parametrize("leaks", [True, False])
def test_the_live_loop_keeps_a_weak_station_and_drops_a_skirt(leaks):
    """A find 400 kHz from a station 20 dB stronger: dropped when it carries that station's programme, kept when it has its own;
    a station already held is not asked again."""
    from nacw.core.channelizer import Channelizer
    from nacw.pipeline import live_emitters as le
    rng = np.random.default_rng(7)
    fs, fc, n = 2.4e6, 95e6, int(0.5 * 2.4e6)
    t = np.arange(n) / fs
    strong = station(rng, n, fs)
    weak = 0.1 * (strong if leaks else station(rng, n, fs))
    x = strong * np.exp(2j * np.pi * -0.3e6 * t) + weak * np.exp(2j * np.pi * 0.1e6 * t) + noise(rng, n, 0.002)
    ch = Channelizer.from_array(x.astype(np.complex64), fs, fc, xp=np)
    live = LiveClassifier({"entries": []})
    b = Band("x", {}, LiveCover(fc, fs, 5e3), sp=le.LiveSpectrum(ch, 0.0, 0.5))
    s = Spot("fm_broadcast", 95.1e6, {}, 95.0e6, 95.2e6, 0.5, n=1)
    found, held = [(s, Em(95.1e6))], [Em(94.7e6)]
    view = WindowSource(ch, 0.0, 0.5)
    assert live._fm_distinct(b, found, held, view) == ([] if leaks else found)
    assert live.stats["emit_skirt_tests"] == 1 and live.stats["emit_skirts"] == int(leaks) and live.skirt_s > 0
    from nacw.core.types import Level
    s.level = Level.VERIFIED
    assert live._fm_distinct(b, found, held, view) == found and live.stats["emit_skirt_tests"] == 1


@pytest.mark.parametrize("dur", [0.3, 1.0])
@pytest.mark.parametrize("leaks", [True, False])
def test_file_mode_judges_a_weak_station_as_the_live_loop_does(leaks, dur, tmp_path):
    """The same find in file mode (phase 19L); without a stronger station within 400 kHz nobody is asked; of two finds one channel apart one stands."""
    from types import SimpleNamespace
    from nacw.core.capture import CaptureIQ
    from nacw.pipeline.emitters import _fm_own
    rng = np.random.default_rng(7)
    fs, fc, n = 2.4e6, 95e6, int(dur * 2.4e6)
    t = np.arange(n) / fs
    strong = station(rng, n, fs)
    weak = 0.1 * (strong if leaks else station(rng, n, fs))
    p = tmp_path / "x.sigmf-data"
    (strong * np.exp(2j * np.pi * -0.3e6 * t) + weak * np.exp(2j * np.pi * 0.1e6 * t) + noise(rng, n, 0.002)).astype(np.complex64).tofile(p)
    cap = CaptureIQ(p, "cf32_le", fs, fc, backend="numpy")

    def find(f, snr=20.0):
        return SimpleNamespace(fc=f, waveform="fm_broadcast", v=SimpleNamespace(measurements={"pilot_snr_db": snr}))
    a = find(95.1e6)
    assert _fm_own(cap, [a], {95.1e6: -20.0, 94.7e6: 0.0}) == ([] if leaks else [a])
    assert _fm_own(cap, [a], {95.1e6: -5.0, 94.7e6: 0.0}) == [a] and _fm_own(cap, [a], {95.1e6: -20.0, 94.3e6: 0.0}) == [a]
    b = find(95.3e6, 10.0)
    assert _fm_own(cap, [a, b], {95.1e6: 0.0, 95.3e6: 0.0}) == [a] and _fm_own(cap, [b], {95.1e6: 0.0, 95.3e6: 0.0}) == []


def test_a_strong_stations_slope_is_no_neighbour():
    """95.9 beside 95.7, which is only the slope of 95.5: searched. 95.7 itself, below 95.5: not. A flat neighbour still counts."""
    lev = {95.3: 5.0, 95.5: 25.0, 95.7: 6.0, 95.9: 5.0, 96.1: 3.0, 96.3: 4.0, 96.5: 4.5}

    class Sp:
        def mean_db(self, lo, hi):
            return lev.get(round(0.5e-6 * (lo + hi), 1), 0.0)
    assert fm_peak(Sp(), 95.9e6) and fm_peak(Sp(), 95.5e6) and not fm_peak(Sp(), 95.7e6) and not fm_peak(Sp(), 96.3e6)


def test_a_named_channel_need_not_win_by_a_hair():
    """101.5 against 101.7 in one scan: 0.2 dB decides nothing about a channel the detector named; 4 dB does."""
    class Sp:
        def __init__(self, d):
            self.lev = {101.3: -1.0, 101.5: 0.0, 101.7: d}

        def mean_db(self, lo, hi):
            return self.lev.get(round(0.5e-6 * (lo + hi), 1), -2.0)
    assert not fm_peak(Sp(0.2), 101.5e6) and fm_peak(Sp(0.2), 101.5e6, NAMED_SLACK_DB) and not fm_peak(Sp(4.0), 101.5e6, NAMED_SLACK_DB)


def test_of_two_finds_one_channel_apart_the_stronger_pilot_stands():
    class V:
        def __init__(self, snr):
            self.measurements = {"pilot_snr_db": snr}

    def em(fc, snr):
        e = Em(fc)
        e.v = V(snr)
        return e

    class Sp:
        def mean_db(self, lo, hi):
            return 0.0
    live = LiveClassifier({"entries": []})
    b = Band("x", {}, LiveCover(101e6, 2.4e6, 5e3), sp=Sp())
    spot = lambda f: Spot("fm_broadcast", f, {}, f - 1e5, f + 1e5, 0.5, n=1)      # noqa: E731
    a, c = (spot(101.5e6), em(101.5e6, 14.0)), (spot(101.7e6), em(101.7e6, 11.0))
    assert live._fm_distinct(b, [a, c], [], None) == [a]
    assert live._fm_distinct(b, [c], [em(101.5e6, 14.0)], None) == [] and live._fm_distinct(b, [a], [em(101.1e6, 14.0)], None) == [a]
