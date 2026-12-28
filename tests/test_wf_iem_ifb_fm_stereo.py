"""Stereo in-ear monitors: the pilot's bound and conditions, and the border with FM broadcast, whose multiplex is the same."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import iem_ifb_fm_stereo as s2
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only
from nacw.synth.waveforms.iem_ifb_fm_stereo import monitor
from tests._stages import foreign_case

V, D, FM = registry.verifier("iem_ifb_fm_stereo"), registry.demodulator("iem_ifb_fm_stereo"), registry.verifier("fm_broadcast")
FS, FC = 600e3, 540.2e6


def case(x, snr=20.0, fc=FC, seed=0):
    return Case(add_noise(np.asarray(x, dtype=np.complex64), FS, 200e3, snr, np.random.default_rng(seed), 1.0), FS, fc, 200e3)


def test_the_bound_covers_noise():
    lp = []
    for k in range(8):
        rng = np.random.default_rng(k)
        lp += [q.log10_p() for q in s2.search(np.stack([noise_only(8000, rng) for _ in range(100)]), 4e5)[1]]
    lp = np.array(lp)
    for q in (-1.0, -2.0):
        assert (lp <= q).mean() <= 1.2 * 10 ** q + 2 * (10 ** q / len(lp)) ** 0.5, q
    assert lp.min() > -4


@pytest.mark.parametrize("offset", (-60e3, 0.0, 45e3))
def test_a_monitor_verifies_off_the_box_s_centre_and_never_more(offset):
    x = monitor(np.random.default_rng(3), FS, 0.05)
    c = case(x * np.exp(2j * np.pi * offset * np.arange(len(x)) / FS), 15.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and abs(v.measurements["pilot_deviation_hz"] - 5e3) < 500 and abs(v.measurements["carrier_offset_hz"] - offset) < 6e3, v.evidence
    assert ladder(0.5, v, d)[0] == Level.VERIFIED and not d.ok and d.integrity_bits == 0
    assert not any(np.ndim(q) for q in d.fields.values())


def test_the_subcarrier_is_in_the_bound():
    """The pilot's place and level alone are not enough at 20 dB and 0.1 s, and a mono mix has nothing else (what chance gives it is counted); the difference signal verifies the same look."""
    mono, wide = (V.verify(emission(case(monitor(np.random.default_rng(4), FS, 0.1, width=w)))) for w in (0.0, 0.8))
    alone = [v.measurements["log10_p_line"] - v.measurements["log10_p_subcarrier"] for v in (mono, wide)]
    assert all(-4 < x < -3 for x in alone) and mono.measurements["log10_p_subcarrier"] > -1.5 and wide.verified and wide.measurements["log10_p_subcarrier"] < -5, (mono.evidence, wide.evidence)
    assert wide.log10_pfa == pytest.approx(max(wide.measurements["log10_p_noise"], wide.measurements["log10_p_line"]), abs=0.01)


@pytest.mark.parametrize("kind", ("nothing", "not locked", "a quarter turn off", "distorted"))
def test_what_is_not_locked_counts_for_nothing(kind):
    """150 carriers of 30 ms with a line at 19 kHz and, about 38 kHz, no signal, one of a free phase, one with m(t) cos(2 p), or what a receiver's distortion makes of a mono programme."""
    rng, t, lp = np.random.default_rng(6), np.arange(int(0.03 * FS)) / FS, []
    from nacw.synth.waveforms.iem_ifb_fm_stereo import music
    for _ in range(15):
        X = []
        for _ in range(10):
            p = 2 * np.pi * 19e3 * t + rng.uniform(0, 2 * np.pi)
            f = 8e3 * music(rng, FS, len(t)) + 4e3 * np.sin(p)
            m = 4e3 * music(rng, FS, len(t))
            f = f + {"nothing": 0.0, "not locked": m * np.sin(2 * np.pi * 38e3 * t + rng.uniform(0, 2 * np.pi)), "a quarter turn off": m * np.cos(2 * p), "distorted": f ** 2 / 60e3}[kind]
            X.append(np.exp(2j * np.pi * np.cumsum(f) / FS))
        X = np.array(X)
        X = X + np.sqrt(0.5 * FS / 200e3 / 100) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
        lp += [q[0] for q in s2.search(X.astype(np.complex64), FS)[2]]
    lp = np.array(lp)
    if kind == "not locked":                    # one free phase a carrier: the pairs agree with each other, and with the pilot as often as chance has it, half of the time
        assert 0.2 < (lp < -1).mean() < 0.7
    else:
        assert (lp <= -1).mean() <= 0.1 and (lp <= -2).mean() <= 0.02, np.sort(lp)[:5]


def test_the_band_divides_monitors_from_stations():
    """The same samples: a monitor at 540.1 MHz, nobody's there as FM broadcast; at 98.1 MHz only fm_broadcast may look."""
    x = monitor(np.random.default_rng(5), FS, 0.3)
    up, down = case(x, fc=540.1e6), case(x, fc=98.1e6)
    assert V.verify(emission(up)).verified and not FM.verify(emission(up)).attempted
    assert not V.verify(emission(down)).attempted and FM.verify(emission(down)).attempted


def test_a_station_moved_to_the_television_band_is_no_monitor():
    """What else tells them apart: the pilot of a station is 6.0 to 7.5 kHz of deviation (a studio link carries it so at 944 to 952 MHz)."""
    for pilot in (6.0e3, 7.5e3):
        v = V.verify(emission(case(monitor(np.random.default_rng(6), FS, 0.1, dev=75e3, pilot_dev=pilot), fc=947.0e6)))
        assert v.attempted and not v.verified and "broadcast station's pilot" in v.evidence, v.evidence


def test_a_studio_link_at_low_deviation_is_taken_for_a_monitor():
    """A declared limit, not a wish: a station's multiplex (its own transmitter's, with RDS) on a studio link at 947 MHz. With the deviation of the air signal its pilot gives it away; set to 50 kHz it
    is a monitor in everything this verifier reads (57 kHz is not read). It may not be more than verified, and the pair is in HARD_LIMITS."""
    from nacw.synth import modulators
    from tests.test_negative_sets import HARD_LIMITS
    assert ("iem_ifb_fm_stereo", "stereo studio link at low deviation") in HARD_LIMITS
    for dev, taken in ((75e3, False), (50e3, True)):
        for k in range(3):
            x = modulators.fm_stereo(FS, 0.1, 15e3, True, True, False, dev_hz=dev, rng=np.random.default_rng(k))
            c = case(x, 25.0, fc=947.0e6)
            v = V.verify(emission(c))
            assert v.verified == taken, (dev, v.evidence)
            assert ladder(0.5, v, D.demod(emission(c), v))[0] <= Level.VERIFIED


def test_lines_of_another_origin():
    t = np.arange(int(0.1 * FS)) / FS
    fm = lambda f: np.exp(2j * np.pi * np.cumsum(f) / FS)                                # noqa: E731
    p = np.sin(2 * np.pi * 19e3 * t)
    for name, x, why in (("a carrier", np.ones(len(t)), ""), ("9 Hz off", fm(4e3 * np.sin(2 * np.pi * 19009.0 * t)), "Hz off"), ("a comb", fm(4e3 * p + 4e3 * np.sin(2 * np.pi * 18e3 * t)), "another line"),
                         ("faint", fm(1e3 * p), "pilot deviation"), ("keyed", np.where(np.mod(t, 0.02) < 0.01, fm(4e3 * p), 0), "")):
        v = V.verify(emission(case(x, 25.0)))
        assert v.attempted and not v.verified and why in v.evidence, (name, v.evidence)


NEAR = ("atsc_tv", "atsc3_tv", "lmr_analog_nbfm", "noaa_weather_radio", "p25_phase1", "wireless_mic_uhf")


@pytest.mark.parametrize("other", NEAR)
def test_neighbours_both_ways(other):
    for k in range(3):
        v = V.verify(emission(foreign_case("iem_ifb_fm_stereo", other, np.random.default_rng(k), 25.0)))
        assert v.attempted and not v.verified, v.evidence
        v = registry.verifier(other).verify(emission(foreign_case(other, "iem_ifb_fm_stereo", np.random.default_rng(k), 25.0)))
        assert v.attempted and not v.verified, v.evidence


def test_the_look_up_names_both_waveforms():
    from nacw.core.library import entry_by_id, load_library
    assert entry_by_id(load_library())["wireless_mic_uhf"]["waveforms"] == ["wireless_mic_uhf", "iem_ifb_fm_stereo"]


def test_carriers_under_one_box_are_found_apart(tmp_path):
    """Two microphones and a monitor in a vacant channel that the detector drew as one box, 8 MSps, all off the look's centre: file mode finds the monitor on its own carrier. A microphone's tone cannot pay for a search over channels and is not looked for."""
    from nacw.core.library import load_library
    from nacw.synth.waveforms.wireless_mic_uhf import microphone
    from tests import test_emitters as te
    want = {522.125: "wireless_mic_uhf", 523.4: "wireless_mic_uhf", 523.8: "iem_ifb_fm_stereo"}
    rng, n, fc = np.random.default_rng(5), int(te.DUR * te.FS), 525e6
    t = np.arange(n) / te.FS
    x = noise_only(n, rng)
    for (f, w), tone in zip(want.items(), (32768.0, 26784.3, None)):
        y = microphone(rng, te.FS, te.DUR, tone, 4e3, 40e3) if tone else monitor(rng, te.FS, te.DUR)
        x = x + np.sqrt(100 * 200e3 / te.FS) * y[:n] * np.exp(2j * np.pi * (f * 1e6 - fc) * t)
    p = tmp_path / "mics.sigmf-data"
    (0.01 * x).astype(np.complex64).tofile(p)
    _, rows, found = te.classify(te.capture(p, fc, [(522.0e6, 523.95e6)]), load_library())
    assert sorted((e.waveform, round(e.fc / 1e6, 1)) for e in found) == [("iem_ifb_fm_stereo", 523.8)]
    assert all(e.level == Level.VERIFIED for e in found)
