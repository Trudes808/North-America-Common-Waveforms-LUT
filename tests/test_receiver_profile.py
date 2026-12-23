"""A receiver's profile (phase 12G, nacw/pipeline/receiver_profile.py): what looks at several tunings tell about each line, what the profile
then names at a tuning never looked at, and that file mode writes "the receiver" only with one."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.pipeline import artefacts as af
from nacw.pipeline import receiver_profile as rp
from nacw.pipeline.boxes import BoxLabel

RATE, CLOCK, DF = 200e6, 200e6, 381.5
FIXED = [122.88e6 * k for k in range(4, 26)] + [2407.9974e6]
KS, OFFSET, LEAK = (2, 3, -5), 2.2198e6, 0.0


def wrap(k, fc):
    return (k * fc + 0.5 * CLOCK) % CLOCK - 0.5 * CLOCK


def look(fc, rng, leak=LEAK, extra=()):
    lo = fc + leak
    f = [x for x in FIXED if abs(x - fc) < 0.5 * RATE] + [lo + wrap(k, lo) for k in KS] + [lo + OFFSET, lo - OFFSET, lo] + list(extra)
    return rp.Seen(fc, RATE, CLOCK, DF, [af.Line(x + rng.uniform(-0.5, 0.5) * DF, 20.0, 600.0) for x in sorted(f)])


@pytest.fixture(scope="module")
def looks():
    rng = np.random.default_rng(1)
    return [look((455.3 + 107.7 * k) * 1e6, rng, extra=[(470.0 + 107.7 * k) * 1e6 + 1e5 * k * k]) for k in range(24)]        # and one passing line each


@pytest.fixture(scope="module")
def profile(looks):
    return rp.build(looks, "ABC123", "n320")


def test_a_profile_tells_how_each_line_moves(looks, profile):
    f = np.array([x["f_hz"] for x in profile.lines])
    inside = [x for x in FIXED if sum(s.covers(x) for s in looks) >= 2]          # seen from one tuning only, a line is not known to be fixed
    assert len(inside) >= 15
    assert all(np.abs(f - x).min() < 600 for x in inside)
    assert {p["k"] for p in profile.products} == set(KS)
    assert sorted(round(o["d_hz"] / 1e4) for o in profile.offsets) == [-222, 222]
    assert profile.clocks[0]["spacing_hz"] == pytest.approx(122.88e6, rel=1e-6) and profile.leakage["seen"] == 24
    assert sum(x["unexplained"] for x in profile.looks) >= 20                   # the passing lines are nobody's


def test_it_names_them_at_a_tuning_never_looked_at_and_little_else(profile):
    fc = 1713.37e6
    assert profile.moving(fc + wrap(3, fc), DF, fc, CLOCK).startswith("mixing product") and "4 x the oscillator" in profile.moving(fc + wrap(3, fc), DF, fc, CLOCK)
    assert "+2.2198 MHz" in profile.moving(fc + OFFSET, DF, fc, CLOCK) and profile.name(122.88e6 * 14, DF)
    assert profile.name(122.88e6 * 40, DF)                                     # its clock's harmonic beyond the looks
    f = np.random.default_rng(2).uniform(fc - 0.5 * RATE, fc + 0.5 * RATE, 5000)
    assert np.mean([bool(profile.name(x, DF) or profile.moving(x, DF, fc, CLOCK)) for x in f]) < 0.002


def test_an_oscillator_off_the_tuned_frequency_carries_its_products_along():
    rng = np.random.default_rng(3)
    p = rp.build([look((455.3 + 107.7 * k) * 1e6, rng, leak=rng.uniform(-5e3, 5e3)) for k in range(24)], "X", "x310")
    assert p.leakage["max_offset_hz"] > 2e3 and len(p.offsets) >= 2
    assert {round(abs(o["d_hz"]) / 1e4) for o in p.offsets} == {222}


def test_profiles_are_found_by_serial(tmp_path, monkeypatch, profile):
    profile.save(tmp_path / "ABC123.json")
    monkeypatch.setenv(rp.ENV, str(tmp_path))
    assert rp.find_profile("ABC123") == profile and rp.find_profile("OTHER") is None and rp.find_profile("") is None
    assert rp.find_profile("ABC123", "none") is None and rp.find_profile("", str(tmp_path / "ABC123.json")) == profile
    assert rp.find_profile("ABC123", str(tmp_path)) == profile and rp.find_profile("../ABC123") is None
    with pytest.raises(ValueError, match="profile of radio ABC123"):
        rp.find_profile("OTHER", str(tmp_path / "ABC123.json"))
    monkeypatch.setenv(rp.ENV, "")
    assert rp.find_profile("ABC123") is None
    (tmp_path / "bad.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(ValueError, match="format"):
        rp.Profile.load(tmp_path / "bad.json")


def test_serials_and_clocks_from_the_metadata():
    assert rp.serial_of({"global": {"argus:radio_serial": "31A7A2A"}}) == "31A7A2A"
    assert rp.serial_of({"global": {"core:hw": "USRP N320 (serial 3459703), Rhodium RX ch0"}}) == "3459703" and rp.serial_of({}) == ""
    assert rp.converter_clock({}, 61.44e6, "n320") == 245.76e6 and rp.converter_clock({}, 50e6, "x310") == 200e6
    assert rp.converter_clock({"global": {"argus:master_clock_rate_hz": 250e6}}, 50e6, "n320") == 250e6
    assert rp.converter_clock({"global": {"core:hw": "USRP N320, master_clock_rate 250e6"}}, 50e6, "n320") == 250e6
    assert rp.converter_clock({}, 12.345e6, "") == 12.345e6


def test_only_a_profile_makes_a_line_the_receivers(tmp_path, profile):
    """The same recording, a line at the third harmonic of the oscillator: without a profile nothing names it, with one it is the receiver's."""
    fs, fc, n = 20e6, 1001.7e6, 5_000_000
    f = fc + wrap(3, fc)                                                       # +5.1 MHz
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(0.5) + 0.1 * np.exp(2j * np.pi * (f - fc) / fs * np.arange(n))
    p = tmp_path / "look.sigmf-data"
    x.astype(np.complex64).tofile(p)
    (tmp_path / "look.sigmf-meta").write_text(json.dumps({"global": {"core:sample_rate": fs, "core:hw": "USRP N320 (serial ABC123)"}}))
    profile.save(tmp_path / "prof" / "ABC123.json")
    col, lib = fs / 1024, load_library()
    for given, label, how in (("none", "signal", "none"), (str(tmp_path / "prof"), "~receiver_clock_line", af.HOW_ARTEFACT)):
        by = {0: [BoxLabel(Region("look", f - 0.1e6, f + 0.1e6, 0.05, 0.002, 4, fs, fc, col, 25e-6, 0.0125), 0, 0)]}
        af.label_open(by, CaptureIQ(p, "cf32_le", fs, fc), lib, profile=given)
        assert (by[0][0].label, by[0][0].how) == (label, how)
    assert "mixing product of this receiver" in by[0][0].evidence
