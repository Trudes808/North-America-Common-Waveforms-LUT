"""GLONASS L1OF (glonass_l1of): code and check against the published ones, acquisition on the raster at several rates and tunings, what repeats or stands in lines, the strings judged
together, GPS both ways, and the search without a box."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ, SnippetSource
from nacw.core.dsp import ca_code as ca
from nacw.core.dsp import glonass_code as gl
from nacw.core.library import load_library
from nacw.core.types import Emission, Level, StageRow
from nacw.pipeline import emitters as em
from nacw.stage2_verify.waveforms import glonass_l1of as s2
from nacw.stage2_verify.waveforms import gps_l1_ca as gps
from nacw.synth.waveforms import glonass_l1of as tx
from nacw.synth.waveforms import gps_l1_ca as gps_tx
from nacw.synth.waveforms._base import noise_only

FC = tx.CENTRE_HZ
VER, DEM = s2.VERIFIER, registry.demodulator("glonass_l1of")


def under_noise(rng, fs, seconds, cn0, channels, fc=FC, **kw):
    """Satellites at C/N0 (dB-Hz, one number each) in unit noise, the band centred on fc."""
    x, truth = tx.sky(rng, fs, seconds, channels, levels_db=cn0, f_mid=fc, **kw)
    a = math.sqrt(sum(10 ** (c / 10) for c in cn0) / fs)
    return (a * x + noise_only(len(x), rng)).astype(np.complex64), truth


def box(x, fs, fc=FC):
    return Emission(source=SnippetSource(x, fs, fc), f_lo=FC - 4.1e6, f_hi=FC + 4.1e6)


# ------------------------------------------------------------------------------------------------ the document's constants
def test_the_code_is_the_published_one():
    c = gl.chips()
    assert "".join(map(str, c[:9])) == "111111100" and len(c) == 511 and int(c.sum()) == 256                    # 3.3.2.1; a maximum-length code holds one 1 more than zeros
    assert np.array_equal(1 - 2.0 * c, tx.code())
    F = np.fft.fft(1 - 2.0 * c)
    side = np.fft.ifft(np.abs(F) ** 2).real
    assert side[0] == pytest.approx(511) and np.allclose(side[1:], -1)
    for turn in (1, 62, 200):                              # at another Doppler, whole kHz away: 1 / sqrt(511) and no more
        assert np.abs(np.fft.ifft(F * np.conj(np.roll(F, turn)))).max() == pytest.approx(math.sqrt(512), rel=1e-6)
    assert (gl.carrier(-7), gl.carrier(6)) == (1598.0625e6, 1605.375e6) and gl.CENTRE_HZ == FC


def test_the_check_is_the_table_s():
    rng = np.random.default_rng(1)
    e = np.concatenate([tx.string(rng) for _ in range(40)])
    for flip in (0, 1):                                    # the polarity is open
        r = gl.strings_of(e[37:] ^ flip)
        assert r["at"] == 163 and r["marks"] == 40 and len(r["strings"]) == 39 and all(ok and live for _, ok, live in r["strings"])
    b = r["strings"][0][0]
    for i in range(85):                                    # one wrong bit is always seen
        c = b.copy()
        c[i] ^= 1
        assert not gl.string_checks(c).all()
    p = gl.string_checks(rng.integers(0, 2, (200000, 85))).all(axis=-1).mean()
    assert abs(p * 256 - 1) < 0.15                         # eight bits' worth on random bits


@pytest.mark.parametrize("data", ["zeros", "ones", "alternating", "one bit"])
def test_a_string_that_says_nothing_is_refused(data):
    d = {"zeros": np.zeros(76, int), "ones": np.ones(76, int), "alternating": np.arange(76) % 2, "one bit": np.eye(76, dtype=int)[40]}[data]
    e = np.tile(tx.string(None, d), 8)
    r = gl.strings_of(e)
    assert len(r["strings"]) == 8 and all(ok for _, ok, _ in r["strings"]) and not any(live for _, _, live in r["strings"])      # the check passes, and it counts for nothing
    assert gl.strings_together([r["strings"]] * 6)["bits"] == 0


def test_dead_and_random_elements_hold_no_string():
    rng = np.random.default_rng(2)
    for e in (np.zeros(2000, int), np.ones(2000, int), np.arange(2000) % 2):
        assert not gl.strings_of(e)["strings"]
    assert sum(len(gl.strings_of(rng.integers(0, 2, 1000))["strings"]) for _ in range(300)) == 0


def test_the_same_string_counts_once_and_four_are_enough():
    rng = np.random.default_rng(3)
    s = [gl.strings_of(tx.string(rng))["strings"] for _ in range(6)]
    assert gl.strings_together([s[0]] * 6)["passed"] == 1                                        # the almanac: the same from every satellite
    assert gl.strings_together([sum(s[:4], [])])["bits"] == pytest.approx(32 - math.log2(200))   # one satellite, four strings: 24.4
    assert gl.strings_together([sum(s[:3], [])])["bits"] < 24
    assert gl.strings_together(s[:5])["bits"] >= 24 > gl.strings_together(s[:4])["bits"]         # five satellites with one each


def test_strings_of_random_bits_stay_under_what_is_claimed():
    rng = np.random.default_rng(4)
    got = []
    for _ in range(4000):
        b = rng.integers(0, 2, (int(rng.integers(1, 7)), int(rng.integers(1, 5)), 85)).astype(np.int8)
        ok = gl.string_checks(b).all(axis=-1)
        got.append(gl.strings_together([[(q, bool(o), True) for q, o in zip(*r)] for r in zip(b, ok)])["bits"])
    got = np.array(got)
    assert (got >= 1).mean() <= 0.5 and (got >= 4).mean() <= 2.0 ** -4 and got.max() < 16


# ------------------------------------------------------------------------------------------------ the search
@pytest.mark.parametrize("fs,off", [(9e6, 0.0), (12.5e6, 1.9e6), (30.72e6, -10e6)])
def test_found_under_the_noise_at_any_rate_and_tuning(fs, off):
    x, truth = under_noise(np.random.default_rng(int(fs)), fs, 0.102, (45, 40, 42), (-7, 0, 6), FC - off)
    v = VER.verify(box(x, fs, FC - off))
    assert v.verified and v.log10_pfa < -20, v.evidence
    m = v.measurements
    assert set(m["channels"]) == {-7, 0, 6} and m["searched_channels"] == 14 and m["power_share"] < 0.05
    want = dict(zip(truth["channels"], truth["doppler_hz"]))
    for k, f in zip(m["channels"], m["doppler_hz"]):
        assert abs(f - want[k]) <= 150


def test_a_strong_satellite_is_not_listed_on_its_neighbours():
    for dop in (200.0, -800.0):                            # (one whose carrier is whole kHz away and 20 dB weaker would be taken for a side of the code)
        x, _ = under_noise(np.random.default_rng(9), 9e6, 0.101, (65, 44), (2, -4), dopplers=(dop, -2300.0))
        s = s2.search(x, 9e6, FC)
        assert [k["channel"] for k in s["found"]] == [2, -4], s["found"]


@pytest.mark.parametrize("kind", ["noise", "carrier", "carrier without noise", "keyed carrier", "comb", "repeats every ms", "repeats every 5 ms", "repeats every 10 ms", "511 kchip/s at random", "wide interferer"])
def test_what_is_not_the_code_is_not_taken(kind):
    fs, rng = 9e6, np.random.default_rng(8)
    n = 909000
    t = np.arange(n) / fs
    noise = noise_only(n, rng)
    x = {"noise": lambda: 0 * t, "carrier": lambda: 100 * np.exp(2j * np.pi * 312345.6 * t), "carrier without noise": lambda: 1e4 * np.exp(2j * np.pi * 284321 * t),
         "keyed carrier": lambda: 30 * np.exp(2j * np.pi * 281250 * t) * (1 - 2.0 * rng.integers(0, 2, 11))[(t * 100).astype(int)],
         "comb": lambda: 30 * sum(np.exp(2j * np.pi * (1e5 * k * t + rng.random())) for k in range(-40, 41)),
         "repeats every ms": lambda: 3 * np.tile(noise_only(9000, rng), 101), "repeats every 5 ms": lambda: 3 * np.tile(noise_only(45000, rng), 21)[:n], "repeats every 10 ms": lambda: 3 * np.tile(noise_only(90000, rng), 11)[:n],
         "511 kchip/s at random": lambda: 10 * np.exp(2j * np.pi * 281250 * t) * (1 - 2.0 * rng.integers(0, 2, 60000))[(t * 511e3).astype(int)],
         "wide interferer": lambda: 10 * noise_only(n, rng)}[kind]()
    s = s2.search((x + noise * (kind != "carrier without noise")).astype(np.complex64), fs, FC, looks_ms=(100,))
    assert not s["found"] and s["best"] > -3, (kind, s["best"])


def test_gps_and_glonass_do_not_take_each_other():
    """Each on the other's own carrier, far stronger than it ever is: neither code answers to the other."""
    fs = 9e6
    x, _ = gps_tx.sky(np.random.default_rng(5), fs, 0.101, (3, 14, 27), levels_db=(0, 0, 0))
    x = (x * np.exp(2j * np.pi * 281250.0 * np.arange(len(x)) / fs) + noise_only(len(x), np.random.default_rng(6))).astype(np.complex64)      # on channel 0
    assert not s2.search(x, fs, FC, looks_ms=(100,))["found"]
    y, _ = tx.sky(np.random.default_rng(7), 9e6, 0.101, (0,), f_mid=1602e6)
    y, r = ca.to_rate(y, 9e6, 100)
    assert not gps.search((y + noise_only(len(y), np.random.default_rng(6))).astype(np.complex64), r, looks_ms=(100,))["found"]


def test_a_box_there_is_something_else():
    fs = 9e6
    x, _ = under_noise(np.random.default_rng(3), fs, 0.05, (52, 51), (1, 5))
    row = lambda y, tid: StageRow(Emission(source=SnippetSource(y, fs, FC), f_lo=FC - 4e6, f_hi=FC + 4e6, track_id=tid), FC, 0.0, len(y))      # noqa: E731
    r = VER.run_rows([x], fs, [row(x, 4)])[0]
    assert not r.verified and "something else" in r.evidence and VER.run_rows([x], fs, [row(x, None)])[0].verified


# ------------------------------------------------------------------------------------------------ the strings, and without a box
def test_too_short_to_read_is_verified():
    x, _ = under_noise(np.random.default_rng(14), 9e6, 0.2, (45,), (-3,))
    v = VER.verify(box(x, 9e6))
    d = DEM.demod(box(x, 9e6), v)
    assert v.verified and not d.ok and d.fields["channels"] == [-3] and d.integrity_bits == 0


def test_the_pipeline_finds_it_without_a_box(tmp_path):
    fs = 9.216e6
    x, _ = under_noise(np.random.default_rng(12), fs, 2.3, (42, 41, 40, 42, 41, 40), (-6, -4, -1, 0, 3, 5), FC + 0.3e6, lead=190)
    p = tmp_path / "look.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    src = CaptureIQ(p, "cf32_le", fs, FC + 0.3e6)
    got, _ = em.find_emitters(src, [], [], load_library(), None)
    assert [(e.waveform, e.label, e.level) for e in got] == [("glonass_l1of", "GLONASS_L1", Level.CONFIRMED)]
    e = got[0]
    assert set(e.v.measurements["channels"]) == {-6, -4, -1, 0, 3, 5} and e.bits >= 24 and e.d.n_ok == 6
    said = repr((e.d.fields, e.v.measurements, e.v.events, e.d.events))
    assert not any(w in said for w in ("lat", "lon", "tow", "day", "ephem", "bits_hex"))
    assert em.explain(em.Spectrum(src), got, FC - 1e6, FC + 1e6) is None                    # it explains no box


def test_not_asked_for_where_a_part_of_the_band_is_missing(tmp_path):
    p = tmp_path / "look.sigmf-data"
    noise_only(200000, np.random.default_rng(1)).tofile(p)
    assert em.find_emitters(CaptureIQ(p, "cf32_le", 9.216e6, FC + 2.4e6), [], [], load_library(), None) == ([], None)
