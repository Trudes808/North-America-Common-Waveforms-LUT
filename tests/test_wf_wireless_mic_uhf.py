"""Analogue wireless microphones: the bound on noise, the tones and what refuses a line of another origin, the neighbours of the television band, and that no sound leaves the stages."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import wireless_mic_uhf as s2
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only
from nacw.synth.waveforms import wireless_mic_uhf as sy
from tests._stages import foreign_case

V, D = registry.verifier("wireless_mic_uhf"), registry.demodulator("wireless_mic_uhf")
FS, FC = 600e3, 522.125e6


def case(x, snr=20.0, seed=0, fs=FS):
    return Case(add_noise(np.asarray(x, dtype=np.complex64), fs, 200e3, snr, np.random.default_rng(seed), 1.0), fs, FC, 200e3)


def fm(f):
    return np.exp(2j * np.pi * np.cumsum(f) / FS)


def test_the_bound_covers_noise():
    """800 rows of 20 ms of noise: the strongest bin stands as high as the bound says, or less often."""
    lp = []
    for k in range(8):
        rng = np.random.default_rng(k)
        lp += [q.log10_p() for q in s2.search(np.stack([noise_only(8000, rng) for _ in range(100)]), 4e5)[1]]
    lp = np.array(lp)
    for q in (-1.0, -2.0):
        assert (lp <= q).mean() <= 1.2 * 10 ** q + 2 * (10 ** q / len(lp)) ** 0.5, q
    assert lp.min() > -4


@pytest.mark.parametrize("fs", (420e3, 600e3, 1.25e6))
@pytest.mark.parametrize("offset", (-60e3, 45e3))
def test_a_microphone_is_a_candidate_with_its_tone_at_any_rate_and_off_the_box_s_centre(fs, offset, monkeypatch):
    """However strong and long the look (1 s, 25 dB): the tone, its deviation and both figures are reported, no bound is claimed. TONE_VERIFIES alone would lift it, to 10^-4.0 or a little less."""
    x = sy.microphone(np.random.default_rng(3), fs, 1.0, 32768.0, 4e3, 40e3)
    c = case(x * np.exp(2j * np.pi * offset * np.arange(len(x)) / fs), 25.0, fs=fs)
    v = V.verify(emission(c))
    d, m = D.demod(emission(c), v), v.measurements
    assert not s2.TONE_VERIFIES and not v.verified and v.log10_pfa is None and "reported, not verified" in v.evidence, v.evidence
    assert m["tone_hz"] == 32768.0 and abs(m["tone_deviation_hz"] - 4e3) < 300 and abs(m["carrier_offset_hz"] - offset) < 8e3 and m["log10_p_noise"] == -12 and -4.4 < m["log10_p_line"] <= -4
    assert m["supports"]["evidence"].startswith("tone 32768")
    assert ladder(0.5, v, d)[0] == Level.CANDIDATE and not d.ok and d.integrity_bits == 0 and d.payload == Payload.CLEAR and d.fields["tone_hz"] == 32768.0
    assert not any(np.ndim(q) for q in d.fields.values()) and not any(np.ndim(q) for q in v.handoff.values())      # numbers, no sound
    lo, hi = v.events[0].f_lo, v.events[0].f_hi
    assert lo < FC + offset < hi and 50e3 < hi - lo < 200e3
    monkeypatch.setattr(s2, "TONE_VERIFIES", True)
    v = V.verify(emission(c))
    assert v.verified and v.log10_pfa == pytest.approx(m["log10_p_line"], abs=0.01)


@pytest.mark.parametrize("fs", (420e3, 10e6))
def test_a_short_look_reports_the_tone_and_stays_a_candidate(fs):
    v = V.verify(emission(case(sy.microphone(np.random.default_rng(3), fs, 0.025, 32768.0, 4e3, 40e3), 15.0, fs=fs)))
    m = v.measurements
    assert not v.verified and v.events and -4 < m["log10_p_line"] < -3 and m["log10_p_noise"] < -4 and m["tone_system"] == "32.768 kHz tone key", v.evidence
    assert ladder(0.5, v, None)[0] == Level.CANDIDATE


@pytest.mark.parametrize("tone", (30720.0, 27333.0, 31500.0))
def test_a_tone_of_the_range_is_evidence_and_never_verifies(tone):
    """25 to 32 kHz is where 256 tones may be, and where anything may be: 1 s at 40 dB. 30.720 kHz has one public source and is not listed."""
    v = V.verify(emission(case(sy.microphone(np.random.default_rng(4), FS, 1.0, tone, 4e3, 50e3), 40.0)))
    assert not v.verified and v.events and v.measurements["log10_p_line"] > -1 and v.measurements["tone_system"] == s2.RANGE_NAME and abs(v.measurements["tone_hz"] - tone) < 0.5, v.evidence


def test_the_reading_is_as_good_as_it_says():
    """Three standard deviations of the tone's frequency: 300 tones of 22 ms at 10 dB, beyond it in fewer than 1.5 %."""
    rng, t = np.random.default_rng(8), np.arange(13200) / FS
    f0 = rng.uniform(26e3, 32e3, 300)
    X = np.exp(1j * (4e3 / f0[:, None]) * np.sin(2 * np.pi * f0[:, None] * t)).astype(np.complex64)
    X += np.sqrt(0.5 * FS / 200e3 / 10) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)).astype(np.complex64)
    a, l = s2.search(X, FS)
    assert np.mean([abs(q.freq - f) > q.accuracy_hz(a.seconds) for q, f in zip(l, f0)]) < 0.015


def test_nothing_of_the_programme_is_kept():
    a, _ = s2.search(sy.microphone(np.random.default_rng(1), FS, 0.05, 32768.0, 4e3, 40e3)[None], FS)
    assert a.k0 * a.df >= 15e3 and all(np.size(v) <= 2 for k, v in vars(a).items() if k != "S")


def test_a_silent_microphone_shows_a_listed_tone_and_not_one_of_the_256():
    rng = np.random.default_rng(5)
    v = V.verify(emission(case(sy.microphone(rng, FS, 0.05, 29997.0, 2e3, 20e3, speaking=False))))
    assert v.events and v.measurements["tone_system"] == "29.997 kHz pilot"
    v = V.verify(emission(case(sy.microphone(rng, FS, 0.05, 27333.0, 4e3, 60e3, speaking=False))))
    assert not v.events and "nothing else on the carrier" in v.evidence


def test_lines_of_another_origin():
    t = np.arange(int(0.1 * FS)) / FS
    tone = np.sin(2 * np.pi * 32768.0 * t)
    tri = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * 31.5e3 * t))
    speech = 30e3 * sy.programme(np.random.default_rng(2), FS, 0.1)[: len(t)]
    for name, x, why in (("a carrier", np.ones(len(t)), ""), ("no tone key", fm(speech), "no line"), ("a spread clock", fm(6e3 * tri), "nothing else"), ("a wide one", fm(60e3 * tri), "tone deviation"),
                         ("a faint tone", fm(speech + 300 * tone), ""), ("a strong tone", fm(speech + 15e3 * tone), "tone deviation"), ("a television set s line rate and its double", fm(5e3 * np.sin(2 * np.pi * 15734.0 * t) + 3e3 * np.sin(2 * np.pi * 31468.0 * t)), "another line"),
                         ("two tones", fm(speech + 4e3 * tone + 4e3 * np.sin(2 * np.pi * 27e3 * t)), "another line"),
                         ("a tone no maker uses", fm(speech + 4e3 * np.sin(2 * np.pi * 32400.0 * t)), "no maker's tone"), ("keyed", np.where(np.mod(t, 0.02) < 0.01, fm(speech + 4e3 * tone), 0), ""),
                         ("AM", (1 + 0.5 * tone) * np.ones(len(t)), "")):
        v = V.verify(emission(case(x, 25.0)))
        assert v.attempted and not v.verified and not v.events and why in v.evidence, (name, v.evidence)      # refused: no look is long enough


def test_the_pilot_of_a_television_station_is_no_microphone():
    """8-VSB: the pilot 309 kHz above the channel's lower edge, a steady line, with the segment syncs every 77.3 us around it."""
    c = registry.synth("atsc_tv").case(np.random.default_rng(0), 30.0)
    f = c.fc_hz + c.truth["f_off_hz"] - 2.690559e6
    for w in ("wireless_mic_uhf", "iem_ifb_fm_stereo"):
        for fc in (f, f + 40e3, c.fc_hz):
            v = registry.verifier(w).verify(Emission(source=SnippetSource(c.iq, c.fs, c.fc_hz), f_lo=fc - 5e4, f_hi=fc + 5e4))
            assert v.attempted and not v.verified, v.evidence


NEAR = ("fm_broadcast", "atsc3_tv", "lmr_analog_nbfm", "noaa_weather_radio", "p25_phase1", "iem_ifb_fm_stereo")


@pytest.mark.parametrize("other", NEAR)
def test_neighbours_both_ways(other):
    for k in range(3):
        v = V.verify(emission(foreign_case("wireless_mic_uhf", other, np.random.default_rng(k), 25.0)))
        assert v.attempted and not v.verified, v.evidence
        v = registry.verifier(other).verify(emission(foreign_case(other, "wireless_mic_uhf", np.random.default_rng(k), 25.0)))
        assert v.attempted and not v.verified, v.evidence
