"""ILS localizer: what the bound is worth, how long a look must be, what does not pass, and that the side of the course is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import navaid
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import ils_localizer as s2
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, speech_like
from nacw.synth.waveforms.ils_localizer import localizer
from nacw.synth.waveforms.vor import vor

V, D = registry.verifier("ils_localizer"), registry.demodulator("ils_localizer")
FS, FC, BW = 50e3, 110.3e6, 8e3


def case(x, fs=FS, snr=20.0, off=0.0, seed=0):
    x = np.asarray(x, np.complex64) * np.exp(2j * np.pi * off * np.arange(len(x)) / fs)
    return Case(add_noise(x.astype(np.complex64), fs, BW, snr, np.random.default_rng(seed), 1.0), fs, FC, BW)


def test_the_share_of_the_pair_in_noise():
    rng, n = np.random.default_rng(1), int(0.4 * FS)
    lp = []
    for _ in range(10):
        X = np.stack([np.exp(2j * np.pi * rng.uniform(-3e3, 3e3) * np.arange(n) / FS) * 3 + noise_only(n, rng) for _ in range(40)]).astype(np.complex64)
        s = navaid.localizer_tones(navaid.carriers(X, FS, 9e3, n_lines=1))
        lp += list(s.log10_p.min(axis=1) + np.log10(s.tried * s.r.shape[1]))
    lp = np.array(lp)
    assert len(lp) == 400 and (lp <= -1).mean() <= 0.12 and (lp <= -2).mean() <= 0.02 and lp.min() > -3.7


@pytest.mark.parametrize("fs,off", ((50e3, 0.0), (80e3, -3000.0), (200e3, 5000.0), (1e6, 2200.0)))
def test_verified_off_centre_at_several_rates_and_never_more(fs, off):
    c = case(localizer(np.random.default_rng(3), fs, 0.6, 0.26, 0.14, "IABC", start=-1.0), fs, off=off)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and v.log10_pfa < -20 and abs(v.measurements["carrier_offset_hz"] - off) < 3 and abs(v.events[0].fc - FC - off) < 3 and abs(v.measurements["depth_sum"] - 0.4) < 0.03
    assert ladder(0.5, v, d)[0] == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.payload == Payload.CLEAR and "station_ident" not in d.fields
    said = " ".join(list(v.measurements) + list(d.fields) + list(v.handoff)).lower()
    assert not any(w in said for w in ("ddm", "d90", "d150", "side", "weaker"))             # where the receiver stands is not returned


def test_two_carriers_are_one_localizer():
    x = localizer(np.random.default_rng(3), FS, 0.6, 0.2, 0.2, "IABC", apart_hz=9e3)
    v = V.verify(emission(case(x, snr=25.0)))
    e = v.events[0]
    assert v.verified and v.measurements["carriers"] == 2 and abs(e.f_lo - FC + 5520) < 30 and abs(e.f_hi - FC - 5520) < 30


def test_how_long_a_look_must_be():
    for dur, want in ((0.03, False), (0.15, False), (0.21, True), (1.5, True)):
        v = V.verify(emission(case(localizer(np.random.default_rng(1), FS, dur, 0.2, 0.2))))
        assert v.verified == want and v.attempted == want, (dur, v.evidence)


def test_what_repeats_every_thirtieth_of_a_second_is_no_localizer():
    """Noise repeated every 1/30 s has seven lines below 250 Hz: in 16 of 4,000 records the pair held 60 % of them and passed every condition, with a bound for white noise of 10^-14 and better."""
    fs, rng, n = 6e3, np.random.default_rng(3), 1200
    lp, passed = [], 0
    for _ in range(20):
        rep = (rng.standard_normal((100, 200)) + 1j * rng.standard_normal((100, 200))) / 2 ** 0.5
        X = 1 + rng.uniform(0.3, 3, (100, 1)) * np.tile(rep, (1, n // 200)) / 8 ** 0.5 + 0.01 * (rng.standard_normal((100, n)) + 1j * rng.standard_normal((100, n)))
        t = navaid.localizer_tones(navaid.carriers(X.astype(np.complex64), fs, 20.0, n_lines=1))
        lp += list(t.log10_p[:, 0])
        for i in range(len(t.r)):
            m = s2.judge(t, i)
            passed += not m["fails"] and m["log10_p"] + np.log10(t.tried) <= -4
    lp = np.array(lp)
    assert passed == 0 and len(lp) > 1900 and (lp <= -1).mean() <= 0.12 and (lp <= -2).mean() <= 0.02 and lp.min() > -5


def test_speech_on_a_localizer_costs_nothing_and_it_is_no_air_band_voice():
    """Speech of 50 % peak depth, the most 3.1.3.8.3.2 allows, lies above the pair. Air-band voice asked on the same carrier says whose it is."""
    air = registry.verifier("air_band_voice")
    mk = lambda k, voice, dur, apart=0.0: localizer(np.random.default_rng(k), FS, dur, 0.24, 0.16, "IABC", start=-1.0, voice=voice, ident=0.055, apart_hz=apart)      # noqa: E731
    n = [sum(V.verify(emission(case(mk(k, voice, 0.8), snr=1.0, seed=k))).verified for k in range(12)) for voice in (0.0, 0.5)]
    assert n[1] >= n[0] - 1 and n[0] >= 9, n
    for k in range(4):
        a = air.verify_iq(case(mk(k, 0.5, 1.2, 9e3 * (k == 3)), snr=30.0, seed=k).iq, FS, FC)
        assert not a.verified and "a localizer's" in a.evidence, a.evidence


def test_what_is_no_localizer():
    t = np.arange(int(0.6 * FS)) / FS
    c = lambda f, a=0.2: a * np.cos(2 * np.pi * f * t)                                      # noqa: E731
    bad = {"a carrier": np.ones(len(t)), "mains hum": 1 + c(60) + c(120) + c(180, 0.1), "60 Hz and its double": 1 + c(60) + c(120), "150 Hz alone": 1 + c(150, 0.4), "90 Hz alone": 1 + c(90, 0.4), "100 and 150 Hz": 1 + c(100) + c(150),
           "a comb at 30 Hz": 1 + sum(c(30 * k, 0.1) for k in range(1, 9)), "frequency modulation": np.exp(1j * (c(90) + c(150))), "too shallow": 1 + c(90, 0.03) + c(150, 0.03),
           "speech": 1 + 0.7 * speech_like(np.random.default_rng(2), FS, 0.6), "a VOR": vor(np.random.default_rng(0), FS, 0.6, "ABC")}
    for name, x in bad.items():
        v = V.verify(emission(case(x, snr=30.0)))
        assert v.attempted and not v.verified and v.log10_pfa is None, (name, v.evidence)


def test_the_identification_needs_seconds():
    rng = np.random.default_rng(5)
    c = case(localizer(rng, FS, 16.0, 0.2, 0.2, "IQXZ", every=9.0, start=-1.0), snr=25.0)
    d = D.demod(emission(c), None)
    assert d.fields.get("station_ident") == "IQXZ" and not d.ok, d.fields
    d = D.demod(emission(Case(c.iq[: int(3 * FS)], FS, FC, BW)), None)
    assert "station_ident" not in d.fields and "depth_sum" in d.fields
