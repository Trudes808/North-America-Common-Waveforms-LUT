"""VOR: what the bound is worth, what a look of 20 to 30 ms gives, what does not pass, and that neither bearing nor speech leaves the stages."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import navaid
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.base import log10_gamma_tail
from nacw.stage2_verify.waveforms import ils_localizer as loc
from nacw.stage2_verify.waveforms import vor as s2
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, voice_band
from nacw.synth.waveforms.ils_localizer import localizer
from nacw.synth.waveforms.vor import vor

V, D = registry.verifier("vor"), registry.demodulator("vor")
BW = 20.9e3


def case(x, fs=80e3, snr=20.0, fc=113.5e6, off=0.0, seed=0):
    x = np.asarray(x, np.complex64) * np.exp(2j * np.pi * off * np.arange(len(x)) / fs)
    return Case(add_noise(x.astype(np.complex64), fs, BW, snr, np.random.default_rng(seed), 1.0), fs, fc, BW)


def test_the_channel_plan():
    v, ils = {round(f / 1e4) for f in s2.CHANNELS_HZ}, {round(f / 1e4) for f in loc.CHANNELS_HZ}
    assert len(v) == 160 and len(ils) == 40 and not v & ils
    assert {10800, 10805, 10820, 11180, 11200, 11210, 11215, 11795} <= v and {10810, 10815, 10830, 11190, 11195} <= ils and max(v) == 11795


@pytest.mark.parametrize("dur", (0.02, 1 / 30, 0.3))
def test_the_share_of_one_template_in_noise(dur):
    """Noise around a carrier: a block's bound (templates and frequencies counted) is no smaller than how often it comes."""
    rng, fs = np.random.default_rng(1), 64e3
    n = int(round(dur * fs))
    lp = []
    for _ in range(8):
        X = np.stack([np.exp(2j * np.pi * rng.uniform(-3e3, 3e3) * np.arange(n) / fs) * 3 + noise_only(n, rng) for _ in range(24)]).astype(np.complex64)
        s = navaid.vor_subcarrier(navaid.carriers(X, fs, 5e3, n_lines=1))
        lp += list((s.log10_p.min(axis=1) + np.log10(s.tried * s.r.shape[1])))
    lp = np.array(lp)
    assert len(lp) == 192 and (lp <= -1).mean() <= 0.1 + 0.05 and (lp <= -2).mean() <= 0.02 and lp.min() > -3.5


@pytest.mark.parametrize("fs,off", ((64e3, 0.0), (80e3, -2300.0), (200e3, 3500.0), (1e6, 4000.0)))
def test_verified_off_centre_at_several_rates_and_never_more(fs, off):
    c = case(vor(np.random.default_rng(3), fs, 0.4, "ABC", start=-1.0), fs, off=off)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert v.verified and v.log10_pfa < -20 and abs(v.measurements["carrier_offset_hz"] - off) < 3 and abs(v.events[0].fc - c.fc_hz - off) < 3
    assert abs(v.measurements["subcarrier_hz"] - 9960) < 15 and abs(v.measurements["nav_30hz_depth"] - 0.3) < 0.03 and abs(v.measurements["subcarrier_depth"] - 0.3) < 0.03
    assert ladder(0.5, v, d)[0] == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.payload == Payload.CLEAR and "station_ident" not in d.fields
    said = " ".join(list(v.measurements) + list(d.fields) + list(v.handoff)).lower()
    assert not any(w in said for w in ("bearing", "radial", "phase"))                       # where the receiver stands is not returned
    assert not any(np.ndim(q) for q in d.fields.values())


@pytest.mark.parametrize("dur,want", ((0.021, True), (0.031, True), (0.015, False)))
def test_a_stored_look_of_20_to_30_ms_is_enough(dur, want):
    hits = 0
    for k in range(8):
        v = V.verify(emission(case(vor(np.random.default_rng(k), 80e3, dur, doppler=bool(k % 2)), seed=k)))
        assert v.attempted or not want
        hits += v.verified
    assert hits == (8 if want else 0)


def test_all_blocks_together_reach_further_and_not_for_what_repeats():
    """At -8 dB in 20.9 kHz no block says it alone and a second together does; noise that repeats at a period which fits 30 Hz does not pass for it."""
    fs, rng = 64e3, np.random.default_rng(8)
    for k in range(4):
        v = V.verify(emission(case(vor(np.random.default_rng(k), fs, 1.0, doppler=bool(k % 2)), fs, -8.0, off=900.0, seed=k)))
        assert v.verified and v.measurements["together"] and abs(v.measurements["subcarrier_hz"] - 9960) < 15, v.evidence
    n = int(0.6 * fs)
    for per in (1 / 30, 1 / 15, 0.05, 0.02, 0.1):
        for share in (0.3, 0.6, 1.0):
            m = int(round(per * fs))
            x = 3 + share * np.tile(noise_only(m, rng), n // m + 1)[:n] + np.sqrt(1 - share ** 2) * noise_only(n, rng)
            v = V.verify(emission(Case(x.astype(np.complex64), fs, 113.5e6, BW)))
            assert v.attempted and not v.verified, (per, share, v.evidence)
    lp = []
    for _ in range(4):
        X = np.stack([np.exp(2j * np.pi * rng.uniform(-3e3, 3e3) * np.arange(n) / fs) * 3 + noise_only(n, rng) for _ in range(16)]).astype(np.complex64)
        p = navaid.vor_subcarrier(navaid.carriers(X, fs, 5e3, n_lines=1)).pooled
        lp += [log10_gamma_tail(p["blocks"], q) + np.log10(p["tried"]) for q in p["sum"]]
    assert len(lp) == 64 and min(lp) > -3.5 and np.mean(np.array(lp) < -1) < 0.12


def test_the_tolerances_and_the_doppler_station():
    for ratio in (15.0, 17.0):
        for sub in (9860.0, 10060.0):
            v = V.verify(emission(case(vor(np.random.default_rng(1), 80e3, 0.3, ratio=ratio, f_sub=sub, doppler=True))))
            assert v.verified and abs(v.measurements["subcarrier_hz"] - sub) < 20, (ratio, sub, v.evidence)


def test_speech_on_a_vor_costs_nothing_and_speech_alone_is_no_vor():
    """Speech 30 % deep lies between the 30 Hz and the subcarrier: near the threshold the same cases verify with it as without. Alone it is neither aid, and on a VOR it is no air-band voice."""
    fs, air = 64e3, registry.verifier("air_band_voice")
    n = [sum(V.verify(emission(case(vor(np.random.default_rng(k), fs, 0.6, "ABC", start=-1.0, voice=voice), fs, -9.0, seed=k))).verified for k in range(12)) for voice in (0.0, 0.3)]
    assert n[1] >= n[0] - 1 and n[0] >= 9, n
    for k in range(4):
        said = case(1 + voice_band(np.random.default_rng(k), fs, 1.0, (0.3, 0.95)[k % 2]), fs, 30.0, seed=k)
        for w, fc in (("vor", 113.5e6), ("ils_localizer", 110.3e6)):
            v = registry.verifier(w).verify(emission(Case(said.iq, fs, fc, BW)))
            assert v.attempted and not v.verified and v.log10_pfa is None, (w, k, v.evidence)
        a = air.verify_iq(case(vor(np.random.default_rng(k), fs, 1.2, "ABC", start=-1.0, voice=0.3, doppler=bool(k % 2)), fs, 34.0, seed=k).iq, fs, 113.5e6)
        assert not a.verified and "a VOR's" in a.evidence, a.evidence


def test_what_is_no_vor():
    fs, t = 80e3, np.arange(int(0.4 * 80e3)) / 80e3
    c = lambda f, a=0.3: a * np.cos(2 * np.pi * f * t)                                      # noqa: E731
    swung = lambda r, f, s: 0.3 * np.cos(2 * np.pi * s * t + r * np.sin(2 * np.pi * f * t))      # noqa: E731
    bad = {"a carrier": np.ones(len(t)), "mains hum": 1 + c(60) + c(120, 0.2) + c(180, 0.1), "a plain tone at 9960 Hz": 1 + c(30) + c(9960), "a comb about 9960 Hz": 1 + sum(c(9960 + 30 * k, 0.05) for k in range(-16, 17)),
           "half the deviation": 1 + swung(8, 30, 9960), "60 Hz deviation": 1 + swung(16, 60, 9960), "another subcarrier": 1 + swung(16, 30, 9300),
           "frequency modulation": np.exp(1j * (swung(16, 30, 9960))), "a localizer": localizer(np.random.default_rng(0), fs, 0.4, 0.2, 0.2, "IABC")}
    for name, x in bad.items():
        v = V.verify(emission(case(x, fs, 30.0)))
        assert v.attempted and not v.verified and v.log10_pfa is None, (name, v.evidence)


def test_the_identification_needs_seconds():
    """A cut of 15 s holds a group sent every 10 s whole; one of 3 s none; speech beside it is not returned."""
    rng, fs = np.random.default_rng(5), 64e3
    for word, unit, voice in (("QXZ", 0.12, 0.0), ("ETA", 0.16, 0.1)):
        c = case(vor(rng, fs, 15.0, word, unit, 10.0, -1.0, voice), fs, 25.0)
        d = D.demod(emission(c), None)
        assert d.fields.get("station_ident") == word and not d.ok, d.fields
        d = D.demod(emission(Case(c.iq[: int(3 * fs)], fs, c.fc_hz, BW)), None)
        assert "station_ident" not in d.fields and d.fields["channel_mhz"] == 113.5
    d = D.demod(emission(case(vor(rng, fs, 15.0, "", voice=0.3), fs, 25.0)), None)
    assert "subcarrier_hz" in d.fields and "station_ident" not in d.fields
