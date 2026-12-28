"""Analogue land-mobile voice: the rate at which other audio passes for voiced, tones and codes read right, and the ceiling."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.channels import NWR_CHANNELS_HZ
from nacw.core.dsp import nbfm, subaudible
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import lmr_analog_nbfm as s2
from nacw.synth.waveforms import lmr_analog_nbfm as tx
from nacw.synth.waveforms._base import add_noise, emission
from tools.audit_false_positives import other_piece

V, D = registry.verifier("lmr_analog_nbfm"), registry.demodulator("lmr_analog_nbfm")


def test_the_share_of_voiced_frames_without_speech():
    """Noise-like audio on an FM carrier and data of the raster's rates: fewer than 1 frame of 1,000 passes for voiced (the bound charges 0.02)."""
    k = n = 0
    for kind in ("analogue FM", "GFSK", "4-FSK"):
        X = np.stack([add_noise(other_piece(kind, "dmr", 100_000, 50e3, np.random.default_rng(s)).astype(np.complex64), 50e3, 12.5e3, 25.0, np.random.default_rng(s)) for s in range(30)])
        v = nbfm.voiced(nbfm.nbfm_rows(X, 50e3))
        n, k = n + int(v.frames.sum()), k + sum(map(len, v.voiced))
    assert n > 3000 and k <= 0.001 * n


def test_tones_and_codes():
    """Every synthetic tone and code is read, and none where there is none."""
    seen = {"ctcss": 0, "dcs": 0, "none": 0}
    for seed in range(40):
        c = tx.SYNTH.case(np.random.default_rng(seed), 12.0)
        v = V.verify(emission(c))
        if v.verified:
            d = D.demod(emission(c), v)
            assert tx.SYNTH.check(c.truth, d), (c.truth, d.fields)
            assert not d.ok and ladder(0.5, v, d)[0] == Level.VERIFIED
            seen["ctcss" if c.truth["ctcss_hz"] else "dcs" if c.truth["dcs_code"] else "none"] += 1
    assert min(seen.values()) >= 5 and sum(seen.values()) >= 38


def test_dcs_words():
    """The two words ETSI prints (134, and 346 in the catalogue's check of the generator); the number of words that count as a code."""
    assert "".join(map(str, subaudible.dcs_word(0o134)[::-1])) == "01011101101100001011100"
    for c in subaudible.CODES:
        w = subaudible.dcs_word(c)
        r = 0
        for b in w:
            r = (r << 1) | int(b)
            r ^= 0xAE3 if r & 0x800 else 0
        assert r == 0
    assert len(subaudible.CODES) == 104 and len(subaudible._words()) <= 2 * 23 * 104


def test_pitch_statistics():
    assert s2.pitches(np.array([100.0, 101, 200, 99, 300]))[0] == 1                 # one clock and its multiples
    n, top = s2.pitches(np.array([100.0, 112, 125, 140, 160]))
    assert n >= 4 and top <= 0.4


def test_the_weather_channels_are_left_out():
    for f in NWR_CHANNELS_HZ:
        assert V.centres(Emission(source=type("S", (), {"rate": 1e6})(), f_lo=f - 6e3, f_hi=f + 6e3)) == []
    assert V.centres(Emission(source=type("S", (), {"rate": 1e6})(), f_lo=155e6 - 6e3, f_hi=155e6 + 6e3)) == [155e6]


def test_an_unmodulated_carrier_is_not_voice():
    """... and one with nothing but a squelch tone is no voice either: it is land mobile by the tone (tests/test_wf_lmr_subaudible.py)."""
    x = np.exp(2j * np.pi * 300.0 * np.arange(60_000) / 50e3).astype(np.complex64)
    for tone in (0.0, 100.0):                                                       # with and without a squelch tone
        y = x * np.exp(1j * 5.0 * np.sin(2 * np.pi * tone * np.arange(60_000) / 50e3))
        v = V.verify_iq(add_noise(y, 50e3, 12.5e3, 25.0, np.random.default_rng(0)), 50e3, 155e6)
        assert "voiced" in v.evidence and v.verified == bool(tone) and v.measurements["by"] == ("ctcss" if tone else "speech")


@pytest.mark.parametrize("snr", (8.0, 12.0))
def test_most_transmissions_verify(snr):
    assert sum(V.verify(emission(tx.SYNTH.case(np.random.default_rng(s), snr))).verified for s in range(20)) >= 18


def test_the_next_channel_s_carrier_is_not_this_one_s():
    """A strong voice channel 12.5 kHz away (the weather station of a recording verified on both its neighbours), and a weather channel's own carrier."""
    for seed in range(6):
        c = tx.SYNTH.case(np.random.default_rng(seed), 25.0, f_off_hz=0.0)
        y = c.iq * np.exp(2j * np.pi * 12.5e3 * np.arange(len(c.iq)) / c.fs)
        assert not V.verify_iq(y.astype(np.complex64), c.fs, 155e6).verified
        if V.verify_iq(c.iq, c.fs, 155e6).verified:
            assert "weather" in V.verify_iq(c.iq, c.fs, 162.55e6).evidence
