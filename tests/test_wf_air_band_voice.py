"""Air-band voice: what the bound is worth around a line, what does not pass, and that no audio leaves the stages."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import am
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import air_band_voice as s2
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, speech_like
from nacw.synth.waveforms.air_band_voice import am_voice

V, D = registry.verifier("air_band_voice"), registry.demodulator("air_band_voice")
FS, FC = 50e3, 127.5e6


def _verify(x, snr=25.0, seed=0):
    return V.verify(emission(Case(add_noise(np.asarray(x, dtype=np.complex64), FS, 8e3, snr, np.random.default_rng(seed), 1.0), FS, FC, 8e3)))


def test_an_audio_band_is_a_fair_coin_around_a_line():
    """Noise around an unmodulated carrier: the bound's probability is no smaller than how often it comes (600 pieces of 0.6 s)."""
    lp = []
    for k in range(12):
        rng = np.random.default_rng(k)
        n = int(0.6 * FS)
        X = np.stack([np.exp(2j * np.pi * rng.uniform(-3e3, 3e3) * np.arange(n) / FS) * rng.choice([0.7, 2.0]) + noise_only(n, rng) for _ in range(50)]).astype(np.complex64)
        s = am.sidebands(am.am_rows(X, FS, n_lines=1))
        lp += [s2.log10_half_tail(*am.mirrored_bands(s, i)) for i in range(len(s.carrier))]
    lp = np.array(lp)
    assert len(lp) >= 550
    for q in (-1.0, -2.0):
        assert (lp <= q).mean() <= 1.4 * 10 ** q + 2 * (10 ** q / len(lp)) ** 0.5, q


@pytest.mark.parametrize("offset", (0.0, -2700.0, 8000.0))
def test_voice_verifies_off_centre_and_never_more(offset):
    rng = np.random.default_rng(3)
    x = am_voice(rng, FS, 1.2, 0.85) * np.exp(2j * np.pi * offset * np.arange(int(1.2 * FS)) / FS)
    v = _verify(x)
    c = Case(add_noise(x.astype(np.complex64), FS, 8e3, 25.0, rng, 1.0), FS, FC, 8e3)
    d = D.demod(emission(c), V.verify(emission(c)))
    assert v.verified and abs(v.measurements["carrier_offset_hz"] - offset) < 5 and abs(v.events[0].fc - FC - offset) < 5
    assert ladder(0.5, v, d)[0] == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.payload == Payload.CLEAR
    assert not any(np.ndim(q) for q in d.fields.values()) and max(len(str(q)) for q in d.fields.values()) < 20      # numbers, no audio


def test_what_is_no_voice():
    t = np.arange(int(1.2 * FS)) / FS
    a = speech_like(np.random.default_rng(1), FS, 1.2)
    keyed = (np.mod(t, 0.3) < 0.15) * np.sign(np.sin(2 * np.pi * 1040 * t))
    for name, x, why in (("a carrier", np.ones(len(t)), "mirror"), ("FM voice", np.exp(2j * np.pi * np.cumsum(2500 * a) / FS), ""), ("small FM", np.exp(0.4j * a), ""),
                         ("a tone", 1 + 0.5 * np.sin(2 * np.pi * 1000 * t), "rise and fall"), ("tones keyed on and off", 1 + 0.5 * keyed, "rise and fall")):
        v = _verify(x)
        assert v.attempted and not v.verified and why in v.evidence, (name, v.evidence)
