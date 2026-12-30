"""Microwave oven: both supplies, never more than verified, and what comes near: beacons, a device with a clock of 16.7 ms, a chirp repeated with the mains, an oven of 50 Hz, an oven under Wi-Fi."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import microwave_oven as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "microwave_oven"
V, D = registry.verifier(WID), registry.demodulator(WID)
FS = sy.SYNTH.fs


def _run(x, snr=20.0, seed=1):
    c = Case(add_noise(x.astype(np.complex64), FS, 1.5e6, snr, np.random.default_rng(seed)), FS, 2455e6, 1.5e6)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    return v, d, ladder(0.5, v, d)[0]


def _bursts(seconds, period, length, f):
    """Bursts of a unit carrier: `f(k, n)` the frequency course (Hz) of burst k over n samples."""
    x = np.zeros(int(seconds * FS), complex)
    for k in range(int(seconds / period)):
        a, n = int((k * period + 1e-3) * FS), int(length * FS)
        n = min(n, len(x) - a)
        if n > 0:
            x[a: a + n] = np.exp(2j * np.pi * np.cumsum(f(k, n)) / FS)
    return x


@pytest.mark.parametrize("supply", ["transformer", "inverter"])
def test_an_oven_is_verified_and_never_more(supply):
    s = sy.MicrowaveOvenSynth()
    s.supply = supply
    for seed in range(3):
        c = s.case(np.random.default_rng(seed), 15.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert v.verified and s.check(c.truth, d) and not d.ok and ladder(0.5, v, d)[0] == Level.VERIFIED and d.payload == Payload.NONE and v.log10_pfa >= -8.0


@pytest.mark.parametrize("what", ["a device that sends every 16.667 ms on one frequency", "... and hops", "beacons every 102.4 ms", "a chirp with a clock of 20 ms (50 Hz)", "a carrier always on"])
def test_what_repeats_otherwise_is_no_oven(what):
    rng = np.random.default_rng(3)
    ramp = lambda k, n: np.linspace(-2e6, 2e6, n)  # noqa: E731
    x = {"a device that sends every 16.667 ms on one frequency": lambda: _bursts(0.2, 1 / 60, 6e-3, lambda k, n: np.full(n, 1e6) + 150e3 * np.repeat(rng.choice([-1, 1], n // 30 + 1), 30)[:n]),
         "... and hops": lambda: _bursts(0.2, 1 / 60, 6e-3, lambda k, n: np.full(n, float(rng.uniform(-8e6, 8e6)))),
         "beacons every 102.4 ms": lambda: _bursts(0.4, 0.1024, 3e-3, ramp),
         "a chirp with a clock of 20 ms (50 Hz)": lambda: _bursts(0.2, 0.02, 6e-3, ramp),
         "a carrier always on": lambda: np.exp(2j * np.pi * 1e6 * np.arange(int(0.15 * FS)) / FS)}[what]()
    v, d, level = _run(x)
    assert not v.verified and level < Level.VERIFIED, v.evidence


def test_a_swept_carrier_switched_with_the_mains_is_what_the_test_calls_an_oven():
    """The limit of the method, stated: nothing but an oven is known to do this, and nothing in the signal says so."""
    assert _run(_bursts(0.2, 1 / 60, 6e-3, lambda k, n: np.linspace(-2e6, 2e6, n)))[0].verified


def test_an_oven_under_wi_fi_like_bursts():
    s = sy.MicrowaveOvenSynth()
    s.supply = "transformer"
    x, _ = s.frames(np.random.default_rng(8))
    rng = np.random.default_rng(4)
    for t in rng.uniform(0, 0.145, 12):                                    # packets 10 dB under the oven, up to 1 ms
        a, n = int(t * FS), int(rng.uniform(0.1e-3, 1e-3) * FS)
        x[a: a + n] += 0.3 * (rng.standard_normal(len(x[a: a + n])) + 1j * rng.standard_normal(len(x[a: a + n]))) / 1.4
    assert _run(x)[0].verified


def test_a_sensor_that_sweeps_at_the_mains_rate_is_not_told_from_an_oven():
    """A declared limit (the audit of 2026-12-28, finding 6): one sweep of 3 MHz in 4 ms per frame, 60 frames a second, verifies, and never more; at 50 a second nothing does."""
    fs = 30.72e6
    t = np.arange(int(0.15 * fs)) / fs
    for rate, verified in ((60.0, True), (50.0, False)):
        u = np.mod(t - 2e-3, 1 / rate)
        on = (u < 4e-3) & (t > 2e-3)
        x = np.where(on, np.exp(2j * np.pi * np.cumsum(np.where(on, 3e6 * (np.abs(2 * u / 4e-3 - 1) - 0.5), 0.0)) / fs), 0).astype(np.complex64)
        c = Case(add_noise(x, fs, 1.5e6, 25.0, np.random.default_rng(0)), fs, 2447e6, 5e6)
        v = registry.verifier(WID).verify(emission(c))
        assert v.verified == verified and (not verified or v.log10_pfa >= -8.0), v.evidence
        assert ladder(0.5, v, registry.demodulator(WID).demod(emission(c), v))[0] <= Level.VERIFIED
