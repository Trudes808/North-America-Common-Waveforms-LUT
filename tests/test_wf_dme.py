"""DME: the spacings of the channel plan, the chance count, what is refused, and a beacon's identification."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import pulse_pairs as pp
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import dme as s2
from nacw.synth.waveforms import dme as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("dme"), registry.demodulator("dme")
FS = 4e6


def _look(times, spacing=12.0, fc=1100e6, width=3.5, snr=20.0, off=0.0, dur=0.3, seed=0):
    x = np.zeros(int(dur * FS), dtype=np.complex64)
    rng = np.random.default_rng(seed)
    for t in times:
        sy.put_pair(x, FS, t, spacing, width, 1.0, off, rng)
    return Case(add_noise(x, FS, 0.5e6, snr, rng, 0.4), FS, fc, 0.5e6)


T = np.array([0.021, 0.0474, 0.113, 0.1502, 0.2311, 0.2788])


@pytest.mark.parametrize("fc,spacing,who", [(1000e6, 12.0, "ground beacon (X"), (1200e6, 12.0, "ground beacon (X"), (1100e6, 12.0, "interrogator (X"), (1040e6, 36.0, "interrogator (Y"),
                                            (1040e6, 30.0, "ground beacon (Y"), (1000e6, 30.0, None), (1000e6, 36.0, None), (1100e6, 18.0, None), (1100e6, 24.0, None)])
def test_spacing_and_channel(fc, spacing, who):
    v = V.verify(emission(_look(T, spacing, fc)))
    assert v.verified == (who is not None)
    if who:
        assert v.measurements["sender"].startswith(who) and v.measurements["pairs"] == 6 and abs(v.measurements["measured_spacing_us"] - spacing) < 0.1
        assert [round(e.t0, 3) for e in v.events] == [round(t, 3) for t in T]


def test_how_many_pairs_it_takes():
    lp = [V.verify(emission(_look(T[:k]))).log10_pfa for k in (1, 2, 3, 4)]
    one, asked = math.log10(1 / 46), math.log10(3)
    assert lp == pytest.approx([asked + k * one - math.log10(math.factorial(k)) for k in (1, 2, 3, 4)], abs=0.02) and lp[1] > -4 >= lp[2]


def test_refused():
    train = np.arange(40) * 1e-3 + 0.01
    for c, why in ((_look(train), "constant interval"), (_look(T, off=250e3), "off the channel"), (_look(T, width=0.9, snr=28.0), "us wide")):
        v = V.verify(emission(c))
        assert not v.verified and why in v.evidence, v.evidence
    t = np.arange(int(0.05 * FS)) / FS
    v = V.verify(emission(Case(add_noise((np.mod(t, 36e-6) < 3.5e-6).astype(np.complex64), FS, 0.5e6, 9.0, np.random.default_rng(1), 1.0), FS, 1100e6, 0.5e6)))
    assert not v.verified, v.evidence


def test_a_carrier_that_sweeps_is_no_dme():
    """Pairs of pulses whose carrier moves by 90 kHz a microsecond, as a clock's does that crosses the channel."""
    c = _look(np.sort(np.random.default_rng(2).uniform(0.001, 0.299, 40)), 30.0, snr=60.0)
    t = np.arange(len(c.iq)) / FS
    d3 = np.convolve(np.abs(c.iq) > 0.05, np.ones(3), mode="same") > 0
    e = np.flatnonzero(np.diff(np.concatenate([[0], d3.astype(int), [0]])))
    x = c.iq.copy()
    for a, b in zip(e[::2], e[1::2]):
        u = t[a:b] - t[a:b].mean()
        x[a:b] *= np.exp(1j * np.pi * 90e9 * u ** 2)
    for y, want in ((c.iq, True), (x, False)):
        v = V.verify(emission(Case(add_noise(y, FS, 0.5e6, 12.0, np.random.default_rng(3), 0.4), FS, 1100e6, 0.5e6)))
        assert v.verified == want and (want or "moves" in v.evidence), v.evidence


def test_random_pulses_make_no_pairs_beyond_the_bound():
    """Shaped pulses at random instants, 2000 a second for 0.3 s: 200 records, the share at or below 10^-1 and 10^-2 (three spacings asked)."""
    rng, lp = np.random.default_rng(5), []
    for _ in range(200):
        t = np.sort(rng.uniform(0, 0.3, 600))
        p = pp.Pulses(t, rng.uniform(20, 60, 600), np.full(600, 3.5), np.zeros(600), np.zeros(600), np.zeros(600), 0.3, 1.0)
        v = V._result(p, 1100e6)
        q = pp.pairs(p)
        lp.append(min(math.log10(3) + len(x.i) * math.log10(x.chance) - math.lgamma(len(x.i) + 1) / math.log(10) if len(x.i) else 0.0 for x in q.values()))
        assert not v.verified
    assert np.mean(np.array(lp) <= -1) <= 0.1 and np.mean(np.array(lp) <= -2) <= 0.02


def test_identification():
    """The Morse letters from the times of the pairs; none from squitter alone, none when the look cuts them off."""
    rng = np.random.default_rng(6)
    for rate, dot in ((900, 0.1), (2700, 0.125), (2000, 0.16)):
        t = sy.beacon_times(rng, rate, 8.0, "MAB", 0.6, dot)
        assert pp.beacon_ident(t, 8.0) == "MAB" and pp.beacon_ident(sy.beacon_times(rng, rate, 8.0), 8.0) == ""
    assert pp.beacon_ident(sy.beacon_times(rng, 900, 30.0, "KX", 12.0), 30.0) == "KX"


def test_a_beacon_on_the_air_names_itself():
    dur = 3.4
    c = _look(sy.beacon_times(np.random.default_rng(7), 800, dur, "NA", 0.3, 0.125), 12.0, 1000e6, dur=dur)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert d.fields["beacon_ident"] == "NA" and d.variant == "beacon" and not d.ok and ladder(0.5, v, d)[0] == Level.VERIFIED


def test_centres_stay_on_the_plan():
    e = type("E", (), {"fc": 1216.0e6, "bw": 1e6, "source": type("S", (), {"rate": 1e7})()})()
    assert V.centres(e) == [] and s2.plan(1024e6) == {12.0: "ground X"} and set(s2.plan(1025e6)) == {12.0, 30.0, 36.0}
