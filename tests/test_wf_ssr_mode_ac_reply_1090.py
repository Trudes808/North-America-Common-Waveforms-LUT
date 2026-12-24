"""Mode A / C replies: what one is worth, what is no reply, and that no code is returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import ssr
from nacw.core.dsp.pulse_edges import Pulses
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import Case, add_noise, emission
from nacw.synth.waveforms import ssr_mode_ac_reply_1090 as sy

V, D = registry.verifier("ssr_mode_ac_reply_1090"), registry.demodulator("ssr_mode_ac_reply_1090")
FS = 16e6


def _case(replies, seed=0, snr=22.0, dur=0.01):
    x = np.zeros(int(dur * FS), dtype=np.complex64)
    for k, y in enumerate(replies):
        i = int((0.5e-3 + k * 1.7e-3) * FS)
        x[i: i + len(y)] = y
    return Case(add_noise(x, FS, 3e6, snr, np.random.default_rng(seed), 0.9), FS, 1090e6, 3e6)


def test_one_reply_is_worth_what_the_docstring_says():
    assert ssr.log10_reply(0) == pytest.approx(-1.75, abs=0.01) and ssr.log10_reply(4) == pytest.approx(-3.8, abs=0.1) and ssr.log10_reply(6) == pytest.approx(-5.0, abs=0.1)
    rng = np.random.default_rng(1)
    few, many = {"A1", "B2", "C4"}, {"A1", "A2", "A4", "B1", "B2", "C1", "C2", "D4"}
    v1, v2 = V.verify(emission(_case([sy.reply(FS, few, rng)]))), V.verify(emission(_case([sy.reply(FS, few, rng)] * 3)))
    v3 = V.verify(emission(_case([sy.reply(FS, many, rng)])))
    assert v1.measurements["replies"] == 1 and not v1.verified and v2.verified and v2.measurements["longest_run"] == 3 and v3.verified


def test_random_pulses_make_replies_no_oftener_than_the_term_says():
    """Pulses of the right width at random instants, 20 in 200 us (3000 records): replies with j pulses against the sum of the terms over every pulse."""
    rng, got = np.random.default_rng(2), 0
    n = 3000
    for _ in range(n):
        t = np.sort(rng.uniform(0, 200e-6, 20))
        got += len([r for r in ssr.replies(Pulses(t, np.full(20, 0.45), np.full(20, 50.0), 200e-6, 1.0)) if r.n])
    assert got <= n * 20 * sum(10 ** ssr.log10_reply(j) for j in range(1, 4))


def test_not_a_reply():
    rng = np.random.default_rng(3)
    y = sy.reply(FS, {"A1", "A4", "B2", "D1"}, rng)
    x_set = y + sy.pulse_shape(np.arange(len(y)) / FS * 1e6 - 1, 10.15, 0.45, 0.08, 0.1)          # the empty place filled
    wide = np.convolve(y, np.ones(9) / 9, mode="same")                                          # pulses of 1 us and more
    train = (np.mod(np.arange(int(8e-3 * FS)) / FS * 1e6, 20.3) < 0.45).astype(float)            # a constant interval of 20.3 us
    for q in (x_set, np.where(wide > 0.05, 1.0, 0.0), train):
        assert V.verify(emission(_case([q] * (1 if q is train else 4)))).measurements["replies"] == 0


def test_no_code_is_returned():
    c = sy.SYNTH.case(np.random.default_rng(4), 20.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert ladder(0.5, v, d)[0] == Level.VERIFIED and set(d.fields) <= {"fc_hz", "replies", "equal_to_one_before", "longest_run", "altitude_like", "spi"}
    assert not any("code" in str(e.stats) + str(e.identity) for e in v.events) and "code" not in str(v.handoff)
    assert d.fields["longest_run"] == 1 and d.fields["equal_to_one_before"] > 0 or d.fields["longest_run"] > 1
