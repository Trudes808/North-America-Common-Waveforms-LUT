"""MDC1200: the block decoder against a transcription of the public encoder, bursts inside a voice transmission, copies, and no unit number returned."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.fec import mdc1200 as fec
from nacw.stage2_verify.waveforms import mdc1200 as s2
from nacw.synth.waveforms import mdc1200 as tx
from nacw.synth.waveforms._base import emission


def bits(octets):
    return np.array([(v >> (7 - j)) & 1 for v in octets for j in range(8)], dtype=np.float32)


def test_blocks_decode_with_errors():
    rng = np.random.default_rng(0)
    soft, want = [], []
    for i in range(40):
        op, arg, unit = int(rng.integers(256)), int(rng.integers(256)), int(rng.integers(1, 65536))
        s = 2 * bits(tx.enc_str(op, arg, unit)) - 1
        s[rng.choice(112, i % 6, replace=False)] *= -0.6
        soft.append(s), want.append((op, arg, unit >> 8, unit & 255))
    o, ok = fec.decode(np.stack(soft))
    assert ok.all() and [tuple(int(v) for v in x[:4]) for x in o] == want
    assert not fec.decode(np.ones((1, 112), np.float32))[1][0] and not fec.decode(-np.ones((1, 112), np.float32))[1][0]


def test_random_blocks_pass_the_check_as_often_as_16_bits_say():
    o, ok = fec.decode(np.random.default_rng(1).standard_normal((60_000, 112)).astype(np.float32))
    assert ok.sum() <= 6


def test_a_burst_is_its_own_event_inside_the_voice_channel():
    """The voice verifies over the whole transmission; the burst is an event of 0.147 s of its own at its place in it."""
    V, D, W = registry.verifier("mdc1200"), registry.demodulator("mdc1200"), registry.verifier("lmr_analog_nbfm")
    n = 0
    for seed in range(12):
        c = tx.SYNTH.case(np.random.default_rng(seed), 20.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert d.ok and tx.SYNTH.check(c.truth, d) and len(d.events) == 1
        e, off = d.events[0], c.truth["t_off_s"]
        assert abs(e.t1 - off - c.truth["t1"]) < 0.004 and 0.12 < e.t1 - e.t0 < 0.15
        w = W.verify(emission(c))
        if c.truth["where"] != "alone" and w.verified:
            n += 1
            assert w.events[0].t0 <= e.t0 + 0.05 and w.events[0].t1 >= e.t1 - 0.05 and w.events[0].t1 - w.events[0].t0 > 3 * (e.t1 - e.t0)
        assert "unit" not in str(d.fields).lower() and set(d.fields) <= {*D.open_fields, "fc_hz"}
    assert n >= 3


def test_copies_count_once():
    """The same burst twice is worth no more than once; two different ones are."""
    one = registry.synth("mdc1200").case(np.random.default_rng(4), 25.0)
    V = registry.verifier("mdc1200")
    a = V.verify_iq(one.iq, one.fs, one.fc_hz)
    b = V.verify_iq(np.concatenate([one.iq, one.iq]), one.fs, one.fc_hz)
    other = registry.synth("mdc1200").case(np.random.default_rng(9), 25.0)
    c = V.verify_iq(np.concatenate([one.iq, other.iq]), one.fs, one.fc_hz)
    assert b.measurements["bursts"] == 2 and -1 < b.log10_pfa - a.log10_pfa < 1 and c.log10_pfa < a.log10_pfa - 8
    assert s2.burst_log10_p(0, 0) < s2.burst_log10_p(2, 30) < s2.burst_log10_p(5, 10) < -6
