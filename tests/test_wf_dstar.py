"""D-STAR: the header coder against MMDVM's transcription, transmissions joined in their middle, the pattern alone, silence frames, no call sign returned."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.fec import dstar as fec
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import dstar as s2
from nacw.synth.waveforms import dstar as tx
from nacw.synth.waveforms._base import emission

V, D = registry.verifier("dstar"), registry.demodulator("dstar")
# MMDVM DStarTX.cpp: places (octet x 8 + bit - 4) of the first coded bits in INTERLEAVE_TABLE_TX, and the octets of SCRAMBLE_TABLE_TX from the ninth on
PLACES = {0: 0, 1: 28, 2: 56, 12: 336, 13: 363, 23: 633, 24: 1, 48: 2}


def test_interleaver_and_scrambler_are_mmdvms():
    assert sorted(fec.PLACE) == list(range(660)) and all(fec.PLACE[i] == p for i, p in PLACES.items())
    assert "".join(map(str, fec.SCRAMBLE[:20])) == "00001110111100101100" and (fec.SCRAMBLE[127:254] == fec.SCRAMBLE[:127]).all()


def test_header_round_trip():
    rng = np.random.default_rng(0)
    for i in range(10):
        h = tx.header_octets(rng, bool(i % 2), i == 3)
        s = 2.0 * np.array(tx.header_bits(h)) - 1
        s[rng.choice(660, 25, replace=False)] *= -0.5
        o, ok = fec.decode(s[None].astype(np.float32))
        assert ok[0] and bytes(o[0]) == h
    assert not fec.decode(np.random.default_rng(1).standard_normal((3000, 660)).astype(np.float32))[1].any()
    assert not any(fec.decode(np.full((1, 660), c, np.float32))[1][0] for c in (-1.0, 0.0, 1.0))


def test_starts_and_late_entries():
    n = {False: 0, True: 0}
    for seed in range(24):
        c = tx.SYNTH.case(np.random.default_rng(seed), 20.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        level = ladder(0.5, v, d)[0]
        assert v.verified and (v.measurements["headers"] == 1) == (not c.truth["late"])
        if not c.truth["late"]:
            assert level == Level.CONFIRMED
        if level == Level.CONFIRMED:
            n[c.truth["late"]] += 1
            assert tx.SYNTH.check(c.truth, d)
            shown = str(d.fields) + d.evidence + v.evidence + str([(e.identity, e.stats) for e in d.events])
            assert not any(s in shown for s in ("KQ", "WQ", "CQ")) and set(d.fields) <= {*D.open_fields, "fc_hz"}
    assert n[False] >= 8 and n[True] >= 4


def test_one_pattern_is_no_evidence():
    assert s2.word_log10_p("pattern", 0) + np.log10(4e4) > -4 > s2.word_log10_p("header", 0) + np.log10(8e4)


def test_silence_frames_are_no_copies():
    bits = np.random.default_rng(0).integers(0, 2, (1, 72 + s2.AFTER)).astype(np.int8).repeat(3, axis=0)
    assert s2._copies(bits) == [False, True, True]
    bits[:, :72] = fec.NULL_VOICE
    assert s2._copies(bits) == [False, False, False]
