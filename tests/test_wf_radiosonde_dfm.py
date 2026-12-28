"""DFM radiosonde: the frame against an independent coder, what constants and alternations give, what a part of a frame and another Manchester sender reach, and no sonde's data in the output."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import dfm as fr
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import radiosonde_dfm as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, gmsk, resample_complex
from tests._stages import foreign_case, noise_case

W = "radiosonde_dfm"
V, D = registry.verifier(W), registry.demodulator(W)


def nibbles(rng) -> list[int]:
    return [int(v) for v in rng.integers(0, 16, 33)]


def run(bits, snr=20.0, cut=(0.0, 9.0), seed=0, dev=2400.0, baud=2500.0):
    y = gmsk(tx.chips(bits), 48e3, baud, 0.5, h=2 * dev / baud)[int(cut[0] * 48e3): int(cut[1] * 48e3)]
    em = emission(Case(add_noise(y, 48e3, 10e3, snr, np.random.default_rng(seed)), 48e3, 402.7e6, 10e3))
    v = V.verify(em)
    d = D.demod(em, v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


def test_the_frame_against_the_other_coder():
    rng = np.random.default_rng(0)
    assert {tuple(tx.codeword(v)) for v in range(16)} == {tuple(int(b) for b in c) for c in fr.CODE}
    for _ in range(20):
        f = np.array(tx.frame(nibbles(rng)), dtype=np.uint8)
        assert fr.check(f)[:2] == (0, 0) and fr.log2_p(*fr.check(f)) <= -24
        f[int(rng.integers(16, 72))] ^= 1
        f[int(rng.integers(72, 176))] ^= 1
        assert fr.check(f)[:2] == (2, 0) and fr.log2_p(*fr.check(f)) <= -20
    # the masks the second description gives span the same checks
    c = fr.CODE.astype(int)
    for mask in (0xAA, 0x66, 0x1E, 0xFF):
        assert not (c[:, [i for i in range(8) if mask >> (7 - i) & 1]].sum(axis=1) % 2).any()
    p = np.mean([fr.log2_p(*fr.check(rng.integers(0, 2, 280))) < 0 for _ in range(3000)])
    assert p == 0


@pytest.mark.parametrize("content", [[0] * 33, [15] * 33, [5] * 33, [0, 15, 0] * 11, [5, 10, 5] * 11])
def test_a_constant_is_not_confirmed(content):
    """Constant and alternating contents are codewords throughout: they count nothing."""
    f = tx.frame(content)
    assert fr.check(f)[:2] == (0, 0) and fr.log2_p(*fr.check(f)) == 0.0
    v, d, lvl = run(f)
    assert not v.verified and not d.ok and d.integrity_bits == 0
    v, d, lvl = run(f * 5)                             # its sync five times: a DFM frame by its framing, and no more
    assert lvl == Level.VERIFIED and not d.ok and d.integrity_bits == 0
    for raw in ([0] * 1400, [1] * 1400, [0, 1] * 700, [0, 0, 1, 1] * 350):
        assert not run(raw)[0].verified


@pytest.mark.parametrize("cut,level", [((0.0, 0.025), Level.CANDIDATE), ((0.0, 0.15), Level.CANDIDATE), ((0.10, 0.20), Level.CANDIDATE), ((0.0, 0.23), Level.CONFIRMED), ((0.15, 0.46), Level.CONFIRMED)])
def test_what_a_part_of_a_transmission_reaches(cut, level):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        v, _, lvl = run(tx.frame(nibbles(rng)) + tx.frame(nibbles(rng)), cut=cut, seed=seed)
        assert lvl == level, (cut, seed, v.evidence)


def test_another_manchester_sender_is_not_one():
    """Random bits in Manchester at this very rate: the sync comes up by chance now and then, and what follows is no code."""
    for seed in range(40):
        v, d, lvl = run([int(b) for b in np.random.default_rng(seed).integers(0, 2, 3000)], snr=25.0, seed=seed)
        assert v.attempted and not v.verified and not d.ok, (seed, v.evidence)


@pytest.mark.parametrize("dev", [1500.0, 2400.0, 3500.0])
def test_the_deviation_is_not_assumed(dev):
    rng = np.random.default_rng(1)
    assert run(tx.frame(nibbles(rng)) + tx.frame(nibbles(rng)), snr=15.0, dev=dev)[2] == Level.CONFIRMED


@pytest.mark.parametrize("fs,centre", [(192e3, 31e3), (1e6, -310e3), (2.5e6, 0.9e6)])
def test_off_the_centre_of_a_wider_record(fs, centre):
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    c = tx.SYNTH.case(np.random.default_rng(5), 60.0)
    x = resample_complex(c.iq, c.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * centre * np.arange(len(x)) / fs), fs, 10e3, 12.0, np.random.default_rng(6), p_on=1.0)
    fc = 402.7e6 + centre
    v = V.verify(em := Emission(source=SnippetSource(x, fs, 402.7e6), f_lo=fc - 7e3, f_hi=fc + 8e3))
    d = D.demod(em, v)
    assert v.verified and d.ok and tx.SYNTH.check(c.truth, d) and abs(d.fields["chip_rate_hz"] - 2500) < 0.5, d.evidence
    assert abs(d.fields["channel_mhz"] - (fc + c.truth["f_off_hz"]) / 1e6) < 1.1e-3


def test_nothing_of_the_sonde_is_returned():
    c = tx.SYNTH.case(np.random.default_rng(2), 25.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert set(d.fields) <= {*D.open_fields, "fc_hz"} and all(isinstance(x, (int, float)) for x in d.fields.values())
    assert len(json.dumps([d.fields, d.evidence, v.evidence, v.measurements, [e.stats for e in d.events]])) < 2000


def test_the_neighbours_and_noise():
    for w in ("lmr_analog_nbfm", "p25_phase1", "dmr", "nxdn", "pocsag", "flex", "radiosonde_rs41"):
        for seed in range(4):
            v = V.verify(emission(foreign_case(W, w, np.random.default_rng(seed), 25.0)))
            assert v.attempted and not v.evidence.startswith("error") and not v.verified, (w, seed, v.evidence)
            r = registry.verifier(w).verify(emission(foreign_case(w, W, np.random.default_rng(seed), 25.0)))
            assert r.attempted and not r.evidence.startswith("error") and not r.verified, (w, seed, r.evidence)
    n = int(1.2 * 48e3)
    for f in (0.0, 1250.0, 2400.0):
        x = np.exp(2j * np.pi * f * np.arange(n) / 48e3).astype(np.complex64)
        assert not V.verify(emission(Case(add_noise(x, 48e3, 10e3, 30.0, np.random.default_rng(1)), 48e3, 402.7e6, 10e3))).verified
    for seed in range(20):
        v = V.verify(emission(noise_case(W, np.random.default_rng(seed))))
        assert v.attempted and not v.verified


def test_the_record():
    assert W in entry_by_id(load_library())["radiosonde_403"]["waveforms"]
