"""LMS-6 radiosonde (403 MHz): the codes against an independent coder, what constants and another order of the bits give, what a part of a block reaches, and no sonde's data in the output."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import ccsds
from nacw.core.fec.rs import ReedSolomon
from nacw.core.library import entry_by_id, load_library
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import radiosonde_lms6 as s2
from nacw.stage3_demod.waveforms import radiosonde_lms6 as s3
from nacw.synth.waveforms import radiosonde_lms6 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, gmsk, resample_complex
from tests._stages import foreign_case, noise_case

W = "radiosonde_lms6"
V, D = registry.verifier(W), registry.demodulator(W)


def rnd(rng, n=223) -> bytes:
    return bytes(int(v) for v in rng.integers(0, 256, n))


def run(bits, snr=20.0, cut=(0.0, 99.0), seed=0, mirror=False, baud=4800.0):
    x = gmsk(bits, 48e3, baud, 1.0, h=2 * tx.DEVIATION_HZ / 4800)[int(cut[0] * 48e3): int(cut[1] * 48e3)]
    em = emission(Case(add_noise(np.conj(x) if mirror else x, 48e3, 12e3, snr, np.random.default_rng(seed)), 48e3, 403.25e6, 12e3))
    v = V.verify(em)
    d = D.demod(em, v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


def test_the_codes_against_the_other_coder():
    rng = np.random.default_rng(0)
    ref = ReedSolomon(8, 0x187, 112, 11, 32)
    words = []
    for _ in range(6):
        a = rnd(rng)
        w = a + tx.parity(a)
        assert ref.is_codeword(w)
        words.append(np.frombuffer(w, np.uint8))
    bad = np.array(words)
    for k, n in enumerate((0, 1, 8, 15, 16, 17)):
        bad[k, rng.choice(255, n, replace=False)] ^= rng.integers(1, 256, n).astype(np.uint8)
    out, n = ccsds.correct(bad)
    assert n.tolist() == [0, 1, 8, 15, 16, -1] and (out[:5] == np.array(words[:5])).all()
    c = tx.coded([bytes(223)])
    assert c[16:80] == s2.WORD.tolist() and "".join(map(str, s2.WORD)) == format(0x56081C971AA73D3E, "064b")
    assert s3.block_bits(0) > 250 and 40 < s3.block_bits(16) < 45


def test_constant_blocks_are_not_confirmed():
    """A constant word is a codeword of this code, whatever the constant."""
    for v in (0, 7, 255):
        data = bytes([v]) * 223
        assert tx.parity(data) == bytes([v]) * 32 and ccsds.correct(np.full((1, 255), v, np.uint8))[1][0] == 0
        got, d, lvl = run(tx.coded([data] * 3))
        assert got.verified and lvl == Level.VERIFIED and not d.ok and d.integrity_bits == 0 and d.n_tried >= 2
    for raw in ([0] * 9000, [1] * 9000, [0, 1] * 4500):
        assert not run(raw)[0].verified


def test_octets_the_other_way_round_are_another_sender():
    """The same blocks with octets most significant bit first, as CCSDS has them: the marker verifies, the codeword does not confirm an LMS-6."""
    rng = np.random.default_rng(1)
    turn = lambda b: bytes(int(format(v, "08b")[::-1], 2) for v in b)      # noqa: E731
    datas = [rnd(rng) for _ in range(3)]
    line = "".join(format(0x1ACFFC1D, "040b") + "".join(format(v, "08b")[::-1] for v in turn(a + tx.parity(a))) for a in datas)
    bits = ccsds.coded(np.array([int(c) for c in line], np.uint8)).tolist()
    v, d, lvl = run(bits)
    assert v.verified and lvl == Level.VERIFIED and not d.ok


@pytest.mark.parametrize("cut,level", [((0.0, 0.025), Level.VERIFIED), ((0.10, 0.125), Level.CANDIDATE), ((0.0, 0.8), Level.VERIFIED), ((0.02, 0.85), Level.CANDIDATE), ((0.0, 0.88), Level.CONFIRMED),
                                       ((0.4, 1.70), Level.VERIFIED), ((0.4, 1.76), Level.CONFIRMED)])
def test_what_a_part_reaches(cut, level):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        v, d, lvl = run(tx.coded([rnd(rng), rnd(rng)]) + [0, 1] * 60, cut=cut, seed=seed)
        assert lvl == level, (cut, seed, v.evidence, d.evidence)


def test_a_slow_clock_and_a_mirrored_band():
    rng = np.random.default_rng(2)
    bits = tx.coded([rnd(rng) for _ in range(3)])
    for baud, mirror in ((4797.8, False), (4800.0, True), (4802.0, True)):
        v, d, lvl = run(bits, snr=12.0, mirror=mirror, baud=baud)
        assert lvl == Level.CONFIRMED and v.measurements["mirrored"] == mirror and d.n_ok >= 2 and abs(d.fields["bit_rate_hz"] - baud) < 0.4, d.fields


@pytest.mark.parametrize("fs,centre", [(192e3, 31e3), (1e6, -310e3), (2.5e6, 0.9e6)])
def test_off_the_centre_of_a_wider_record(fs, centre):
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    c = tx.SYNTH.case(np.random.default_rng(5), 60.0)
    x = resample_complex(c.iq, c.fs, fs)
    x = add_noise(x * np.exp(2j * np.pi * centre * np.arange(len(x)) / fs), fs, 12e3, 12.0, np.random.default_rng(6), p_on=1.0)
    fc = 403.25e6 + centre
    v = V.verify(em := Emission(source=SnippetSource(x, fs, 403.25e6), f_lo=fc - 8e3, f_hi=fc + 9e3))
    d = D.demod(em, v)
    assert v.verified and tx.SYNTH.check(c.truth, d) and abs(d.fields["channel_mhz"] - (fc + c.truth["f_off_hz"]) / 1e6) < 1.2e-3, d.evidence


def test_nothing_of_the_sonde_is_returned():
    c = tx.SYNTH.case(np.random.default_rng(2), 25.0)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    assert set(d.fields) <= {*D.open_fields, "fc_hz"} and all(isinstance(x, (int, float)) for x in d.fields.values())
    assert len(json.dumps([d.fields, d.evidence, v.evidence, v.measurements, [e.stats for e in d.events]])) < 2000


def test_frames_across_blocks_are_counted():
    rng = np.random.default_rng(4)
    s = rnd(rng, 100) + tx.frame(rng) + rnd(rng, 40) + tx.frame(rng) + rnd(rng, 83)
    v, d, _ = run(tx.coded([s[223 * i: 223 * i + 223] for i in range(3)]) + [0, 1] * 60)
    assert d.n_ok == 3 and d.fields["frames"] == 2


def test_the_neighbours_and_noise():
    for w in ("lmr_analog_nbfm", "p25_phase1", "dmr", "nxdn", "pocsag", "flex", "radiosonde_rs41", "radiosonde_dfm", "radiosonde_imet4"):
        for seed in range(3):
            v = V.verify(emission(foreign_case(W, w, np.random.default_rng(seed), 25.0)))
            assert v.attempted and not v.evidence.startswith("error") and not v.verified, (w, seed, v.evidence)
            r = registry.verifier(w).verify(emission(foreign_case(w, W, np.random.default_rng(seed), 25.0)))
            assert r.attempted and not r.evidence.startswith("error") and not r.verified, (w, seed, r.evidence)
    for seed in range(15):
        v = V.verify(emission(noise_case(W, np.random.default_rng(seed))))
        assert v.attempted and not v.verified


def test_the_record():
    assert W in entry_by_id(load_library())["radiosonde_403"]["waveforms"]
