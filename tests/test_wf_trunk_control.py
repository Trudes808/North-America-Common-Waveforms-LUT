"""motorola_type2_control and edacs_control: the codes against their own definitions, what the bound and the check give on constant and repeated words, neighbours both ways, and that no field of a
word but its kind and the system's number comes out."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import frame_train as ft
from nacw.core.fec import edacs, smartnet
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.synth import modulators as sm
from nacw.synth.waveforms import motorola_type2_control as tx
from nacw.synth.waveforms._base import add_noise, noise_only, resample_complex
from tests._stages import run_stages

TYPE2, EDACS = "motorola_type2_control", "edacs_control"
IDS = (TYPE2, EDACS)
NEIGHBOURS = ("p25_phase1", "p25_phase1_lsm", "dmr", "nxdn", "lmr_analog_nbfm", "mdc1200", "pocsag", "flex")


def gf2_mul(a: int, b: int) -> int:
    r = 0
    while b:
        r ^= a if b & 1 else 0
        a, b = a << 1, b >> 1
    return r


def gf2_mod(a: int, m: int) -> int:
    while a.bit_length() >= m.bit_length():
        a ^= m << (a.bit_length() - m.bit_length())
    return a


def of_bits(b) -> int:
    return int("".join(str(int(x)) for x in b), 2)


def fsk(bits, wid):
    s, v = registry.synth(wid), registry.verifier(wid)
    return sm.cpm(2.0 * np.asarray(bits, float) - 1.0, v.rate, s.fs, 2 * (3.0e3 if wid == TYPE2 else 2.8e3) / v.rate, None, 2)


# ------------------------------------------------------------------------------------------------ the codes
def test_the_cyclic_code_of_length_45():
    """The three divisors of x^45 + 1 of degree 10 whose code is 45 long: the patents leave these, the generator used is one."""
    full = 1 << 45 | 1
    fits = [g for g in range(1 << 10, 1 << 11) if g & 1 and gf2_mod(full, g) == 0 and all(gf2_mod(1 << n | 1, g) for n in (3, 5, 9, 15))]
    assert fits == sorted(gf2_mul(0b1001001, q) for q in (0b10011, 0b11001, 0b11111)) and smartnet.GENERATOR in fits
    assert smartnet.GENERATOR == gf2_mul(0b1001001, 0b10011)
    d = np.random.default_rng(0).integers(0, 2, (30, 27)).astype(np.uint8)
    for r in d:
        assert gf2_mod(of_bits(np.concatenate([r, r.astype(int) @ smartnet.CHECK % 2])), smartnet.GENERATOR) == 0


def test_a_word_as_the_patents_order_it():
    """US 5,784,388: OUTREG(2 i) = BITREG(i), OUTREG(2 i + 1) = BITREG(i + 38), then the sequence $198703565B; $AC in front."""
    d = np.random.default_rng(1).integers(0, 2, (20, 27)).astype(np.uint8)
    for r, w in zip(d, smartnet.encode(d)):
        assert of_bits(w[:8]) == 0xAC and len(w) == 84
        reg = w[8:]
        out = [int(reg[i // 2 + (38 if i % 2 else 0)]) for i in range(37)]
        a = [0x198703565B >> (36 - i) & 1 for i in range(37)]
        assert [x ^ y for x, y in zip(out, a)][:27] == list(r) and reg[38 + 18] == 0
        assert [int(reg[19 + j]) for j in range(1, 19)] == [out[2 * j] ^ out[2 * j - 1] for j in range(1, 19)]


def test_a_word_puts_two_wrong_bits_right_and_random_ones_do_not_pass():
    rng = np.random.default_rng(2)
    d = rng.integers(0, 2, (400, 27)).astype(np.uint8)
    x = smartnet.encode(d)[:, 8:]
    for j in range(76):
        y = x[:4].copy()
        y[:, j] ^= 1
        got, ok, n = smartnet.decode(y)
        assert ok.all() and (n == 1).all() and (got == d[:4]).all(), j
    y = x.copy()
    for r in y:
        r[rng.choice(76, 2, replace=False)] ^= 1
    got, ok, _ = smartnet.decode(y)
    assert ok.mean() > 0.85 and (got[ok] == d[ok]).all()
    assert smartnet.decode(rng.integers(0, 2, (100_000, 76)))[1].sum() == 0
    assert abs(smartnet.WORD_BITS - (49 - math.log2(2927))) < 1e-9


def test_the_bch_code_corrects_two_errors_in_forty():
    assert edacs.GENERATOR == gf2_mul(0b1000011, 0b1010111)
    h = [1 << (11 - j) for j in range(12)]
    syn = [of_bits(r) for r in edacs.CHECK] + h                # the syndrome of one wrong bit at each place
    two = [0] + syn + [a ^ b for a, b in itertools.combinations(syn, 2)]
    assert len(set(two)) == len(two) == 1 + 40 + 780
    m = np.random.default_rng(3).integers(0, 2, (40, 2, 28)).astype(np.uint8)
    x = edacs.encode(m)
    assert x.shape == (40, 288) and of_bits(x[0, :48]) == 0x555557125555
    assert (x[:, 88:128] == 1 - x[:, 48:88]).all() and (x[:, 128:168] == x[:, 48:88]).all()
    v, agree, ok = edacs.decode(x[:, 48:])
    assert ok.all() and agree.all() and (v[:, :28] == m.reshape(-1, 28)).all()


@pytest.mark.parametrize("b", (0, 1))
def test_a_constant_word_is_refused(b):
    assert not smartnet.decode(np.full((1, 76), b))[1].any()                     # the sequence added at the transmitter is there for that
    assert not edacs.decode(np.full((1, 240), b))[1].any()                       # the middle copy is inverted
    for w in ([b, 1 - b] * 120,):
        assert not smartnet.decode(np.array(w[:76])[None])[1].any() and not edacs.decode(np.array(w)[None])[2].any()


@pytest.mark.parametrize("wid", IDS)
def test_valid_frames_around_a_constant_word_earn_nothing(wid):
    """Frames whose words are all zero as information (a valid codeword of the BCH code; a word with its check for the other): the same frame again and again is one frame, and its word is none."""
    z = smartnet.encode(np.zeros((43, 27), np.uint8)) if wid == TYPE2 else edacs.encode(np.zeros((34, 2, 28), np.uint8))
    s = registry.synth(wid)
    x = add_noise(fsk(z.reshape(-1), wid), s.fs, s.bw_hz, 25.0, np.random.default_rng(4))
    v = registry.verifier(wid).verify_iq(x, s.fs, 0.0)
    d = registry.demodulator(wid).demod_iq(x, s.fs, 0.0, None)
    assert not v.verified and not d.ok and d.n_ok == 0 and d.integrity_bits == 0, (v.evidence, d.evidence)


@pytest.mark.parametrize("wid", IDS)
def test_one_word_repeated_does_not_confirm(wid):
    r = np.random.default_rng(5)
    z = np.repeat(smartnet.encode(r.integers(0, 2, (1, 27))), 43, axis=0) if wid == TYPE2 else np.repeat(edacs.encode(r.integers(0, 2, (1, 2, 28))), 34, axis=0)
    s = registry.synth(wid)
    x = add_noise(fsk(z.reshape(-1), wid), s.fs, s.bw_hz, 25.0, r)
    v = registry.verifier(wid).verify_iq(x, s.fs, 0.0)
    d = registry.demodulator(wid).demod_iq(x, s.fs, 0.0, None)
    assert not v.verified and not d.ok, (v.evidence, d.evidence)


def check_rows(generator: int) -> np.ndarray:
    rows = []
    for i in range(27):
        r = 1 << (36 - i)
        for b in range(36, 9, -1):
            if r >> b & 1:
                r ^= generator << (b - 10)
        rows.append([r >> (9 - j) & 1 for j in range(10)])
    return np.array(rows, np.uint8)


@pytest.mark.parametrize("quartic,right", [(0b10011, True), (0b11001, False), (0b11111, False)])
def test_a_carrier_of_another_generator_is_not_confirmed(quartic, right, monkeypatch):
    """The three generators the patents leave share a factor: one genuine word in sixteen passes a wrong one, and two were enough (the audit of 2026-12-28, question 6: 13 and 17 of 20 carriers confirmed). The share of the
    words that pass tells."""
    from nacw.core.types import Level
    from nacw.pipeline.confidence import ladder
    from nacw.synth.waveforms._base import Case, emission
    s, own = registry.synth(TYPE2), smartnet.CHECK
    levels = []
    for k in range(8):
        r = np.random.default_rng(k)
        words = r.integers(0, 2, (44, 27)).astype(np.uint8)
        monkeypatch.setattr(smartnet, "CHECK", check_rows(gf2_mul(0b1001001, quartic)))
        bits = smartnet.encode(words).reshape(-1)[30:]
        monkeypatch.setattr(smartnet, "CHECK", own)
        c = Case(add_noise(fsk(bits, TYPE2), s.fs, s.bw_hz, 20.0, r), s.fs, s.fc_hz, s.bw_hz)
        v = registry.verifier(TYPE2).verify(emission(c))
        d = registry.demodulator(TYPE2).demod(emission(c), v)
        assert v.verified and (d.fields["share_ok"] > 0.95 if right else d.fields["share_ok"] < 0.3) and "%" in d.evidence
        levels.append(ladder(0.5, v, d)[0])
    assert set(levels) == {Level.CONFIRMED if right else Level.VERIFIED}


# ------------------------------------------------------------------------------------------------ the bound
def test_what_verifies():
    a, b = registry.verifier(TYPE2).frame, registry.verifier(EDACS).frame
    assert ft.bound([0, 0], a, 1344) > VERIFY_MAX_LOG10_PFA >= ft.bound([0, 0, 0], a, 1344)
    assert ft.bound([0], b, 4608) == 0.0 and ft.bound([0, 0], b, 4608) <= VERIFY_MAX_LOG10_PFA
    assert ft.bound([2] * 40, a, 1344) == 0.0                                    # a dotted line has two wrong bits of the eight, always


@pytest.mark.parametrize("wid", IDS)
def test_noise_and_frames_that_repeat(wid):
    """The best of 80 seconds of noise against the bound, and noise that repeats at the frame length (one chance match in every frame)."""
    v, s = registry.verifier(wid), registry.synth(wid)
    best = []
    for k in range(80):
        r = v.verify_iq(noise_only(int(s.fs), np.random.default_rng(k)), s.fs, 0.0)
        best.append(r.log10_pfa or 0.0)
        assert not r.verified, r.evidence
    assert min(best) > -3.0
    n = int(round(v.frame.length * s.fs / v.rate))
    for k in range(12):
        x = np.tile(noise_only(n, np.random.default_rng(1000 + k)), int(s.fs) // n)
        assert not v.verify_iq(x, s.fs, 0.0).verified
        x = add_noise(x, s.fs, s.bw_hz, 10.0, np.random.default_rng(k))
        assert not v.verify_iq(x, s.fs, 0.0).verified


# ------------------------------------------------------------------------------------------------ the transmitter
@pytest.mark.parametrize("fs", (50e3, 200e3, 390.625e3))
@pytest.mark.parametrize("wid", IDS)
def test_rates_and_offsets(wid, fs):
    s = registry.synth(wid)
    for k, off in enumerate((-2.0e3, 0.0, 1.5e3)):
        c = s.case(np.random.default_rng(k), 15.0, f_off_hz=0.0)
        c.iq = resample_complex(c.iq, c.fs, fs)
        c.iq = add_noise(c.iq * np.exp(2j * np.pi * off / fs * np.arange(len(c.iq))), fs, s.bw_hz, 25.0, np.random.default_rng(k)).astype(np.complex64)
        c.fs = fs
        v, d = run_stages(wid, c)[:2]
        assert v.verified and d.ok and s.check(c.truth, d), (v.evidence, d.evidence)
        assert abs(v.measurements["carrier_offset_hz"] - off) < 400
        flipped = registry.demodulator(wid).demod_iq(np.conj(c.iq), fs, c.fc_hz)
        assert flipped.ok


def test_nothing_of_a_word_but_its_kind_comes_out():
    """Neither the fields nor the events nor the text hold a 16-bit field of any word but the system's own number."""
    s = registry.synth(TYPE2)
    c = s.case(np.random.default_rng(6), 25.0)
    _, d = run_stages(TYPE2, c)[:2]
    assert set(d.fields) <= {"carrier_offset_hz", "bit_rate_hz", "words", "words_ok", "distinct_words", "share_ok", "kinds", "frames", "frame_bits", "system_id", "fc_hz", "fs_hz"}
    assert set(d.fields["kinds"]) <= {"first of a pair", "system status", "system number", "other"} and d.fields["system_id"] == c.truth["system_id"]
    assert all(not e.identity and set(e.stats) == {"new"} for e in d.events)
    w = tx.words(np.random.default_rng(7), 43, 0x1234)                          # announced once only: not reported
    low = w[:, 17:] @ (1 << np.arange(9, -1, -1))
    w = np.concatenate([w[:4], w[4:][~np.isin(low[4:], (0x308, 0x30B))]])
    x = add_noise(fsk(smartnet.encode(w).reshape(-1), TYPE2), s.fs, s.bw_hz, 25.0, np.random.default_rng(8))
    d = registry.demodulator(TYPE2).demod_iq(x, s.fs, 0.0)
    assert d.ok and "system_id" not in d.fields


# ------------------------------------------------------------------------------------------------ neighbours
def cross(target, source, seeds):
    s, v, d = registry.synth(source), registry.verifier(target), registry.demodulator(target)
    for k in seeds:
        rng = np.random.default_rng(300 + k)
        if hasattr(s, "draw_mode"):
            s.draw_mode(rng)
        c = s.case(rng, 25.0)
        fs = max(c.fs, 50e3)
        x = resample_complex(c.iq, c.fs, fs) if fs != c.fs else c.iq
        r = v.verify_iq(x, fs, c.fc_hz)
        g = d.demod_iq(x, fs, c.fc_hz, None)
        assert not r.verified and not g.ok, (target, source, k, r.evidence, g.evidence)


@pytest.mark.parametrize("other", NEIGHBOURS)
@pytest.mark.parametrize("wid", IDS)
def test_neighbours(wid, other):
    cross(wid, other, range(4))
    cross(other, wid, range(3))


def test_the_two_do_not_take_each_other():
    cross(TYPE2, EDACS, range(4))
    cross(EDACS, TYPE2, range(4))


@pytest.mark.parametrize("wid", IDS)
def test_carriers_tones_and_dotting(wid):
    v, s = registry.verifier(wid), registry.synth(wid)
    n = int(s.fs)
    t = np.arange(n) / s.fs
    rng = np.random.default_rng(9)
    kinds = {"carrier": np.ones(n), "dotting": fsk(np.arange(int(v.rate)) % 2, wid), "pairs": fsk(np.arange(int(v.rate)) // 2 % 2, wid), "random bits": fsk(rng.integers(0, 2, int(v.rate)), wid),
             "wobbling tone": np.exp(3j * np.sin(2 * np.pi * 0.5 * v.rate * t + 4 * np.sin(2 * np.pi * 3 * t))), "sweep": np.exp(2j * np.pi * 2000 * t * t)}
    for name, x in kinds.items():
        for snr in (10.0, 30.0):
            assert not v.verify_iq(add_noise(x.astype(np.complex64), s.fs, s.bw_hz, snr, rng), s.fs, 0.0).verified, name


# ------------------------------------------------------------------------------------------------ a look
def test_a_look_names_both_beside_their_neighbours(tmp_path):
    """File mode over half a second of 20 MSps: each control channel confirmed at its own place and named, the neighbours as before, nothing taken for another."""
    import csv

    from nacw.cli import main
    from tools import wave3c_scene
    scene = [(TYPE2, 855.2375e6, None), (EDACS, 857.4375e6, None), ("p25_phase1", 852.0125e6, None), ("dmr", 853.8625e6, None), ("lmr_analog_nbfm", 859.9625e6, None)]
    wave3c_scene.build(tmp_path / "x", 20e6, 861.3e6, 1.0, 22.0, scene=scene, name="trunk_scene")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    rows = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    mid = lambda r: 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"]))
    for w, f, name in ((TYPE2, 855.2375e6, "/SmartNet"), (EDACS, 857.4375e6, "/EDACS")):
        here = [r for r in rows if abs(mid(r) - f) < 3e4]
        assert here and all(r["waveform"] == w and r["level"] == "confirmed" and name in r["label"] for r in here), [(r["label"], r["level"], r["waveform"]) for r in here]
    for r in rows:
        if r["level"] in ("verified", "confirmed"):
            assert any(r["waveform"] == w and abs(mid(r) - f) < 0.1e6 for w, f, _ in scene), (r["label"], r["waveform"], mid(r))
