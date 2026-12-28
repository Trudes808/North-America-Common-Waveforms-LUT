"""Digital selective calling on marine channel 70: the character code against the standard's table, what a call returns, constant content, cut calls, the bound, and the neighbours."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import dsc
from nacw.stage2_verify.waveforms import vhf_dsc_ch70 as s2
from nacw.synth.waveforms import vhf_dsc_ch70 as tx
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only, resample_complex

from tests._stages import foreign_case

W = "vhf_dsc_ch70"
V, D = registry.verifier(W), registry.demodulator(W)
# Table A1-1 of Recommendation ITU-R M.493-16, Y a one and B a zero, bit 1 first
TABLE = {0: "BBBBBBBYYY", 1: "YBBBBBBYYB", 43: "YYBYBYBBYY", 64: "BBBBBBYYYB", 104: "BBBYBYYYBB", 105: "YBBYBYYBYY", 106: "BYBYBYYBYY", 107: "YYBYBYYBYB", 108: "BBYYBYYBYY", 109: "YBYYBYYBYB",
         110: "BYYYBYYBYB", 111: "YYYYBYYBBY", 112: "BBBBYYYYBB", 116: "BBYBYYYBYY", 117: "YBYBYYYBYB", 120: "BBBYYYYBYY", 122: "BYBYYYYBYB", 125: "YBYYYYYBBY", 127: "YYYYYYYBBB"}
rng_ = np.random.default_rng


def shown(bits: str, snr: float = 20.0, seed: int = 0, lead_s: float = 0.02, tail_s: float = 0.03, fs: float = 50e3):
    x = np.concatenate([np.zeros(int(lead_s * fs), np.complex64), tx.modulate(bits, fs), np.zeros(int(tail_s * fs), np.complex64)])
    c = Case(add_noise(x, fs, 16e3, snr, rng_(seed)), fs, tx.SYNTH.fc_hz, 16e3, {}, snr)
    v = V.verify(emission(c))
    return v, D.demod(emission(c), v)


def content(m: int, seed: int = 0) -> list[int]:
    return [int(v) for v in rng_(seed).integers(0, 100, m)]


# ------------------------------------------------------------------------------------------------ the format
def test_the_characters_are_the_table_s():
    for k, y in TABLE.items():
        assert "".join("BY"[b] for b in dsc.character(k)) == y == tx.ten_bits(k)
        assert dsc.symbols(dsc.character(k)) == k
    every = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    s = dsc.symbols(every)
    assert (s >= 0).sum() == 128 and set(s[s >= 0]) == set(range(128))                  # one in eight: three bits


def test_constant_words_are_no_characters_and_no_call():
    """All zeros, all ones and the dot pattern fail the characters' own check; a stream of any one character has no phasing; a call of constant content passes its ECC and is refused."""
    for w in (np.zeros(10, int), np.ones(10, int), np.arange(10) % 2, 1 - np.arange(10) % 2):
        assert dsc.symbols(w) == -1
    for sym in (0, 64, 111, 125, 127):
        v, d = shown(tx.ten_bits(sym) * 60)
        assert not v.verified and not d.ok, sym
    for bits in ("B" * 600, "Y" * 600, "BY" * 300, "BBYY" * 150):
        v, d = shown(bits)
        assert not v.verified and not d.ok
    for same in (0, 99, 126):
        v, d = shown(tx.line(tx.call_symbols(116, [same] * 14, 127)))
        assert v.verified and not d.ok and d.integrity_bits == 0 and "constant content refused" in d.evidence


# ------------------------------------------------------------------------------------------------ both stages
@pytest.mark.parametrize("fs", [50e3, 192e3, 1e6])
def test_calls_at_several_rates_and_off_the_centre(fs):
    got = set()
    for seed in range(6):
        c = tx.SYNTH.case(rng_(seed), 40.0, f_off_hz=(-2500.0, 0.0, 2500.0)[seed % 3])
        x = resample_complex(c.iq, c.fs, fs) if fs != c.fs else c.iq
        c = Case(add_noise(x, fs, 16e3, 12.0, rng_(seed + 50), 1.0), fs, c.fc_hz, c.bw_hz, c.truth)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert v.verified and v.log10_pfa < -12 and d.ok and d.integrity_bits >= 24 and tx.SYNTH.check(c.truth, d), (seed, v.evidence, d.evidence)
        e, off = d.events[0], c.truth["t_off_s"]
        assert abs(e.t0 - off - c.truth["t0"]) < 2e-3 and abs(e.t1 - off - c.truth["t1"]) < 2e-3
        got.add(c.truth["kind"])
    assert len(got) >= 3


def test_sensitivity():
    """SNR in 16 kHz: verified in every call at 5 dB, confirmed in 9 of 10 at 7 dB (of 100 calls: 100 at 7 dB, 96 at 6, 99 at 5, 84 at 4)."""
    for snr, least in ((7.0, 18), (5.0, 0)):
        n = 0
        for seed in range(20):
            c = tx.SYNTH.case(rng_(seed), snr)
            v = V.verify(emission(c))
            assert v.verified
            n += D.demod(emission(c), v).ok
        assert n >= least


def test_nothing_of_a_call_s_content_comes_out():
    body = [13, 57, 91, 24, 68, 35, 79, 46, 82, 17, 93, 28, 64, 39]                      # made up
    v, d = shown(tx.line(tx.call_symbols(112, body, 127)))
    assert d.ok and d.fields["kinds"] == {"distress": 1} and d.fields["lengths"] == {16: 1} and set(d.fields) <= {*D.open_fields, "fc_hz"}
    said = repr((v.evidence, v.measurements, v.events, d.evidence, d.fields, d.events, d.variant, d.search))
    pairs = "".join(f"{b:02d}" for b in body)
    assert not any(pairs[i: i + 4] in said for i in range(0, len(pairs) - 2, 2)) and str(body[0]) + ", " + str(body[1]) not in said
    assert d.integrity_bits == 3 * 16 + 7


def test_a_wrong_check_character_or_end_stays_verified():
    good = tx.call_symbols(120, content(19), 127)
    total = 120 ^ 127
    for c in content(19):
        total ^= c
    for bad in (tx.call_symbols(120, content(19), 127, ecc=total ^ 5), tx.call_symbols(113, content(19), 127), tx.call_symbols(120, content(19), 126)):
        v, d = shown(tx.line(bad))
        assert v.verified and not d.ok
    assert shown(tx.line(good))[1].ok


def test_five_alerts_without_a_gap():
    """Distress alerts follow one another with no gap (11.1): five calls, each its own event; the bound is one call's."""
    one = tx.line(tx.call_symbols(112, content(14), 127))
    v, d = shown(one * 5)
    a, _ = shown(one)
    assert v.measurements["calls"] == 5 and d.fields["kinds"] == {"distress": 5} and v.log10_pfa >= a.log10_pfa
    t = np.array([(e.t0, e.t1) for e in d.events])
    assert np.allclose(np.diff(t[:, 0]), len(one) / 1200, atol=2e-3) and (t[1:, 0] >= t[:-1, 1] - 2e-3).all()


def test_how_much_of_a_call_is_needed():
    """20 to 30 ms of a call reach nothing wherever they lie; 60 ms inside the phasing verify; the phasing with a call cut off before its check stays verified; the whole call confirms."""
    x = tx.modulate(tx.line(tx.call_symbols(120, content(19), 127)), 50e3)
    def look(t0, dur, seed=0):
        i = int(t0 * 50e3)
        y = add_noise(x[i: i + int(dur * 50e3)], 50e3, 16e3, 20.0, rng_(seed))
        v = V.verify_iq(y, 50e3, tx.SYNTH.fc_hz)
        return v, D.demod_iq(y, 50e3, tx.SYNTH.fc_hz, v)
    for t0 in np.arange(0, 0.5, 0.02):
        for dur in (0.02, 0.03):
            assert not look(t0, dur)[0].verified
    assert all(look(t0, 0.06)[0].verified for t0 in (0.025, 0.05, 0.08))
    assert not any(look(t0, 0.06)[0].verified for t0 in (0.2, 0.3, 0.4))
    v, d = look(0.0, 0.4)
    assert v.verified and not d.ok
    assert look(0.0, len(x) / 50e3)[1].ok


# ------------------------------------------------------------------------------------------------ the bound
def test_the_bound():
    """Random bits against the sequence as often as the term says, and no place kept in noise."""
    w = np.concatenate([s2.WORD[s2.AT["dx"]][:10], s2.WORD[s2.AT["rx"]]])
    x = rng_(1).integers(0, 2, (400_000, len(w)), dtype=np.uint8)
    e = (x != w).sum(axis=1)
    for k in (25, 30, 35):
        assert (e <= k).mean() < 1.3 * 10 ** s2.phasing_log10_p(90, k) + 1e-5
    assert s2.phasing_log10_p(40, 0) < s2.MAX_LOG10_P < s2.phasing_log10_p(39, 0)
    for seed in range(30):
        y = noise_only(50_000, rng_(seed))
        v = V.verify_iq(y, 50e3, tx.SYNTH.fc_hz)
        assert not v.events and not v.verified and not D.demod_iq(y, 50e3, tx.SYNTH.fc_hz, v).ok


def test_what_repeats_with_the_phasing_s_own_period_is_not_it():
    """Any 20 bits over and over, the DX character among them (16.7 ms, 60 Hz): the RX characters count down and it does not."""
    for seed in range(20):
        r = "".join("BY"[int(b)] for b in rng_(seed).integers(0, 2, 10))
        v, _ = shown((tx.ten_bits(125) + r) * 30, seed=seed)
        assert not v.verified
    for sym in dsc.RX:
        assert not shown((tx.ten_bits(125) + tx.ten_bits(sym)) * 30)[0].verified


# ------------------------------------------------------------------------------------------------ the neighbours, both ways
@pytest.mark.parametrize("source", ["ais", "lmr_analog_nbfm", "aprs_ax25_1200", "eas_same_afsk", "mdc1200", "noaa_weather_radio", "pocsag"])
def test_neighbours(source):
    for seed in range(3):
        c = foreign_case(W, source, rng_(seed), 25.0)
        v = V.verify(emission(c))
        assert v.attempted and not v.evidence.startswith("error") and not v.verified and not D.demod(emission(c), v).ok
        c = foreign_case(source, W, rng_(seed), 25.0)
        v = registry.verifier(source).verify(emission(c))
        assert v.attempted and not v.evidence.startswith("error"), v.evidence
        d = registry.demodulator(source).demod(emission(c), v)
        assert not v.verified and not (d.ok and not d.weak and d.integrity_bits >= 24), (v.evidence, d.evidence)


def test_a_carrier_is_nothing():
    for f in (0.0, 1300.0, 2100.0):
        n = np.arange(50_000)
        x = add_noise(np.exp(2j * math.pi * f * n / 50e3).astype(np.complex64), 50e3, 16e3, 20.0, rng_(0))
        assert not V.verify_iq(x, 50e3, tx.SYNTH.fc_hz).verified
