"""FM broadcast / RDS: golden vectors of the block code, the PI <-> call-sign rule, the verifier's bounds and the
legacy defect (the achieved multiplex rate is kept).

    python -m pytest -q tests/test_wf_fm_broadcast.py
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from nacw.core.bits import int_to_bits
from nacw.core.fec.crc import poly_remainder
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import fm_broadcast as s2
from nacw.stage3_demod.waveforms import fm_broadcast as s3
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import Case, add_noise, emission
from nacw.synth.waveforms.fm_broadcast import SYNTH, callsign_to_pi, rds_block, rds_groups

# IEC 62106 Annex B / NRSC-4-A Table B.1: the parity-check matrix H (26 x 10) of the (26,16) block code, and the
# syndromes y H of a valid block carrying each offset word (the catalog's parity_matrix_syndromes)
H_ANNEX_B = """1000000000 0100000000 0010000000 0001000000 0000100000 0000010000 0000001000 0000000100 0000000010 0000000001
1011011100 0101101110 0010110111 1010000111 1110011111 1100010011 1101010101 1101110110 0110111011 1000000001
1111011100 0111101110 0011110111 1010100111 1110001111 1100011011""".split()
H_SYNDROMES = {"A": 0x3D8, "B": 0x3D4, "C": 0x25C, "C'": 0x3CC, "D": 0x258}
# gr-rds lib/constants.h: x^10 d(x) mod g(x) for the offset words (its bit-serial syndrome of a valid block)
GR_RDS_SYNDROMES = {"A": 383, "B": 14, "C": 303, "C'": 748, "D": 663}


def test_offset_words_match_gr_rds_division_syndromes():
    for name, d in s2.RDS_OFFSETS.items():
        assert poly_remainder(np.concatenate([int_to_bits(d, 10), np.zeros(10, np.uint8)]), s2.RDS_GEN, 10) == GR_RDS_SYNDROMES[name]


@pytest.mark.parametrize("name", list(H_SYNDROMES))
def test_encoder_blocks_match_the_annex_b_parity_matrix(name):
    H = np.array([[int(c) for c in r] for r in H_ANNEX_B], dtype=np.int64)
    rng = np.random.default_rng(3)
    for _ in range(20):
        b = rds_block(int(rng.integers(0, 1 << 16)), name)
        assert int("".join(str(int(v)) for v in (b @ H) % 2), 2) == H_SYNDROMES[name]
        assert poly_remainder(b, s2.RDS_GEN, 10) == s2.RDS_OFFSETS[name]          # what the verifier tests


def test_syndrome_search_finds_the_blocks_in_order():
    bits = rds_groups(0x2D2F, "KLBJ FM ", 10, 3)
    noise = np.random.default_rng(0).integers(0, 2, 41).astype(np.uint8)
    names = s2._syndrome_names(np.concatenate([noise, bits]))
    ch = s2.disjoint_chains(s2.find_chains(names))
    assert ch and ch[0][0] == 41 and len(ch[0][1]) == 12
    assert [s2.OFFSET_NAMES[i] for i in ch[0][1][:5]] == ["A", "B", "C", "D", "A"]


@pytest.mark.parametrize("call,pi", [("KLBJ", 0x2D2F), ("KAMX", 0x114F), ("KKMJ", 0x2BA9), ("WAAA", 0x54A8), ("KAAA", 0x1000)])
def test_rbds_call_sign_rule(call, pi):
    """NRSC-4-A D.6.1; the first three are the Austin stations decoded on air (2026-11)."""
    assert callsign_to_pi(call) == pi
    assert s3.rds_pi_to_callsign(pi) == call


def test_chain_counts_and_bound():
    assert [s2.chain_count(m) for m in (1, 2, 3, 4)] == [5, 6, 7, 8]
    # 3 blocks among 1000 windows x 2 clock hypotheses: log10(2000 x 7 x 2^-30)
    assert s2.rds_log10_pfa([(0, [0, 1, 2])], 1000) == pytest.approx(np.log10(2000 * 7) - 30 * np.log10(2), abs=1e-9)
    assert s2.rds_log10_pfa([], 1000) == 0.0


def _fm_case(fs: float, snr: float, seed: int, pilot: bool = True, rds: bool = True, pi: int = 0x2D2F) -> Case:
    rng = np.random.default_rng(seed)
    bits = rds_groups(pi, "KLBJ FM ", 10, 40, rng) if rds else None
    x = sm.fm_stereo(fs, 0.6, 15e3, pilot, rds, False, rng=rng, rds_bits=bits)
    return Case(add_noise(x, fs, 200e3, snr, rng), fs, SYNTH.fc_hz, 200e3, {"pi": f"{pi:04X}"}, snr)


def test_legacy_defect_achieved_mpx_rate_is_kept():
    """f60ea81 decode_rds set fsr = 228e3 after resample(): a rate whose ratio to 228 kHz is not a small fraction
    must keep the rate the resampler achieved, and the decode must still work there."""
    fs = 480037.0
    up, down = Fraction(228e3 / fs).limit_denominator(4000).numerator, Fraction(228e3 / fs).limit_denominator(4000).denominator
    achieved = fs * up / down
    assert achieved != 228e3
    case = _fm_case(fs, 25.0, 5)
    fe = s2.front_end(case.iq, fs)
    assert fe.fs_mpx == pytest.approx(achieved, rel=1e-12) and fe.fs_mpx != 228e3
    d = s3.decode_rds(case.iq, fs)
    assert d.ok and not d.weak and d.fields["pi"] == "2D2F" and d.fields["mpx_rate_hz"] == fe.fs_mpx


def test_mono_station_without_pilot_or_rds_stays_a_candidate():
    case = _fm_case(480e3, 25.0, 6, pilot=False, rds=False)
    v = s2.VERIFIER.verify(emission(case))
    assert not v.verified and v.log10_pfa is None
    d = s3.DEMODULATOR.demod(emission(case), None)
    assert not d.ok


def test_mono_station_with_rds_verifies_by_block_sync_alone():
    case = _fm_case(480e3, 25.0, 7, pilot=False, rds=True, pi=0x114F)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    assert v.verified and not v.measurements["pilot"] and v.measurements["rds_blocks"] >= 3
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and d.fields["pi"] == "114F" and d.fields["callsign"] == "KAMX" and d.variant == "mono"
    assert ladder(0.5, v, d)[0] == Level.CONFIRMED


def _multiplex(lines, snr: float, seed: int, programme: bool = True) -> Case:
    """0.6 s of a stereo multiplex with unmodulated lines [(Hz, share of the peak deviation)] beside its pilot, no RDS."""
    fs, dur, rng = 480e3, 0.6, np.random.default_rng([7, seed])
    t = np.arange(int(dur * fs)) / fs
    x = 0.09 * np.sin(2 * np.pi * 19e3 * t) + sum(a * np.sin(2 * np.pi * f * t + f) for f, a in lines)
    if programme:
        x = x + 0.6 * sm.audio_like(fs, dur, 15e3, rng) + 0.2 * sm.audio_like(fs, dur, 15e3, rng) * np.sin(2 * np.pi * 38e3 * t)
    return Case(add_noise(sm.normalise(sm.fm_mod(x.astype(np.float32), fs, 75e3)), fs, 200e3, snr, rng), fs, 98.1e6, 200e3, {}, snr)


@pytest.mark.parametrize("programme", (True, False))
@pytest.mark.parametrize("lines", ([(67e3, 0.1)], [(67e3, 0.03)], [(92e3, 0.1)], [(92e3, 0.03)], [(67e3, 0.1), (92e3, 0.1)], [(67e3, 0.03), (92e3, 0.03)],
                                   [(67e3, 0.1), (92e3, 0.1), (76e3, 0.02), (95e3, 0.02)]))
def test_idle_subsidiary_carriers_are_no_comb(lines, programme):
    """A 67 or 92 kHz subcarrier without programme is one line and like itself at any distance (such stations failed at 30 dB, 2026-12-28); harmonics of the pilot are the station's own too."""
    for seed in range(2):
        v = s2.VERIFIER.verify(emission(_multiplex(lines, 30.0, seed, programme)))
        assert v.verified and v.measurements["pilot"], v.evidence


@pytest.mark.parametrize("lines", ((64e3, 71e3, 83e3), (66.5e3, 85.5e3, 104.5e3)))
def test_three_other_lines_are_a_comb(lines):
    v = s2.VERIFIER.verify(emission(_multiplex([(f, 0.1) for f in lines], 30.0, 0, False)))
    assert not v.verified, v.evidence


def test_stereo_measurements_pilot_harmonics():
    case = SYNTH.case(np.random.default_rng(8), 30.0)
    v = s2.VERIFIER.verify(emission(case))
    m = v.measurements
    assert v.verified and m["pilot"] and abs(m["pilot_offset_hz"]) < 1.0
    assert 6.0 <= m["pilot_injection_pct"] <= 12.0                      # fm_stereo: 0.09 of the MPX peak
    assert m["lmr_38k_offset_hz"] is not None and abs(m["lmr_38k_offset_hz"]) < 2.0     # 38 kHz = 2 x pilot
    assert m["rds_57k_offset_hz"] is not None and abs(m["rds_57k_offset_hz"]) < 2.0     # 57 kHz = 3 x pilot
    assert v.handoff["chains"] and v.handoff["n_alignments"] > 0


def test_one_group_is_weak_and_never_confirms():
    """A single complete group passes 40 check bits but stays VERIFIED: two groups are needed."""
    rng = np.random.default_rng(9)
    bits = np.concatenate([rng.integers(0, 2, 60).astype(np.uint8), rds_groups(0x2BA9, "KKMJ FM ", 5, 1),
                           rng.integers(0, 2, 60).astype(np.uint8)])
    names = s2._syndrome_names(bits)
    chains = [[s, [s2.OFFSET_NAMES[i] for i in seq]] for s, seq in s2.disjoint_chains(s2.find_chains(names))]
    d = s3.decode_rds(None, 0.0, {"_rds_bits": bits, "chains": chains, "n_alignments": 2 * len(names)})
    assert d.ok and d.weak and d.n_ok == 1 and d.fields["pi"] == "2BA9"
    assert 24 <= d.integrity_bits <= 40
    v = s2.VERIFIER.result(-10.0)
    assert ladder(0.5, v, d)[0] == Level.VERIFIED


def test_noise_pilot_term_follows_its_bound():
    """The pilot statistic on noise (P(term <= -1) <= 0.1 per record by the bound; 1000 seeds measured 0.035) never
    verifies. Over 20 records at most 6 may reach -1 (P(>= 7 of 20 | p = 0.1) < 0.3 %)."""
    terms = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        iq = ((rng.standard_normal(288000) + 1j * rng.standard_normal(288000)) / np.sqrt(2)).astype(np.complex64)
        r = s2.search(s2.front_end(iq, 480e3))
        terms.append(r["pilot_line"]["log10_pfa"])
        assert r["pilot"] is None and not r["chains"]
    assert min(terms) > -4.0 and sum(t <= -1.0 for t in terms) <= 6
