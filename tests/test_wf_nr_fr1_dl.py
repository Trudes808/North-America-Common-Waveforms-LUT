"""NR FR1 downlink: what the registry-driven tests do not cover.

  * the null tails of the verifier (exact Beta tails against scipy; the product of two p-values) and their calibration
    on noise records;
  * the PBCH payload chain of the test transmitter and of the receiver against a transcription of srsRAN_4G
    pbch_nr.c (pbch_nr_pbch_msg_pack, pbch_nr_scramble), and the MIB layout;
  * the cases the transmitter only draws sometimes: an SSB half a subcarrier off the carrier grid (k_SSB odd), the
    second half frame, 1 beam;
  * one SSB alone never verifies; the PSS of a real cell does not make a second cell 43 subcarriers away (the PSS
    m-sequences are cyclic shifts of one another); an all-zero payload is refused; one CRC pass does not confirm;
  * on air (`data`): the n77 cell PCI 319 at 3809.28 and 3709.92 MHz of the C-band sweep look, confirmed by CRC-24C.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core.fec.polar import NR_PBCH_PAYLOAD_G, decode_pbch
from nacw.core.nr import pbch as P
from nacw.core.nr import ssb as S
from nacw.core.seq.gold import gold_c
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import nr_fr1_dl as s2
from nacw.stage3_demod.base import integrity_bits
from nacw.stage3_demod.waveforms import nr_fr1_dl as s3
from nacw.synth.waveforms import nr_fr1_dl as sy
from nacw.synth.waveforms._base import Case, emission, noise_only

CBAND = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/n320_cell_cband_tdd_3700-3900MHz_c3800M_r200M_g60_ch0")


# ------------------------------------------------------------------------------------------ null tails
def test_beta_tails_equal_scipy():
    from scipy.stats import beta
    for a, b, x in [(1, 126, 0.03), (1, 126, 0.08), (2, 60, 0.1), (2, 60, 0.3), (6, 121, 0.1), (6, 121, 0.3)]:
        assert S.log10_beta_tail(a, b, x) == pytest.approx(math.log10(beta.sf(x, a, b)), abs=1e-6)
    assert S.log10_beta1_tail(126, 0.05) == pytest.approx(math.log10(beta.sf(0.05, 1, 126)), abs=1e-9)


def test_product_of_two_p_values_is_a_valid_p_value():
    rng = np.random.default_rng(1)
    u = rng.random((200000, 2))
    lp = np.array([S.log10_product_p(math.log10(a), math.log10(b)) for a, b in u[:20000]])
    for t in (-1.0, -2.0, -3.0):                                         # exact for uniforms: within 3 sigma of 10^t
        assert np.mean(lp <= t) <= 10 ** t + 3 * math.sqrt(10 ** t / len(lp))


def test_noise_null_is_calibrated_per_candidate():
    """Per refined candidate on noise: P(p_sss <= t), P(p_dmrs <= t) and P(p <= t) stay at or below t (union bounds)."""
    ps, pd, pc = [], [], []
    for i in range(12):
        x = noise_only(int(0.03 * sy.FS), np.random.default_rng(300 + i))
        fe = s2.front_end(x, sy.FS, 3.75e9)
        for g in fe.grids:
            r = S.refine(g, S.pss_candidates(g, 64))
            ps += list(r.log10_p_sss)
            pd += list(r.log10_p_dmrs)
            pc += [S.log10_product_p(a, b) for a, b in zip(r.log10_p_sss, r.log10_p_dmrs)]
    for arr in (np.array(ps), np.array(pd), np.array(pc)):
        for t in (-1.0, -1.5):
            assert np.mean(arr <= t) <= 10 ** t * 1.3 + 0.01


# ------------------------------------------------------------------------------------------ payload chain
def _srsran_pack_scramble(payload24, sfn, hrf, k_ssb_msb, pci, l_max=8):
    """Transcription of srsRAN_4G lib/src/phy/phch/pbch_nr.c pbch_nr_pbch_msg_pack + pbch_nr_scramble (L_max 4 / 8)."""
    G = list(NR_PBCH_PAYLOAD_G)
    a = [0] * 32
    j_sfn, j_other = 0, 14
    for i in range(24):
        if 1 <= i < 7:
            a[G[j_sfn]] = payload24[i]
            j_sfn += 1
        else:
            a[G[j_other]] = payload24[i]
            j_other += 1
    for sh in (3, 2, 1, 0):
        a[G[j_sfn]] = (sfn >> sh) & 1
        j_sfn += 1
    a[G[10]] = hrf
    a[G[11]], a[G[12]], a[G[13]] = k_ssb_msb, 0, 0
    M = 32 - 3
    v = 2 * a[G[7]] + a[G[8]]
    c = np.asarray(gold_c(pci, 32, offset=M * v))
    out, j = [], 0
    for i in range(32):
        if i in (G[10], G[8], G[7]):
            out.append(a[i])
        else:
            out.append(a[i] ^ int(c[j]))
            j += 1
    return np.array(a, dtype=np.uint8), np.array(out, dtype=np.uint8)


def test_payload_chain_equals_srsran_and_the_receiver_inverts_it():
    rng = np.random.default_rng(7)
    for _ in range(40):
        pci, sfn, hrf = int(rng.integers(0, 1008)), int(rng.integers(0, 1024)), int(rng.integers(0, 2))
        k_ssb = int(rng.integers(0, 24))
        mib = sy.mib_bits(sfn, int(rng.integers(0, 2)), k_ssb, int(rng.integers(0, 2)), int(rng.integers(0, 256)),
                          int(rng.integers(0, 2)), int(rng.integers(0, 2)))
        a_ref, ap_ref = _srsran_pack_scramble(mib, sfn, hrf, k_ssb >> 4, pci)
        a = sy.pbch_payload(mib, sfn, hrf, k_ssb, 8)
        ap = sy.pbch_scramble_payload(a, pci, sfn)
        assert np.array_equal(a, a_ref) and np.array_equal(ap, ap_ref)
        abar = P.payload_abar(ap, pci)                                   # receiver: descramble + de-interleave
        assert np.array_equal(abar[:24], mib)
        m = P.mib_fields(abar, 8)
        assert m["sfn"] == sfn and m["half_frame"] == hrf and m["k_ssb"] == k_ssb and m["message_choice"] == 0


def test_mib_layout():
    mib = sy.mib_bits(sfn=0b1011010110, scs_common=1, k_ssb=0b10111, dmrs_pos=1, pdcch_sib1=0xA5, barred=0, intra=1)
    assert mib.tolist() == [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    a = sy.pbch_scramble_payload(sy.pbch_payload(mib, 0b1011010110, 1, 0b10111, 8), 17, 0b1011010110)
    m = P.mib_fields(P.payload_abar(a, 17), 8)
    assert (m["sfn"], m["scs_common_khz"], m["k_ssb"], m["dmrs_type_a_position"], m["pdcch_config_sib1"]) == (726, 30, 23, 3, 0xA5)
    assert (m["coreset0_index"], m["search_space0_index"], m["cell_barred"], m["intra_freq_reselection"]) == (10, 5, True, "notAllowed")


def test_pbch_codeword_round_trip_through_the_synth_symbols():
    """The synth's 432 QPSK symbols, demapped and descrambled by the receiver, decode to the synth's payload."""
    pci, sfn, ssb = 501, 37, 5
    mib = sy.mib_bits(sfn, 0, 3, 0, 77, 1, 0)
    sym = sy.pbch_symbols(pci, sfn, 0, ssb, 8, mib, 3)
    llr = np.empty((1, 864), dtype=np.float32)
    llr[0, 0::2], llr[0, 1::2] = sym.real, sym.imag
    llr = P.descramble_llr(llr, np.array([pci]), np.array([ssb]))
    r = decode_pbch(llr)
    assert bool(r.ok[0])
    assert np.array_equal(P.payload_abar(np.asarray(r.bits[0]), pci)[:24], mib)


def test_all_zero_payload_is_refused():
    Y = np.zeros((1, 4, 240), dtype=np.complex64)
    llr, _ = P.pbch_llr(Y, np.array([5]), np.array([0]))
    r = P.polar_decode_batch(llr)
    assert not np.asarray(r.bits[0]).any()          # zero input: the decoder returns the all-zero word (CRC-24C 0)
    res = {"cells": [{"pci": 5, "nid1": 1, "nid2": 2, "scs_hz": 30e3, "case": "C", "l_max": 8, "log10_pfa": -10.0, "f_ssb_hz": 0.0,
                      "half_shift": False, "ssbs": [{"grid": 0, "row": 0, "sym": 0, "k0": 56, "pci": 5, "ibar": 0, "ssb_index": 0,
                                                     "hrf": -1, "l_max": 8, "case": "C", "scs": 30e3, "t_s": 0.0, "log10_p": -10.0}]}]}
    fe = type("F", (), {"grids": [type("G", (), {"Y": np.zeros((1, 8, 512), dtype=np.complex64)})()]})()
    out = s3.decode_cells(fe, res)
    assert all(not d["crc"] for d in out["decoded"])


def test_one_crc_pass_never_confirms():
    for n in (1, 2, 10, 100):
        assert integrity_bits(24, 8 * n, 1) < 24


# ------------------------------------------------------------------------------------------ special cases
def _run(case):
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v) if v.verified else None
    return v, d, ladder(0.5, v, d)[0]


@pytest.mark.parametrize("seed", [3, 4])
def test_half_subcarrier_ssb_and_second_half_frame(seed):
    case = sy.SYNTH.case(np.random.default_rng(seed), 15.0, kind="tdd30", half_shift=True)
    v, d, lvl = _run(case)
    assert lvl == Level.CONFIRMED and sy.SYNTH.check(case.truth, d), (v.evidence, d.evidence if d else "")
    assert d.fields["half_subcarrier_ssb"] and d.fields["k_ssb"] % 2 == 1
    for seed in range(40):                                               # a case in the second half frame
        rng = np.random.default_rng(1000 + seed)
        case = sy.SYNTH.case(rng, 15.0, kind="fdd15")
        if case.truth["hrf"] == 1:
            break
    v, d, lvl = _run(case)
    assert lvl == Level.CONFIRMED and sy.SYNTH.check(case.truth, d) and d.fields["half_frame"] == 1


def test_one_ssb_alone_never_verifies():
    """One beam, a record holding a single burst: one SSB, strong, not verified; the demodulator alone does not pass."""
    case = sy.SYNTH.case(np.random.default_rng(5), 25.0, kind="fdd15", beams=[1])
    first = [t for t, sfn in case.truth["frames"] if sfn % 2 == 0 and t + case.truth["t_off_s"] >= 0][0] + case.truth["t_off_s"]
    a = int(max(first, 0) * sy.FS)
    iq = case.iq[a: a + int(0.015 * sy.FS)]
    c1 = Case(iq, case.fs, case.fc_hz, case.bw_hz, case.truth, case.snr_db)
    v = s2.VERIFIER.verify(emission(c1))
    assert not v.verified, v.evidence
    best = v.handoff["_search"]["best"]
    assert best is not None and best["pci"] == case.truth["pci"] and best["n_ssb"] == 1 and best["best_log10_p"] < -20
    d = s3.DEMODULATOR.demod(emission(c1), None)
    assert not d.ok


def test_pss_alias_makes_no_second_cell():
    for seed in range(4):
        case = sy.SYNTH.case(np.random.default_rng(50 + seed), 30.0)
        v = s2.VERIFIER.verify(emission(case))
        assert v.verified and v.measurements["cells"] == [case.truth["pci"]], v.evidence


def test_noise_never_verifies():
    for i in range(6):
        for fc in (3.75e9, 634.5e6):
            c = Case(noise_only(int(0.05 * sy.FS), np.random.default_rng(700 + i)), sy.FS, fc, 8.64e6, {}, -math.inf)
            v = s2.VERIFIER.verify(emission(c))
            assert not v.verified and (v.log10_pfa is None or v.log10_pfa > -4)


def test_gscn():
    assert s2.gscn(3809.28e6) == (8061, pytest.approx(0.0, abs=1e-3))
    g, d = s2.gscn(634.85e6 + 1e3)                                       # N 529, M 1: GSCN 3 x 529 - 1
    assert g == 1586 and d == pytest.approx(-1e3, abs=1e-3)


# ------------------------------------------------------------------------------------------ on air
@pytest.mark.data
@pytest.mark.parametrize("fc,k_ssb", [(3809.28e6, 0), (3709.92e6, 22)])
def test_on_air_n77_cell_confirmed(fc, k_ssb):
    if not CBAND.is_dir():
        pytest.skip("C-band sweep look not found")
    from nacw.core.capture import CaptureIQ
    meta = json.loads(next(CBAND.glob("*.sigmf-meta")).read_text())
    cap = CaptureIQ(next(CBAND.glob("*.sigmf-data")), meta["global"]["core:datatype"], meta["global"]["core:sample_rate"],
                    meta["captures"][0]["core:frequency"])
    em = Emission(source=cap, f_lo=fc - 10e6, f_hi=fc + 10e6, t0=0.0, t1=0.1)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["pci"] == 319 and v.measurements["scs_hz"] == 30e3, v.evidence
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and d.integrity_bits >= 24 and d.fields["pci"] == 319 and d.fields["k_ssb"] == k_ssb, d.evidence
    assert d.fields["ssb_indices"] == [2] and d.fields["pdcch_config_sib1"] == 182
