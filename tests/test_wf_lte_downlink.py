"""LTE downlink: golden vectors of the new coders and layouts, the legacy defect fix, and the special cases.

  * Gold sequence (TS 36.211 7.2) against a bit-serial implementation written from the spec;
  * tail-biting convolutional code (TS 36.212 5.1.3.1) against srsRAN's convcoder.c algorithm with its taps
    {0x6D, 0x4F, 0x57} (the catalog's 133 / 171 / 165 octal were "unverified": they are the same taps reversed);
  * rate matching (TS 36.212 5.1.4.2) against srsRAN's rm_conv_tx loops and RM_PERM_CC table;
  * CRC masks (Table 5.3.1.1-1) and the MIB layout against the payload srsRAN's pbch_file_test expects from its
    recorded signal (PCI 150, 2 ports: 50 RB, PHICH normal / 1, SFN 28);
  * SSS m0 / m1 against entries of TS 36.211 Table 6.11.2.1-1;
  * the legacy defect: lte_candidates capped with max(max_cands, 30) instead of min;
  * one PSS occurrence (no 5 ms repetition) does not verify; one MIB frame does not confirm;
  * PBCH of 1 / 2 / 4 ports end to end; soft combining over a 40 ms period at -6 dB; a TDD carrier; two synchronised cells on one carrier (the second one decoded, counted);
  * on-air (slow, skipped without the capture): PCI 208 at 739 MHz (2 ports) and PCI 319 at 751 MHz (4 ports)
    confirmed by their MIB CRC, in the N320 stress capture of 2026-11-03.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.fec.lte_bch import (CRC_MASKS, RM_PERM_CC, TBCC, bch_attach_crc, bch_crc_ports, bch_decode, bch_derate,
                                   bch_encode, gold_sequence, rm_conv_tx)
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import lte_downlink as s2
from nacw.stage3_demod.base import integrity_bits
from nacw.stage3_demod.waveforms import lte_downlink as s3
from nacw.synth.waveforms import lte_downlink as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

FS = sy.LTE_SYNTH_FS


# ------------------------------------------------------------------------------------------ helpers
def _carrier(pci, n_rb, ports, sfn0, n_frames, rng, pbch_frames=None, start=0, duplex="FDD"):
    """Clean baseband of one cell at 7.68 MSps (each port its own random complex gain). `pbch_frames`: indices of the
    frames that carry the real PBCH (the others get random QPSK on the PBCH REs)."""
    L = int(FS * 0.01)
    sig = np.zeros((ports, n_frames * L), dtype=np.complex128)
    for f in range(n_frames):
        sfn = (sfn0 + f) % 1024
        G = sy.lte_dl_frame_grid(pci, n_rb, ports, sfn, sy.lte_mib_bits(n_rb, 0, 2, sfn), rng, duplex=duplex)
        if pbch_frames is not None and f not in pbch_frames:
            ls, ks = s3.pbch_re(pci)
            c0 = 6 * n_rb - 36
            G[:, 7 + ls, c0 + ks] = (rng.choice([-1, 1], (ports, 240)) + 1j * rng.choice([-1, 1], (ports, 240))) / 2
        sig[:, f * L:(f + 1) * L] = sy.lte_dl_ofdm(G)
    g = np.exp(2j * np.pi * rng.random(ports)) * rng.uniform(0.6, 1.0, ports)
    x = (g[:, None] * sig).sum(axis=0)[start:]
    return (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64)


def _case(x, snr, rng, bw=4.5e6):
    return Case(add_noise(x, FS, bw, snr, rng), FS, 751e6, bw, {}, snr)


def _stages(case):
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v) if v.verified else None
    return v, d, ladder(0.5, v, d)[0]


# ------------------------------------------------------------------------------------------ golden vectors
def test_gold_sequence_matches_a_bit_serial_reference():
    def ref(c_init, n):
        x1 = [1] + [0] * 30
        x2 = [(c_init >> i) & 1 for i in range(31)]
        for k in range(1600 + n):
            x1.append((x1[k + 3] + x1[k]) % 2)
            x2.append((x2[k + 3] + x2[k + 2] + x2[k + 1] + x2[k]) % 2)
        return np.array([(x1[k + 1600] + x2[k + 1600]) % 2 for k in range(n)], dtype=np.uint8)
    crs_init = 1024 * (7 * (1 + 1) + 0 + 1) * (2 * 319 + 1) + 2 * 319 + 1
    for c_init in (0, 1, 150, 319, 503, crs_init, (1 << 31) - 1):
        assert np.array_equal(gold_sequence(c_init, 1920), ref(c_init, 1920)), c_init


def test_tbcc_equals_srsran_convcoder_with_its_taps():
    """srsRAN convcoder.c: sr = (sr << 1) | bit (newest input at the LSB), output parity(sr & poly[j]), poly
    {0x6D, 0x4F, 0x57}, tail-biting start from the last K - 1 inputs."""
    def srsran_encode(bits, poly=(0x6D, 0x4F, 0x57), K=7):
        sr = 0
        for i in range(len(bits) - K + 1, len(bits)):
            sr = (sr << 1) | int(bits[i])
        out = []
        for b in bits:
            sr = (sr << 1) | int(b)
            out += [bin(sr & p).count("1") & 1 for p in poly]
        return np.array(out, dtype=np.uint8)
    rng = np.random.default_rng(3)
    for _ in range(20):
        b = rng.integers(0, 2, 40)
        assert np.array_equal(TBCC.encode(b, tail_biting=True), srsran_encode(b))
    assert TBCC.gens == (0o133, 0o171, 0o165)


def test_rate_matching_equals_srsran_rm_conv_tx():
    """srsRAN lib/src/phy/fec/turbo/rm_conv.c: sub-block interleaver (32 columns, dummies first, RM_PERM_CC),
    bit collection of the 3 streams, circular reading skipping the dummies."""
    srs_perm = (1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30)
    assert tuple(RM_PERM_CC) == srs_perm

    def srsran_rm_conv_tx(inp, out_len, NCOLS=32):
        in_len = len(inp)
        nrows = (in_len // 3 - 1) // NCOLS + 1
        K_p = nrows * NCOLS
        ndummy = max(K_p - in_len // 3, 0)
        tmp = []
        for s in range(3):
            for j in range(NCOLS):
                for i in range(nrows):
                    y = i * NCOLS + srs_perm[j]
                    tmp.append(None if y < ndummy else int(inp[(y - ndummy) * 3 + s]))
        out, j = [], 0
        while len(out) < out_len:
            if tmp[j] is not None:
                out.append(tmp[j])
            j = (j + 1) % (3 * K_p)
        return np.array(out, dtype=np.uint8)
    rng = np.random.default_rng(4)
    for _ in range(5):
        coded = rng.integers(0, 2, 120).astype(np.uint8)
        assert np.array_equal(rm_conv_tx(coded, 1920), srsran_rm_conv_tx(coded, 1920))


def test_crc_masks_and_the_mib_srsran_expects_from_its_recorded_signal():
    assert CRC_MASKS == {1: 0x0000, 2: 0xFFFF, 4: 0x5555}
    # srsRAN lib/src/phy/phch/test/pbch_file_test.c: signal.1.92M.dat (PCI 150, 2 ports, sfn_offset 0) carries this MIB
    payload = np.array([0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
    f = s3.mib_fields(payload, 0)
    assert (f["dl_bandwidth_rb"], f["phich_duration"], f["phich_resource"], f["sfn"]) == (50, "normal", "1", 28)
    assert np.array_equal(sy.lte_mib_bits(50, 0, 2, 28), payload)
    for ports in (1, 2, 4):
        w = bch_attach_crc(payload, ports)
        assert bch_crc_ports(w) == ports
        e = bch_encode(payload, ports)
        assert len(e) == 1920 and np.array_equal(e[:120], e[480:600])          # 16 repetitions of the 120-bit buffer
        for s in range(4):
            bits, metric = bch_decode(bch_derate(2.0 * e[480 * s: 480 * (s + 1)] - 1.0))
            assert np.array_equal(bits[:24], payload) and bch_crc_ports(bits) == ports and metric == pytest.approx(1.0)
    assert bch_crc_ports(np.zeros(40, dtype=np.uint8)) == 0                        # an erased block never passes


def test_sss_m0_m1_table_entries():
    """TS 36.211 Table 6.11.2.1-1 entries (and the PSS roots of Table 6.11.1.1-1)."""
    assert [s2.lte_sss_m0m1(n) for n in (0, 1, 29, 30, 58, 59)] == [(0, 1), (1, 2), (29, 30), (0, 2), (28, 30), (0, 3)]
    assert len(s2.LTE_M_TO_NID1) == 168 and s2.PSS_ROOTS == (25, 29, 34)


def test_pbch_re_layout():
    """240 REs per frame: symbols 0 / 1 of slot 1 skip the 4-port CRS subcarriers (k = PCI mod 3 modulo 3)."""
    for pci in (0, 1, 2, 150, 503):
        ls, ks = s3.pbch_re(pci)
        assert len(ls) == 240 and [int(np.sum(ls == l)) for l in range(4)] == [48, 48, 72, 72]
        assert not np.any((ks[ls < 2] % 3) == pci % 3)


# ------------------------------------------------------------------------------------------ the legacy defect
def test_lte_candidates_cap_is_min_not_max():
    """The legacy code returned out[:max(max_cands, 30)], so up to 30 centres whatever max_cands said."""
    rng = np.random.default_rng(8)
    fs, n = 30.72e6, int(0.02 * 30.72e6)
    X = np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    f = np.fft.fftfreq(n, 1 / fs)
    X[np.abs(f) > 9.6e6] *= 0.01                                   # a 19.2 MHz occupied block, 40 dB over the floor
    src = SnippetSource(np.fft.ifft(X).astype(np.complex64), fs, 750e6)
    many = s2.lte_candidates(src, 750e6, 24e6, max_cands=30)
    assert len(many) > 15                                           # what the legacy cap let through
    assert len(s2.lte_candidates(src, 750e6, 24e6)) == 15
    assert s2.lte_candidates(src, 750e6, 24e6, max_cands=5) == many[:5]


# ------------------------------------------------------------------------------------------ special cases
def test_one_pss_occurrence_does_not_verify():
    """A strong single half-frame (one PSS + SSS, no 5 ms repetition) in 60 ms of noise: the fold bound drops the
    largest term, so it does not verify; the full carrier does."""
    rng = np.random.default_rng(21)
    x = _carrier(77, 25, 1, 10, 6, rng)[: int(0.06 * FS)]
    one = np.zeros_like(x)
    a = int(0.0203 * FS)
    one[a: a + int(0.005 * FS)] = x[a: a + int(0.005 * FS)]
    v, _, _ = _stages(_case(one, 20.0, np.random.default_rng(1)))
    assert not v.verified, v.evidence
    v, d, lvl = _stages(_case(x, 20.0, np.random.default_rng(2)))
    assert v.verified and lvl == Level.CONFIRMED and d.fields["pci"] == 77


def test_one_mib_frame_does_not_confirm():
    """Only frame 2 of 6 carries the real PBCH: one CRC-16 pass among 12 x 6 checks is not a proof."""
    rng = np.random.default_rng(22)
    x = _carrier(201, 15, 2, 500, 7, rng, pbch_frames={2}, start=int(0.004 * FS))[: int(0.06 * FS)]
    v, d, lvl = _stages(_case(x, 25.0, np.random.default_rng(3), bw=2.7e6))
    assert v.verified and d is not None
    assert d.n_ok == 1 and not d.ok and lvl == Level.VERIFIED
    assert d.fields["pci"] == 201 and d.depth == "D1"


@pytest.mark.parametrize("ports", [1, 2, 4])
def test_pbch_of_1_2_4_ports_and_the_integrity_count(ports):
    rng = np.random.default_rng(30 + ports)
    x = _carrier(3 * 55 + ports % 3, 25, ports, 1020, 7, rng, start=int(0.0037 * FS))[: int(0.06 * FS)]
    v, d, lvl = _stages(_case(x, 15.0, np.random.default_rng(ports)))
    assert lvl == Level.CONFIRMED, d.evidence if d else v.evidence
    assert d.fields["tx_ports"] == ports and d.fields["dl_bandwidth_rb"] == 25 and d.fields["phich_resource"] == "1"
    F = d.fields["pbch_frames"]
    assert d.n_ok == F and d.integrity_bits == pytest.approx(integrity_bits(16 * F, 12, 1))     # 12 global hypotheses
    assert d.fields["sfn"] in range(1020, 1024) or d.fields["sfn"] in range(0, 4)               # SFN wraps at 1024
    assert d.payload.value == "clear" and d.encryption == "none at PHY: MIB is broadcast" and d.depth == "D4"


def test_soft_combining_of_a_40_ms_period_and_its_count():
    """At -6 dB no two single frames pass; the frames of each 40 ms period combined do (6 frames = at most 3 periods
    under a hypothesis): P <= 12 C(3, 2) 2^-32 + 12 C(6, 2) 2^-32 (the union with the single-frame procedure)."""
    case = sy.SYNTH.case(np.random.default_rng(404), -6.0)
    v, d, lvl = _stages(case)
    assert lvl == Level.CONFIRMED and d.fields["pbch_combined"] and d.n_ok == 2 and d.fields["pbch_frames"] == 6
    assert d.integrity_bits == pytest.approx(32 - math.log2(12 * 3 + 12 * 15))
    assert sy.SYNTH.check(case.truth, d)


def test_tdd_carrier():
    """TDD configuration 2 (SSS three symbols before the PSS, PSS in subframes 1 / 6, uplink subframes silent)."""
    rng = np.random.default_rng(50)
    x = _carrier(3 * 12 + 2, 15, 2, 7, 7, rng, start=int(0.0021 * FS), duplex="TDD")[: int(0.06 * FS)]
    v, d, lvl = _stages(_case(x, 10.0, np.random.default_rng(5), bw=2.7e6))
    assert v.verified and v.measurements["duplex"] == "TDD" and v.measurements["pci"] == 38
    assert lvl == Level.CONFIRMED and d.fields["duplex"] == "TDD" and d.fields["tx_ports"] == 2


def test_two_synchronised_cells_the_second_is_decoded_and_counted():
    """Cell A (stronger, NID2 2) carries no valid PBCH, cell B (NID2 1) does, same timing (a GPS-synchronised
    network, as on air at 751 MHz): the demodulator tries A, then B, and nets log2(2 cells) from the bits."""
    rng = np.random.default_rng(40)
    st = int(0.0061 * FS)
    a = _carrier(3 * 90 + 2, 25, 2, 100, 7, rng, pbch_frames=set(), start=st)[: int(0.06 * FS)]
    b = _carrier(3 * 106 + 1, 25, 4, 100, 7, rng, start=st)[: int(0.06 * FS)]
    v, d, lvl = _stages(_case(a + 0.7 * b, 20.0, np.random.default_rng(4)))
    assert v.verified and set(v.measurements["cells"]) >= {272, 319}
    assert lvl == Level.CONFIRMED and d.fields["pci"] == 319 and d.fields["tx_ports"] == 4
    F, n = d.fields["pbch_frames"], d.n_ok
    assert d.fields["cells_tried"] == 2
    assert d.integrity_bits == pytest.approx(integrity_bits(16 * n, 12 * math.comb(F, n) * 2, 1))


# ------------------------------------------------------------------------------------------ on air
CAPTURE = Path("/srv/shared/Datasets/ARGUS/OOD_captures/OTA/n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1/"
               "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1.sigmf-meta")


@pytest.mark.slow
@pytest.mark.skipif(not CAPTURE.exists(), reason="real capture not available")
def test_on_air_mib_crc_passes():
    from nacw.core.capture import CaptureIQ
    from nacw.core.types import Emission
    m = json.loads(CAPTURE.read_text())
    data = CAPTURE.with_name(CAPTURE.name[: -len(".sigmf-meta")] + ".sigmf-data")
    cap = CaptureIQ(data, m["global"]["core:datatype"], float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"]))
    want = {739e6: (208, 2), 751e6: (319, 4)}
    for fc, (pci, ports) in want.items():
        em = Emission(source=cap, f_lo=fc - 5e6, f_hi=fc + 5e6, t0=0.0, t1=0.12)
        v = s2.VERIFIER.verify(em)
        d = s3.DEMODULATOR.demod(em, v)
        assert v.verified and pci in v.measurements["cells"]
        assert ladder(0.5, v, d)[0] == Level.CONFIRMED, d.evidence
        assert (d.fields["pci"], d.fields["tx_ports"], d.fields["dl_bandwidth_rb"], d.fields["sfn"]) == (pci, ports, 50, 1014)
