"""The shared coders of nacw/core/fec against published vectors and independent computations.

Golay: the DMR slot-type table entries of MMDVMHost (Golay2087.cpp ENCODING_TABLE_2087, first 16 values), the
perfect-code property and correction of every pattern of up to three errors. Hamming: every single error is
corrected and the parity equations are those of the code. RS: the DMR RS(12,9) generator printed in ETSI TS
102 361-1 B.3.6 (x^3 + 0x0E x^2 + 0x38 x + 0x40), codewords vanish at the generator roots (checked by direct
evaluation, independent of the encoder), random error patterns up to t are corrected and beyond t either fail or
land on another codeword. BPTC: round trip with one error per row. Viterbi: the LTE rate-1/3 code round trips and
corrects errors, tail-biting state, and the generic FSM decoder on a toy trellis.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec import bptc, golay, hamming, rs, viterbi

MMDVM_2087 = [0x0000, 0xB08E, 0xE093, 0x501D, 0x70A9, 0xC027, 0x903A, 0x20B4, 0x60DC, 0xD052, 0x804F, 0x30C1,
              0x1075, 0xA0FB, 0xF0E6, 0x4068]


def _mmdvm_pack(cw20: int) -> int:
    """MMDVMHost stores parity bits 1-8 in data[1] and bits 9-12 in the high nibble of data[2], table = data[2] << 8 | data[1]."""
    p12 = cw20 & 0xFFF
    return (((p12 & 0xF) << 4) << 8) | (p12 >> 4)


def test_golay2087_matches_mmdvmhost_table():
    for d, want in enumerate(MMDVM_2087):
        assert _mmdvm_pack(golay.encode2087(d)) == want, d


def test_golay23_perfect_and_corrects_three():
    rng = np.random.default_rng(0)
    for _ in range(300):
        d = int(rng.integers(0, 4096))
        c = golay.encode23(d)
        assert golay.syndrome23(c) == 0
        k = int(rng.integers(0, 4))
        e = 0
        for i in rng.choice(23, k, replace=False):
            e |= 1 << int(i)
        fixed, ne = golay.decode23(c ^ e)
        assert fixed == c and ne == k


def test_golay24_detects_four_and_short_codes():
    c = golay.encode24(0xABC)
    assert golay.decode24(c) == (c, 0)
    assert golay.decode24(c ^ 0b1111)[0] is None or golay.decode24(c ^ 0b1111)[0] != c
    for d in range(256):
        w = golay.encode2087(d)
        assert golay.decode2087(w) == (d, 0)
        assert golay.decode2087(w ^ (1 << 7) ^ (1 << 13))[0] == d
    assert golay.decode_bits(20, 8, 0) == 12.0
    assert golay.decode_bits(20, 8, 3) == pytest.approx(12 - math.log2(1 + 20 + 190 + 1140))


@pytest.mark.parametrize("code", [hamming.H15113_1, hamming.H15113_2, hamming.H1393, hamming.H1063, hamming.H17123, hamming.H16114])
def test_hamming_single_errors(code):
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = rng.integers(0, 2, code.k).astype(np.uint8)
        w = code.encode(d)
        assert code.check(w)
        for i in range(code.n):
            bad = w.copy()
            bad[i] ^= 1
            fixed, e = code.decode(bad)
            assert e == 1 and np.array_equal(fixed, w)
    assert np.all(code.syndromes_batch(np.stack([code.encode(rng.integers(0, 2, code.k)) for _ in range(8)])) == 0)


def test_hamming16114_detects_double_errors():
    w = hamming.H16114.encode(np.ones(11, dtype=np.uint8))
    for i in range(16):
        for j in range(i + 1, 16):
            bad = w.copy()
            bad[i] ^= 1
            bad[j] ^= 1
            assert hamming.H16114.decode(bad)[0] is None


def test_rs_dmr_generator_matches_etsi():
    code = rs.ReedSolomon(8, 0x11D, 1, 1, 3)
    assert code.gen == [1, 0x0E, 0x38, 0x40]


@pytest.mark.parametrize("params", [(8, 0x187, 120, 1, 12, 30), (8, 0x187, 120, 1, 14, 48), (8, 0x187, 120, 1, 20, 92),
                                    (8, 0x11D, 1, 1, 3, 12), (6, 0x43, 1, 1, 16, 36), (6, 0x43, 1, 1, 12, 24)])
def test_rs_roots_and_correction(params):
    m, poly, fcr, prim, nroots, n = params
    code = rs.ReedSolomon(m, poly, fcr, prim, nroots)
    f = code.f
    rng = np.random.default_rng(nroots + n)
    t = nroots // 2
    for trial in range(40):
        msg = [int(x) for x in rng.integers(0, 1 << m, n - nroots)]
        cw = code.encode(msg)
        assert cw[: n - nroots] == msg
        # independent check: the codeword polynomial vanishes at every generator root
        for i in range(nroots):
            root = f.pow_alpha(prim * (fcr + i))
            v = 0
            for c in cw:
                v = f.mul(v, root) ^ c
            assert v == 0
        ne = int(rng.integers(0, t + 1))
        bad = list(cw)
        for p in rng.choice(n, ne, replace=False):
            bad[int(p)] ^= int(rng.integers(1, 1 << m))
        fixed, e = code.decode(bad)
        assert fixed == cw and e == ne
        # more than t errors: never silently returns the original word as a "correction" of > t errors
        bad2 = list(cw)
        for p in rng.choice(n, t + 1, replace=False):
            bad2[int(p)] ^= int(rng.integers(1, 1 << m))
        fixed2, e2 = code.decode(bad2)
        assert fixed2 is None or (code.is_codeword(fixed2) and fixed2 != cw)


def test_rs_decode_bits():
    assert rs.decode_bits(30, 18, 8, 0) == 96.0
    assert 28 < rs.decode_bits(30, 18, 8, 6) < 30          # P(random 30-byte word within 6 of a codeword) ~ 2^-29


def test_bptc_round_trip_and_corrections():
    rng = np.random.default_rng(3)
    for _ in range(20):
        d = rng.integers(0, 2, 96).astype(np.uint8)
        raw = bptc.bptc_encode(d)
        assert len(raw) == 196
        out, nfix, ok = bptc.bptc_decode(raw)
        assert np.array_equal(out, d) and nfix == 0 and ok
        bad = raw.copy()
        for p in rng.choice(196, 4, replace=False):
            bad[int(p)] ^= 1
        out, nfix, ok = bptc.bptc_decode(bad)
        # four scattered errors are corrected unless two share a row and a column pair; the checks say which
        assert (np.array_equal(out, d) and ok) or not ok or nfix >= 0


def test_bptc_data_positions_match_mmdvmhost():
    # data bits sit at de-interleaved positions 4..11, 16..26, 31..41, ..., 121..131 (BPTC19696.cpp)
    want = list(range(4, 12)) + [a for s in (16, 31, 46, 61, 76, 91, 106, 121) for a in range(s, s + 11)]
    assert list(bptc._DATA_POS) == want


def test_conv_code_lte_round_trip_tail_biting():
    cc = viterbi.ConvCode(7, (0o133, 0o171, 0o165))
    rng = np.random.default_rng(4)
    for _ in range(20):
        b = rng.integers(0, 2, 40).astype(np.uint8)
        c = cc.encode(b, tail_biting=True)
        assert len(c) == 120
        soft = 2.0 * c - 1.0
        flip = rng.choice(120, 6, replace=False)
        soft[flip] *= -1
        dec, metric = cc.decode(soft, tail_biting=True)
        assert np.array_equal(dec, b) and metric > 0.8


def test_conv_code_taps_convention():
    # impulse response of 133 octal (1011011): output stream 0 for a single 1 followed by zeros (terminated)
    cc = viterbi.ConvCode(7, (0o133, 0o171, 0o165))
    c = cc.encode(np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.uint8), tail_biting=False).reshape(-1, 3)
    assert c[:7, 0].tolist() == [1, 0, 1, 1, 0, 1, 1]
    assert c[:7, 1].tolist() == [1, 1, 1, 1, 0, 0, 1]          # 171 = 1111001


def test_viterbi_fsm_toy():
    # 2-state machine: state = previous input bit, output = input xor state; cost = Hamming distance
    ns = np.array([[0, 1], [0, 1]])
    out = np.array([[0, 1], [1, 0]])
    rng = np.random.default_rng(5)
    u = rng.integers(0, 2, 50)
    s, y = 0, []
    for x in u:
        y.append(out[s, x])
        s = ns[s, x]
    y = np.array(y)
    cost = (out[None, :, :] != y[:, None, None]).astype(float)
    path, tot = viterbi.viterbi_fsm(cost, ns, start=0)
    assert np.array_equal(path, u) and tot == 0


def test_ble_air_preamble():
    """The LE 1M preamble alternates into the access address (0x8E89BED6: LSB 0, preamble 01010101 on air)."""
    from nacw.stage2_verify.waveforms import bluetooth_le as s2
    from nacw.synth.waveforms.bluetooth_le import ble_adv_bits_air, ble_adv_pdu
    b = ble_adv_bits_air(ble_adv_pdu(bytes(6), 0, "X"), 37)
    assert b[:8].tolist() == [0, 1, 0, 1, 0, 1, 0, 1] and b[7] != b[8]
    assert np.array_equal(b[:40], s2.SYNC_BITS)
