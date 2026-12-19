"""Convolutional encoders, puncturing, 802.11 / HT interleavers and LTE convolutional rate matching
(nacw.core.fec.convcode), checked against transcriptions of the reference implementations:
gr-ieee802-11 lib/utils.cc (encoder, puncturing, interleave), cloud9477 gr-ieee80211 lib/cloud80211phy.cc
(5/6 puncturing, interleaver tables), srsRAN_4G convcoder.c (tail-biting encoder) and rm_conv.c (rate matching)."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from nacw.core.fec import convcode as cc

RNG = np.random.default_rng(20261219)


# ============================================================================================ reference transcriptions
def _ones(n):
    return bin(n & 0xFF).count("1")


def gr_convolutional_encoding(bits):
    """gr-ieee802-11 utils.cc convolutional_encoding(): newest bit in the register LSB, taps 0155 / 0117."""
    out = np.zeros(2 * len(bits), dtype=np.uint8)
    state = 0
    for i, b in enumerate(bits):
        state = ((state << 1) & 0x7E) | int(b)
        out[2 * i] = _ones(state & 0o155) % 2
        out[2 * i + 1] = _ones(state & 0o117) % 2
    return out


def gr_puncturing(coded, rate):
    """gr-ieee802-11 utils.cc puncturing(): 2/3 drops i % 4 == 3, 3/4 drops i % 6 in {3, 4}."""
    out = []
    for i, v in enumerate(coded):
        if rate == "1/2":
            out.append(v)
        elif rate == "2/3":
            if i % 4 != 3:
                out.append(v)
        elif rate == "3/4":
            if i % 6 not in (3, 4):
                out.append(v)
    return np.array(out, dtype=coded.dtype)


SV_PUNC_56 = (1, 1, 1, 0, 0, 1, 1, 0, 0, 1)          # cloud80211phy.cc


def cloud_punct56(coded):
    return np.array([v for i, v in enumerate(coded) if SV_PUNC_56[i % 10]], dtype=coded.dtype)


def gr_interleave(inp, n_cbps, n_bpsc, n_sym, reverse=False):
    """gr-ieee802-11 utils.cc interleave(), loops transcribed."""
    s = max(n_bpsc // 2, 1)
    first = [s * (j // s) + ((j + int(math.floor(16.0 * j / n_cbps))) % s) for j in range(n_cbps)]
    second = [16 * i - (n_cbps - 1) * int(math.floor(16.0 * i / n_cbps)) for i in range(n_cbps)]
    out = np.zeros_like(inp)
    for i in range(n_sym):
        for k in range(n_cbps):
            if reverse:
                out[i * n_cbps + second[first[k]]] = inp[i * n_cbps + k]
            else:
                out[i * n_cbps + k] = inp[i * n_cbps + second[first[k]]]
    return out


def srsran_convcoder_encode(inp, polys=(0x6D, 0x4F, 0x57), K=7, tail_biting=True):
    """srsRAN convcoder.c srsran_convcoder_encode(), transcribed (register newest bit in the LSB)."""
    n = len(inp)
    R = len(polys)
    length = n if tail_biting else n + K - 1
    sr = 0
    if tail_biting:
        for i in range(n - K + 1, n):
            sr = (sr << 1) | (int(inp[i]) & 1)
    out = np.zeros(R * length, dtype=np.uint8)
    for i in range(length):
        bit = int(inp[i]) & 1 if i < n else 0
        sr = (sr << 1) | bit
        for j in range(R):
            out[R * i + j] = bin(sr & polys[j]).count("1") & 1
    return out


RM_PERM_CC = (1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
              0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30)
RM_PERM_CC_INV = (16, 0, 24, 8, 20, 4, 28, 12, 18, 2, 26, 10, 22, 6, 30, 14,
                  17, 1, 25, 9, 21, 5, 29, 13, 19, 3, 27, 11, 23, 7, 31, 15)


def srsran_rm_conv_tx(inp, out_len):
    """srsRAN rm_conv.c srsran_rm_conv_tx(), transcribed (None = SRSRAN_TX_NULL)."""
    in_len = len(inp)
    ncols = 32
    nrows = (in_len // 3 - 1) // ncols + 1
    K_p = nrows * ncols
    ndummy = max(K_p - in_len // 3, 0)
    tmp = []
    for s in range(3):
        for j in range(ncols):
            for i in range(nrows):
                if i * ncols + RM_PERM_CC[j] < ndummy:
                    tmp.append(None)
                else:
                    tmp.append(int(inp[(i * ncols + RM_PERM_CC[j] - ndummy) * 3 + s]))
    out = []
    j = 0
    while len(out) < out_len:
        if tmp[j] is not None:
            out.append(tmp[j])
        j += 1
        if j == 3 * K_p:
            j = 0
    return np.array(out, dtype=np.uint8)


def srsran_rm_conv_rx(inp, out_len):
    """srsRAN rm_conv.c srsran_rm_conv_rx(), transcribed (None = SRSRAN_RX_NULL)."""
    in_len = len(inp)
    ncols = 32
    nrows = (out_len // 3 - 1) // ncols + 1
    K_p = nrows * ncols
    ndummy = max(K_p - out_len // 3, 0)
    tmp = [None] * (3 * K_p)
    k = j = 0
    while k < in_len:
        d_i = (j % K_p) // nrows
        d_j = (j % K_p) % nrows
        if d_j * ncols + RM_PERM_CC[d_i] >= ndummy:
            tmp[j] = float(inp[k]) if tmp[j] is None else tmp[j] + float(inp[k])
            k += 1
        j += 1
        if j == 3 * K_p:
            j = 0
    out = np.zeros(out_len, dtype=np.float64)
    for i in range(out_len // 3):
        d_i = (i + ndummy) // ncols
        d_j = (i + ndummy) % ncols
        for jj in range(3):
            o = tmp[K_p * jj + RM_PERM_CC_INV[d_j] * nrows + d_i]
            out[i * 3 + jj] = 0.0 if o is None else o
    return out


# cloud80211phy.cc tables (coded bit k -> interleaved position), copied verbatim for the 1-bit cases
CLOUD_MAP_INTEL_LEGACY_BPSK = (
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
    1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46,
    2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47)
CLOUD_MAP_INTEL_NONLEGACY_BPSK = (
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49,
    2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51)
CLOUD_MAP_INTEL_NONLEGACY_BPSK2 = (
    30, 34, 38, 42, 46, 50, 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47, 51, 3, 7, 11, 15, 19, 23, 27,
    32, 36, 40, 44, 48, 0, 4, 8, 12, 16, 20, 24, 28, 33, 37, 41, 45, 49, 1, 5, 9, 13, 17, 21, 25, 29)
# SHA-256 of ",".join(str(v) for v in table) for every cloud80211phy.cc interleaver table
CLOUD_DIGESTS = {
    ("legacy", 1): "feab795aeb341eadc32a62bc9e0e82ca857e5fae74388538bf94d994a579016f",
    ("legacy", 2): "1088e08fc220d7881e0cea8057ae81ae15245cfc9b1ae1bee527d107987c4b2b",
    ("legacy", 4): "0ea80b2e4b395184f8f72ca5168656b84399a79bd2472c30447dbe2a1f964d8d",
    ("legacy", 6): "2f1b48aa57e4c2e21140f71c2af54d52d25744a1cff7deafdf6476860002d8e8",
    ("ht", 1, 1): "634ae3fab6aba07a785bff4ceb5bb9ce9e4cecdbcb5c45c09cab6db6024e1040",
    ("ht", 1, 2): "3f36903e0349a1157fc6b153ed70e490bb80ec9f5bd1cf45c85e60bfc999194d",
    ("ht", 2, 1): "e5509473857e7463bec2fa3425e58c354ddee99144805ba97869a47fd60a3b8e",
    ("ht", 2, 2): "124e8fe6384459952f76387200041fecf647c0ce50d04489a2695ebfd9bcb000",
    ("ht", 4, 1): "b56ec9ef14e3c9826da78047d75a8d3b986f56e9b58dbfeb104ce37409e006a0",
    ("ht", 4, 2): "d1efa465d3f2c8ef84db136c93e61c3a30ee1f2794850c041f87ef0c09c996fa",
    ("ht", 6, 1): "02095628ae3ba595efd848844684e441ef41248bf69b69030ca0d0bfd5137312",
    ("ht", 6, 2): "47544282cf32c8f299eed2e24707f95edc14ff6f63803519158d31e029e1c721",
    ("ht", 8, 1): "cd2b402a55f8504a5b2a817c7d8689d7fd1fea8e1ac5adf57dec82af43c0b596",
    ("ht", 8, 2): "69e665b4011c950c506d30bcee0ce6691348bef9891563216f408f9ed3152cd5",
}
# and of the deinterleave tables (interleaved position -> coded bit), which must be the inverses
CLOUD_DEINT_DIGESTS = {
    ("legacy", 1): "1ce5a2c43d84bb147493084cdee5ecce6e15f266572f6ab0f14783ee36fb6ef9",
    ("legacy", 6): "c46f01344f8a5fa2dd2cd3afcfcb2ed432b706ad6d8128b522c0428bcc873bd7",
    ("ht", 2, 2): "4fa2f052bbdbc0d54bb37c039843683ff1015f6947c7d65234880b17c3bc03b8",
    ("ht", 8, 2): "8b7f5d40467e17dda0b6e68584778121caafa15fdce23fad26a3a09261d84c4b",
}


def _digest(p):
    return hashlib.sha256(",".join(str(int(v)) for v in p).encode()).hexdigest()


def _bits(*shape):
    return RNG.integers(0, 2, size=shape, dtype=np.uint8)


# ============================================================================================ encoders
def test_bcc_impulse_response_is_generator_taps():
    u = np.zeros(10, dtype=np.uint8)
    u[0] = 1
    a, b = cc.conv_encode(u, layout="streams")
    np.testing.assert_array_equal(a[:7], [1, 0, 1, 1, 0, 1, 1])      # 133 octal
    np.testing.assert_array_equal(b[:7], [1, 1, 1, 1, 0, 0, 1])      # 171 octal
    assert not a[7:].any() and not b[7:].any()
    np.testing.assert_array_equal(cc.bcc_encode(u)[:4], [1, 1, 0, 1])


def test_bcc_matches_gr_ieee802_11():
    x = _bits(6, 333)
    x[:, -6:] = 0
    y = cc.bcc_encode(x)
    assert y.shape == (6, 666) and y.dtype == np.uint8
    for r in range(6):
        np.testing.assert_array_equal(y[r], gr_convolutional_encoding(x[r]))


@pytest.mark.parametrize("tail_biting", [False, True])
def test_encoder_linearity(tail_biting):
    a, b = _bits(4, 3, 97), _bits(4, 3, 97)
    g = cc.LTE_TBCC_GENERATORS
    e = lambda v: cc.conv_encode(v, g, 7, tail_biting=tail_biting)  # noqa: E731
    np.testing.assert_array_equal(e(a ^ b), e(a) ^ e(b))
    assert not e(np.zeros((2, 97), np.uint8)).any()


@pytest.mark.parametrize("n", [40, 7, 61, 200])
def test_lte_tbcc_matches_srsran(n):
    x = _bits(8, n)
    y = cc.lte_tbcc_encode(x)
    for r in range(8):
        np.testing.assert_array_equal(y[r], srsran_convcoder_encode(x[r]))
    s = cc.lte_tbcc_encode(x, layout="streams")
    np.testing.assert_array_equal(s, y.reshape(8, n, 3).transpose(0, 2, 1))


def test_zero_start_with_tail_equals_srsran_non_tail_biting():
    x = _bits(3, 50)
    y = cc.conv_encode(np.concatenate([x, np.zeros((3, 6), np.uint8)], -1), cc.LTE_TBCC_GENERATORS, 7)
    for r in range(3):
        np.testing.assert_array_equal(y[r], srsran_convcoder_encode(x[r], tail_biting=False))


def test_tail_biting_end_state_equals_start_state():
    # a cyclic shift of the input cyclically shifts the tail-biting codeword (the code is quasi-cyclic)
    x = _bits(80)
    s = cc.lte_tbcc_encode(x, layout="streams")
    s2 = cc.lte_tbcc_encode(np.roll(x, 5), layout="streams")
    np.testing.assert_array_equal(s2, np.roll(s, 5, axis=-1))


def test_encoder_rejects_bad_generator():
    with pytest.raises(ValueError):
        cc.conv_encode(_bits(10), (0o333,), 7)
    with pytest.raises(ValueError):
        cc.conv_encode(_bits(3), cc.LTE_TBCC_GENERATORS, 7, tail_biting=True)


# ============================================================================================ puncturing
@pytest.mark.parametrize("rate", ["1/2", "2/3", "3/4"])
def test_puncture_matches_gr(rate):
    x = _bits(5, 2 * 216)
    p = cc.puncture(x, rate)
    for r in range(5):
        np.testing.assert_array_equal(p[r], gr_puncturing(x[r], rate))


def test_puncture_56_matches_cloud():
    x = _bits(4, 2 * 260)
    p = cc.puncture(x, (5, 6))
    for r in range(4):
        np.testing.assert_array_equal(p[r], cloud_punct56(x[r]))
    assert cc.punctured_length(2 * 260, "5/6") == 2 * 260 * 6 // 10


@pytest.mark.parametrize("rate", ["1/2", "2/3", "3/4", "5/6"])
def test_depuncture_inverts_positions(rate):
    n = 2 * 240
    pos = np.arange(1, n + 1, dtype=np.float32)
    kept = cc.puncture(np.tile(pos, (3, 1)), rate)
    back = cc.depuncture(kept, rate)
    assert back.shape == (3, n) and back.dtype == np.float32
    m = back[0] != 0
    np.testing.assert_array_equal(back[0][m], pos[m])
    mask = np.tile(np.array(cc.PUNCTURE_MASKS[rate], bool), n // len(cc.PUNCTURE_MASKS[rate]))
    np.testing.assert_array_equal(m, mask)
    np.testing.assert_array_equal(cc.puncture(back, rate), kept)


def test_depuncture_needs_length_when_ambiguous():
    with pytest.raises(ValueError):
        cc.depuncture(np.ones(5, np.float32), "3/4")
    out = cc.depuncture(np.ones(5, np.float32), "3/4", n_coded=7)
    np.testing.assert_array_equal(out, [1, 1, 1, 0, 0, 1, 1])


# ============================================================================================ 802.11 interleavers
@pytest.mark.parametrize("n_cbps,n_bpsc", [(48, 1), (96, 2), (192, 4), (288, 6)])
def test_wifi_interleaver_matches_gr(n_cbps, n_bpsc):
    n_sym = 3
    x = np.arange(n_sym * n_cbps, dtype=np.int32)
    ref = gr_interleave(x, n_cbps, n_bpsc, n_sym)
    np.testing.assert_array_equal(cc.wifi_interleave(x, n_cbps, n_bpsc), ref)
    np.testing.assert_array_equal(gr_interleave(ref, n_cbps, n_bpsc, n_sym, reverse=True), x)
    np.testing.assert_array_equal(cc.wifi_deinterleave(ref, n_cbps, n_bpsc), x)
    p = cc.wifi_interleave_perm(n_cbps, n_bpsc)
    assert _digest(p) == CLOUD_DIGESTS[("legacy", n_bpsc)]
    if ("legacy", n_bpsc) in CLOUD_DEINT_DIGESTS:
        assert _digest(np.argsort(p)) == CLOUD_DEINT_DIGESTS[("legacy", n_bpsc)]


def test_wifi_interleaver_bpsk_table_and_shapes():
    np.testing.assert_array_equal(cc.wifi_interleave_perm(48, 1), CLOUD_MAP_INTEL_LEGACY_BPSK)
    x = _bits(2, 5, 4 * 192)
    y = cc.wifi_interleave(x, 192, 4)
    y2 = cc.wifi_interleave(x.reshape(2, 5, 4, 192), 192, 4)
    np.testing.assert_array_equal(y.reshape(2, 5, 4, 192), y2)
    np.testing.assert_array_equal(cc.wifi_deinterleave(y, 192, 4), x)
    with pytest.raises(ValueError):
        cc.wifi_interleave(x[..., :100], 192, 4)


@pytest.mark.parametrize("n_bpscs", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("iss", [1, 2])
def test_ht_interleaver_matches_cloud_tables(n_bpscs, iss):
    p = cc.ht_interleave_perm(n_bpscs, iss)
    assert p.size == 52 * n_bpscs
    assert _digest(p) == CLOUD_DIGESTS[("ht", n_bpscs, iss)]
    if ("ht", n_bpscs, iss) in CLOUD_DEINT_DIGESTS:
        assert _digest(np.argsort(p)) == CLOUD_DEINT_DIGESTS[("ht", n_bpscs, iss)]
    x = RNG.standard_normal((3, 2 * p.size)).astype(np.float32)
    y = cc.ht_interleave(x, n_bpscs, iss)
    np.testing.assert_array_equal(y[:, p], x[:, : p.size])
    np.testing.assert_array_equal(cc.ht_deinterleave(y, n_bpscs, iss), x)


def test_ht_interleaver_bpsk_tables_and_unverified_guard():
    np.testing.assert_array_equal(cc.ht_interleave_perm(1, 1), CLOUD_MAP_INTEL_NONLEGACY_BPSK)
    np.testing.assert_array_equal(cc.ht_interleave_perm(1, 2), CLOUD_MAP_INTEL_NONLEGACY_BPSK2)
    with pytest.raises(ValueError):
        cc.ht_interleave_perm(2, 3)
    assert cc.ht_interleave_perm(2, 3, rot_mult=1).size == 104


# ============================================================================================ SIG chains
def test_lsig_and_sig2_chains_invert():
    b24 = _bits(7, 24)
    b24[:, 18:] = 0
    c = cc.encode_lsig_bits(b24)
    assert c.shape == (7, 48)
    np.testing.assert_array_equal(cc.lsig_coded_llr(c), cc.bcc_encode(b24))
    np.testing.assert_array_equal(c[:, CLOUD_MAP_INTEL_LEGACY_BPSK], cc.bcc_encode(b24))
    b48 = _bits(7, 48)
    b48[:, 42:] = 0
    c2 = cc.encode_sig2_bits(b48)
    assert c2.shape == (7, 96)
    enc = cc.bcc_encode(b48)
    np.testing.assert_array_equal(cc.sig2_coded_llr(c2), enc)
    np.testing.assert_array_equal(c2[:, 48:][:, CLOUD_MAP_INTEL_LEGACY_BPSK], enc[:, 48:])
    llr = (1.0 - 2.0 * c2).astype(np.float32)
    np.testing.assert_array_equal(cc.sig2_coded_llr(llr) < 0, enc.astype(bool))


def test_wifi_coded_llr_chain():
    data = _bits(2, 4 * 144)                              # 4 symbols of 16-QAM 3/4 (N_DBPS 144)
    coded = cc.bcc_encode(data)
    tx = cc.wifi_interleave(cc.puncture(coded, "3/4"), 192, 4)
    llr = cc.wifi_coded_llr((1.0 - 2.0 * tx).astype(np.float32), 192, 4, "3/4")
    assert llr.shape == coded.shape
    known = llr != 0
    np.testing.assert_array_equal((llr < 0)[known], coded.astype(bool)[known])
    assert known.mean() == pytest.approx(4 / 6)


# ============================================================================================ LTE rate matching
@pytest.mark.parametrize("D,E", [(40, 1920), (40, 100), (32, 96), (33, 1000), (70, 200), (1, 10), (64, 191)])
def test_lte_rate_match_matches_srsran(D, E):
    d = _bits(3, 3 * D)
    e = cc.lte_conv_rate_match(d, E)
    assert e.shape == (3, E) and e.dtype == np.uint8
    for r in range(3):
        np.testing.assert_array_equal(e[r], srsran_rm_conv_tx(d[r], E))
    llr = RNG.standard_normal((3, E)).astype(np.float32)
    back = cc.lte_conv_rate_dematch(llr, D)
    assert back.shape == (3, 3 * D)
    for r in range(3):
        np.testing.assert_allclose(back[r], srsran_rm_conv_rx(llr[r], 3 * D), rtol=1e-5, atol=1e-5)


def test_lte_rate_match_streams_layout_and_inverse():
    D = 40
    s = _bits(2, 3, D)
    serial = s.transpose(0, 2, 1).reshape(2, 3 * D)
    np.testing.assert_array_equal(cc.lte_conv_rate_match(s, 500, layout="streams"),
                                  cc.lte_conv_rate_match(serial, 500))
    e = cc.lte_conv_rate_match(serial, 3 * D)            # E = 3D: a pure permutation
    llr = (1.0 - 2.0 * e).astype(np.float32)
    back = cc.lte_conv_rate_dematch(llr, D)
    np.testing.assert_array_equal(back < 0, serial.astype(bool))
    np.testing.assert_array_equal(np.abs(back), 1.0)
    bs = cc.lte_conv_rate_dematch(llr, D, layout="streams")
    np.testing.assert_array_equal(bs, back.reshape(2, D, 3).transpose(0, 2, 1))


def test_lte_pbch_1920():
    mib = _bits(5, 40)
    e = cc.lte_pbch_encode(mib)
    assert e.shape == (5, 1920)
    d = cc.lte_tbcc_encode(mib)
    for r in range(2):
        np.testing.assert_array_equal(e[r], srsran_rm_conv_tx(srsran_convcoder_encode(mib[r]), 1920))
    np.testing.assert_array_equal(e[:, :120], e[:, 120:240])           # 1920 = 16 x 120: whole repetitions
    llr = (1.0 - 2.0 * e).astype(np.float32)
    back = cc.lte_pbch_dematch(llr)
    assert back.shape == (5, 120)
    np.testing.assert_array_equal(back, 16.0 * (1.0 - 2.0 * d))
    # a quarter of the frame (one 10 ms PBCH block of 480 bits) zero-filled: 4 repetitions each
    part = llr.copy()
    part[:, 480:] = 0
    np.testing.assert_array_equal(cc.lte_pbch_dematch(part), 4.0 * (1.0 - 2.0 * d))


# ============================================================================================ GPU == NumPy
@pytest.mark.gpu
def test_gpu_matches_numpy(cp):
    x = _bits(16, 2 * 216)
    x[:, -6:] = 0
    g = cp.asarray(x)
    np.testing.assert_array_equal(cp.asnumpy(cc.bcc_encode(g)), cc.bcc_encode(x))
    np.testing.assert_array_equal(cp.asnumpy(cc.lte_tbcc_encode(g[:, :40])), cc.lte_tbcc_encode(x[:, :40]))
    c = cc.bcc_encode(x)
    for rate in ("2/3", "3/4", "5/6"):
        p = cc.puncture(c, rate)
        pg = cc.puncture(cp.asarray(c), rate)
        np.testing.assert_array_equal(cp.asnumpy(pg), p)
        llr = (1.0 - 2.0 * p).astype(np.float32)
        n = c.shape[-1]
        np.testing.assert_array_equal(cp.asnumpy(cc.depuncture(cp.asarray(llr), rate, n)),
                                      cc.depuncture(llr, rate, n))
    y = _bits(8, 3 * 288)
    np.testing.assert_array_equal(cp.asnumpy(cc.wifi_interleave(cp.asarray(y), 288, 6)), cc.wifi_interleave(y, 288, 6))
    np.testing.assert_array_equal(cp.asnumpy(cc.wifi_deinterleave(cp.asarray(y), 288, 6)),
                                  cc.wifi_deinterleave(y, 288, 6))
    h = _bits(8, 2 * 312)
    np.testing.assert_array_equal(cp.asnumpy(cc.ht_interleave(cp.asarray(h), 6, 2)), cc.ht_interleave(h, 6, 2))
    mib = _bits(32, 40)
    e = cc.lte_pbch_encode(mib)
    eg = cc.lte_pbch_encode(cp.asarray(mib))
    np.testing.assert_array_equal(cp.asnumpy(eg), e)
    llr = RNG.standard_normal((32, 1920)).astype(np.float32)
    np.testing.assert_allclose(cp.asnumpy(cc.lte_pbch_dematch(cp.asarray(llr))), cc.lte_pbch_dematch(llr),
                               rtol=1e-5, atol=1e-5)
    s24 = _bits(4, 24)
    np.testing.assert_array_equal(cp.asnumpy(cc.encode_lsig_bits(cp.asarray(s24))), cc.encode_lsig_bits(s24))
