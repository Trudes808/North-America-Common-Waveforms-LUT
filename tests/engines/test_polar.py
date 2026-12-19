"""Tests for nacw.core.fec.polar: the 5G NR polar code as the NR PBCH uses it (TS 38.212 5.3.1, 5.4.1, 7.1)."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.fec import gf2
from nacw.core.fec import polar as P

# Reference vectors of Sionna's Polar5GEncoder test (NVlabs/sionna test/codes/polar/<name>_u.npy and _c.npy, used by
# test/unit/fec/test_polar_encoding.py::test_ref_implementation; "pre-generated test cases" covering repetition,
# puncturing and shortening). Uplink configuration: CRC-11 (TS 38.212 5.1, D^11+D^10+D^9+D^5+1), n_max = 10,
# I_IL = 0, channel interleaver I_BIL = 1. Rows 0 and 1 of each file, packed MSB first as hex: (k, E, u, c).
_SIONNA_REF = [
    # E45_k30_K41: k = 30 payload bits, CRC-11, E = 45
    (30, 45,
     "d9da7be8",
     ("06df5b156698")),
    (30, 45,
     "868c7628",
     ("8eb5ec19ff20")),
    # E70_k32_K43: k = 32 payload bits, CRC-11, E = 70
    (32, 70,
     "33214938",
     ("714fef12307da330fc")),
    (32, 70,
     "6ae179aa",
     ("bb906997ec6b0d9d2c")),
    # E127_k29_K40: k = 29 payload bits, CRC-11, E = 127
    (29, 127,
     "ff187c60",
     ("2b6f73dcb919d2abd29c4ac27b13253a")),
    (29, 127,
     "76c53f40",
     ("b0cd2569ccc95aa7af4fe35dc188b048")),
    # E1023_k400_K411: k = 400 payload bits, CRC-11, E = 1023
    (400, 1023,
     "6e42a6e03480a6883d8effd967d6be3cce1a8e625ad3da5e9b52486650e0c248de8f8419aa7fe3cb307b680cf6099e394418",
     ("aae5ea7420fbe5effa749de9a738fe33de8291e076702b43775c22a8c95991899f7818701dc9110d94207cf9e24338f22580"
      "9ad57f02f04bee2390fec0ca546b9bcebabaf80f254fb8c61c7717c9d62a8245f2668993a8b0ff61b6c732b89687390689ed"
      "d8351e00a403607e07fb09549a27a390198f516d57c19d2efdcfdc3a")),
    (400, 1023,
     "e9ffef673877da8f718ec5fdc70e705f71266b56145b5ed5c7f1637c1655fdc9da0fbc43e27c7a4a82c0da04163a1347b085",
     ("99731a2fd3152064b94870efc63e6dc3a6092538b8c40e1c4c6412cf4517f06f2bc8108107fc8d3ee1920a13c55007f70219"
      "d8d3fb115476cacc77ce7899a0dcaf20129f118cfaaff02ded0b9a287f61ee69baf41017c5ee596b38a6f46cf46ff41201da"
      "926f129353f174981b6390b161111b102bc2357d29fb23482776813c")),
    # E70_k28_K39: k = 28 payload bits, CRC-11, E = 70
    (28, 70,
     "d9da7be0",
     ("579f1c04b090d7d584")),
    (28, 70,
     "a1a31d80",
     ("d503ed36d5e2862794")),
]

CRC11_POLY = 0x621        # D^11 + D^10 + D^9 + D^5 + 1 (Sionna crc.py CRC11 coefficients [11, 10, 9, 5, 0])


def _unhex(h: str, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:n]


def _awgn_llr(e, esn0_db: float, rng):
    """BPSK 0 -> +1, unit symbol energy, AWGN at Es/N0; LLR = 2 y / sigma^2."""
    sigma2 = 10.0 ** (-esn0_db / 10.0) / 2.0
    y = (1.0 - 2.0 * e) + rng.normal(0.0, np.sqrt(sigma2), e.shape)
    return (2.0 * y / sigma2).astype(np.float32)


# ============================================================================================ construction
def test_mother_length():
    assert P.polar_mother_length(56, 864, 9) == 512 == P.PBCH_N
    # the Sionna reference cases (their encoded bits match below, so these N are right)
    assert P.polar_mother_length(41, 45, 10) == 64
    assert P.polar_mother_length(43, 70, 10) == 128
    assert P.polar_mother_length(39, 70, 10) == 64
    assert P.polar_mother_length(40, 127, 10) == 128
    assert P.polar_mother_length(411, 1023, 10) == 1024
    # DCI-like downlink sizes at aggregation levels 1, 2, 4, 8, 16 (E = 108 L)
    assert [P.polar_mother_length(64, 108 * al, 9) for al in (1, 2, 4, 8, 16)] == [128, 256, 512, 512, 512]
    code = P.polar_code(56, 864)
    assert code.N == 512 and code.mode == "repetition" and code.info.size == 56


def test_tables_are_permutations():
    q = P.NR_POLAR_Q_1024
    assert q.size == 1024 and np.array_equal(np.sort(q), np.arange(1024))
    q512 = P.reliability_sequence(512)
    assert q512.size == 512 and np.array_equal(q512, q[q < 512])
    assert np.array_equal(np.sort(P.NR_POLAR_SUBBLOCK_P), np.arange(32))
    assert np.array_equal(np.sort(P.NR_POLAR_CRC_IL_MAX), np.arange(164))
    assert np.array_equal(np.sort(P.NR_PBCH_PAYLOAD_G), np.arange(32))
    assert np.array_equal(np.sort(P.NR_PBCH_J_OF_ABAR), np.arange(32))
    for N in (32, 64, 512, 1024):
        assert np.array_equal(np.sort(P.subblock_interleaver_pattern(N)), np.arange(N))
    for E in (45, 70, 864, 1023):
        assert np.array_equal(np.sort(P.channel_interleaver_pattern(E)), np.arange(E))
    # the PBCH information set: the 56 most reliable indices < 512, in increasing order
    assert np.array_equal(P.polar_code(56, 864).info, np.sort(q512[-56:]))


def test_crc24c_polynomial_second_source():
    # Sionna crc.py CRC24C coefficients (TS 38.212 5.1) against the catalog value 0xB2B117
    coeffs = [24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0]
    assert sum(1 << c for c in coeffs if c < 24) == P.CRC24C_POLY


def test_reliability_partial_order():
    """If the binary ones of i are a subset of those of j, channel j is at least as reliable (later in Q)."""
    q = P.NR_POLAR_Q_1024
    pos = np.empty(1024, dtype=np.int64)
    pos[q] = np.arange(1024)
    i = np.arange(1024)[:, None]
    j = np.arange(1024)[None, :]
    subset = ((i & j) == i) & (i != j)
    assert np.all(pos[None, :] > pos[:, None], where=subset)
    assert int(subset.sum()) == 3 ** 10 - 1024        # every (i subset j) pair, i != j, was checked


def test_reliability_is_pluggable():
    q = P.NR_POLAR_Q_1024
    q512 = P.reliability_sequence(512)
    i, j = np.nonzero(q == q512[-56])[0][0], np.nonzero(q == q512[-57])[0][0]
    q_alt = q.copy()
    q_alt[[i, j]] = q_alt[[j, i]]                    # swap the 56th and 57th most reliable channels of N = 512
    a = P.polar_code(56, 864).info
    b = P.polar_code(56, 864, Q=q_alt).info
    assert np.setdiff1d(b, a).tolist() == [q512[-57]] and np.setdiff1d(a, b).tolist() == [q512[-56]]
    assert P.polar_code(56, 864, Q=q_alt) is P.polar_code(56, 864, Q=tuple(q_alt))     # cached by value
    rng = np.random.default_rng(5)
    c = P.crc24c_attach(rng.integers(0, 2, (16, 32), dtype=np.uint8))
    e = P.polar_encode(c, 864, Q=q_alt)
    assert not np.array_equal(e, P.polar_encode(c, 864))
    r = P.polar_decode(_awgn_llr(e, -3.0, rng), 56, Q=q_alt)
    assert r.ok.all() and np.array_equal(r.bits, c[:, :32])
    with pytest.raises(ValueError):
        P.polar_code(56, 864, Q=np.arange(100))


# ============================================================================================ CRC
def test_crc24c_attach_and_check():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, (64, 32), dtype=np.uint8)
    c = P.crc24c_attach(a)
    assert c.shape == (64, 56) and c.dtype == np.uint8 and np.array_equal(c[:, :32], a)
    assert P.crc24c_ok(c).all()
    flips = np.eye(56, dtype=np.uint8)[rng.integers(0, 56, 64)]
    assert not P.crc24c_ok(c ^ flips).any()
    assert not P.crc24c_attach(np.zeros((1, 32), np.uint8))[0, 32:].any()


def test_crc_interleaver_roundtrip():
    rng = np.random.default_rng(2)
    for K in (36, 56, 100, 164):
        pi = P.crc_interleaver_pattern(K)
        assert np.array_equal(np.sort(pi), np.arange(K))
        c = rng.integers(0, 2, (8, K), dtype=np.uint8)
        cp_ = P.crc_interleave(c)
        assert np.array_equal(cp_, c[:, pi])
        assert np.array_equal(P.crc_deinterleave(cp_), c)
        x = rng.normal(size=(3, K)).astype(np.float32)
        assert np.array_equal(P.crc_deinterleave(P.crc_interleave(x)), x)


@pytest.mark.parametrize("K", [164, 56])
def test_crc_interleaver_distributes_the_crc(K):
    """Every CRC-24C parity bit comes, in the interleaved order, after all the payload bits it depends on."""
    A = K - 24
    M, _ = gf2.crc_check_matrix(P.CRC24C_POLY, 24, A)          # (A, 24): p_j depends on a_i iff M[i, j]
    pi = P.crc_interleaver_pattern(K)
    pos = np.empty(K, dtype=np.int64)
    pos[pi] = np.arange(K)                                       # position of c_i in c'
    for j in range(24):
        deps = np.nonzero(M[:, j])[0]
        assert deps.size > 0
        assert pos[A + j] > pos[deps].max(), f"parity bit {j} precedes a payload bit it depends on"


# ============================================================================================ encoder
def test_polar_transform_matches_dense_generator():
    rng = np.random.default_rng(3)
    for n in (5, 6, 9):
        N = 1 << n
        G = np.array([[1]], dtype=np.int64)
        for _ in range(n):
            G = np.kron(G, np.array([[1, 0], [1, 1]], dtype=np.int64))
        u = rng.integers(0, 2, (4, N), dtype=np.uint8)
        d = P.polar_transform(u)
        assert np.array_equal(d, (u.astype(np.int64) @ G) % 2)
        assert np.array_equal(P.polar_transform(d), u)            # involution


def test_zero_payload_gives_zero_codeword():
    e = P.encode_pbch(np.zeros((2, 32), dtype=np.uint8))
    assert e.shape == (2, 864) and e.dtype == np.uint8 and not e.any()


def test_encoder_linearity_and_shapes():
    rng = np.random.default_rng(4)
    a = rng.integers(0, 2, (3, 5, 32), dtype=np.uint8)
    b = rng.integers(0, 2, (3, 5, 32), dtype=np.uint8)
    ea, eb, eab = P.encode_pbch(a), P.encode_pbch(b), P.encode_pbch(a ^ b)
    assert ea.shape == (3, 5, 864)
    assert np.array_equal(eab, ea ^ eb)
    assert np.array_equal(ea[:, :, 512:], ea[:, :, :352])        # repetition: e_k = y_(k mod 512)


def test_encoder_steps_explicit():
    """encode_pbch equals the chain written out from TS 38.212 with the module's tables."""
    rng = np.random.default_rng(6)
    a = rng.integers(0, 2, (4, 32), dtype=np.uint8)
    c = P.crc24c_attach(a)
    cp_ = c[:, P.crc_interleaver_pattern(56)]
    info = np.sort(P.reliability_sequence(512)[-56:])
    u = np.zeros((4, 512), dtype=np.uint8)
    u[:, info] = cp_
    d = P.polar_transform(u)
    n = np.arange(512)
    J = P.NR_POLAR_SUBBLOCK_P[(32 * n) // 512] * 16 + n % 16
    y = d[:, J]
    e = y[:, np.arange(864) % 512]
    assert np.array_equal(P.encode_pbch(a), e)


@pytest.mark.parametrize("row", range(10))
def test_sionna_reference_vectors(row):
    k, E, uh, ch = _SIONNA_REF[row]
    u = _unhex(uh, k)[None, :]
    c_ref = _unhex("".join(ch), E)
    c = np.concatenate([u, gf2.crc_batch(u, CRC11_POLY, 11)], axis=-1)
    e = P.polar_encode(c, E, n_max=10, i_il=False, i_bil=True)
    assert np.array_equal(e[0], c_ref)


# ============================================================================================ rate matching
def test_rate_matching_inverse_repetition():
    rng = np.random.default_rng(7)
    d = rng.integers(0, 2, (6, 512), dtype=np.uint8)
    y = P.subblock_interleave(d)
    assert np.array_equal(P.subblock_deinterleave(y), d)
    e = P.rate_match(d, 56, 864)
    assert np.array_equal(e, y[:, np.arange(864) % 512])
    llr_d = P.rate_recover((1.0 - 2.0 * e).astype(np.float32), 56, 512)
    assert llr_d.dtype == np.float32 and llr_d.shape == (6, 512)
    assert np.array_equal((llr_d < 0).astype(np.uint8), d)
    mag = P.subblock_interleave(np.abs(llr_d))
    assert np.array_equal(mag[0], np.where(np.arange(512) < 352, 2.0, 1.0))   # 352 positions sent twice


@pytest.mark.parametrize("K,E", [(64, 108), (64, 216), (40, 300), (100, 200)])
def test_rate_matching_inverse_short(K, E):
    rng = np.random.default_rng(8)
    N = P.polar_mother_length(K, E, 9)
    code = P.polar_code(K, E)
    d = rng.integers(0, 2, (4, N), dtype=np.uint8)
    e = P.rate_match(d, K, E)
    llr_d = P.rate_recover((1.0 - 2.0 * e).astype(np.float32), K, N)
    sent = np.zeros(N, dtype=bool)
    sent[code.rm] = True
    assert np.array_equal((llr_d[:, sent] < 0).astype(np.uint8), d[:, sent])
    if code.mode == "puncturing":
        assert not llr_d[:, ~sent].any()
    else:
        assert code.mode == "shortening" and np.all(llr_d[:, ~sent] == P.KNOWN_BIT_LLR)


@pytest.mark.parametrize("K,E", [(64, 108), (100, 200), (41, 45), (43, 70), (120, 250)])
def test_shortened_code_bits_are_zero(K, E):
    """With shortening, the frozen-set rule makes every unsent code bit 0, whatever the payload."""
    n_max = 10 if K < 56 else 9
    code = P.polar_code(K, E, n_max=n_max, i_il=False)
    assert code.mode == "shortening"
    rng = np.random.default_rng(9)
    u = np.zeros((64, code.N), dtype=np.uint8)
    u[:, code.info] = rng.integers(0, 2, (64, K), dtype=np.uint8)
    y = P.subblock_interleave(P.polar_transform(u))
    assert not y[:, E:].any()


def test_puncturing_frozen_set_rule():
    """Explicit TS 38.212 5.4.1.1 pre-freezing for both puncturing branches (as OAI and Sionna write it)."""
    for K, E in ((64, 216), (40, 300)):
        N = P.polar_mother_length(K, E, 9)
        J = P.subblock_interleaver_pattern(N)
        pre = set(J[: N - E].tolist())
        t = -((2 * E - 3 * N) // 4) if 4 * E >= 3 * N else -((4 * E - 9 * N) // 16)
        pre |= set(range(t))
        cand = [i for i in P.reliability_sequence(N).tolist() if i not in pre]
        assert np.array_equal(P.polar_info_positions(K, E, N), np.sort(cand[-K:]))
    assert 4 * 300 < 3 * 512                                     # (40, 300) is the E < 3N/4 branch


# ============================================================================================ PBCH payload helpers
def test_pbch_payload_interleaver():
    rng = np.random.default_rng(10)
    a = rng.integers(0, 2, (5, 32), dtype=np.uint8)
    ap = P.pbch_payload_interleave(a)
    G = P.NR_PBCH_PAYLOAD_G
    assert np.array_equal(ap[:, G], a)                          # a'_G(j) = a_j
    assert np.array_equal(P.pbch_payload_deinterleave(ap), a)
    # generation order, written out the way srsRAN pbch_nr_pbch_msg_pack does it
    abar = rng.integers(0, 2, (32,), dtype=np.uint8)
    ref = np.zeros(32, dtype=np.uint8)
    j_sfn, j_other = 0, 14
    for i in range(24):
        if 1 <= i < 7:
            ref[G[j_sfn]] = abar[i]
            j_sfn += 1
        else:
            ref[G[j_other]] = abar[i]
            j_other += 1
    for i in range(24, 28):
        ref[G[j_sfn]] = abar[i]
        j_sfn += 1
    ref[G[10]] = abar[28]
    ref[G[11]], ref[G[12]], ref[G[13]] = abar[29], abar[30], abar[31]
    assert np.array_equal(P.pbch_payload_interleave(abar, abar_order=True), ref)
    assert np.array_equal(P.pbch_payload_deinterleave(ref, abar_order=True), abar)


# ============================================================================================ decoder
def test_decode_pbch_awgn_curve():
    rng = np.random.default_rng(11)
    B = 128
    a = rng.integers(0, 2, (B, 32), dtype=np.uint8)
    e = P.encode_pbch(a)
    rates = {}
    for esn0 in (0.0, -6.0, -11.0, -14.0):
        r = P.decode_pbch(_awgn_llr(e, esn0, rng))
        assert r.bits.shape == (B, 32) and r.bits.dtype == np.uint8 and r.ok.dtype == bool
        assert r.metric.dtype == np.float32
        right = np.all(r.bits == a, axis=-1)
        assert not np.any(r.ok & ~right), f"false accept at {esn0} dB"
        rates[esn0] = float(r.ok.mean())
    assert rates[0.0] == 1.0 and rates[-6.0] >= 0.99
    assert rates[-11.0] >= 0.9
    assert rates[-14.0] <= 0.6                                   # the waterfall is reached
    assert rates[0.0] >= rates[-6.0] >= rates[-11.0] >= rates[-14.0]


def test_decode_noise_is_never_ok():
    rng = np.random.default_rng(12)
    r = P.decode_pbch(rng.normal(0.0, 4.0, (256, 864)).astype(np.float32))
    assert int(r.ok.sum()) == 0


def test_decode_noiseless_metric_zero_and_batch_shape():
    rng = np.random.default_rng(13)
    a = rng.integers(0, 2, (2, 3, 32), dtype=np.uint8)
    llr = (1.0 - 2.0 * P.encode_pbch(a)).astype(np.float32) * 4.0
    r = P.decode_pbch(llr)
    assert r.bits.shape == (2, 3, 32) and r.ok.shape == (2, 3) and r.metric.shape == (2, 3)
    assert r.ok.all() and np.array_equal(r.bits, a) and not r.metric.any()


def test_plain_sc_decodes_at_high_snr():
    rng = np.random.default_rng(14)
    a = rng.integers(0, 2, (64, 32), dtype=np.uint8)
    r = P.decode_pbch(_awgn_llr(P.encode_pbch(a), -6.0, rng), L=1)
    assert r.ok.all() and np.array_equal(r.bits, a)


@pytest.mark.parametrize("K,E", [(64, 108), (64, 216), (40, 300), (64, 432)])
def test_decode_punctured_and_shortened(K, E):
    rng = np.random.default_rng(15)
    a = rng.integers(0, 2, (32, K - 24), dtype=np.uint8)
    e = P.polar_encode(P.crc24c_attach(a), E)
    r = P.polar_decode(_awgn_llr(e, 0.0, rng), K)
    assert r.ok.all() and np.array_equal(r.bits, a)


def test_decode_uplink_with_custom_check():
    """I_IL = 0, I_BIL = 1, n_max = 10, CRC-11 through the `check` hook (the Sionna reference configuration)."""
    rng = np.random.default_rng(16)
    u = rng.integers(0, 2, (32, 32), dtype=np.uint8)
    c = np.concatenate([u, gf2.crc_batch(u, CRC11_POLY, 11)], axis=-1)
    e = P.polar_encode(c, 70, n_max=10, i_il=False, i_bil=True)
    r = P.polar_decode(_awgn_llr(e, 3.0, rng), 43, n_max=10, i_il=False, i_bil=True, n_crc=11,
                       check=lambda cand: gf2.crc_ok(cand, 32, CRC11_POLY, 11))
    assert r.ok.all() and np.array_equal(r.bits, u)


def test_not_implemented_and_errors():
    with pytest.raises(NotImplementedError):
        P.polar_info_positions(20, 100, 128, n_pc=3)
    with pytest.raises(NotImplementedError):
        P.polar_code(20, 100, n_max=10, i_il=False)
    with pytest.raises(ValueError):
        P.decode_pbch(np.zeros((2, 100), dtype=np.float32))
    with pytest.raises(ValueError):
        P.crc_interleaver_pattern(165)


# ============================================================================================ GPU
@pytest.mark.gpu
def test_gpu_encoder_matches_numpy(cp):
    rng = np.random.default_rng(20)
    a = rng.integers(0, 2, (64, 32), dtype=np.uint8)
    assert np.array_equal(cp.asnumpy(P.encode_pbch(cp.asarray(a))), P.encode_pbch(a))
    c = rng.integers(0, 2, (8, 64), dtype=np.uint8)
    for E in (108, 216, 300):
        assert np.array_equal(cp.asnumpy(P.polar_encode(cp.asarray(c), E)), P.polar_encode(c, E))
    u = rng.integers(0, 2, (8, 512), dtype=np.uint8)
    assert np.array_equal(cp.asnumpy(P.polar_transform(cp.asarray(u))), P.polar_transform(u))
    x = rng.normal(size=(4, 864)).astype(np.float32)
    assert np.array_equal(cp.asnumpy(P.rate_recover(cp.asarray(x), 56, 512)), P.rate_recover(x, 56, 512))
    k, E, uh, ch = _SIONNA_REF[6]
    u1 = _unhex(uh, k)[None, :]
    c1 = np.concatenate([u1, gf2.crc_batch(u1, CRC11_POLY, 11)], axis=-1)
    e1 = P.polar_encode(cp.asarray(c1), E, n_max=10, i_il=False, i_bil=True)
    assert np.array_equal(cp.asnumpy(e1)[0], _unhex("".join(ch), E))


@pytest.mark.gpu
def test_gpu_decoder_matches_numpy(cp):
    rng = np.random.default_rng(21)
    a = rng.integers(0, 2, (128, 32), dtype=np.uint8)
    llr = _awgn_llr(P.encode_pbch(a), -8.0, rng)
    rn = P.decode_pbch(llr)
    rg = P.decode_pbch(cp.asarray(llr))
    assert rn.ok.all()
    assert np.array_equal(cp.asnumpy(rg.bits), rn.bits) and np.array_equal(cp.asnumpy(rg.ok), rn.ok)
    np.testing.assert_allclose(cp.asnumpy(rg.metric), rn.metric, rtol=1e-4, atol=1e-3)
    r1n = P.decode_pbch(llr, L=1)
    r1g = P.decode_pbch(cp.asarray(llr), L=1)
    assert np.array_equal(cp.asnumpy(r1g.bits), r1n.bits) and np.array_equal(cp.asnumpy(r1g.ok), r1n.ok)
    noise = rng.normal(0.0, 4.0, (64, 864)).astype(np.float32)
    assert not bool(P.decode_pbch(cp.asarray(noise)).ok.any())


@pytest.mark.gpu
def test_gpu_decoder_short_codes(cp):
    rng = np.random.default_rng(22)
    a = rng.integers(0, 2, (32, 40), dtype=np.uint8)
    for E in (108, 216):
        llr = _awgn_llr(P.polar_encode(P.crc24c_attach(a), E), 1.0, rng)
        rn = P.polar_decode(llr, 64)
        rg = P.polar_decode(cp.asarray(llr), 64)
        assert rn.ok.all() and np.array_equal(cp.asnumpy(rg.bits), rn.bits)
        assert np.array_equal(cp.asnumpy(rg.ok), rn.ok)
