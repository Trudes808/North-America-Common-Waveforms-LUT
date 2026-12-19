"""GF(2) frame checks (nacw/core/fec/gf2.py) against bit-serial references, standard check values, independent
byte-oriented implementations (zlib, binascii) and the frozen legacy remainders; CuPy against NumPy."""
from __future__ import annotations

import binascii
import zlib

import numpy as np
import pytest

from _helpers import js, ref
from nacw.core.fec import gf2

CHECK = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))

# name: (poly, width, init, xorout, refin, refout)
CRCS = {
    "ccitt_false": (0x1021, 16, 0xFFFF, 0, False, False),
    "kermit": (0x1021, 16, 0, 0, True, True),
    "modes": (0x1FFF409, 24, 0, 0, False, False),
    "ble": (0x65B, 24, 0x555555, 0, False, False),
    "crc32": (0x04C11DB7, 32, 0xFFFFFFFF, 0xFFFFFFFF, True, True),
}


# ------------------------------------------------------------------------------------ independent references
def crc_serial(bits, poly, width, init=0, xorout=0, refin=False, refout=False) -> int:
    """Bit-serial CRC register (the catalogue model), one bit at a time."""
    bits = [int(b) for b in bits]
    if refin:
        bits = [b for i in range(0, len(bits), 8) for b in bits[i: i + 8][::-1]]
    mask = (1 << width) - 1
    r = init & mask
    for b in bits:
        fb = ((r >> (width - 1)) & 1) ^ b
        r = (r << 1) & mask
        if fb:
            r ^= poly & mask
    if refout:
        r = int(f"{r:0{width}b}"[::-1], 2)
    return r ^ (xorout & mask)


def poly_rem_serial(bits, gen, degree) -> int:
    r = 0
    top = 1 << degree
    for b in bits:
        r = (r << 1) | int(b)
        if r & top:
            r ^= gen
    return r


def kermit_bytes(data: bytes) -> int:
    crc = 0
    for by in data:
        crc ^= by
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc & 0xFFFF


def ints(a) -> list[int]:
    return [int(v) for v in np.asarray(a).ravel()]


# ------------------------------------------------------------------------------------ CRC
@pytest.mark.parametrize("name,expect", [("ccitt_false", 0x29B1), ("kermit", 0x2189), ("crc32", 0xCBF43926)])
def test_check_values(name, expect):
    poly, w, init, xo, ri, ro = CRCS[name]
    assert int(gf2.crc_value(CHECK, poly, w, init, xo, ri, ro)) == expect


def test_ble_catalogue_check_value():
    # CRC-24/BLE in the catalogue is the reflected form of the air-order LFSR: same register, bytes consumed LSB first
    assert int(gf2.crc_value(CHECK, 0x65B, 24, 0x555555, 0, True, True)) == 0xC25A56


@pytest.mark.parametrize("name", list(CRCS))
def test_crc_equals_bit_serial(name):
    poly, w, init, xo, ri, ro = CRCS[name]
    rng = np.random.default_rng(sum(map(ord, name)))
    lengths = [8, 24, 56, 112, 200, 1000] + ([] if ri else [1, 13, 61, 203])
    for n in lengths:
        m = rng.integers(0, 2, (9, n)).astype(np.uint8)
        got = ints(gf2.crc_value(m, poly, w, init, xo, ri, ro))
        want = [crc_serial(row, poly, w, init, xo, ri, ro) for row in m]
        assert got == want, (name, n)


def test_crc_equals_independent_byte_implementations():
    rng = np.random.default_rng(5)
    for nbytes in (1, 2, 7, 14, 33, 100):
        data = [bytes(rng.integers(0, 256, nbytes).astype(np.uint8)) for _ in range(6)]
        bits = np.stack([np.unpackbits(np.frombuffer(d, dtype=np.uint8)) for d in data])
        assert ints(gf2.crc_value(bits, *CRCS["crc32"])) == [zlib.crc32(d) for d in data]
        assert ints(gf2.crc_value(bits, *CRCS["ccitt_false"])) == [binascii.crc_hqx(d, 0xFFFF) for d in data]
        assert ints(gf2.crc_value(bits, *CRCS["kermit"])) == [kermit_bytes(d) for d in data]


def test_crc_matrix_is_affine_map():
    poly, w, init, xo, ri, ro = CRCS["crc32"]
    M, c = gf2.crc_check_matrix(poly, w, 64, init, xo, ri, ro)
    assert M.shape == (64, 32) and c.shape == (32,) and M.dtype == np.uint8
    m = np.random.default_rng(1).integers(0, 2, 64).astype(np.uint8)
    reg = (m.astype(np.int64) @ M.astype(np.int64) + c) % 2
    assert int(gf2.bits_to_uint(reg.astype(np.uint8))) == crc_serial(m, poly, w, init, xo, ri, ro)
    assert int(gf2.bits_to_uint(c)) == crc_serial(np.zeros(64), poly, w, init, xo, ri, ro)


def test_refin_needs_whole_bytes():
    with pytest.raises(ValueError):
        gf2.crc_batch(np.zeros((2, 13), np.uint8), *CRCS["kermit"])


def test_frozen_legacy_crcs():
    r = ref("decode")
    msgs = [np.array(m, dtype=np.uint8) for m in js(r["crc_msgs"])]
    for i, m in enumerate(msgs):
        assert int(gf2.bits_to_uint(gf2.poly_remainder_batch(m, 0x1FFF409, 24))) == int(r["crc_modes"][i])
        assert int(gf2.crc_value(m, 0x1021, 16, 0xFFFF)) == int(r["crc_ccitt_msb"][i])
        assert int(gf2.crc_value(m, 0x65B, 24, 0x555555)) == int(r["crc_ble"][i])
        # BCH syndromes of the (left zero-padded) codeword candidates
        for gen, n, k, key, reps in ((0xCD930BDD3B2B, 63, 16, "rem_p25", 2), (0x769, 31, 21, "rem_pocsag", 3)):
            cw = np.concatenate([m] * reps)[:n]
            cw = np.concatenate([np.zeros(n - len(cw), np.uint8), cw])
            H = gf2.bch_syndrome_matrix(gen, n, k)
            assert int(gf2.bits_to_uint(gf2.syndromes(cw, H))) == int(r[key][i]), (key, i)


def test_modes_crc_is_remainder_of_augmented_message():
    rng = np.random.default_rng(7)
    m = rng.integers(0, 2, (32, 88)).astype(np.uint8)
    crc = gf2.crc_batch(m, 0x1FFF409, 24)
    aug = np.concatenate([m, np.zeros((32, 24), np.uint8)], axis=1)
    assert np.array_equal(crc, gf2.poly_remainder_batch(aug, 0x1FFF409, 24))
    frames = np.concatenate([m, crc], axis=1)                        # a DF17 frame: 88 bits + 24 parity
    assert not gf2.poly_remainder_batch(frames, 0x1FFF409, 24).any()
    assert gf2.crc_ok(frames, 88, 0x1FFF409, 24).all()
    bad = frames.copy()
    bad[np.arange(32), rng.integers(0, 112, 32)] ^= 1
    assert not gf2.crc_ok(bad, 88, 0x1FFF409, 24).any()
    assert ints(gf2.bits_to_uint(gf2.poly_remainder_batch(bad, 0x1FFF409, 24))) == \
        [poly_rem_serial(b, 0x1FFF409, 24) for b in bad]


@pytest.mark.parametrize("name", list(CRCS))
def test_crc_ok(name):
    poly, w, init, xo, ri, ro = CRCS[name]
    rng = np.random.default_rng(11)
    m = rng.integers(0, 2, (50, 96)).astype(np.uint8)
    frames = np.concatenate([m, gf2.crc_batch(m, poly, w, init, xo, ri, ro)], axis=1)
    assert gf2.crc_ok(frames, 96, poly, w, init, xo, ri, ro).all()
    frames[np.arange(50), rng.integers(0, 96 + w, 50)] ^= 1
    assert not gf2.crc_ok(frames, 96, poly, w, init, xo, ri, ro).any()


def test_batch_equals_single_rows_and_leading_axes():
    poly, w, init, xo, ri, ro = CRCS["ble"]
    m = np.random.default_rng(3).integers(0, 2, (3, 4, 120)).astype(np.uint8)
    got = gf2.crc_batch(m, poly, w, init, xo, ri, ro)
    assert got.shape == (3, 4, 24)
    for i in range(3):
        for j in range(4):
            assert np.array_equal(got[i, j], gf2.crc_batch(m[i, j], poly, w, init, xo, ri, ro))


def test_chunking_does_not_change_results():
    poly, w, init, xo, ri, ro = CRCS["crc32"]
    m = np.random.default_rng(4).integers(0, 2, (257, 64)).astype(np.uint8)
    a = gf2.crc_batch(m, poly, w, init, xo, ri, ro)
    b = gf2.crc_batch(m, poly, w, init, xo, ri, ro, max_bytes=64 * 4 * 10)      # 10 rows per chunk
    assert np.array_equal(a, b)
    H = gf2.bch_syndrome_matrix(0x769, 31, 21)
    cw = np.random.default_rng(5).integers(0, 2, (257, 31)).astype(np.uint8)
    assert np.array_equal(gf2.syndromes(cw, H), gf2.syndromes(cw, H, max_bytes=31 * 4 * 7))


def test_empty_batch():
    out = gf2.crc_batch(np.zeros((0, 40), np.uint8), *CRCS["modes"])
    assert out.shape == (0, 24)


# ------------------------------------------------------------------------------------ cyclic codes
@pytest.mark.parametrize("gen,n,k", [(0x769, 31, 21), (0xCD930BDD3B2B, 63, 16), (0b1011, 7, 4)])
def test_bch_codewords_have_zero_syndrome(gen, n, k):
    rng = np.random.default_rng(n)
    info = rng.integers(0, 2, (40, k)).astype(np.uint8)
    par = gf2.poly_remainder_batch(np.concatenate([info, np.zeros((40, n - k), np.uint8)], axis=1), gen, n - k)
    cw = np.concatenate([info, par], axis=1)                                    # systematic codewords
    H = gf2.bch_syndrome_matrix(gen, n, k)
    assert H.shape == (n - k, n)
    assert not gf2.syndromes(cw, H).any()
    # every single-bit error gives a distinct non-zero syndrome (the codes correct at least one error)
    E = np.eye(n, dtype=np.uint8)
    s = gf2.bits_to_uint(gf2.syndromes(E, H))
    assert (s != 0).all() and len(np.unique(s)) == n
    # and the syndrome equals the bit-serial remainder for arbitrary words
    words = rng.integers(0, 2, (20, n)).astype(np.uint8)
    assert ints(gf2.bits_to_uint(gf2.syndromes(words, H))) == [poly_rem_serial(wd, gen, n - k) for wd in words]


def test_bch_rejects_wrong_degree():
    with pytest.raises(ValueError):
        gf2.bch_syndrome_matrix(0x769, 31, 20)


# ------------------------------------------------------------------------------------ packed bits
@pytest.mark.parametrize("n", [1, 8, 13, 64, 203])
def test_pack_unpack_round_trip(n):
    b = np.random.default_rng(n).integers(0, 2, (3, 5, n)).astype(np.uint8)
    pm = gf2.pack_bits(b, "msb")
    pl = gf2.pack_bits(b, "lsb")
    assert pm.shape == (3, 5, (n + 7) // 8) and pm.dtype == np.uint8
    assert np.array_equal(pm, np.packbits(b, axis=-1))
    assert np.array_equal(pl, np.packbits(b, axis=-1, bitorder="little"))
    assert np.array_equal(gf2.unpack_bits(pm, n, "msb"), b)
    assert np.array_equal(gf2.unpack_bits(pl, n, "lsb"), b)


@pytest.mark.parametrize("w", [1, 10, 24, 47, 64])
def test_uint_round_trip(w):
    rng = np.random.default_rng(w)
    v = rng.integers(0, 2**63, 50, dtype=np.uint64) & np.uint64((1 << w) - 1 if w < 64 else 2**64 - 1)
    if w == 64:
        v |= np.uint64(1) << np.uint64(63)
    for order in ("msb", "lsb"):
        b = gf2.uint_to_bits(v, w, order)
        assert b.shape == (50, w)
        assert np.array_equal(gf2.bits_to_uint(b, order), v)
    assert gf2.bits_to_uint(gf2.uint_to_bits(0x8E89BED6, 32)) == 0x8E89BED6
    assert gf2.uint_to_bits(0b1011, 4).tolist() == [1, 0, 1, 1]
    assert gf2.uint_to_bits(0b1011, 4, "lsb").tolist() == [1, 1, 0, 1]


# ------------------------------------------------------------------------------------ CuPy == NumPy
@pytest.mark.gpu
@pytest.mark.parametrize("name", list(CRCS))
def test_gpu_crc_equals_numpy(cp, name):
    poly, w, init, xo, ri, ro = CRCS[name]
    m = np.random.default_rng(21).integers(0, 2, (2, 300, 112)).astype(np.uint8)
    want = gf2.crc_batch(m, poly, w, init, xo, ri, ro)
    got = gf2.crc_batch(cp.asarray(m), poly, w, init, xo, ri, ro)
    assert isinstance(got, cp.ndarray) and got.dtype == cp.uint8
    assert np.array_equal(cp.asnumpy(got), want)
    assert np.array_equal(cp.asnumpy(gf2.crc_value(cp.asarray(m), poly, w, init, xo, ri, ro)),
                          gf2.crc_value(m, poly, w, init, xo, ri, ro))
    frames = np.concatenate([m, want], axis=-1)
    frames[0, :50, 3] ^= 1
    assert np.array_equal(cp.asnumpy(gf2.crc_ok(cp.asarray(frames), 112, poly, w, init, xo, ri, ro)),
                          gf2.crc_ok(frames, 112, poly, w, init, xo, ri, ro))
    M, c = gf2.crc_check_matrix(poly, w, 112, init, xo, ri, ro, xp=cp)
    assert isinstance(M, cp.ndarray) and np.array_equal(cp.asnumpy(M), gf2.crc_check_matrix(poly, w, 112, init, xo, ri, ro)[0])


@pytest.mark.gpu
def test_gpu_tf32_guard_still_exact(cp, monkeypatch):
    monkeypatch.setenv("CUPY_TF32", "1")
    poly, w, init, xo, ri, ro = CRCS["crc32"]
    m = np.random.default_rng(22).integers(0, 2, (100, 4096)).astype(np.uint8)
    got = cp.asnumpy(gf2.crc_value(cp.asarray(m), poly, w, init, xo, ri, ro))
    assert ints(got) == [crc_serial(row, poly, w, init, xo, ri, ro) for row in m[:5]] + ints(gf2.crc_value(m[5:], poly, w, init, xo, ri, ro))


@pytest.mark.gpu
def test_gpu_syndromes_and_bits_equal_numpy(cp):
    rng = np.random.default_rng(23)
    words = rng.integers(0, 2, (500, 63)).astype(np.uint8)
    H = gf2.bch_syndrome_matrix(0xCD930BDD3B2B, 63, 16)
    Hc = gf2.bch_syndrome_matrix(0xCD930BDD3B2B, 63, 16, xp=cp)
    s_np = gf2.syndromes(words, H)
    assert np.array_equal(cp.asnumpy(gf2.syndromes(cp.asarray(words), Hc)), s_np)
    assert np.array_equal(cp.asnumpy(gf2.syndromes(cp.asarray(words), H)), s_np)       # host H is moved over
    assert np.array_equal(cp.asnumpy(gf2.poly_remainder_batch(cp.asarray(words), 0x1FFF409, 24)),
                          gf2.poly_remainder_batch(words, 0x1FFF409, 24))
    b = rng.integers(0, 2, (7, 203)).astype(np.uint8)
    for order in ("msb", "lsb"):
        p = gf2.pack_bits(cp.asarray(b), order)
        assert np.array_equal(cp.asnumpy(p), gf2.pack_bits(b, order))
        assert np.array_equal(cp.asnumpy(gf2.unpack_bits(p, 203, order)), b)
        v = gf2.bits_to_uint(cp.asarray(b[:, :64]), order)
        assert np.array_equal(cp.asnumpy(v), gf2.bits_to_uint(b[:, :64], order))
        assert np.array_equal(cp.asnumpy(gf2.uint_to_bits(v, 64, order)), b[:, :64])
    assert isinstance(gf2.uint_to_bits(5, 8, xp=cp), cp.ndarray)
