"""Phase 8S, item 4: the shared coders the family packages need on the device.

    gf2.crc_ragged / crc_ok_ragged   one matrix product for packets of different lengths (the CRCs checked in Python
                                     per packet today: BLE, BR/EDR, Wi-Fi FCS, 802.15.4), no read back
    viterbi_batch.viterbi_tailbiting the LTE BCH / HD Radio PIDS tail-biting decode for a batch, against ConvCode
    rs_batch.RsBatch                 against rs.ReedSolomon on UAT's three codes (the audit's parity test)
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.fec import gf2
from nacw.core.fec.viterbi import ConvCode
from nacw.core.fec.viterbi_batch import viterbi_tailbiting

BACKENDS = ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)]
CRCS = {"ccitt_false": (0x1021, 16, 0xFFFF, 0, False, False), "kermit": (0x1021, 16, 0, 0, True, True),
        "modes": (0x1FFF409, 24, 0, 0, False, False), "ble": (0x65B, 24, 0x555555, 0, False, False),
        "crc32": (0x04C11DB7, 32, 0xFFFFFFFF, 0xFFFFFFFF, True, True)}


def _xp(backend):
    if backend == "cupy":
        import cupy
        return cupy
    return np


def _h(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


@pytest.fixture(scope="module")
def cupti():
    from tools.audit_gpu_stages import Cupti
    c = Cupti()
    if not c.ok:
        pytest.skip(f"CUPTI unavailable: {c.error}")
    yield c
    c.close()


# ------------------------------------------------------------------------------------------------ ragged CRC
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(CRCS))
def test_crc_ragged_equals_crc_batch_per_packet(backend, name):
    poly, w, init, xo, ri, ro = CRCS[name]
    rng = np.random.default_rng(40)
    L = 400
    bits = rng.integers(0, 2, (60, L)).astype(np.uint8)
    n = rng.integers(1, L // 8 + 1, 60) * 8 if ri else rng.integers(1, L + 1, 60)
    ref = np.stack([gf2.crc_batch(bits[p, :n[p]][None], poly, w, init, xo, ri, ro)[0] for p in range(60)])
    xp = _xp(backend)
    got = gf2.crc_ragged(xp.asarray(bits), xp.asarray(n), poly, w, init, xo, ri, ro)
    assert np.array_equal(_h(got), ref)
    if not ri:                                       # the catalogue check value, as one row among others
        chk = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
        row = np.zeros((2, 128), np.uint8)
        row[0, :72] = chk
        r = gf2.bits_to_uint(gf2.crc_ragged(xp.asarray(row), xp.asarray([72, 0]), poly, w, init, xo, ri, ro))
        assert int(_h(r)[0]) == int(_h(gf2.crc_value(xp.asarray(chk[None]), poly, w, init, xo, ri, ro))[0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_crc_ok_ragged(backend):
    poly, w, init, xo, ri, ro = CRCS["ble"]
    rng = np.random.default_rng(41)
    P, L = 40, 300
    n = rng.integers(8, L - w, P)
    bits = rng.integers(0, 2, (P, L)).astype(np.uint8)
    reg = gf2.crc_ragged(bits, n, poly, w, init, xo, ri, ro)
    for p in range(P):
        bits[p, n[p]: n[p] + w] = reg[p]
    flip = np.arange(P) % 3 == 0
    bits[flip, 0] ^= 1
    xp = _xp(backend)
    ok = _h(gf2.crc_ok_ragged(xp.asarray(bits), xp.asarray(n), poly, w, init, xo, ri, ro))
    assert np.array_equal(ok, ~flip)


@pytest.mark.gpu
def test_crc_ragged_device_reads_nothing(cupti):
    import cupy as cp
    bits = cp.asarray(np.random.default_rng(42).integers(0, 2, (64, 512)).astype(np.uint8))
    n = cp.asarray(np.random.default_rng(43).integers(1, 64, 64) * 8)
    gf2.crc_ragged(bits, n, *CRCS["crc32"])
    cp.cuda.Device().synchronize()
    cupti.start()
    gf2.crc_ragged(bits, n, *CRCS["crc32"])
    cp.cuda.Device().synchronize()
    c = cupti.stop()["counts"]
    assert c.get("d2h", 0) == 0 and c.get("h2d", 0) == 0


# ------------------------------------------------------------------------------------------------ tail-biting Viterbi
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("snr_db", [4.0, 0.0, -2.0])
def test_viterbi_tailbiting_equals_convcode(backend, snr_db):
    """LTE BCH words (40 bits, K = 7, rate 1/3): the batched decode equals ConvCode's, bits and metric, down to -2 dB
    Es/N0 per coded bit (where ConvCode itself gets about 38 % of the words wrong). Measured in phase 8S on 2000 words
    per SNR: 0 differing words at 6, 2, 0 and -2 dB; at -4 dB 2 of 2000 differ (float32 against float64 path metrics
    at a near-tie; ConvCode decoded 1773 of the 2000 wrongly there)."""
    cc = ConvCode(7, (0o133, 0o171, 0o165))
    rng = np.random.default_rng(44 + int(snr_db))
    msgs = rng.integers(0, 2, (300, 40)).astype(np.uint8)
    sig = 2.0 * np.stack([cc.encode(m, tail_biting=True) for m in msgs]).astype(np.float64) - 1.0
    soft = (sig + rng.standard_normal(sig.shape) * 10 ** (-snr_db / 20)).astype(np.float32).astype(np.float64)
    ref = [cc.decode(s, tail_biting=True) for s in soft]
    xp = _xp(backend)
    bits, metric = viterbi_tailbiting(xp.asarray(-soft))
    assert np.array_equal(_h(bits), np.stack([r[0] for r in ref]))
    np.testing.assert_allclose(_h(metric), [r[1] for r in ref], atol=1e-5)


# ------------------------------------------------------------------------------------------------ RS
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("code", ["basic", "long", "uplink"])
def test_rs_batch_matches_reed_solomon_on_uat_codes(backend, code):
    """RsBatch (errors-only, batched) gives rs.ReedSolomon's decode on UAT's codes (GF(256) 0x187, fcr 120): the
    corrected word and error count, or failure, for 0 .. t + 3 symbol errors."""
    from nacw.core.fec import uat_fec as U
    from nacw.core.fec.rs_batch import RsBatch
    rs, n, k = {"basic": (U.RS_BASIC, 30, 18), "long": (U.RS_LONG, 48, 34), "uplink": (U.RS_UPLINK, 92, 72)}[code]
    t = (n - k) // 2
    rng = np.random.default_rng(45)
    words, ref = [], []
    for trial in range(120):
        cw = np.array(rs.encode(rng.integers(0, 256, k)), dtype=np.int64)
        e = trial % (t + 4)
        pos = rng.choice(n, e, replace=False)
        cw[pos] ^= rng.integers(1, 256, e)
        words.append(cw)
        ref.append(rs.decode(list(cw)))
    xp = _xp(backend)
    out, ne = RsBatch(prim_poly=U.UAT_GF_POLY, fcr=U.UAT_FCR, nroots=n - k).decode(xp.asarray(np.array(words, np.uint8)))
    out, ne = _h(out), _h(ne)
    assert any(r[0] is None for r in ref) and any(r[1] > 0 for r in ref)
    for i, (cw_ref, e_ref) in enumerate(ref):
        if cw_ref is None:
            assert ne[i] == -1, i
        else:
            assert ne[i] == e_ref and np.array_equal(out[i], np.array(cw_ref, dtype=np.uint8)), i
