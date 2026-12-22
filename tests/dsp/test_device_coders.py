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
