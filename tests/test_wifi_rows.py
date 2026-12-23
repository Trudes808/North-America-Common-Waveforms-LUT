"""Phase 8F4: the pieces the Wi-Fi family's batched stages are built from (nacw.core.wifi.rows, the packed PSDU decode).

    host_many       many device arrays to the host in one transfer, bit for bit, any dtype and shape (strided too)
    CutCache        the per-cut front-end cache forgets a source that is gone
    _pack_psdus     octets, FCS and constant guard on the device equal _bytes_lsb / mac.fcs_ok / _constant
    decode_many     the PSDUs of several front ends decoded together equal each front end's decode()
"""
from __future__ import annotations

import gc

import numpy as np
import pytest

from nacw.core.backend import gpu_available

XPS = [pytest.param("numpy", id="numpy"), pytest.param("cupy", id="cupy", marks=pytest.mark.gpu)]


def _xp(name):
    if name == "cupy":
        if not gpu_available():
            pytest.skip("no GPU")
        import cupy
        return cupy
    return np


@pytest.mark.parametrize("backend", XPS)
def test_host_many_is_bit_exact(backend):
    from nacw.core.wifi.rows import host_many
    xp = _xp(backend)
    M = xp.arange(4000, dtype=xp.int32).reshape(100, 40)
    arrays = [M[:, 3], M[::2, 5], xp.asarray([True, False, True]), xp.asarray([1.5, np.nan, -0.0]),
              xp.asarray([1 + 2j, 3 - 1j], dtype=xp.complex64), xp.zeros((2, 3), dtype=xp.int8) - 3,
              xp.zeros(0, dtype=xp.float32), xp.asarray(7, dtype=xp.uint8), M[:4, :2]]
    got = host_many(arrays)
    for a, h in zip(arrays, got):
        ref = a.get() if hasattr(a, "get") else np.asarray(a)
        assert isinstance(h, np.ndarray) and h.dtype == ref.dtype and h.shape == ref.shape
        assert np.array_equal(h, ref, equal_nan=True)
    assert host_many([]) == []


def test_cut_cache_forgets_a_source_that_is_gone():
    from nacw.core.wifi.rows import CutCache

    class Src:
        pass
    c = CutCache(4)
    a, b = Src(), Src()
    c.put(a, ("k",), 1)
    assert c.get(a, ("k",)) == 1 and len(c) == 1
    del a
    gc.collect()
    c.put(b, ("k",), 2)
    assert len(c) == 1 and c.get(b, ("k",)) == 2


@pytest.mark.parametrize("backend", XPS)
def test_packed_psdus_equal_the_host_octets_and_fcs(backend):
    """_pack_psdus over descrambled bits (SERVICE first, LSB first per octet): octets as _bytes_lsb, FCS as mac.fcs_ok,
    the constant guard as _constant, for frames with a valid FCS, a corrupted one and constant octet strings."""
    from nacw.core.wifi import mac, psdu
    xp = _xp(backend)
    rng = np.random.default_rng(3)
    frames = []
    for n in (14, 61, 300, 1500):
        body = rng.integers(0, 256, n - 4, dtype=np.uint8).tobytes()
        frames.append(body + mac.crc32_ieee(body).to_bytes(4, "little"))
    bad = bytearray(frames[1])
    bad[7] ^= 0x10
    frames += [bytes(bad), b"\x00" * 20, b"\xff" * 33]
    T = 16 + 8 * max(len(f) for f in frames) + 40
    desc = np.zeros((len(frames), T), dtype=np.uint8)
    desc[:, :16] = rng.integers(0, 2, (len(frames), 16))                     # SERVICE (not part of the PSDU)
    for i, f in enumerate(frames):
        desc[i, 16: 16 + 8 * len(f)] = np.unpackbits(np.frombuffer(f, np.uint8), bitorder="little")
        desc[i, 16 + 8 * len(f):] = rng.integers(0, 2, T - 16 - 8 * len(f))     # tail / pad bits after the PSDU
    lengths = np.array([len(f) for f in frames])
    out, evm, (fcs, const) = psdu._pack_psdus(xp.asarray(desc), lengths, xp.zeros(len(frames), xp.float32), check=True)
    for i, f in enumerate(frames):
        assert out[i] == psdu._bytes_lsb(desc[i, 16: 16 + 8 * len(f)]) == f
        assert bool(fcs[i]) == mac.fcs_ok(f)
        assert bool(const[i]) == psdu._constant(f)
    assert list(fcs[:4]) == [True] * 4 and not fcs[4]


@pytest.mark.parametrize("backend", XPS)
def test_decode_many_equals_decode_per_front_end(backend):
    """psdu.decode_many over three front ends (one PSDU rate mix each) equals psdu.decode on each alone: the same
    PSDUs, octets, FCS results and tries."""
    from nacw.core.wifi import detect, ppdu, psdu, tx
    xp = _xp(backend)
    fes = []
    for seed, rates in ((5, (6, 24)), (6, (12, 6, 54)), (7, (24,))):
        rng = np.random.default_rng(seed)
        pp = [tx.nonht_ppdu(tx.data_frame("02:11:22:33:44:55", "0a:00:00:00:00:01", int(rng.integers(30, 400)), rng), r,
                            int(rng.integers(1, 128))) for r in rates]
        x, _ = tx.scene(pp, rng)
        x = (x + 0.02 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
        fes.append(ppdu.front_end(xp.asarray(x), 20e6))
    items = [(fe, np.nonzero(fe.host("fmt") == detect.NON_HT)[0]) for fe in fes]
    together = psdu.decode_many(items)
    for (fe, idx), got in zip(items, together):
        alone = psdu.decode(fe, idx)
        assert len(got) == len(alone) > 0
        for r, a in zip(got, alone):
            assert (r.index, r.kind, r.rate, r.psdu_len, r.psdu, r.fcs_ok, r.mpdus, r.n_fcs_tried, r.t_s) == \
                   (a.index, a.kind, a.rate, a.psdu_len, a.psdu, a.fcs_ok, a.mpdus, a.n_fcs_tried, a.t_s)
        assert any(r.fcs_ok for r in got)


@pytest.mark.gpu
def test_stf_candidates_on_the_device_are_the_hosts_and_do_not_depend_on_the_batch():
    """Phase 13S: the device's own form of the L-STF search finds the same plateaus in rows of several blocks, with stretches of zeros after strong
    frames (nothing may be left of a sum there), and gives a row the same values alone and among others."""
    if not gpu_available():
        pytest.skip("no GPU")
    import cupy as cp

    from nacw.core.wifi import ppdu, tx
    rng = np.random.default_rng(13)
    N = 700_000
    X = np.zeros((3, N), dtype=np.complex64)
    for r, snr in enumerate((30.0, 8.0, 15.0)):
        for s in range(3000 + 777 * r, N - 60_000, 61_003):
            f = tx.nonht_ppdu(bytes(rng.integers(0, 256, 300, dtype=np.uint8)), 6, 9)
            X[r, s: s + len(f)] += (1000 * f).astype(np.complex64)
        p = np.mean(np.abs(X[r][X[r] != 0]) ** 2)
        X[r] += (np.sqrt(p / 10 ** (snr / 10) / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))).astype(np.complex64)
        for s in range(20_000, N, 150_000):                                     # dropped samples
            X[r, s: s + 9000] = 0
    host = ppdu.stf_candidates(X, block=1 << 18, per_row=True)
    dev = [cp.asnumpy(v) if hasattr(v, "get") else v for v in ppdu.stf_candidates(cp.asarray(X), block=1 << 18, per_row=True)]
    assert len(host[0]) >= 20 and host[5] == dev[5]
    for k in (0, 1, 6):
        assert np.array_equal(host[k], dev[k])
    np.testing.assert_allclose(dev[2], host[2], atol=1e-3)                      # Hz
    np.testing.assert_allclose(dev[3], host[3], atol=1e-6)
    np.testing.assert_allclose(dev[4], host[4], atol=1e-6)
    for r in range(3):
        alone = [cp.asnumpy(v) for v in ppdu.stf_candidates(cp.asarray(X[r: r + 1]), block=1 << 18, per_row=True)[1:5]]
        for a, k in zip(alone, (1, 2, 3, 4)):
            assert np.array_equal(a, dev[k][dev[0] == r])
