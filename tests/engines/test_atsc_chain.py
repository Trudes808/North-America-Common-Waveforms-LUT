"""ATSC 1.0 receive chain engines: batched RS(207,187), the 12-way trellis decoder, the byte de-interleaver, the
de-randomiser and the block equaliser (nacw/core/fec/rs_batch.py, nacw/core/fec/atsc.py, nacw/core/dsp/vsb_eq.py).

The transmit side used as the reference is the test transmitter nacw/synth/waveforms/atsc_tv.py, written from GNU Radio
gr-dtv's transmit blocks (FIFO interleaver, encode_helper with the 8-state tables), not from the receiver's index maps.
The real-capture check that the whole chain matches what stations send is in tests/test_wf_atsc_tv.py (`data`)."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.backend import free_pools
from nacw.core.dsp import vsb_eq
from nacw.core.fec import atsc as A
from nacw.core.fec.rs import ReedSolomon
from nacw.core.fec.rs_batch import RsBatch
from nacw.synth.waveforms import atsc_tv as tx


def _rs_words(rng, n, errs):
    rs = ReedSolomon(8, 0x11D, 0, 1, 20)
    W, T = [], []
    for i in range(n):
        cw = np.array(rs.encode(rng.integers(0, 256, 187)), dtype=np.uint8)
        w = cw.copy()
        e = errs[i % len(errs)]
        pos = rng.choice(207, e, replace=False)
        w[pos] ^= rng.integers(1, 256, e).astype(np.uint8)
        W.append(w)
        T.append(cw)
    return np.array(W), np.array(T)


def test_rs_batch_equals_reference_decoder():
    rng = np.random.default_rng(3)
    errs = list(range(13))
    W, T = _rs_words(rng, 130, errs)
    fixed, nerr = RsBatch().decode(W)
    rs = ReedSolomon(8, 0x11D, 0, 1, 20)
    for i in range(len(W)):
        ref, n = rs.decode(W[i])
        assert int(nerr[i]) == n, (i, errs[i % 13], nerr[i], n)
        if n >= 0:
            assert (fixed[i] == np.array(ref)).all()
        if errs[i % 13] <= 10:
            assert int(nerr[i]) == errs[i % 13] and (fixed[i] == T[i]).all()


def test_rs_batch_parity_equals_synth_encoder():
    rng = np.random.default_rng(4)
    msgs = rng.integers(0, 256, (20, 187)).astype(np.uint8)
    rs = ReedSolomon(8, 0x11D, 0, 1, 20)
    par = tx.rs_parity(msgs)
    for m, p in zip(msgs, par):
        assert list(p) == rs.encode(m)[187:]
    cw = np.concatenate([msgs, par], axis=1)
    assert not RsBatch().syndromes(cw).any()


def test_trellis_explicit_form_equals_gr_tables():
    """Z2 = X2 ^ P, P' = Z2; Z1 = X1; Z0 = D0; D0' = X1 ^ D1; D1' = D0 (state = 4 P + 2 D1 + D0) is gr-dtv's table."""
    for st in range(8):
        P, D1, D0 = st >> 2, (st >> 1) & 1, st & 1
        for u in range(4):
            X2, X1 = u >> 1, u & 1
            Z2 = X2 ^ P
            nxt = 4 * Z2 + 2 * D0 + (X1 ^ D1)
            out = 4 * Z2 + 2 * X1 + D0
            assert A.GR_NEXT_STATE[(st << 2) + u] == nxt and A.GR_OUT_SYMBOL[(st << 2) + u] == out


def test_trellis_map_equals_synth_encode_helper():
    enc, byt, sh = A.trellis_map()
    e2, b2, s2 = tx._encode_helper_order()
    assert (enc == e2).all() and (byt == b2).all() and (sh == s2).all()
    pos = A.byte_positions()
    assert sorted(pos.reshape(-1).tolist()) == list(range(12 * 828))


@pytest.mark.parametrize("d0", [0, 5, -7, 300])
def test_trellis_decode_round_trip(d0):
    rng = np.random.default_rng(10 + d0)
    G = 4
    g0 = int(np.floor(d0 / 12))
    groups = rng.integers(0, 256, (G, 12 * 207)).astype(np.uint8)
    st = np.zeros(12, dtype=np.int64)
    sym = tx.trellis_encode(groups, st).reshape(G * 12, 828)
    lev = (2.0 * sym - 7.0 + 0.6 * rng.standard_normal(sym.shape)).astype(np.float32)
    off = d0 - 12 * g0
    by, ok = A.trellis_decode(lev[None, off:], d0)
    ref = groups.reshape(G * 12, 207)[off:]
    assert ok[0].mean() > 0.99
    assert ((by[0] != ref) & ok[0]).sum() == 0


def test_deinterleave_inverts_the_fifo_interleaver():
    rng = np.random.default_rng(5)
    n = 2 * 312
    pk = rng.integers(0, 256, (n, 207)).astype(np.uint8)
    il = tx.interleave(pk, {})
    words, comp, ks = A.deinterleave(il[None], np.ones((1, n, 207), dtype=bool), 0)
    assert comp[0].all() and ks[0] == 0
    assert (words[0] == pk[ks]).all()
    # a window starting mid-field (data segment 100) recovers the packets wholly inside it
    words, comp, ks = A.deinterleave(il[None, 100:], np.ones((1, n - 100, 207), dtype=bool), 100)
    assert comp[0].all() and ks[0] == 100 and (words[0] == pk[ks]).all()


def test_randomizer_equals_synth_and_restores_sync():
    assert (A.randomizer_field_bytes().reshape(-1) == tx.randomizer_bytes()).all()
    rng = np.random.default_rng(6)
    data = rng.integers(0, 256, (1, 3, 187)).astype(np.uint8)
    ks = np.array([0, 311, 312])
    r = data ^ A.randomizer_field_bytes()[ks % 312][None]
    ts = A.derandomize(r, ks)
    assert (ts[..., 0] == 0x47).all() and (ts[..., 1:] == data).all()


def test_binomial_tail():
    assert vsb_eq.log10_binom_tail_half(511, 200) == 0.0
    assert vsb_eq.log10_binom_tail_half(511, 511) == pytest.approx(-511 * np.log10(2), abs=1e-6)
    assert -80 < vsb_eq.log10_binom_tail_half(511, 450) < -60
    assert vsb_eq.log10_binom_tail_half(40000, 30000) < -1000


def test_equalizer_removes_an_echo():
    """Synthetic station with a -10 dB echo at 2 us at 30 dB SNR: the block LS equaliser brings the known PN511 symbols
    (not the slicer-locked decisions) to a clean eye and almost every RS packet decodes."""
    from nacw.core.seq import atsc as sa
    from nacw.stage2_verify.waveforms import atsc_tv as s2
    from nacw.stage3_demod.waveforms.atsc_tv import decode_window
    from nacw.synth.waveforms._base import add_noise
    rng = np.random.default_rng(8)
    sy = tx.SYNTH
    x, _ = sy.frames(rng, echoes=[(2.0, 0.316 * np.exp(1j))])
    fe = s2.front_end(add_noise(x, sy.fs, sy.bw_hz, 30.0, rng), sy.fs)
    r = s2.search(fe)[0]
    assert r["compared"] >= 511
    eq = vsb_eq.equalize(fe.symbols, fe.n_segments, np.array([r["field_phase"]]), np.array([r["parity0"]]))
    lev, _ = sa.field_sync_segment(r["parity0"])
    e = eq.symbols[0, r["field_phase"], 4:515] - np.asarray(lev)[4:515]
    assert 10 * np.log10(25.0 / np.mean(e ** 2)) > 20.0
    w = decode_window(fe, r["field_phase"], r["parity0"])
    assert w["n_tried"] > 300 and w["n_ok"] >= 0.95 * w["n_tried"]


@pytest.mark.gpu
def test_chain_numpy_equals_cupy():
    import cupy as cp
    rng = np.random.default_rng(9)
    W, _ = _rs_words(rng, 40, [0, 3, 10, 12])
    fn, nn = RsBatch().decode(W)
    fg, ng = RsBatch().decode(cp.asarray(W))
    assert (cp.asnumpy(ng) == nn).all() and (cp.asnumpy(fg) == fn).all()
    groups = rng.integers(0, 256, (2, 12 * 207)).astype(np.uint8)
    sym = tx.trellis_encode(groups, np.zeros(12, dtype=np.int64)).reshape(24, 828)
    lev = (2.0 * sym - 7.0 + 0.8 * rng.standard_normal(sym.shape)).astype(np.float32)
    bn, on = A.trellis_decode(lev[None], 0)
    bg, og = A.trellis_decode(cp.asarray(lev)[None], 0)
    assert (cp.asnumpy(bg) == bn).all() and (cp.asnumpy(og) == on).all()
    free_pools()


@pytest.mark.gpu
def test_rs_fused_kernel_equals_the_vectorised_decoder():
    """Phase 8F3: RsBatch.decode(fused=True) on the device (one thread per word) gives the vectorised decoder's corrected
    words and error counts exactly: clean words, 1 .. t errors, t + 1 .. t + 3 (failures or miscorrections), random
    words."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(31)
    W, _ = _rs_words(rng, 420, list(range(14)))
    W = np.concatenate([W, rng.integers(0, 256, (60, 207)).astype(np.uint8)])
    dec = RsBatch()
    f0, n0 = dec.decode(cp.asarray(W))
    f1, n1 = dec.decode(cp.asarray(W), fused=True)
    fh, nh = dec.decode(W)
    assert np.array_equal(n0.get(), n1.get()) and np.array_equal(f0.get(), f1.get())
    assert np.array_equal(nh, n1.get()) and np.array_equal(fh, f1.get())
    assert (n1.get() == -1).sum() > 0 and (n1.get() == 0).sum() > 0 and (n1.get() == 10).sum() > 0


@pytest.mark.gpu
@pytest.mark.parametrize("M,T", [(12, 3000), (24, 9936), (3, 100)])
def test_trellis_kernel_equals_the_numpy_step_loop(M, T):
    """Phase 8F3: viterbi_streams on CuPy (one kernel, a thread per chunk) gives the NumPy step loop's dibits and Z2 bit
    for bit: random 8-level symbols with noise and invalid stretches, and integer symbols (many exact metric ties)."""
    cp = pytest.importorskip("cupy")
    from nacw.core.fec import atsc as fa
    rng = np.random.default_rng(M * 7 + T)
    y = (rng.integers(0, 8, (M, T)) * 2 - 7 + rng.normal(0, 1.2, (M, T))).astype(np.float32)
    v = rng.random((M, T)) > 0.05
    v[:, :37] = False
    for yy, vv in ((y, v), (np.round(y).astype(np.float32), None)):
        dh, zh = fa.viterbi_streams(yy, vv)
        dd, zd = fa.viterbi_streams(cp.asarray(yy), None if vv is None else cp.asarray(vv))
        assert np.array_equal(dh, dd.get()) and np.array_equal(zh, zd.get())
