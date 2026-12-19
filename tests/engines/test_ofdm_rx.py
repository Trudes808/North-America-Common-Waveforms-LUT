"""Unit tests of the batched OFDM receive engine `nacw.core.dsp.ofdm_rx` on simple synthetic inputs (no standard's
sequences: random templates and grids). The three numerology chains (Wi-Fi, LTE, NR) are in test_ofdm_rx_chains.py."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.fft as sfft

from nacw.core.dsp import ofdm_rx as orx

RNG = np.random.default_rng(20261219)


def _qpsk(shape, rng=RNG):
    return ((rng.choice([-1.0, 1.0], shape) + 1j * rng.choice([-1.0, 1.0], shape)) / np.sqrt(2)).astype(np.complex64)


def _ofdm_tx(X, nfft, cp, first=0):
    """Frequency grids X (B, n_sym, nfft) in FFT order -> time rows with the CP pattern (IFFT scaled 1/nfft)."""
    lay = orx.symbol_layout(X.shape[1], nfft, cp, first)
    t = sfft.ifft(X, axis=-1)
    out = np.zeros((X.shape[0], lay.total), dtype=np.complex64)
    for i in range(X.shape[1]):
        c = int(lay.cp_len[i])
        s = int(lay.cp_start[i])
        out[:, s: s + c] = t[:, i, nfft - c:]
        out[:, s + c: s + c + nfft] = t[:, i]
    return out


def _cfo(x, f, fs, n0=0):
    n = np.arange(x.shape[-1]) + n0
    return (x * np.exp(2j * np.pi * np.asarray(f)[:, None] * n[None, :] / fs)).astype(np.complex64)


def _awgn(x, snr_db, rng=RNG, ref_power=None):
    p = np.mean(np.abs(x) ** 2) if ref_power is None else ref_power
    s = np.sqrt(p / 10 ** (snr_db / 10) / 2)
    return (x + s * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))).astype(np.complex64)


# ============================================================================================ layout
def test_symbol_layout_lte_subframe():
    lay = orx.symbol_layout(14, 128, (10, 9, 9, 9, 9, 9, 9))
    assert lay.total == 1920
    assert lay.cp_len.tolist() == [10, 9, 9, 9, 9, 9, 9] * 2
    assert lay.useful_start[0] == 10 and lay.useful_start[7] == 960 + 10
    assert lay.cp_start[6] == 138 + 5 * 137
    lay2 = orx.symbol_layout(3, 128, (10, 9, 9, 9, 9, 9, 9), first=6)
    assert lay2.cp_len.tolist() == [9, 10, 9]
    assert orx.symbol_layout(4, 64, 16).total == 320


# ============================================================================================ CP sync
@pytest.mark.parametrize("cp,nfft", [(16, 64), ((10, 9, 9, 9, 9, 9, 9), 128)])
def test_cp_sync_timing_and_cfo(cp, nfft):
    B = 6
    pat = (cp,) if np.isscalar(cp) else cp
    n_sym = 3 * len(pat) + (8 if len(pat) == 1 else 0)
    fs = 1.0e6
    X = _qpsk((B, n_sym, nfft))
    tx = _ofdm_tx(X, nfft, cp)
    period = orx.symbol_layout(len(pat), nfft, cp).total
    off = RNG.integers(0, period, B)
    scs = fs / nfft
    f = RNG.uniform(-0.45, 0.45, B) * scs
    rows = np.zeros((B, tx.shape[1] + period), dtype=np.complex64)
    for b in range(B):
        rows[b, off[b]: off[b] + tx.shape[1]] = tx[b]
    rows = _cfo(rows, f, fs)
    r = orx.cp_sync(rows, nfft, cp, fs, return_metric=True)
    assert r.period == period
    assert np.array_equal(r.start, off % period)
    np.testing.assert_allclose(r.cfo_hz, f, atol=1e-3 * scs)
    assert np.all(r.metric > 0.99)
    assert r.lam.shape == (B, period)
    # in noise (10 dB) the timing is still within a sample or two and the CFO within 2 % of the spacing
    rn = orx.cp_sync(_awgn(rows, 10), nfft, cp, fs, rho=10 / 11)
    d = (rn.start - off) % period
    d = np.where(d > period // 2, d - period, d)
    assert np.all(np.abs(d) <= 2)
    np.testing.assert_allclose(rn.cfo_hz, f, atol=0.02 * scs)


def test_cp_sync_batch_shape_and_max_periods():
    X = _qpsk((2, 3, 20, 64))
    tx = _ofdm_tx(X.reshape(6, 20, 64), 64, 16).reshape(2, 3, -1)
    r = orx.cp_sync(tx, 64, 16, 20e6, max_periods=5)
    assert r.start.shape == (2, 3) and r.cfo_hz.shape == (2, 3)
    assert np.all(r.start == 0)
    assert r.n_periods <= 6


# ============================================================================================ Schmidl-Cox / lag CFO
def test_repeat_sync_exact_cfo_on_pure_repetition():
    B, L, reps, fs = 5, 16, 10, 20e6
    base = _qpsk((B, L))
    pre = np.tile(base, (1, reps))
    starts = RNG.integers(50, 200, B)
    rows = np.zeros((B, 600), dtype=np.complex64)
    for b in range(B):
        rows[b, starts[b]: starts[b] + L * reps] = pre[b]
    f = np.array([37e3, -52e3, 0.0, 250e3, -400e3])
    rows = _cfo(rows, f, fs)
    r = orx.repeat_sync(rows, L, 48, fs=fs, return_metric=True)
    assert r.found.all()
    np.testing.assert_allclose(r.cfo_hz, f, atol=1e-3)                  # exact up to float rounding
    assert np.all((r.start <= starts) & (r.start >= starts - 48))
    # the plateau (M = 1) covers d = s .. s + L reps - L - W exactly
    assert np.all(r.end >= starts + L * reps - L - 48)
    assert np.all(r.metric > 0.8)
    assert np.allclose(r.m[np.arange(B), starts], 1.0, atol=1e-5)


def test_repeat_sync_not_found_on_noise():
    x = _awgn(np.zeros((4, 2000), dtype=np.complex64), 0, ref_power=1.0)
    r = orx.repeat_sync(x, 16, 48, fs=20e6)
    assert not r.found.any()
    assert np.all(r.start == -1) and np.all(np.isnan(r.cfo_hz))


def test_lag_cfo_exact():
    B, fs = 4, 20e6
    blk = _qpsk((B, 64))
    rows = np.zeros((B, 400), dtype=np.complex64)
    s = np.array([10, 50, 90, 200])
    for b in range(B):
        rows[b, s[b]: s[b] + 128] = np.tile(blk[b], 2)
    f = np.array([12e3, -140e3, 3.3e3, 0.0])
    rows = _cfo(rows, f, fs)
    fo, nc = orx.lag_cfo(rows, s, 64, 64, fs)
    np.testing.assert_allclose(fo, f, atol=1e-2)
    np.testing.assert_allclose(nc, 1.0, atol=1e-5)


# ============================================================================================ fine timing
def test_fine_sync_template_shift_and_timing():
    B, L, nfft, fs = 6, 128, 128, 1.92e6
    T = _qpsk((3, L))
    tsel = RNG.integers(0, 3, B)
    shifts = np.arange(-2, 3)
    k_true = RNG.choice(shifts, B)
    pos = RNG.integers(100, 1500, B)
    rows = _awgn(np.zeros((B, 2000), dtype=np.complex64), 0, ref_power=0.01)
    n = np.arange(L)
    for b in range(B):
        rows[b, pos[b]: pos[b] + L] += T[tsel[b]] * np.exp(2j * np.pi * k_true[b] * (pos[b] + n) / nfft)
    r = orx.fine_sync(rows, T, shifts=shifts, nfft=nfft, fs=fs)
    assert np.array_equal(r.start, pos)
    assert np.array_equal(r.template, tsel)
    assert np.array_equal(r.shift, k_true)
    assert np.all(r.metric > 0.9) and np.all(r.second < 0.5)
    assert r.per_hyp.shape == (B, 3, 5)
    # the complex peak carries the phase of the shift phasor at the start: exp(j 2 pi k pos / nfft)
    np.testing.assert_allclose(np.angle(np.exp(1j * (r.phase - 2 * np.pi * k_true * pos / nfft))), 0, atol=0.05)
    # windowed search around a coarse estimate gives the same answer
    rw = orx.fine_sync(rows, T, center=pos + RNG.integers(-20, 21, B), half_width=24, shifts=shifts, nfft=nfft, fs=fs)
    assert np.array_equal(rw.start, pos) and np.array_equal(rw.shift, k_true)
    np.testing.assert_allclose(rw.metric, r.metric, rtol=1e-5)


def test_fine_sync_residual_cfo_from_halves():
    B, L, fs = 4, 160, 20e6
    T = _qpsk((L,))
    f = np.array([1e3, -5e3, 8e3, 0.0])
    rows = np.zeros((B, 600), dtype=np.complex64)
    rows[:, 200: 200 + L] = T
    rows = _cfo(rows, f, fs)
    r = orx.fine_sync(rows, T, center=210, half_width=32, fs=fs)
    assert np.all(r.start == 200) and np.all(r.template == 0) and np.all(r.shift == 0)
    np.testing.assert_allclose(r.cfo_hz, f, atol=1.0)


# ============================================================================================ extraction
@pytest.mark.parametrize("backoff", [0, 4])
def test_extract_symbols_roundtrip_with_cfo(backoff):
    B, n_sym, nfft, fs = 5, 9, 128, 1.92e6
    cp = (10, 9, 9, 9, 9, 9, 9)
    used = np.r_[-36:0, 1:37]
    X = np.zeros((B, n_sym, nfft), dtype=np.complex64)
    X[..., used % nfft] = _qpsk((B, n_sym, used.size))
    tx = _ofdm_tx(X, nfft, cp)
    starts = RNG.integers(0, 300, B)
    rows = np.zeros((B, tx.shape[1] + 400), dtype=np.complex64)
    for b in range(B):
        rows[b, starts[b]: starts[b] + tx.shape[1]] = tx[b]
    f = RNG.uniform(-30e3, 30e3, B)
    rows = _cfo(rows, f, fs)
    g, ok = orx.extract_symbols(rows, starts, n_sym, nfft, cp, cfo_hz=f, fs=fs, backoff=backoff, used_bins=used)
    assert g.shape == (B, n_sym, used.size) and g.dtype == np.complex64 and ok.all()
    np.testing.assert_allclose(g, X[..., used % nfft], atol=2e-4)
    gf, _ = orx.extract_symbols(rows, starts, n_sym, nfft, cp, cfo_hz=f, fs=fs, backoff=backoff)
    np.testing.assert_allclose(gf, X, atol=2e-4)
    # windows past the end are flagged and zeroed, not an error
    g2, ok2 = orx.extract_symbols(rows, rows.shape[1] - 300, 3, nfft, cp, cfo_hz=f, fs=fs, backoff=backoff)
    assert ok2[:, 0].all() and ok2[:, 1].all() and not ok2[:, 2].any()
    assert np.all(g2[:, 2] == 0)
    g3, ok3 = orx.extract_symbols(rows, -20, 2, nfft, cp, backoff=backoff)      # first window starts before 0
    assert not ok3[:, 0].any() and ok3[:, 1].all() and np.all(g3[:, 0] == 0)


def test_bins_to_cols():
    grid_bins = np.r_[-26:0, 1:27]
    c = orx.bins_to_cols(np.array([-21, -7, 7, 21, 0, 30]), grid_bins)
    assert c.tolist() == [5, 19, 32, 46, -1, -1]


# ============================================================================================ channel estimation
def test_channel_from_training_and_noise():
    B, R, n = 64, 2, 52
    H = (RNG.standard_normal((B, n)) + 1j * RNG.standard_normal((B, n))).astype(np.complex64)
    X = RNG.choice([-1.0, 1.0], n).astype(np.float32)
    s2 = 0.01
    Y = H[:, None, :] * X + np.sqrt(s2 / 2) * (RNG.standard_normal((B, R, n)) + 1j * RNG.standard_normal((B, R, n)))
    He, nv = orx.channel_from_training(Y.astype(np.complex64), X)
    assert He.shape == (B, n) and nv.shape == (B,)
    assert np.mean(np.abs(He - H) ** 2) < s2                            # averaged: s2 / 2 expected
    assert 0.7 * s2 < np.mean(nv) < 1.3 * s2
    Xz = X.copy()
    Xz[3] = 0
    He2, _ = orx.channel_from_training(Y.astype(np.complex64), Xz)
    assert np.all(He2[:, 3] == 0)


def _smooth_channel(B, bins, t=None):
    """A channel linear in the bin (and in time when t is given): exactly reproducible by linear interpolation."""
    a = (RNG.standard_normal(B) + 1j * RNG.standard_normal(B))[:, None]
    s = (RNG.standard_normal(B) + 1j * RNG.standard_normal(B))[:, None] * 0.01
    H = a + s * bins[None, :]
    if t is not None:
        d = (RNG.standard_normal(B) + 1j * RNG.standard_normal(B))[:, None, None] * 0.05
        H = H[:, None, :] + d * t[None, :, None]
    return H.astype(np.complex64)


def test_scattered_pilots_reproduce_linear_channel():
    B, n_sym = 4, 14
    grid_bins = np.r_[-36:0, 1:37]                                       # LTE 6 RB, DC skipped
    n_cols = grid_bins.size
    t = np.arange(n_sym, dtype=np.float64)
    H = _smooth_channel(B, grid_bins, t)                                 # (B, n_sym, n_cols)
    X = _qpsk((B, n_sym, n_cols))
    Y = H * X
    ref_syms = [0, 4, 7, 11]
    vshift = np.array([0, 1, 2, 5])                                      # per-row pilot positions
    cols = np.zeros((B, 4, 12), dtype=np.int64)
    for i, v in enumerate([0, 3, 0, 3]):
        cols[:, i, :] = 6 * np.arange(12)[None, :] + (v + vshift[:, None]) % 6
    vals = np.take_along_axis(X[:, ref_syms, :], cols, axis=-1)
    Hh, h_ls, ok = orx.channel_from_pilots(Y, grid_bins, ref_syms, cols, vals, time="linear")
    assert ok.all() and h_ls.shape == (B, 4, 12)
    # inside the pilot span and between the reference symbols the linear model is reproduced exactly
    lo = np.searchsorted(grid_bins, grid_bins[cols].min(axis=2).max())   # inside every symbol's pilot span
    hi = np.searchsorted(grid_bins, grid_bins[cols].max(axis=2).min())
    np.testing.assert_allclose(Hh[:, 0:12, lo: hi + 1], H[:, 0:12, lo: hi + 1], atol=1e-4)
    # flat beyond the last reference symbol and beyond the outermost pilot
    np.testing.assert_allclose(Hh[:, 12], Hh[:, 11], atol=1e-6)
    np.testing.assert_allclose(Hh[:, 13], Hh[:, 11], atol=1e-6)
    for b in range(B):
        first_col = cols[b, 0].min()
        np.testing.assert_allclose(Hh[b, 0, :first_col], H[b, 0, first_col], atol=1e-4)


def test_interp_freq_padding_unsorted_and_empty():
    bins = np.array([[10, -10, 0, -1], [5, 5, 5, 5], [0, 0, 0, 0]])
    valid = np.array([[True, True, True, False], [True, False, False, False], [False] * 4])
    h = np.array([[2 + 2j, 0, 1 + 1j, 99], [3j, 99, 99, 99], [7, 7, 7, 7]], dtype=np.complex64)
    out = orx.interp_freq(h, bins, valid, np.arange(-12, 13))
    tgt = np.arange(-12, 13)
    exp0 = np.interp(tgt, [-10, 0, 10], [0, 1, 2]) * (1 + 1j)
    np.testing.assert_allclose(out[0], exp0, atol=1e-6)
    np.testing.assert_allclose(out[1], 3j, atol=1e-6)
    assert np.all(out[2] == 0)
    lin = orx.interp_freq(h, bins, valid, tgt, edge="linear")          # the outermost lines extended
    np.testing.assert_allclose(lin[0], (1 + tgt / 10) * (1 + 1j), atol=1e-6)
    np.testing.assert_allclose(lin[1], 3j, atol=1e-6)                    # one pilot: flat
    assert np.all(lin[2] == 0)


def test_interp_time_modes():
    H = np.arange(3 * 2, dtype=np.float32).reshape(1, 3, 2).astype(np.complex64)      # refs at 1, 3, 7
    lin = orx.interp_time(H, [1, 3, 7], 9, "linear")
    assert lin.shape == (1, 9, 2)
    np.testing.assert_allclose(lin[0, :, 0].real, [0, 0, 1, 2, 2.5, 3, 3.5, 4, 4])
    near = orx.interp_time(H, [1, 3, 7], 9, "nearest")
    np.testing.assert_allclose(near[0, :, 0].real, [0, 0, 0, 2, 2, 2, 4, 4, 4])
    mean = orx.interp_time(H, [1, 3, 7], 4, "mean")
    np.testing.assert_allclose(mean[0, :, 1].real, 3.0)


def test_pilot_noise_var_on_linear_channel():
    B, P = 256, 24
    bins = 3 * np.arange(P)
    H = _smooth_channel(B, bins)
    s2 = 0.02
    h = H + np.sqrt(s2 / 2) * (RNG.standard_normal((B, P)) + 1j * RNG.standard_normal((B, P)))
    nv = orx.pilot_noise_var(h.astype(np.complex64), bins)
    assert nv.shape == (B,)
    assert 0.9 * s2 < nv.mean() < 1.1 * s2
    # a gap in the spacing is skipped, an all-invalid row gives NaN
    v = np.ones((2, P), bool)
    v[1] = False
    nv2 = orx.pilot_noise_var(h[:2].astype(np.complex64), np.r_[bins[:12], bins[12:] + 50], v)
    assert np.isfinite(nv2[0]) and np.isnan(nv2[1])


# ============================================================================================ equalisation / CPE
def test_equalize_zf_and_mmse():
    B, n_sym, n = 3, 4, 52
    H = (RNG.standard_normal((B, n)) + 1j * RNG.standard_normal((B, n))).astype(np.complex64)
    H[0, 0] = 0
    X = _qpsk((B, n_sym, n))
    Y = H[:, None, :] * X
    xz, nz = orx.equalize(Y, H, noise_var=0.1)
    np.testing.assert_allclose(xz[:, :, 1:], X[:, :, 1:], atol=1e-5)
    assert np.all(xz[0, :, 0] == 0) and np.all(np.isinf(nz[0, :, 0]))
    np.testing.assert_allclose(nz[1, 2], 0.1 / np.abs(H[1]) ** 2, rtol=1e-5)
    xm, nm = orx.equalize(Y, np.broadcast_to(H[:, None, :], Y.shape), noise_var=np.full(B, 0.1), method="mmse")
    p = np.abs(H) ** 2
    np.testing.assert_allclose(xm, (p / (p + 0.1))[:, None, :] * X, atol=1e-5)
    np.testing.assert_allclose(nm[2, 0], 0.1 / (p[2] + 0.1), rtol=1e-5)
    x0, n0 = orx.equalize(Y, H)
    assert n0 is None


def test_track_common_phase_removes_phase_and_slope():
    B, n_sym = 4, 6
    grid_bins = np.r_[-26:0, 1:27]
    pcols = orx.bins_to_cols(np.array([-21, -7, 7, 21]), grid_bins)
    X = _qpsk((B, n_sym, grid_bins.size))
    pv = RNG.choice([-1.0, 1.0], (n_sym, 4)).astype(np.float32)
    X[:, :, pcols] = pv
    phi = RNG.uniform(-np.pi, np.pi, (B, n_sym))
    slope = RNG.uniform(-0.01, 0.01, (B, n_sym))
    Y = X * np.exp(1j * (phi[..., None] + slope[..., None] * grid_bins)).astype(np.complex64)
    out, ph, sl = orx.track_common_phase(Y, pcols, pv)
    np.testing.assert_allclose(np.angle(np.exp(1j * (ph - phi))), 0, atol=0.03)         # slope averages out
    out2, ph2, sl2 = orx.track_common_phase(Y, pcols, pv, weights=np.ones(grid_bins.size), grid_bins=grid_bins, slope=True)
    np.testing.assert_allclose(sl2, slope, atol=1e-5)
    np.testing.assert_allclose(np.angle(np.exp(1j * (ph2 - phi))), 0, atol=1e-4)
    np.testing.assert_allclose(out2, X, atol=1e-4)


# ============================================================================================ quality
def test_reference_quality_and_decision_evm():
    B, P = 8, 2000
    x = _qpsk((B, P))
    e = 0.1
    y = x + e / np.sqrt(2) * (RNG.standard_normal((B, P)) + 1j * RNG.standard_normal((B, P)))
    q = orx.reference_quality(y.astype(np.complex64), x)
    np.testing.assert_allclose(q.evm, e, rtol=0.1)
    np.testing.assert_allclose(q.snr_db, 20, atol=1.0)
    assert np.all(q.ncorr > 0.99)
    qg = orx.reference_quality((2j * y).astype(np.complex64), x, fit_gain=True)
    np.testing.assert_allclose(qg.evm, e, rtol=0.1)
    np.testing.assert_allclose(qg.gain, 2j, atol=0.02)
    d = orx.decision_evm(y.astype(np.complex64), "qpsk")
    np.testing.assert_allclose(d, e, rtol=0.1)


def test_pilot_coherence_picks_the_right_hypothesis():
    B, P, n_hyp = 6, 60, 8
    bins = 4 * np.arange(P)
    H = _smooth_channel(B, bins)
    seqs = _qpsk((B, n_hyp, P))
    true = RNG.integers(0, n_hyp, B)
    Y = H * seqs[np.arange(B), true]
    Y = Y + 0.05 * (RNG.standard_normal(Y.shape) + 1j * RNG.standard_normal(Y.shape))
    h = Y[:, None, :] / seqs                                             # LS under every hypothesis
    c = orx.pilot_coherence(h.astype(np.complex64))
    assert c.shape == (B, n_hyp)
    assert np.array_equal(np.argmax(c, axis=1), true)
    assert np.all(c[np.arange(B), true] > 0.9)
    pooled = orx.pilot_coherence(np.stack([h, h], axis=2).astype(np.complex64), axis=-2)
    np.testing.assert_allclose(pooled, c, rtol=1e-5)


def test_match_sequences():
    C, P, B = 20, 62, 5
    cand = RNG.choice([-1.0, 1.0], (C, P)).astype(np.float32)
    pick = RNG.integers(0, C, B)
    y = (cand[pick] * np.exp(1j * RNG.uniform(0, 6, (B, 1)))).astype(np.complex64)
    best, score, second, sc = orx.match_sequences(y, cand)
    assert np.array_equal(best, pick) and np.allclose(score, 1, atol=1e-5) and np.all(second < 0.6)
    per_row = np.broadcast_to(cand, (B, C, P))
    best2, *_ = orx.match_sequences(y, per_row)
    assert np.array_equal(best2, pick)


# ============================================================================================ GPU
@pytest.mark.gpu
def test_gpu_units_match_numpy(cp):
    B, nfft, fs = 8, 64, 20e6
    X = _qpsk((B, 30, nfft))
    tx = _ofdm_tx(X, nfft, 16)
    rows = _awgn(_cfo(np.concatenate([np.zeros((B, 37), np.complex64), tx], axis=1), RNG.uniform(-1e5, 1e5, B), fs), 15)
    g = cp.asarray(rows)
    a, b = orx.cp_sync(rows, nfft, 16, fs), orx.cp_sync(g, nfft, 16, fs)
    assert np.array_equal(a.start, b.start.get())
    np.testing.assert_allclose(a.cfo_hz, b.cfo_hz.get(), rtol=1e-4, atol=1.0)
    a, b = orx.repeat_sync(rows, 80, 64, fs=fs), orx.repeat_sync(g, 80, 64, fs=fs)
    assert np.array_equal(a.start, b.start.get()) and np.array_equal(a.end, b.end.get())
    tm = tx[0, 37: 37 + 80]
    a = orx.fine_sync(rows, tm, shifts=[-1, 0, 1], nfft=nfft, fs=fs)
    b = orx.fine_sync(g, cp.asarray(tm), shifts=[-1, 0, 1], nfft=nfft, fs=fs)
    assert np.array_equal(a.start, b.start.get()) and np.array_equal(a.shift, b.shift.get())
    np.testing.assert_allclose(a.metric, b.metric.get(), atol=1e-5)
    ga, oa = orx.extract_symbols(rows, 37, 10, nfft, 16, cfo_hz=a.cfo_hz, fs=fs, backoff=4)
    gb, ob = orx.extract_symbols(g, 37, 10, nfft, 16, cfo_hz=cp.asarray(a.cfo_hz), fs=fs, backoff=4)
    np.testing.assert_allclose(ga, gb.get(), atol=1e-3)
    bins = np.array([[10, -10, 0, -1], [5, 5, 5, 5]])
    valid = np.array([[True, True, True, False], [True, False, False, False]])
    h = np.array([[2 + 2j, 0, 1 + 1j, 99], [3j, 99, 99, 99]], dtype=np.complex64)
    np.testing.assert_allclose(orx.interp_freq(h, bins, valid, np.arange(-12, 13)),
                               orx.interp_freq(cp.asarray(h), cp.asarray(bins), cp.asarray(valid), np.arange(-12, 13)).get(),
                               atol=1e-6)
