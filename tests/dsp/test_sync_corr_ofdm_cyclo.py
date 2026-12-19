"""correlate.py, sync.py, ofdm.py, cyclo.py and the fm line helpers against the frozen legacy outputs."""
from __future__ import annotations

import numpy as np
import pytest

import _signals as S
from _helpers import check_input, js, ref, rel_err
from nacw.core.dsp import bursts as bu
from nacw.core.dsp import correlate as co
from nacw.core.dsp import cyclo, fm, ofdm
from nacw.core.dsp import spectral as sp
from nacw.core.dsp import sync

D = ref("decode")
FSK, FSK_FS, _ = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)


# ------------------------------------------------------------------------------------------------ correlate
def test_xcorr_bank_matches_direct():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((3, 3000)) + 1j * rng.standard_normal((3, 3000))).astype(np.complex64)
    tm = (rng.standard_normal((4, 64)) + 1j * rng.standard_normal((4, 64))).astype(np.complex64)
    x[1, 500:564] = 3 * tm[2]
    c = co.xcorr_bank(x, tm)
    assert c.shape == (3, 4, 3000 - 64 + 1)
    for b in range(3):
        for t in range(4):
            raw = np.abs(np.correlate(x[b].astype(np.complex128), tm[t].astype(np.complex128), "valid"))
            e = np.convolve(np.abs(x[b].astype(np.complex128)) ** 2, np.ones(64), "valid")
            want = raw / (np.sqrt(e) * np.linalg.norm(tm[t]))
            assert np.max(np.abs(c[b, t] - want)) < 2e-5
    assert int(np.argmax(c[1, 2])) == 500 and c[1, 2, 500] == pytest.approx(1.0, abs=1e-5)
    # unnormalised, real input, and short templates with their own lengths
    craw = co.xcorr_bank(x.real.copy(), tm.real.copy(), normalize=False)
    assert rel_err(craw[0, 0], np.abs(np.correlate(x[0].real, tm[0].real, "valid"))) < 1e-5
    tz = tm.copy()
    tz[0, 40:] = 0
    cz = co.xcorr_bank(x, tz, lengths=[40, 64, 64, 64])
    e40 = np.convolve(np.abs(x[0].astype(np.complex128)) ** 2, np.ones(40), "valid")[: 3000 - 64 + 1]
    want = np.abs(np.correlate(x[0].astype(np.complex128), tz[0, :40].astype(np.complex128), "valid"))[: 3000 - 64 + 1]
    assert np.max(np.abs(cz[0, 0] - want / (np.sqrt(e40) * np.linalg.norm(tz[0])))) < 2e-5


def test_xcorr_bank_chunking_is_invisible():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((5, 4000)) + 1j * rng.standard_normal((5, 4000))).astype(np.complex64)
    tm = (rng.standard_normal((6, 100)) + 1j * rng.standard_normal((6, 100))).astype(np.complex64)
    assert np.allclose(co.xcorr_bank(x, tm), co.xcorr_bank(x, tm, max_bytes=1), atol=1e-6)


def test_top_peaks_and_differential():
    c = np.zeros((2, 100))
    c[0, [10, 12, 50, 90]] = [5, 4, 3, 2]
    idx, val = co.top_peaks(c, 3, min_separation=5, threshold=1.0)
    assert list(idx[0]) == [10, 50, 90] and list(val[0]) == [5, 3, 2]
    assert list(idx[1]) == [-1, -1, -1]
    x = np.exp(2j * np.pi * 0.01 * np.arange(64)).astype(np.complex64)[None]
    d = co.differential(x, 4)
    assert d.shape == (1, 60) and np.allclose(np.angle(d), 2 * np.pi * 0.04, atol=1e-5)


def test_soft_pattern_search_is_legacy_sync_corr():
    s = co.soft_pattern_search(D["soft_stream"], D["soft_pattern"])
    assert np.max(np.abs(s - D["sync_corr"])) < 1e-12
    bank = np.stack([D["soft_pattern"], -D["soft_pattern"], D["soft_pattern"][::-1].copy()])
    sb = co.soft_pattern_search(np.stack([D["soft_stream"], D["soft_stream"] * 0.3]), bank)
    assert sb.shape == (2, 3, len(D["soft_stream"]) - 24 + 1)
    assert np.max(np.abs(sb[0, 0] - D["sync_corr"])) < 1e-12 and np.max(np.abs(sb[0, 1] + D["sync_corr"])) < 1e-12
    assert np.max(np.abs(sb[1, 0] - D["sync_corr"])) < 1e-9          # scale invariant
    s32 = co.soft_pattern_search(D["soft_stream"].astype(np.float32), D["soft_pattern"])
    assert np.max(np.abs(s32 - D["sync_corr"])) < 1e-4


@pytest.mark.parametrize("max_err", [0, 1, 2])
def test_hard_pattern_search_is_legacy_find_pattern(max_err):
    hit, err = co.hard_pattern_search(D["pattern_bits"], D["pattern"], max_err)
    assert list(np.flatnonzero(hit)) == list(D[f"find_pattern_{max_err}"])
    pos, cnt = co.mask_positions(hit[None])
    assert list(pos[0, : int(cnt[0])]) == list(D[f"find_pattern_{max_err}"])
    assert int(err[1700]) == 1 and int(err[3333]) == 2 and int(err[100]) == 0


def test_hard_pattern_bank_batch():
    bits = np.stack([D["pattern_bits"], 1 - D["pattern_bits"]])
    bank = np.stack([D["pattern"], 1 - D["pattern"]])
    hit, err = co.hard_pattern_search(bits, bank, 1)
    assert hit.shape == (2, 2, len(D["pattern_bits"]) - 31)
    assert np.array_equal(hit[0, 0], hit[1, 1]) and np.array_equal(hit[0, 1], hit[1, 0])


@pytest.mark.gpu
def test_correlate_gpu_equal_numpy(cp):
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((4, 5000)) + 1j * rng.standard_normal((4, 5000))).astype(np.complex64)
    tm = (rng.standard_normal((3, 80)) + 1j * rng.standard_normal((3, 80))).astype(np.complex64)
    assert np.max(np.abs(cp.asnumpy(co.xcorr_bank(cp.asarray(x), cp.asarray(tm))) - co.xcorr_bank(x, tm))) < 1e-5
    s = cp.asnumpy(co.soft_pattern_search(cp.asarray(D["soft_stream"]), cp.asarray(D["soft_pattern"])))
    assert np.max(np.abs(s - D["sync_corr"])) < 1e-12
    h, e = co.hard_pattern_search(cp.asarray(D["pattern_bits"]), cp.asarray(D["pattern"]), 2)
    assert list(np.flatnonzero(cp.asnumpy(h))) == list(D["find_pattern_2"])
    i1, v1 = co.top_peaks(x.real.copy(), 5, 20)
    i2, v2 = co.top_peaks(cp.asarray(x.real.copy()), 5, 20)
    assert np.array_equal(i1, cp.asnumpy(i2))


# ------------------------------------------------------------------------------------------------ sync
def _fsk_on():
    a, e, c = bu.find_segments(FSK, FSK_FS, 2e-3, 0.005)
    assert np.array_equal(np.stack([a[: int(c)], e[: int(c)]], 1), D["co_segs"])
    return sync.segments_mask(a[None], e[None], c[None], len(FSK))


def test_carrier_offset_and_center_equal_legacy():
    check_input(FSK, D["fsk__fp"])
    on = _fsk_on()
    off = sync.carrier_offset_psd_centroid(FSK[None], FSK_FS, on)
    assert abs(float(off[0]) - float(D["co_with_segs"])) < 1e-3                 # Hz
    assert abs(float(sync.carrier_offset_psd_centroid(FSK, FSK_FS)) - float(D["co_no_segs"])) < 1e-3
    p, fsp = S.psk_signal(12, order=2, f_off=20e3)
    assert abs(float(sync.carrier_offset_psd_centroid(p, fsp)) - float(D["co_psk"])) < 1e-2
    yc, o2 = sync.center(FSK[None], FSK_FS, on)
    assert float(o2[0]) == float(off[0])
    assert rel_err(yc[0, :4096], D["center_head"]) < 1e-5


def test_carrier_offset_batch_with_different_lengths():
    """Rows whose on-masks give different segment lengths (nperseg groups) equal single-row calls."""
    on = _fsk_on()[0]
    p, _ = S.psk_signal(12, n=len(FSK), order=2, f_off=20e3)
    short = np.zeros(len(FSK), dtype=bool)
    short[:3000] = True
    none = np.zeros(len(FSK), dtype=bool)
    none[:100] = True
    Y = np.stack([FSK, p, FSK, p])
    M = np.stack([on, np.ones(len(FSK), bool), short, none])
    got = sync.carrier_offset_psd_centroid(Y, FSK_FS, M)
    for b in range(4):
        # float32 spectra summed in a different grouping: equal to 1e-3 Hz
        assert float(got[b]) == pytest.approx(float(sync.carrier_offset_psd_centroid(Y[b:b + 1], FSK_FS, M[b:b + 1])[0]), abs=1e-3)
    assert float(got[3]) == 0.0                                                   # < 256 samples


@pytest.mark.parametrize("ph", [0, 3, 17, 39])
def test_slice_bits_equals_legacy(ph):
    f = D["slice_f"]
    b, n = sync.slice_bits(f, 40, ph, 123, 500)
    assert np.array_equal(b[: int(n)], D[f"slice_ph{ph}"])
    b, n = sync.slice_bits(f, 40, ph, 0, 10_000, invert=True)
    assert np.array_equal(b[: int(n)], D[f"slice_ph{ph}_inv"]) and np.all(b[int(n):] == 0)


def test_slice_bits_per_row_phase_and_soft():
    f = D["slice_f"]
    F2 = np.stack([f, f, f])
    b, n = sync.slice_bits(F2, 40, np.array([0, 17, 39]), np.array([123, 0, 5]), 400)
    for r, (ph, st) in enumerate(((0, 123), (17, 0), (39, 5))):
        b1, n1 = sync.slice_bits(f, 40, ph, st, 400)
        assert np.array_equal(b[r], b1) and int(n[r]) == int(n1)
    soft, _ = sync.slice_bits(f, 40, 3, 0, 100, soft=True)
    assert np.array_equal((soft > 0).astype(np.uint8), sync.slice_bits(f, 40, 3, 0, 100)[0])


def test_lmr_soft_symbols_equal_legacy():
    lf = D["lmr_f"]
    soft = sync.normalize_outer(sync.slice_all_phases(lf - float(np.mean(lf)), 40))
    assert soft.shape == D["lmr_soft"].shape and list(D["lmr_phases"]) == list(range(40))
    assert np.max(np.abs(soft - D["lmr_soft"])) < 1e-5


def test_symbol_timing_energy():
    rng = np.random.default_rng(4)
    sym = rng.choice([-1.0, 1.0], 400)
    from nacw.core.dsp.filters import rrc_taps
    h = rrc_taps(0.35, 8, 6).astype(np.float64)
    up = np.zeros(400 * 8)
    up[::8] = sym
    y = np.convolve(np.convolve(up, h, "same"), h, "same")                     # matched filtered: peak at phase 0
    Y = np.stack([np.roll(y, k) for k in (0, 3, 5)])
    ph, m = sync.symbol_timing_energy(Y, 8)
    assert list(ph) == [0, 3, 5] and m.shape == (3, 8)


@pytest.mark.gpu
def test_sync_gpu_equal_numpy(cp):
    on = _fsk_on()
    a = sync.carrier_offset_psd_centroid(FSK[None], FSK_FS, on)
    g = sync.carrier_offset_psd_centroid(cp.asarray(FSK[None]), FSK_FS, cp.asarray(on))
    assert abs(float(g[0]) - float(a[0])) < 1e-2
    f = D["slice_f"]
    b, n = sync.slice_bits(cp.asarray(np.stack([f, f])), 40, cp.asarray([3, 17]), 0, 800)
    for r, ph in enumerate((3, 17)):
        assert np.array_equal(cp.asnumpy(b[r]), sync.slice_bits(f, 40, ph, 0, 800)[0])
    lf = D["lmr_f"]
    sg = sync.normalize_outer(sync.slice_all_phases(cp.asarray(lf - float(np.mean(lf))), 40))
    assert np.max(np.abs(cp.asnumpy(sg) - D["lmr_soft"])) < 1e-5
    ph, _ = sync.symbol_timing_energy(cp.asarray(np.stack([f, f])), 40)
    assert np.array_equal(cp.asnumpy(ph), sync.symbol_timing_energy(np.stack([f, f]), 40)[0])


# ------------------------------------------------------------------------------------------------ OFDM
O = ref("ofdm")
OFDM_CASES = {
    "lte": (lambda: S.ofdm_signal(41), 1.08e6),
    "lte_gaps": (lambda: S.ofdm_signal(41, gap_every=4), 1.08e6),
    "wifi": (lambda: S.ofdm_signal(42, fs=40e6, nfft=128, cp=32, n_used=104, snr_db=20), 17e6),
    "psk": (lambda: S.psk_signal(43, n=1 << 16), 160e3),
    "noise": (lambda: (S.cnoise(np.random.default_rng(44), 1 << 16), 1e6), 400e3),
}


@pytest.mark.parametrize("name", list(OFDM_CASES))
def test_cp_autocorr_equals_legacy(name):
    gen, bw = OFDM_CASES[name]
    y, fs = gen()
    check_input(y, O[f"{name}__fp"])
    r = ofdm.cp_autocorr(y[None], fs, bw)
    assert r.row(0) == js(O[f"{name}__out"])


def test_cp_autocorr_batch_per_row_bandwidth():
    """Rows of one batch with different bandwidths (different search ranges) equal single-row calls."""
    (a, fs), _ = S.ofdm_signal(41), None
    b, _ = S.ofdm_signal(41, gap_every=4)
    p, _ = S.psk_signal(43, n=len(a), fs=fs)
    Y = np.stack([a, b, p, a])
    bws = np.array([1.08e6, 1.08e6, 160e3, 300e3])
    r = ofdm.cp_autocorr(Y, fs, bws)
    for i in range(4):
        assert r.row(i) == ofdm.cp_autocorr(Y[i:i + 1], fs, float(bws[i])).row(0)
    assert ofdm.cp_autocorr(Y[:, :1000], fs, 1e6).row(0) == {"measured": False}


@pytest.mark.gpu
def test_cp_autocorr_gpu_equal_numpy(cp):
    Y = np.stack([S.ofdm_signal(41)[0], S.ofdm_signal(41, gap_every=4)[0]])
    a = ofdm.cp_autocorr(Y, 1.92e6, 1.08e6)
    g = ofdm.cp_autocorr(cp.asarray(Y), 1.92e6, 1.08e6)
    for i in range(2):
        ra, rg = a.row(i), g.row(i)
        assert [p["tu_s"] for p in ra["peaks"]] == [p["tu_s"] for p in rg["peaks"]]
        assert all(abs(p["height"] - q["height"]) <= 1e-4 for p, q in zip(ra["peaks"], rg["peaks"]))
        assert ra.get("ts_s") == rg.get("ts_s")
    w, fsw = S.ofdm_signal(42, fs=40e6, nfft=128, cp=32, n_used=104, snr_db=20)
    assert ofdm.cp_autocorr(cp.asarray(w[None]), fsw, 17e6).row(0) == js(O["wifi__out"])


# ------------------------------------------------------------------------------------------------ rate lines
Q = ref("rate")


def _rate_cases():
    out = {}
    y, fs = S.psk_signal(12, order=2, f_off=20e3)
    out["bpsk"] = (y, fs, 160e3, None)
    y, fs = S.psk_signal(51, order=4, sps=10, f_off=-35e3)
    out["qpsk"] = (y, fs, 130e3, None)
    y, fs, on = S.fsk_burst_train(31)
    out["fsk"] = (y, fs, 19.2e3, on)
    out["fsk_ungated"] = (y, fs, 19.2e3, None)
    x, fs = S.tones_in_noise(11)
    out["tones"] = (x, fs, 700e3, None)
    return out


RATE = _rate_cases()


@pytest.mark.parametrize("name", list(RATE))
def test_rate_spectra_equal_legacy(name):
    y, fs, bw, on = RATE[name]
    check_input(y, Q[f"{name}__fp"])
    r = cyclo.rate_spectra(y[None], fs, bw, None if on is None else on[None])
    assert cyclo.rate_row(r, 0) == js(Q[f"{name}__rate"])
    L = cyclo.finst_rate_spectrum(y[None], fs, bw, None if on is None else on[None])
    assert L.row(0) == (js(Q[f"{name}__finst_lines"]) or [])
    fr, sn, ct = fm.fm_demod_lines(y[None], fs, None if on is None else on[None])
    assert sp.lines_row(fr, sn, ct, 0) == js(Q[f"{name}__fm"])["lines"]
    fr, sn, ct = fm.am_env_lines(y[None], fs)
    assert sp.lines_row(fr, sn, ct, 0) == js(Q[f"{name}__am"])["lines"]


def test_fm_and_am_lines_pilot_and_tones():
    y, fs = S.fm_with_pilot(13)
    fr, sn, ct = fm.fm_demod_lines(y, fs)
    assert sp.lines_row(fr, sn, ct) == js(Q["fmpilot__fm"])["lines"]
    a, fsa = S.am_tone_signal(14)
    fr, sn, ct = fm.am_env_lines(a, fsa)
    assert sp.lines_row(fr, sn, ct) == js(Q["amtone__am"])["lines"]


def test_rate_spectra_batch_mixed_bandwidth():
    names = ["bpsk", "qpsk", "tones"]
    Y = np.stack([RATE[k][0][: 1 << 16] for k in names])
    bws = np.array([RATE[k][2] for k in names])
    r = cyclo.rate_spectra(Y, 1e6, bws)
    L = cyclo.finst_rate_spectrum(Y, 1e6, bws)
    for i, k in enumerate(names):
        one = cyclo.rate_spectra(Y[i:i + 1], 1e6, float(bws[i]))
        assert cyclo.rate_row(r, i) == cyclo.rate_row(one, 0)
        assert L.row(i) == cyclo.finst_rate_spectrum(Y[i:i + 1], 1e6, float(bws[i])).row(0)
    assert cyclo.rate_spectra(Y[:, :1000], 1e6, bws)["measured"].tolist() == [False] * 3


@pytest.mark.gpu
def test_rate_spectra_gpu_equal_numpy(cp):
    for name in ("bpsk", "fsk", "tones"):
        y, fs, bw, on = RATE[name]
        on_g = None if on is None else cp.asarray(on[None])
        r = cyclo.rate_spectra(cp.asarray(y[None]), fs, bw, on_g)
        assert cyclo.rate_row(r, 0) == js(Q[f"{name}__rate"])
        L = cyclo.finst_rate_spectrum(cp.asarray(y[None]), fs, bw, on_g)
        assert L.row(0) == (js(Q[f"{name}__finst_lines"]) or [])
