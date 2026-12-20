"""Uplink engine (nacw.core.lte.uplink_rx) and the LTE / NR uplink sequences (nacw.core.lte.uplink, nacw.core.nr.uplink).

  * the base-sequence phase tables against srsRAN_4G lib/src/phy/common/zc_sequence.c (an independent transcription:
    SHA-256 of srsRAN's int8 tables, computed from its source on 2026-12-19, plus its first and last rows literally);
  * the Zadoff-Chu root q against srsRAN's float formula (zc_sequence_q), for every group, v and prime length used;
  * n_PN(ns), f_gh(ns) and v(ns) against a bit-serial Gold generator written from TS 36.211 7.2 / 5.5.1.3 / 5.5.2.1.1;
  * CP lengths (TS 36.211 Table 5.6-1, TS 38.211 5.3.1);
  * the null calibration of the RS test (Rayleigh-randomised phases: <= the Beta bound) and of the comb F test, on
    noise and on constant-modulus QPSK inputs; why the randomisation is there (phases alone exceed the bound);
  * the front end measures the LTE half-subcarrier shift and the NR grid; the LTE-M helper returns per-row detections;
  * NumPy / CuPy agreement of the RS scores (gpu).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from nacw.core.lte import uplink as U
from nacw.core.lte import uplink_rx as rx
from nacw.core.nr import uplink as N

SRSRAN_SHA256 = {
    "lte12": "e2b12bc6356d4f642f9643614f950bbb92ac3d85169675729a37d7b96aa775f4",
    "lte24": "98520699b23c497987e3a86b27cc0e9a7ed9719cbb5ad3fe7880187e42466de3",
    "nr6": "6fa4003de33de1d7bddf60364ea59cc2250c8d4bd1d678e3839709e17cfd76da",
    "nr12": "a34fae61959547fb7cb5220b3d47f535db8a316babc7c8adb5bd3d85d797c121",
    "nr18": "f8b7b96d905af55af359582706a6248b5298479ff61a10667f131c0edda0761a",
    "nr24": "e82262655866e2455536067d3f439750b85e566d9c87152c57c926e1ce06d467",
}
SRSRAN_ROWS = {   # zc_sequence.c, rows u = 0 and u = 29
    "lte12": ([-1, 1, 3, -3, 3, 3, 1, 1, 3, 1, -3, 3], [3, -3, -3, -1, -1, -3, -1, 3, -3, 3, 1, -1]),
    "nr6": ([-3, -1, 3, 3, -1, -3], [1, 1, -3, 1, -1, -1]),
    "nr12": ([-3, 1, -3, -3, -3, 3, -3, -1, 1, 1, 1, -3], [-3, 3, -3, 3, -3, -3, 3, -1, -1, 1, 3, -3]),
}


def _tables():
    return {"lte12": U.PHI_12, "lte24": U.PHI_24, "nr6": N.PHI[6], "nr12": N.PHI[12], "nr18": N.PHI[18], "nr24": N.PHI[24]}


def test_phase_tables_equal_srsran():
    for name, t in _tables().items():
        assert t.shape == (30, int(name[3:] if name.startswith("lte") else name[2:]))
        assert hashlib.sha256(np.ascontiguousarray(t, dtype=np.int8).tobytes()).hexdigest() == SRSRAN_SHA256[name], name
    for name, (r0, r29) in SRSRAN_ROWS.items():
        t = _tables()[name]
        assert list(t[0]) == r0 and list(t[29]) == r29
    assert not np.array_equal(U.PHI_12, N.PHI[12]) and not np.array_equal(U.PHI_24, N.PHI[24])   # NR's own tables


def test_zc_root_equals_srsran_float_formula():
    def srsran_q(u, v, n):                      # zc_sequence.c zc_sequence_q (float arithmetic)
        q_hat = np.float32(n) * (u + 1) / np.float32(31)
        q = q_hat + 0.5 + v if int(2 * q_hat) % 2 == 0 else q_hat + 0.5 - v
        return int(q)
    for m in U.ALLOWED_M:
        if m < 36:
            continue
        n = U.largest_prime_below(m)
        for u in range(30):
            for v in (0, 1):
                assert U.zc_q(u, v, n) == srsran_q(u, v, n), (m, u, v)


def test_base_sequences_constant_modulus_and_zc_autocorrelation():
    for m in (12, 24, 36, 72, 300):
        for u in (0, 7, 29):
            r = U.base_sequence(u, 0, m)
            assert np.allclose(np.abs(r), 1.0)
    n = U.largest_prime_below(300)
    x = U.base_sequence(5, 1, 300)[:n]
    ac = np.abs(np.fft.ifft(np.fft.fft(x) * np.conj(np.fft.fft(x))))
    assert ac[0] == pytest.approx(n, rel=1e-6) and ac[1:].max() < 1e-6 * n
    for mz in (6, 12, 18, 24, 30, 36, 144):
        assert np.allclose(np.abs(N.base_sequence(3, 0, mz)), 1.0)
    t, lab = U.bank(72)
    assert t.shape == (60, 72) and list(lab[:4]) == [0, 1, 2, 3]
    t, lab = N.comb_bank(24)
    assert t.shape == (30, 12) and list(lab[:3]) == [0, 2, 4]


def _gold_serial(c_init: int, n: int) -> np.ndarray:
    x1 = [1] + [0] * 30
    x2 = [(c_init >> i) & 1 for i in range(31)]
    for k in range(1600 + n):
        x1.append((x1[k + 3] + x1[k]) % 2)
        x2.append((x2[k + 3] + x2[k + 2] + x2[k + 1] + x2[k]) % 2)
    return np.array([(x1[k + 1600] + x2[k + 1600]) % 2 for k in range(n)])


def test_hopping_patterns_against_a_serial_gold_generator():
    for pci in (0, 31, 100, 503):
        c = _gold_serial(pci // 30, 160)
        assert np.array_equal(U.f_gh(pci), [sum(int(c[8 * ns + i]) << i for i in range(8)) % 30 for ns in range(20)])
        c = _gold_serial((pci // 30) * 32 + pci % 30, 8 * 7 * 20)
        assert np.array_equal(U.n_pn(pci), [sum(int(c[56 * ns + i]) << i for i in range(8)) for ns in range(20)])
        assert np.array_equal(U.v_hop(pci), c[:20])
        assert U.group_of(pci, 3) == pci % 30
        assert U.group_of(pci, 3, group_hopping=True) == (int(U.f_gh(pci)[3]) + pci % 30) % 30


def test_cyclic_prefixes():
    assert rx.numerology(15e3, 2048).cp == (160,) + (144,) * 6                # TS 36.211 Table 5.6-1 (Ts)
    assert rx.numerology(15e3, 128).cp == (10,) + (9,) * 6
    n30 = rx.numerology(30e3, 1024)                                            # 30.72 MSps: 2.34 / 2.86 us
    assert n30.cp == (88,) + (72,) * 13 and n30.period == 15360
    assert rx.numerology(15e3, 512).period == 3840
    assert rx.allowed_widths(25)[:8] == (12, 24, 36, 48, 60, 72, 96, 108)


def test_log_beta_sf_equals_scipy():
    from scipy import stats
    for W, L, F in ((2, 12, 0.5), (5, 120, 0.2), (10, 300, 0.12)):
        assert math.exp(rx.log_beta_sf(F, W, L)) == pytest.approx(stats.beta.sf(F, W, L - W), rel=1e-9)
    R = np.array([0.1, 0.5, 0.9])
    assert np.allclose(np.exp(rx.log_f_cdf(R, 36)), stats.f.cdf(R, 36, 36), rtol=1e-9)


def _null_front(g):
    num = rx.numerology(15e3, 512)
    B, S, K = g.shape
    return rx.UlFront(num, num.fs, np.arange(K) - K // 2, g.astype(np.complex64), np.ones((B, S), bool), np.zeros((B, S)),
                      np.zeros(S, int), np.zeros(B), np.zeros(B), np.zeros(B), np.zeros(B), 1.0)


def _lam(g, M, bank, spacing=1):
    fe = _null_front(g)
    S = g.shape[1]
    hyp = rx.Hypotheses(np.zeros(S, int), np.arange(S), np.full(S, 2), np.full(S, M), np.ones((1, S), int))
    sc = rx.rs_scores(fe, hyp, bank, 60, spacing=spacing)
    return sc.lam[:, sc.lam.sum(axis=0) > 0], fe, hyp


@pytest.mark.parametrize("M,bank,spacing", [(12, U.bank, 1), (24, U.bank, 1), (120, U.bank, 1), (24, N.comb_bank, 2)])
def test_rs_test_is_calibrated_on_noise_and_constant_modulus_inputs(M, bank, spacing):
    rng = np.random.default_rng(M + spacing)
    S, K = 4000, 128
    gauss = (rng.standard_normal((1, S, K)) + 1j * rng.standard_normal((1, S, K))) / np.sqrt(2)
    qpsk = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (1, S, K)) + rng.uniform(0, 2 * np.pi, K)))
    for g in (gauss, qpsk):
        lam, _, _ = _lam(g, M, bank, spacing)
        n = lam.size
        for t, p in ((4.6, 0.01), (6.9, 1e-3)):
            k = int((lam >= t).sum())
            assert k <= n * p + 4 * math.sqrt(n * p), (M, t, k, n * p)          # within 4 sigma of the bound


def test_phases_alone_would_exceed_the_bound():
    """The reason for the Rayleigh randomisation: the Beta law applied to phases alone under-states the tail."""
    rng = np.random.default_rng(3)
    S, L, W = 200000, 12, 2
    y = np.exp(2j * np.pi * rng.random((S, L)))
    P = np.abs(np.fft.ifft(y, axis=1)) ** 2
    P /= P.sum(axis=1, keepdims=True)
    F = np.maximum(P + np.roll(P, -1, axis=1), 0).max(axis=1)
    lam = rx.rs_lambda(F, W, L)
    assert np.mean(lam >= 6.9) > 1.6e-3                                         # > 1.6 x the 1e-3 the bound claims


def test_comb_test_is_calibrated():
    rng = np.random.default_rng(5)
    g = (rng.standard_normal((1, 20000, 64)) + 1j * rng.standard_normal((1, 20000, 64))) / np.sqrt(2)
    fe = _null_front(g)
    S = g.shape[1]
    hyp = rx.Hypotheses(np.zeros(S, int), np.arange(S), np.full(S, 4), np.full(S, 36), np.ones((1, S), int))
    lc, _ = rx.comb_scores(fe, hyp)
    assert np.mean(lc >= 4.6) == pytest.approx(0.01, abs=0.0025)


def _lte_case(seed=3, snr=20.0):
    from nacw.synth.waveforms.lte_ul import SYNTH
    return SYNTH.case(np.random.default_rng(seed), snr)


def test_front_end_measures_the_lte_half_subcarrier_shift():
    c = _lte_case()
    band = rx.cut_bandwidth(c.bw_hz)
    res = U.search_pusch(c.iq, c.fs, band, fc_hz=c.fc_hz)
    assert res.log10_pfa < -10 and res.detections
    segs = sorted({d["segment"] for d in res.detections})
    g = rx.grid_offset(c.fc_hz, float(np.median(res.fe.cfo_hz[segs])))
    assert g["grid_class"].startswith("LTE") and g["grid_lte_like_hz"] < 600
    assert abs(abs(float(np.median(res.fe.cfo_hz[segs]))) - 7500) < 600         # the 7.5 kHz shift, seen as the grid offset


def test_lte_m_helper_returns_detections_per_row():
    c1, c2 = _lte_case(3), _lte_case(4)
    n = min(len(c1.iq), len(c2.iq))
    batch = np.stack([c1.iq[:n], np.zeros(n, np.complex64) + c2.iq[:n] * 0, c2.iq[:n]])
    out = U.pusch_transmissions(batch, c1.fs, band_hz=3.0e6)
    assert len(out) == 3 and out[0] and not out[1] and out[2]
    d = out[0][0]
    for k in ("t_subframe_s", "k0", "n_rb", "rb_start", "f_lo_hz", "u", "v", "n_cs", "slots", "lambda", "log10_p"):
        assert k in d
    assert {x["u"] for x in out[0]} <= set(c1.truth["u_set"])
    assert all(x["n_rb"] == c1.truth["n_rb"] for x in out[0])


@pytest.mark.gpu
def test_rs_scores_numpy_equals_cupy(cp):
    c = _lte_case(6)
    band = rx.cut_bandwidth(c.bw_hz)
    fe_n = rx.front_end(c.iq, c.fs, band, 15e3)
    fe_g = rx.front_end(cp.asarray(c.iq), c.fs, band, 15e3)
    assert fe_n.B == fe_g.B and fe_n.S == fe_g.S
    assert np.allclose(fe_n.cfo_hz, fe_g.cfo_hz, atol=2.0)
    hyp = rx.allocation_hypotheses(fe_n, U.ALLOWED_M)
    a = rx.rs_scores(fe_n, hyp, U.bank, 60)
    b = rx.rs_scores(fe_g, hyp, U.bank, 60)
    assert np.allclose(a.lam, b.lam, rtol=2e-3, atol=0.05)
