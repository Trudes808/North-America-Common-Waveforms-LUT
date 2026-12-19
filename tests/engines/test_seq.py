"""Reference-sequence generators (`nacw.core.seq`): every sequence against a property the standard promises, a second
source, or an independent algorithm.

Second sources used here:
* the catalog text itself (docs/catalog), read from the YAML, so the module constants cannot drift from it;
* transcriptions of srsRAN_4G's generators (gen_sss.c, pss_nr.c, sss_nr.c, dmrs_pbch.c, refsignal_dl.c,
  sequence.c; read on 2026-12-19), written in the loop style of that code, independent of the vectorised modules;
* IEEE 802.11 Annex I time-domain L-STF / L-LTF samples and the 17.3.5.5 127-bit scrambler sequence, as published
  (3 decimals), which agree with the catalog's frequency-domain values.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from nacw.core.seq import atsc, gold, lfsr, lte, nr, wifi, zc

CATALOG = Path(__file__).resolve().parents[2] / "docs" / "catalog"


@lru_cache(maxsize=4)
def _record(fname: str, rid: str) -> dict:
    d = yaml.safe_load((CATALOG / fname).read_text())
    return next(w for w in d["waveforms"] if w.get("id") == rid)


def _sync(rec: dict, name_start: str) -> dict:
    return next(s for s in rec["verify"]["sync"] if s["name"].startswith(name_start))


def _periodic_xcorr(a, b):
    return np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))


# ================================================================================================== LFSR / m-seq
def _naive_recurrence(taps, init, n):
    x = list(init)
    while len(x) < n:
        x.append(sum(x[len(x) - len(init) + t] for t in taps) % 2)
    return np.array(x[:n], np.uint8)


@pytest.mark.parametrize("taps,init", [((0, 3), [1] + [0] * 30), ((0, 1, 2, 3), [1, 0, 1] + [0] * 28),
                                       ((0, 4), [0, 1, 1, 0, 1, 1, 1]), ((0, 1, 3, 4, 6, 7), [0] * 7 + [1, 0])])
def test_recurrence_equals_naive(taps, init):
    assert np.array_equal(lfsr.recurrence(taps, init, 300), _naive_recurrence(taps, init, 300))


def test_fibonacci_galois_m_sequences():
    for poly in (0b1011, 0b10011, 0b100101, 0b10001001, 0b1000010001):      # primitive: x^3+x+1 .. x^9+x^4+1
        L = poly.bit_length() - 1
        f = np.asarray(lfsr.m_sequence(poly))
        assert lfsr.is_m_sequence(f)
        g = np.asarray(lfsr.galois(poly, 1, (1 << L) - 1))
        assert lfsr.is_m_sequence(g)
        # both forms satisfy the recurrence of the same characteristic polynomial
        taps = lfsr.poly_taps(poly)
        for s in (f, g):
            ext = np.concatenate([s, s])
            assert all(ext[i + L] == np.bitwise_xor.reduce(ext[[i + t for t in taps]]) for i in range(len(s)))
    assert not lfsr.is_m_sequence(lfsr.m_sequence(0b10101))          # x^4 + x^2 + 1 is not primitive
    st = 0b1101
    assert np.array_equal(lfsr.fibonacci(0b10011, st, 4), [1, 1, 0, 1])   # MSB of the state comes out first


def test_whiten_is_an_involution():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, (3, 50), dtype=np.uint8)
    s = lfsr.m_sequence(0b10001001)[:50]
    assert np.array_equal(lfsr.whiten(lfsr.whiten(b, s), s), b)


# ================================================================================================== Zadoff-Chu
@pytest.mark.parametrize("u,n", [(25, 63), (29, 63), (34, 63), (129, 839), (1, 139), (5, 31)])
def test_zadoff_chu_cazac(u, n):
    x = np.asarray(zc.zadoff_chu(u, n)).astype(np.complex128)
    assert np.allclose(np.abs(x), 1)
    assert np.allclose(np.abs(np.fft.fft(x)), np.sqrt(n), atol=1e-3)   # constant amplitude in frequency
    ac = np.abs(_periodic_xcorr(x, x))
    assert ac[0] == pytest.approx(n, rel=1e-5) and np.max(ac[1:]) < 1e-2   # ideal periodic autocorrelation


def test_zadoff_chu_conjugate_roots_and_batch():
    assert np.allclose(zc.zadoff_chu(34, 63), np.conj(zc.zadoff_chu(29, 63)), atol=1e-6)
    assert zc.zadoff_chu(np.array([[25, 29], [34, 1]]), 63).shape == (2, 2, 63)


# ================================================================================================== Gold c(n)
def _gold_loop(ci, n, Nc=1600):
    """srsRAN_4G sequence.c / sequence_test.c style: explicit x1, x2 arrays."""
    L = Nc + n + 31
    x1 = np.zeros(L, np.uint8)
    x2 = np.zeros(L, np.uint8)
    x1[0] = 1
    for i in range(31):
        x2[i] = (ci >> i) & 1
    for i in range(L - 31):
        x1[i + 31] = (x1[i + 3] + x1[i]) & 1
        x2[i + 31] = (x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) & 1
    return ((x1[Nc:Nc + n] + x2[Nc:Nc + n]) & 1).astype(np.int64)


def test_gold_equals_loop_definition():
    cis = [0, 1, 2, 3, 504, 12345, 0x12345678, 2 ** 31 - 1]
    got = gold.gold_c(np.array(cis), 300)
    for i, ci in enumerate(cis):
        assert np.array_equal(got[i], _gold_loop(ci, 300))
    assert np.array_equal(gold.gold_c(77, 50, offset=250), _gold_loop(77, 300)[250:])
    long = gold.gold_c(9, 3000)                                    # crosses the 1024 / 2048 cache sizes
    assert np.array_equal(long, _gold_loop(9, 3000))
    with pytest.raises(ValueError):
        gold.gold_c(2 ** 31, 4)


def test_gold_qpsk():
    q = gold.qpsk(np.array([0, 0, 0, 1, 1, 0, 1, 1], np.uint8))
    assert np.allclose(q * np.sqrt(2), [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])


# ================================================================================================== LTE
def test_lte_pss_matches_catalog_formula_and_properties():
    rec = _record("04_cellular.yaml", "lte_dl")
    assert "root u = 25, 29, 34" in _sync(rec, "PSS")["definition"]
    for nid2, u in enumerate((25, 29, 34)):
        n = np.arange(62)
        ref = np.where(n <= 30, np.exp(-1j * np.pi * u * n * (n + 1) / 63), np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63))
        assert np.allclose(lte.pss(nid2), ref, atol=2e-6)
    assert np.allclose(lte.pss(2), np.conj(lte.pss(1)), atol=1e-6)    # roots 29 and 34 = 63 - 29 are conjugates
    assert np.array_equal(lte.SYNC_BINS, np.r_[-31:0, 1:32])
    assert lte.k_to_bin(np.array([0, 35, 36, 71]), 6).tolist() == [-36, -1, 1, 36]


def _srsran_sss(cell_id):
    """Transcription of srsRAN_4G sync/gen_sss.c (generate_zsc_tilde, generate_m0m1, srsran_sss_generate)."""
    x = [0] * 31
    x[4] = 1
    s_t = x[:]
    for i in range(26):
        s_t[i + 5] = (s_t[i + 2] + s_t[i]) % 2
    c_t = x[:]
    for i in range(26):
        c_t[i + 5] = (c_t[i + 3] + c_t[i]) % 2
    z_t = x[:]
    for i in range(26):
        z_t[i + 5] = (z_t[i + 4] + z_t[i + 2] + z_t[i + 1] + z_t[i]) % 2
    s_t, c_t, z_t = ([1 - 2 * v for v in a] for a in (s_t, c_t, z_t))
    id1, id2 = cell_id // 3, cell_id % 3
    qp = id1 // 30
    q = (id1 + qp * (qp + 1) // 2) // 30
    mp = id1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    s = lambda m: [s_t[(i + m) % 31] for i in range(31)]  # noqa: E731
    c = lambda o: [c_t[(i + id2 + o) % 31] for i in range(31)]  # noqa: E731
    z = lambda m: [z_t[(i + m % 8) % 31] for i in range(31)]  # noqa: E731
    s0, s1, c0, c1, z0, z1 = s(m0), s(m1), c(0), c(3), z(m0), z(m1)
    sig0, sig5 = np.zeros(62), np.zeros(62)
    for i in range(31):
        sig0[2 * i], sig0[2 * i + 1] = s0[i] * c0[i], s1[i] * c1[i] * z0[i]
        sig5[2 * i], sig5[2 * i + 1] = s1[i] * c0[i], s0[i] * c1[i] * z1[i]
    return sig0, sig5


def test_lte_sss_against_srsran_and_identity_properties():
    for pci in (0, 1, 2, 89, 90, 91, 250, 377, 501, 503):
        a, b = _srsran_sss(pci)
        assert np.array_equal(lte.sss(pci // 3, pci % 3, 0), a)
        assert np.array_equal(lte.sss(pci // 3, pci % 3, 5), b)
    m0, m1 = lte.sss_m0_m1(np.arange(168))
    assert (m0[0], m1[0]) == (0, 1) and (m0[30], m1[30]) == (0, 2)
    assert len(set(zip(m0.tolist(), m1.tolist()))) == 168
    A, B = lte.sss_all(0), lte.sss_all(5)
    both = np.concatenate([A, B])
    assert len({r.tobytes() for r in both}) == 1008                  # every (PCI, subframe) distinct
    corr = A @ np.concatenate([A, B]).T / 62.0
    np.fill_diagonal(corr[:, :504], 0)
    assert np.max(np.abs(corr)) < 0.6                                # identity detection by correlation is unambiguous
    assert lte.sss(np.array([1, 2]), np.array([0, 2]), 0).shape == (2, 62)


def _srsran_crs(pci, ns, l, n_rb, port):
    """Transcription of srsRAN_4G refsignal_dl.c: c_init, m' = m + 110 - N_RB, v and the frequency index."""
    ncp = 1
    c_init = 1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + ncp
    c = _gold_loop(c_init, 4 * 110)
    vals, ks = [], []
    ref_idx = 0 if l == 0 else 1
    if port == 0:
        v = 0 if ref_idx % 2 == 0 else 3
    elif port == 1:
        v = 3 if ref_idx % 2 == 0 else 0
    elif port == 2:
        v = 0 if ns % 2 == 0 else 3
    else:
        v = 3 if ns % 2 == 0 else 0
    for i in range(2 * n_rb):
        mp = i + 110 - n_rb
        vals.append(((1 - 2 * c[2 * mp]) + 1j * (1 - 2 * c[2 * mp + 1])) / np.sqrt(2))
        ks.append(6 * i + (v + pci % 6) % 6)
    return np.array(vals), np.array(ks)


@pytest.mark.parametrize("pci,ns,l,n_rb,port", [(0, 0, 0, 6, 0), (1, 0, 4, 6, 0), (301, 7, 0, 25, 1),
                                                (503, 19, 4, 100, 1), (77, 3, 1, 50, 2), (77, 4, 1, 15, 3),
                                                (12, 10, 0, 110, 0)])
def test_lte_crs_against_srsran(pci, ns, l, n_rb, port):
    v, k = lte.crs(pci, ns, l, n_rb, port=port)
    rv, rk = _srsran_crs(pci, ns, l, n_rb, port)
    assert np.allclose(v, rv, atol=1e-6) and np.array_equal(k, rk)
    assert lte.crs_c_init(pci, ns, l) == 1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1


def test_lte_crs_batch_and_errors():
    v, k = lte.crs(np.arange(6), 0, 0, 6)
    assert v.shape == (6, 12) and k.shape == (6, 12)
    assert np.array_equal(k[:, 0], np.arange(6))                     # v_shift = PCI mod 6
    with pytest.raises(ValueError):
        lte.crs(0, 0, 2, 6, port=0)
    assert lte.crs_symbols(0) == (0, 4) and lte.crs_symbols(1, ncp=0) == (0, 3) and lte.crs_symbols(3) == (1,)


def test_lte_numerology_and_constants():
    rec = _record("04_cellular.yaml", "lte_dl")
    ofdm = rec["lut"]["ofdm"]
    for bw, nfft in ofdm["fft_size_by_bw"].items():
        n_rb = {"1.4": 6, "3": 15, "5": 25, "10": 50, "15": 75, "20": 100}[str(bw)]
        num = lte.numerology(n_rb)
        assert num["nfft"] == nfft and num["fs"] == pytest.approx(ofdm["sample_rate_msps_by_bw"][bw] * 1e6)
        assert num["cp_first"] == ofdm["cp_ts"]["normal_first"] * nfft // 2048
        assert num["cp_other"] == ofdm["cp_ts"]["normal_other"] * nfft // 2048
    integ = " ".join(rec["demod"]["integrity"])
    assert "1 port 0x0000, 2 ports 0xFFFF" in integ and "4 ports 0x5555" in integ
    assert lte.MIB_CRC_MASK == {1: 0, 2: 0xFFFF, 4: 0x5555}
    assert np.array_equal(lte.pbch_scrambling(17, 100), _gold_loop(17, 100))
    ks = " ".join(rec["verify"]["known_structure"])
    for cfi, word in lte.PCFICH_CFI_CODEWORDS.items():
        spaced = " ".join(word[i:i + 4] for i in range(0, 32, 4))
        assert f"CFI{cfi} {spaced}" in ks


# ================================================================================================== NR
def test_nr_pss_m_sequence_and_srsran():
    rec = _record("04_cellular.yaml", "nr_fr1_dl")
    assert "[1 1 1 0 1 1 0]" in _sync(rec, "NR PSS")["definition"]
    x = [0, 1, 1, 0, 1, 1, 1]                                        # srsRAN pss_nr.c: x[6..0] = 1 1 1 0 1 1 0
    for i in range(120):
        x.append((x[i + 4] + x[i]) % 2)
    x = np.array(x[:127])
    assert lfsr.is_m_sequence(x)
    for nid2 in range(3):
        ref = 1 - 2 * x[(np.arange(127) + 43 * nid2) % 127]
        assert np.array_equal(nr.pss(nid2), ref)
    P = np.asarray(nr.pss(np.arange(3))).astype(np.float64)
    G = P @ P.T
    assert np.allclose(np.diag(G), 127) and np.allclose(G[~np.eye(3, dtype=bool)], -1)   # shifts of one m-sequence


def test_nr_sss_against_srsran():
    x0 = [1, 0, 0, 0, 0, 0, 0]
    x1 = [1, 0, 0, 0, 0, 0, 0]
    for i in range(120):
        x0.append((x0[i + 4] + x0[i]) % 2)
        x1.append((x1[i + 1] + x1[i]) % 2)
    d0, d1 = 1 - 2 * np.array(x0[:127]), 1 - 2 * np.array(x1[:127])
    assert lfsr.is_m_sequence(np.array(x0[:127])) and lfsr.is_m_sequence(np.array(x1[:127]))
    for pci in (0, 1, 2, 335, 336, 500, 1007):
        id1, id2 = pci // 3, pci % 3
        m0 = (15 * (id1 // 112) + 5 * id2) % 127
        m1 = id1 % 112
        n = np.arange(127)
        assert np.array_equal(nr.sss(id1, id2), d0[(n + m0) % 127] * d1[(n + m1) % 127])
    S = np.asarray(nr.sss_all())
    assert len({r.tobytes() for r in S}) == 1008


def test_nr_pbch_dmrs_against_srsran():
    for pci, ssb, hf, lmax in ((0, 0, 0, 4), (1, 3, 1, 4), (500, 6, 0, 8), (1007, 7, 1, 8), (42, 2, 1, 8)):
        i = int(nr.i_ssb_bar(ssb, hf, lmax))
        ref_i = (ssb & 3) + 4 * hf if lmax == 4 else ssb & 7           # srsRAN dmrs_pbch.c
        assert i == ref_i
        cinit = (((ref_i + 1) * (pci // 4 + 1)) << 11) + ((ref_i + 1) << 6) + pci % 4
        c = _gold_loop(cinit, 288)
        r = ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2)
        assert np.allclose(nr.pbch_dmrs(pci, i), r, atol=1e-6)
        v = pci % 4                                                    # srsRAN mapping loops
        kl = [(1, k) for k in range(v, 240, 4)] + [(2, k) for k in range(v, 48, 4)] + \
             [(2, k) for k in range(192 + v, 240, 4)] + [(3, k) for k in range(v, 240, 4)]
        l, k = nr.pbch_dmrs_positions(pci)
        assert list(zip(l.tolist(), k.tolist())) == kl
        dl, dk = nr.pbch_data_positions(pci)
        assert len(dl) == 432 and not set(zip(dl.tolist(), dk.tolist())) & set(kl)
        assert set(dl.tolist()) == {1, 2, 3}


def test_nr_ssb_grid_and_bins():
    pbch = np.exp(1j * np.pi / 4 * (2 * np.arange(432) + 1)).astype(np.complex64)
    g = nr.ssb_grid(np.array([5, 6]), np.array([0, 3]), pbch=np.stack([pbch, pbch]))
    assert g.shape == (2, 4, 240)
    assert np.array_equal(g[0, 0, 56:183].real, nr.pss(2)) and np.all(g[0, 0, :56] == 0)
    assert np.array_equal(g[1, 2, 56:183].real, nr.sss(2, 0))
    l, k = nr.pbch_dmrs_positions(6)
    assert np.allclose(g[1, l, k], nr.pbch_dmrs(6, 3))
    l, k = nr.pbch_data_positions(5)
    assert np.allclose(g[0, l, k], pbch)
    assert np.count_nonzero(g[0]) == 127 + 127 + 576
    assert nr.ssb_bin(120) == 0 and np.array_equal(nr.ssb_bin(np.array([0, 239])), [-120, 119])


def test_nr_numerology():
    a = nr.numerology(30e3, 7.68e6)
    assert (a["nfft"], a["cp_other"], a["cp_first"]) == (256, 18, 22)
    b = nr.numerology(15e3, 30.72e6)
    assert (b["nfft"], b["cp_other"], b["cp_first"]) == (2048, 144, 160)    # = LTE's 2048 / 144 / 160 Ts
    with pytest.raises(ValueError):
        nr.numerology(30e3, 5e6)


# ================================================================================================== Wi-Fi
ANNEX_STF = [(0.023, 0.023), (-0.132, 0.002), (-0.013, -0.079), (0.143, -0.013), (0.092, 0.0), (0.143, -0.013),
             (-0.013, -0.079), (-0.132, 0.002), (0.046, 0.046), (0.002, -0.132), (-0.079, -0.013), (-0.013, 0.143),
             (0.0, 0.092), (-0.013, 0.143), (-0.079, -0.013), (0.002, -0.132), (0.046, 0.046)]
ANNEX_LTF_SYMBOL = [(0.156, 0.0), (-0.005, -0.120), (0.040, -0.111), (0.097, 0.083), (0.021, 0.028), (0.060, -0.088),
                    (-0.115, -0.055), (-0.038, -0.106), (0.098, -0.026), (0.053, 0.004), (0.001, -0.115),
                    (-0.137, -0.047), (0.024, -0.059), (0.059, -0.015), (-0.022, 0.161), (0.119, -0.004),
                    (0.062, -0.062)]
SCRAMBLER_17355 = ("00001110 11110010 11001001 00000010 00100110 00101110 10110110 00001100 11010100 11100111 "
                   "10110100 00101010 11111010 01010001 10111000 1111111")


def test_wifi_preamble_against_catalog_and_annex_i():
    rec = _record("05_wifi_bt_154_drones.yaml", "wifi_ofdm_80211ag")
    ltf_txt = _sync(rec, "L-LTF")["as_symbols"]
    cat = [int(v) for v in ltf_txt.split("=")[1].split(";")[0].replace(" ", "").split(",") if v]
    assert tuple(cat) == wifi.LLTF_VALUES
    stf_txt = _sync(rec, "L-STF")["as_symbols"]
    for k, c in wifi.LSTF_C.items():
        assert f"{k:+d}:{c:+d}".replace("+-", "-") in stf_txt.replace(" ", "")
    stf = np.asarray(wifi.lstf_time())
    assert np.allclose(stf, np.tile(stf[:16], 10))                    # 0.8 us periodicity
    win = stf[:17].copy()
    win[0] *= 0.5                                                      # Annex I applies a half-weight edge window
    assert np.max(np.abs(win - np.array([complex(*v) for v in ANNEX_STF]))) < 1e-3
    ltf = np.asarray(wifi.lltf_time())
    assert np.allclose(ltf[32:96], ltf[96:160]) and np.allclose(ltf[:32], ltf[64:96])   # GI2 + 2 x 3.2 us
    assert np.max(np.abs(ltf[32:49] - np.array([complex(*v) for v in ANNEX_LTF_SYMBOL]))) < 1e-3
    assert np.allclose(np.fft.fft(wifi.ltf_symbol()), wifi.lltf_freq(), atol=1e-5)
    assert np.allclose(np.fft.fft(stf[:64]), wifi.lstf_freq(), atol=1e-5)


def test_wifi_scrambler_and_pilot_polarity():
    seq = np.asarray(wifi.scrambler_sequence(127, 127))
    assert "".join(map(str, seq)) == SCRAMBLER_17355.replace(" ", "")     # IEEE 802.11 17.3.5.5
    assert lfsr.is_m_sequence(seq)
    assert np.array_equal(wifi.PILOT_POLARITY, 1 - 2 * seq.astype(np.int8))   # 17.3.5.10: p_n from the scrambler
    rec = _record("05_wifi_bt_154_drones.yaml", "wifi_ofdm_80211ag")
    txt = _sync(rec, "Pilot polarity")["as_symbols"]
    cat = [int(v) for v in txt.split("(")[0].replace(" ", "").split(",") if v]
    assert np.array_equal(wifi.PILOT_POLARITY, cat)
    p = wifi.pilots(130, first=0)
    assert p.shape == (130, 4) and np.array_equal(p[127], p[0]) and np.array_equal(p[4], [-1, -1, -1, 1])
    assert np.array_equal(wifi.PILOT_BINS, [-21, -7, 7, 21]) and wifi.DATA_BINS.size == 48
    assert 0 not in wifi.DATA_BINS and not set(wifi.PILOT_BINS) & set(wifi.DATA_BINS)


def test_wifi_scrambler_state_recovery_and_descramble():
    rng = np.random.default_rng(1)
    seeds = rng.integers(1, 128, 6)
    data = rng.integers(0, 2, (6, 200), dtype=np.uint8)
    data[:, :7] = 0                                                    # SERVICE: first 7 bits zero
    tx = data ^ np.asarray(wifi.scrambler_sequence(seeds, 200))
    out, state = wifi.descramble_ofdm(tx)
    assert np.array_equal(out, data)
    assert np.array_equal(wifi.scrambler_sequence(state, 5), np.asarray(wifi.scrambler_sequence(seeds, 12))[:, 7:])


def test_barker_and_selfsync_scrambler():
    rec = _record("05_wifi_bt_154_drones.yaml", "wifi_80211b_dsss")
    chips = [int(v) for v in _sync(rec, "Barker")["as_symbols"].split()]
    assert np.array_equal(wifi.barker11(), chips)
    b = np.asarray(wifi.barker11()).astype(int)
    ac = np.correlate(b, b, "full")
    assert ac[10] == 11 and np.max(np.abs(np.delete(ac, 10))) <= 1     # Barker property
    rng = np.random.default_rng(2)
    d = rng.integers(0, 2, (4, 333), dtype=np.uint8)
    for state in (0, 0b1101100, 0x7F):
        s = wifi.scramble_selfsync(d, state=state)
        assert np.array_equal(wifi.descramble_selfsync(s, state=state), d)
        assert np.array_equal(wifi.descramble_selfsync(s)[:, 7:], d[:, 7:])   # self-synchronising after 7 bits
    ones = wifi.scramble_selfsync(np.ones((1, 128), np.uint8), state=0b1011011)
    assert 30 < int(ones.sum()) < 98                                   # scrambled SYNC is not constant


def test_wifi_numerology():
    rec = _record("05_wifi_bt_154_drones.yaml", "wifi_ofdm_80211ag")
    o = rec["lut"]["ofdm"]
    n20 = wifi.legacy_numerology(20)
    assert n20["fs"] == float(o["sample_rate_hz"]) and n20["nfft"] == o["fft_size"] and n20["scs"] == float(o["scs_hz"])
    assert n20["t_sym"] * 1e6 == pytest.approx(o["symbol_us"]) and n20["gi_s"] * 1e6 == pytest.approx(o["cp_us"])
    assert wifi.legacy_numerology(10)["gi_s"] == pytest.approx(1.6e-6)
    assert wifi.legacy_numerology(5)["scs"] == pytest.approx(78125)


# ================================================================================================== ATSC
def test_atsc_pn_sequences_against_catalog():
    rec = _record("01_broadcast.yaml", "atsc_tv")
    hexv = _sync(rec, "Field sync PN511")["value_hex"].split()[0]
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(hexv), np.uint8))[:511]
    assert np.array_equal(atsc.pn511(), bits) and hexv == atsc.PN511_HEX
    p63 = _sync(rec, "Field sync PN63")["as_symbols"].split(";")[0]
    assert np.array_equal(atsc.pn63(), [int(c) for c in p63])
    assert lfsr.is_m_sequence(atsc.pn511()) and lfsr.is_m_sequence(atsc.pn63())
    assert "x^9 + x^7 + x^6 + x^4 + x^3 + x + 1" in _sync(rec, "Field sync PN511")["as_symbols"]
    assert _sync(rec, "VSB mode")["value_hex"] == f"{atsc.MODE_WORD:06X}"
    assert atsc.SYMBOL_RATE == pytest.approx(rec["lut"]["symbol_rate_hz"], abs=0.01)
    assert atsc.PILOT_FROM_EDGE_HZ == pytest.approx(309440.6, abs=0.1)


def test_atsc_field_sync_segment():
    f0, known = atsc.field_sync_segment(0)
    f1, _ = atsc.field_sync_segment(1)
    assert f0.shape == (832,) and int(known.sum()) == 728
    assert np.array_equal(f0[:4], atsc.SEGMENT_SYNC)
    assert np.array_equal(f0[4:515], 10.0 * atsc.pn511() - 5)
    assert np.array_equal(f0[515:578], f0[641:704]) and np.array_equal(f0[578:641], f0[515:578])
    assert np.array_equal(f1[578:641], -f0[578:641])                   # middle PN63 inverted in the second field
    assert np.array_equal(np.delete(f1, np.r_[578:641]), np.delete(f0, np.r_[578:641]))
    mode = (f0[704:728] > 0).astype(int)
    assert int("".join(map(str, mode)), 2) == 0x0A5F5A
    assert np.all(f0[~known] == 0)


# ================================================================================================== GPU
@pytest.mark.gpu
def test_seq_gpu_equal_numpy(cp):
    pairs = [
        (zc.zadoff_chu(np.array([25, 29]), 63), zc.zadoff_chu(np.array([25, 29]), 63, xp=cp)),
        (gold.gold_c(np.arange(40), 500), gold.gold_c(np.arange(40), 500, xp=cp)),
        (lte.pss(np.arange(3)), lte.pss(np.arange(3), xp=cp)),
        (lte.sss_all(5), lte.sss_all(5, xp=cp)),
        (lte.crs(np.arange(10), 3, 4, 25)[0], lte.crs(np.arange(10), 3, 4, 25, xp=cp)[0]),
        (lte.crs(np.arange(10), 3, 4, 25)[1], lte.crs(np.arange(10), 3, 4, 25, xp=cp)[1]),
        (nr.pss(1), nr.pss(1, xp=cp)), (nr.sss_all(), nr.sss_all(xp=cp)),
        (nr.pbch_dmrs(np.arange(8), np.arange(8)), nr.pbch_dmrs(np.arange(8), np.arange(8), xp=cp)),
        (nr.ssb_grid(np.arange(4), 2), nr.ssb_grid(np.arange(4), 2, xp=cp)),
        (wifi.lstf_time(), wifi.lstf_time(xp=cp)), (wifi.lltf_freq(), wifi.lltf_freq(xp=cp)),
        (wifi.pilots(9, 3), wifi.pilots(9, 3, xp=cp)),
        (wifi.scrambler_sequence(np.array([1, 93]), 300), wifi.scrambler_sequence(np.array([1, 93]), 300, xp=cp)),
        (atsc.field_sync_segment(1)[0], atsc.field_sync_segment(1, xp=cp)[0]),
        (lte.place(lte.pss(np.arange(3)), lte.SYNC_BINS, 128), lte.place(lte.pss(np.arange(3), xp=cp), lte.SYNC_BINS, 128)),
    ]
    for a, b in pairs:
        assert isinstance(b, cp.ndarray)
        assert np.allclose(np.asarray(a), cp.asnumpy(b), atol=1e-6)
    rng = np.random.default_rng(3)
    d = rng.integers(0, 2, (3, 100), dtype=np.uint8)
    s = wifi.scramble_selfsync(d, state=5)
    assert np.array_equal(cp.asnumpy(wifi.scramble_selfsync(cp.asarray(d), state=5)), s)
    assert np.array_equal(cp.asnumpy(wifi.descramble_selfsync(cp.asarray(s), state=5)), d)
    tx = d ^ wifi.scrambler_sequence(np.array([3, 50, 127]), 100)
    tx[:, :7] = np.asarray(wifi.scrambler_sequence(np.array([3, 50, 127]), 7))
    o1, s1 = wifi.descramble_ofdm(tx)
    o2, s2 = wifi.descramble_ofdm(cp.asarray(tx))
    assert np.array_equal(o1, cp.asnumpy(o2)) and np.array_equal(s1, cp.asnumpy(s2))
