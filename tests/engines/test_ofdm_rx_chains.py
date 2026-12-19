"""End-to-end receive chains of `nacw.core.dsp.ofdm_rx` on three numerologies, on synthetic signals built here from
`nacw.core.seq` (transmit side: IFFT through `fft_of`, CP pattern, a short multipath FIR inside the CP, CFO, AWGN,
a random start; one batch of rows with different channels, CFOs, offsets and identities per call).

* Wi-Fi 20 MHz (nfft 64, CP 16, 20 MSps): L-STF + L-LTF + an L-SIG-like BPSK symbol + QPSK / 16-QAM data symbols
  with pilots p_n x (1, 1, 1, -1) on bins -21, -7, 7, 21. Schmidl-Cox on the STF -> coarse CFO -> L-LTF fine
  timing -> lag-64 fine CFO -> LS channel from the 2 LTF repetitions -> ZF -> CPE + slope tracking -> decisions.
* LTE 1.4 MHz (nfft 128 at 1.92 MSps, CP 10 / 9, 72 subcarriers + DC): subframes 9, 0, 1 with PSS / SSS (FDD, slot 0
  symbols 6 / 5), CRS port 0 and QPSK elsewhere. CP timing -> fractional CFO -> PSS x 3 roots x 5 integer shifts ->
  SSS (PCI) with the PSS as channel reference -> CRS LS + frequency / time interpolation -> ZF -> QPSK decisions.
* NR SSB at 30 kHz on a 256 grid at 7.68 MSps (CP 22 / 18 from the catalog formula): slots of random QPSK with an
  SSB in slot symbols 2-5. CP timing -> fractional CFO -> NR PSS x 3 x 5 shifts -> SSS (PCI) -> PBCH DM-RS
  i_SSB blind detection (pilot coherence) -> DM-RS LS + frequency interpolation -> ZF -> PBCH QPSK decisions.

Numerology constants and where they come from (docs/catalog):
  Wi-Fi: 04/05 catalog record wifi_ofdm_80211ag: 20 MHz, 64-point FFT, 0.8 us GI (16 samples), L-STF 10 x 16
  samples, L-LTF = 1.6 us GI2 (32) + 2 x 64, pilots p_n x (1, 1, 1, -1) on -21, -7, 7, 21; cross-checked against
  `wifi.legacy_numerology()` and `len(wifi.lltf_time())` below.
  LTE: 04_cellular lte record: cp_ts normal_first 160 / normal_other 144 Ts, Ts = 1 / (15000 x 2048); at 1.92 MSps
  (16 Ts per sample) 10 / 9 samples; PSS last symbol of slots 0 and 10, SSS the symbol before (FDD); CRS port 0
  in l = 0 and 4. Cross-checked against `lte.numerology(6)`.
  NR: 04_cellular nr record cp_formula: Tc = 1 / (480e3 x 4096), kappa = 64, N_u = 2048 kappa 2^-mu,
  N_CP = 144 kappa 2^-mu (+ 16 kappa for l = 0 and 7 x 2^mu); SSB: PSS symbol 0, SSS symbol 2, k 56..182.
  Cross-checked against `nr.numerology(30e3, 7.68e6)`.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from nacw.core.backend import to_host, xp_of
from nacw.core.dsp import ofdm_rx as orx
from nacw.core.dsp import qam
from nacw.core.dsp._util import fft_of
from nacw.core.dsp.resample import mix

if importlib.util.find_spec("nacw.core.seq") is None:                  # the generators are written separately
    pytest.skip("nacw.core.seq is not there yet", allow_module_level=True)
from nacw.core.seq import lte, nr, wifi  # noqa: E402


# ============================================================================================ shared transmit side
def ofdm_tx(X, nfft, cp, first=0):
    """Frequency grids X (B, n_sym, nfft) in FFT order -> time rows (B, total) with the CP pattern; IFFT scaled 1/nfft."""
    t = fft_of(X).ifft(X, axis=-1).astype(np.complex64)
    lay = orx.symbol_layout(X.shape[1], nfft, cp, first)
    out = np.zeros((X.shape[0], lay.total), dtype=np.complex64)
    for i in range(X.shape[1]):
        c, s = int(lay.cp_len[i]), int(lay.cp_start[i])
        out[:, s: s + c] = t[:, i, nfft - c:]
        out[:, s + c: s + c + nfft] = t[:, i]
    return out


def multipath(B, max_delay, rng):
    """(B, max_delay + 1) FIR taps: a path at delay 0 and two later ones at random delays 1..max_delay, random
    complex gains (the first path strongest), unit energy."""
    h = np.zeros((B, max_delay + 1), dtype=np.complex128)
    h[:, 0] = rng.uniform(0.8, 1.0, B) * np.exp(2j * np.pi * rng.random(B))
    for mag in (0.4, 0.2):
        d = rng.integers(1, max_delay + 1, B)
        h[np.arange(B), d] += mag * rng.uniform(0.5, 1.0, B) * np.exp(2j * np.pi * rng.random(B))
    return (h / np.sqrt((np.abs(h) ** 2).sum(axis=1, keepdims=True))).astype(np.complex64)


def impair(x, taps, cfo, fs, snr_db, sig_power, rng):
    y = np.zeros_like(x)
    N = x.shape[1]
    for d in range(taps.shape[1]):
        y[:, d:] += taps[:, d: d + 1] * x[:, : N - d]
    n = np.arange(N)
    y = y * np.exp(2j * np.pi * cfo[:, None] * n[None, :] / fs)
    s = np.sqrt(sig_power / 10 ** (snr_db / 10) / 2)
    return (y + s * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))).astype(np.complex64)


def place_rows(frames, offsets, N):
    rows = np.zeros((frames.shape[0], N), dtype=np.complex64)
    for b in range(frames.shape[0]):
        rows[b, offsets[b]: offsets[b] + frames.shape[1]] = frames[b]
    return rows


def _np(a):
    return to_host(a)


# ============================================================================================ Wi-Fi 20 MHz
WIFI_FS = 20e6
WIFI_USED = np.r_[-26:0, 1:27]
WIFI_SCHEMES = ("qpsk", "16qam")
WIFI_BACKOFF = 8


def wifi_scheme(i):
    return "bpsk" if i == 0 else WIFI_SCHEMES[(i - 1) % len(WIFI_SCHEMES)]


def wifi_scene(B, n_data, snr_db, seed, max_delay=6, cfo_max=120e3):
    rng = np.random.default_rng(seed)
    n_sym = 1 + n_data
    X = np.zeros((B, n_sym, 64), dtype=np.complex64)
    X[:, :, np.asarray(wifi.PILOT_BINS) % 64] = wifi.pilots(n_sym, first=0)
    bits = []
    dcol = np.asarray(wifi.DATA_BINS) % 64
    for i in range(n_sym):
        sch = wifi_scheme(i)
        b = rng.integers(0, 2, (B, 48 * qam.bits_per_symbol(sch)), dtype=np.uint8)
        X[:, i, dcol] = qam.map_bits(b, sch, "ieee80211")
        bits.append(b)
    pre = np.concatenate([wifi.lstf_time(), wifi.lltf_time()])
    frame = np.concatenate([np.broadcast_to(pre, (B, pre.size)), ofdm_tx(X, 64, 16)], axis=1)
    off = rng.integers(40, 240, B)
    rows = place_rows(frame, off, 240 + frame.shape[1] + 120)
    taps = multipath(B, max_delay, rng)
    cfo = rng.uniform(-cfo_max, cfo_max, B)
    cfo[: min(B, 3)] = [37e3, -52e3, 81.5e3][: min(B, 3)]                # tens of kHz
    y = impair(rows, taps, cfo, WIFI_FS, snr_db, float(np.mean(np.abs(frame) ** 2)), rng)
    return y, dict(off=off, s_ltf=off + 160, cfo=cfo, X=X, bits=bits, taps=taps)


def wifi_rx(y, n_data):
    xp = xp_of(y)
    fs = WIFI_FS
    rs = orx.repeat_sync(y, 16, 48, fs=fs)
    y1 = mix(y, -xp.nan_to_num(rs.cfo_hz), fs)
    ft = orx.fine_sync(y1, wifi.lltf_time(xp=xp), center=rs.start + 160, half_width=48)
    fo, ltf_nc = orx.lag_cfo(y1, ft.start + 24, 64, 64, fs)
    cfo = xp.nan_to_num(rs.cfo_hz) + fo
    g_ltf, _ = orx.extract_symbols(y, ft.start, 2, 64, (32, 0), cfo_hz=cfo, fs=fs, backoff=WIFI_BACKOFF,
                                   used_bins=WIFI_USED)
    H, nv = orx.channel_from_training(g_ltf, wifi.lltf_freq(xp=xp)[xp.asarray(WIFI_USED % 64)])
    g, ok = orx.extract_symbols(y, ft.start + 160, 1 + n_data, 64, 16, cfo_hz=cfo, fs=fs, backoff=WIFI_BACKOFF,
                                used_bins=WIFI_USED)
    xe, nvar = orx.equalize(g, H, noise_var=nv)
    pc = orx.bins_to_cols(np.asarray(wifi.PILOT_BINS), WIFI_USED)
    xe, ph, sl = orx.track_common_phase(xe, pc, wifi.pilots(1 + n_data, first=0, xp=xp),
                                        weights=xp.abs(H) ** 2, grid_bins=WIFI_USED, slope=True)
    dc = xp.asarray(orx.bins_to_cols(np.asarray(wifi.DATA_BINS), WIFI_USED))
    return dict(rs=rs, ft=ft, cfo=cfo, H=H, nv=nv, data=xe[..., dc], nvar=nvar[..., dc], phase=ph, slope=sl,
                ok=ok, ltf_ncorr=ltf_nc)


def wifi_decisions(r, n_sym):
    return [_np(qam.demap_hard(r["data"][:, i], wifi_scheme(i), "ieee80211")) for i in range(n_sym)]


def test_wifi_numerology_matches_catalog():
    num = wifi.legacy_numerology(20)
    assert num["nfft"] == 64 and num["cp"] == 16 and num["fs"] == WIFI_FS
    assert wifi.lstf_time().shape == (160,) and wifi.lltf_time().shape == (160,)
    # L-STF period 16, L-LTF = GI2 (last 32 samples of the long symbol) + 2 identical long symbols
    stf, ltf = wifi.lstf_time(), wifi.lltf_time()
    np.testing.assert_allclose(stf[16:], stf[:-16], atol=1e-6)
    np.testing.assert_allclose(ltf[32:96], ltf[96:160], atol=1e-6)
    np.testing.assert_allclose(ltf[:32], ltf[64:96], atol=1e-6)
    np.testing.assert_allclose(fft_of(ltf).fft(ltf[32:96]), wifi.lltf_freq(), atol=1e-5)   # IFFT scaled 1/64


@pytest.mark.parametrize("snr_db", [25.0])
def test_wifi_chain(snr_db):
    B, n_data = 24, 6
    y, t = wifi_scene(B, n_data, snr_db, seed=1)
    r = wifi_rx(y, n_data)
    assert r["rs"].found.all()
    err = r["ft"].start - t["s_ltf"]
    assert np.all((err >= -1) & (err <= 2)), err                        # first path is the strongest
    assert np.all(err <= WIFI_BACKOFF) and np.all(err - WIFI_BACKOFF >= 6 - 16)   # CP-safe FFT windows
    assert np.all(r["ft"].metric > 0.8)
    assert np.all(np.abs(r["rs"].cfo_hz - t["cfo"]) < 15e3)
    assert np.all(np.abs(r["cfo"] - t["cfo"]) < 3e3), r["cfo"] - t["cfo"]
    assert np.all(r["ltf_ncorr"] > 0.95)
    assert r["ok"].all()
    dec = wifi_decisions(r, 1 + n_data)
    for i in range(1 + n_data):
        if wifi_scheme(i) in ("bpsk", "qpsk"):
            assert np.array_equal(dec[i], t["bits"][i]), (i, np.sum(dec[i] != t["bits"][i]))
    n16 = sum(int(np.sum(dec[i] != t["bits"][i])) for i in range(1 + n_data) if wifi_scheme(i) == "16qam")
    assert n16 <= 0.001 * B * 48 * 4 * n_data
    # noise variance from the 2 LTF repetitions ~ the true per-RE noise (64 x per-sample variance)
    sig_p = float(np.mean(np.abs(np.concatenate([wifi.lstf_time(), wifi.lltf_time()])) ** 2))
    true_nv = 64 * sig_p / 10 ** (snr_db / 10)
    assert 0.6 * true_nv < float(np.median(r["nv"])) < 1.6 * true_nv
    # soft demapping works with the returned per-RE variance
    llr = qam.demap_soft(r["data"][:, 1], "qpsk", "ieee80211", noise_var=r["nvar"][:, 1])
    assert np.array_equal((llr < 0).astype(np.uint8), t["bits"][1])


def test_wifi_16qam_error_free_and_evm_falls_with_snr():
    B, n_data = 16, 4
    evm = []
    for snr in (10.0, 20.0, 32.0):
        y, t = wifi_scene(B, n_data, snr, seed=2)
        r = wifi_rx(y, n_data)
        X = t["X"][:, :, np.asarray(wifi.DATA_BINS) % 64]
        evm.append(float(np.mean(orx.reference_quality(r["data"], X).evm)))
        if snr == 32.0:
            dec = wifi_decisions(r, 1 + n_data)
            for i in range(1 + n_data):
                assert np.array_equal(dec[i], t["bits"][i]), (i, wifi_scheme(i))
    assert evm[0] > evm[1] > evm[2], evm
    assert evm[2] < 0.08


# ============================================================================================ LTE 1.4 MHz
LTE_NRB = 6
LTE_FS = 1.92e6
LTE_NFFT = 128
LTE_PAT = (10, 9, 9, 9, 9, 9, 9)
LTE_BACKOFF = 3
LTE_USED = np.asarray(lte.k_to_bin(np.arange(12 * LTE_NRB), LTE_NRB))
LTE_PSS_USEFUL = int(orx.symbol_layout(14, LTE_NFFT, LTE_PAT).useful_start[6])   # 832: slot 0 symbol 6
LTE_CRS = ((0, 0, 0), (4, 0, 4), (7, 1, 0), (11, 1, 4))                         # (subframe symbol, slot, l)


def lte_scene(B, snr_db, seed, max_delay=3, int_shifts=(-2, -1, 1, 2, 0)):
    rng = np.random.default_rng(seed)
    pci = rng.integers(0, 504, B)
    n_id1, n_id2 = pci // 3, pci % 3
    sfs = (9, 0, 1)
    n_sym = 14 * len(sfs)
    X = np.zeros((B, n_sym, LTE_NFFT), dtype=np.complex64)
    data = np.ones((B, n_sym, 72), dtype=bool)
    col = LTE_USED % LTE_NFFT
    rows_b = np.arange(B)[:, None]
    for j, sf in enumerate(sfs):
        for s in range(14):
            ns, l = 2 * sf + s // 7, s % 7
            i = 14 * j + s
            if l in (0, 4):
                v, k = lte.crs(pci, ns, l, LTE_NRB, port=0)
                X[rows_b, i, col[k]] = v
                data[rows_b, i, k] = False
            if sf == 0 and s in (5, 6):
                seqv = lte.sss(n_id1, n_id2, 0) if s == 5 else lte.pss(n_id2)
                X[:, i, np.asarray(lte.SYNC_BINS) % LTE_NFFT] = seqv
                data[:, i, :] = False
    qp = qam.map_bits(rng.integers(0, 2, (B, n_sym, 72 * 2), dtype=np.uint8), "qpsk", "3gpp")
    Xu = X[:, :, col]
    Xu[data] = qp[data]
    X[:, :, col] = Xu
    tx = ofdm_tx(X, LTE_NFFT, LTE_PAT)
    off = rng.integers(1100, 1800, B)
    frames = np.stack([tx[b, off[b]: off[b] + 3600] for b in range(B)])
    taps = multipath(B, max_delay, rng)
    k_int = rng.choice(np.asarray(int_shifts), B)
    k_int[: min(B, 4)] = [-2, -1, 1, 2][: min(B, 4)]
    cfo = k_int * 15e3 + rng.uniform(-5e3, 5e3, B)
    y = impair(frames, taps, cfo, LTE_FS, snr_db, float(np.mean(np.abs(tx) ** 2)), rng)
    sf0 = 1920 - off                                                     # CP start of subframe 0 in the row
    return y, dict(pci=pci, n_id2=n_id2, cfo=cfo, k_int=k_int, sf0=sf0, X=X[:, 14:28], data=data[:, 14:28], taps=taps)


def _ifft_templates(Xf):
    return fft_of(Xf).ifft(Xf, axis=-1).astype(np.complex64)


def lte_rx(y):
    xp = xp_of(y)
    fs = LTE_FS
    cs = orx.cp_sync(y, LTE_NFFT, LTE_PAT, fs)
    y1 = mix(y, -cs.cfo_hz, fs)
    tmpl = _ifft_templates(lte.place(lte.pss(np.arange(3), xp=xp), lte.SYNC_BINS, LTE_NFFT, xp=xp))
    ft = orx.fine_sync(y1, tmpl, shifts=range(-2, 3), nfft=LTE_NFFT, fs=fs)
    n_id2 = ft.template
    cfo = cs.cfo_hz + ft.shift * (fs / LTE_NFFT)
    sf0 = ft.start - LTE_PSS_USEFUL
    g, ok = orx.extract_symbols(y, sf0, 14, LTE_NFFT, LTE_PAT, cfo_hz=cfo, fs=fs, backoff=LTE_BACKOFF,
                                used_bins=LTE_USED)
    # SSS with the PSS as channel reference -> N_ID1 -> PCI
    sc = xp.asarray(orx.bins_to_cols(np.asarray(lte.SYNC_BINS), LTE_USED))
    hp = g[:, 6][:, sc] / lte.pss(to_host(n_id2), xp=xp)
    z = g[:, 5][:, sc] * xp.conj(hp) / xp.maximum(xp.abs(hp) ** 2, 1e-12)
    cand = lte.sss_all(0, xp=xp)[3 * xp.arange(168)[None, :] + n_id2[:, None]]        # (B, 168, 62)
    n_id1, sss_score, sss_second, _ = orx.match_sequences(z, cand, coherent=True)
    pci = 3 * n_id1 + n_id2
    # CRS port 0 (columns = k: the used map is ascending in k); identities go to the host-cached generators
    vs, ks = zip(*[lte.crs(to_host(pci), ns, l, LTE_NRB, port=0, xp=xp) for _, ns, l in LTE_CRS])
    ref_vals, ref_cols = xp.stack(vs, axis=1), xp.stack(ks, axis=1)
    H, h_ls, okp = orx.channel_from_pilots(g, LTE_USED, [s for s, _, _ in LTE_CRS], ref_cols, ref_vals)
    nv = orx.pilot_noise_var(h_ls, xp.asarray(LTE_USED)[ref_cols], okp, axis=-2)
    xe, nvar = orx.equalize(g, H, noise_var=nv)
    pss_q = orx.reference_quality(xe[:, 6][:, sc], lte.pss(to_host(n_id2), xp=xp))
    return dict(cs=cs, ft=ft, n_id2=n_id2, cfo=cfo, sf0=sf0, pci=pci, sss_score=sss_score, sss_second=sss_second,
                H=H, nv=nv, xe=xe, nvar=nvar, ok=ok, pss_q=pss_q,
                crs_coherence=orx.pilot_coherence(h_ls, okp, axis=-2))


def _qpsk_errors(xe, X, mask):
    xe, X, mask = _np(xe), _np(X), _np(mask)
    bad = (np.sign(xe.real) != np.sign(X.real)) | (np.sign(xe.imag) != np.sign(X.imag))
    return int(np.sum(bad & mask))


def test_lte_numerology_matches_catalog():
    num = lte.numerology(LTE_NRB)
    ts_per_sample = 15000 * 2048 / LTE_FS                                # Ts = 1 / (15000 x 2048)
    assert num["nfft"] == LTE_NFFT and num["fs"] == LTE_FS and num["n_symb_slot"] == 7
    assert num["cp_first"] == 160 / ts_per_sample == LTE_PAT[0]
    assert num["cp_other"] == 144 / ts_per_sample == LTE_PAT[1]
    assert orx.symbol_layout(7, LTE_NFFT, LTE_PAT).total == int(0.5e-3 * LTE_FS)


def test_lte_chain():
    B = 16
    y, t = lte_scene(B, 25.0, seed=3)
    r = lte_rx(y)
    assert np.array_equal(r["n_id2"], t["n_id2"])
    assert np.array_equal(r["pci"], t["pci"])
    assert np.all(r["sss_score"] > 0.8) and np.all(r["sss_second"] < 0.5)
    err = r["sf0"] - t["sf0"]
    assert np.all((err >= -1) & (err <= 1)), err
    assert np.all(np.abs(r["cfo"] - t["cfo"]) < 300.0), r["cfo"] - t["cfo"]
    assert np.array_equal(r["ft"].shift, t["k_int"])
    assert set(t["k_int"][:4].tolist()) == {-2, -1, 1, 2}
    # coarse CP timing lands on a symbol boundary of the slot (pattern phase may be off by whole symbols)
    bounds = orx.symbol_layout(7, LTE_NFFT, LTE_PAT).cp_start
    d = (r["cs"].start - t["sf0"]) % 960
    assert np.all(np.min(np.abs(d[:, None] - np.r_[bounds, 960][None, :]), axis=1) <= 2), d
    assert np.all(r["cs"].metric > 0.5)
    assert r["ok"].all()
    assert _qpsk_errors(r["xe"], t["X"][:, :, LTE_USED % LTE_NFFT], t["data"]) == 0
    assert np.all(r["pss_q"].snr_db > 12)
    assert np.all(r["crs_coherence"] > 0.8)


def test_lte_evm_falls_with_snr():
    evm = []
    for snr in (8.0, 18.0, 30.0):
        y, t = lte_scene(8, snr, seed=4)
        r = lte_rx(y)
        assert np.array_equal(r["pci"], t["pci"])
        q = orx.reference_quality(r["xe"].reshape(8, -1), t["X"][:, :, LTE_USED % LTE_NFFT].reshape(8, -1),
                                  valid=t["data"].reshape(8, -1))
        evm.append(float(np.mean(q.evm)))
    assert evm[0] > evm[1] > evm[2], evm


# ============================================================================================ NR SSB, 30 kHz
NR_FS = 7.68e6
NR_SCS = 30e3
NR_BACKOFF = 4


def nr_numerology(fs=NR_FS, mu=1):
    """N_u and the CP pattern of one slot from the catalog formula (Tc = 1 / (480e3 4096), kappa = 64)."""
    tc, kappa = 1.0 / (480e3 * 4096), 64
    per = fs * tc
    n_u = 2048 * kappa * 2.0 ** -mu * per
    cp_short = 144 * kappa * 2.0 ** -mu * per
    cp_long = (144 * kappa * 2.0 ** -mu + 16 * kappa) * per
    sub = [cp_long if l in (0, 7 * 2 ** mu) else cp_short for l in range(14 * 2 ** mu)]   # one subframe
    for v in (n_u, cp_short, cp_long):
        assert abs(v - round(v)) < 1e-9
    return int(round(n_u)), tuple(int(round(v)) for v in sub[:14])


NR_NFFT, NR_PAT = nr_numerology()
NR_BINS = np.asarray(nr.ssb_bin(np.arange(240)))
NR_SSB_SYM = 2                                                            # case C: first SSB symbol of the slot
NR_PSS_USEFUL = int(orx.symbol_layout(14, NR_NFFT, NR_PAT).useful_start[NR_SSB_SYM])
NR_SLOT = orx.symbol_layout(14, NR_NFFT, NR_PAT).total


def nr_scene(B, snr_db, seed, max_delay=8, int_shifts=(-2, -1, 1, 2, 0)):
    rng = np.random.default_rng(seed)
    pci = rng.integers(0, 1008, B)
    ibar = rng.integers(0, 8, B)
    n_slots = 3
    n_sym = 14 * n_slots
    col = NR_BINS % NR_NFFT
    X = np.zeros((B, n_sym, NR_NFFT), dtype=np.complex64)
    X[:, :, col] = qam.map_bits(rng.integers(0, 2, (B, n_sym, 480), dtype=np.uint8), "qpsk", "3gpp")
    pbch = qam.map_bits(rng.integers(0, 2, (B, 864), dtype=np.uint8), "qpsk", "3gpp")
    ssb = np.asarray(nr.ssb_grid(pci, ibar, pbch=pbch))                    # (B, 4, 240)
    s0 = 14 + NR_SSB_SYM
    X[:, s0: s0 + 4, :] = 0
    for i in range(4):
        X[:, s0 + i, col] = ssb[:, i]
    tx = ofdm_tx(X, NR_NFFT, NR_PAT)
    ssb_tx = NR_SLOT + NR_PSS_USEFUL                                      # PSS useful start in the 3-slot block
    off = rng.integers(ssb_tx - 1500, ssb_tx - 150, B)
    frames = np.stack([tx[b, off[b]: off[b] + 5000] for b in range(B)])
    taps = multipath(B, max_delay, rng)
    k_int = rng.choice(np.asarray(int_shifts), B)
    k_int[: min(B, 4)] = [-2, -1, 1, 2][: min(B, 4)]
    cfo = k_int * NR_SCS + rng.uniform(-10e3, 10e3, B)
    y = impair(frames, taps, cfo, NR_FS, snr_db, float(np.mean(np.abs(tx) ** 2)), rng)
    return y, dict(pci=pci, n_id2=pci % 3, ibar=ibar, cfo=cfo, k_int=k_int, pss=ssb_tx - off, ssb=ssb, taps=taps)


def _by_symbol(l, k, values, xp):
    """Per-row DM-RS (l, k, value) lists (B, 144) -> (cols (B, 3, 60) -1 padded, values (B, 3, 60)) for SSB
    symbols 1, 2, 3 (60, 24 and 60 REs), sorted by k within a symbol."""
    B = l.shape[0]
    order = xp.argsort(l * 1000 + k, axis=1)
    ks = xp.take_along_axis(k, order, axis=1)
    vs = xp.take_along_axis(values, order, axis=-1) if values.ndim == 2 else xp.take_along_axis(
        values, xp.broadcast_to(order[:, None, :], values.shape), axis=-1)
    cols = xp.full((B, 3, 60), -1, dtype=xp.int64)
    vals = xp.zeros(vs.shape[:-1] + (3, 60), dtype=xp.complex64)
    for i, (a, n) in enumerate(((0, 60), (60, 24), (84, 60))):
        cols[:, i, :n] = ks[:, a: a + n]
        vals[..., i, :n] = vs[..., a: a + n]
    return cols, vals


def nr_rx(y):
    xp = xp_of(y)
    fs = NR_FS
    cs = orx.cp_sync(y, NR_NFFT, NR_PAT, fs)
    y1 = mix(y, -cs.cfo_hz, fs)
    Xp = xp.zeros((3, NR_NFFT), dtype=xp.complex64)
    pss_cols = xp.asarray(NR_BINS[np.asarray(nr.PSS_K)] % NR_NFFT)
    Xp[:, pss_cols] = nr.pss(np.arange(3), xp=xp)
    ft = orx.fine_sync(y1, _ifft_templates(Xp), shifts=range(-2, 3), nfft=NR_NFFT, fs=fs)
    n_id2 = ft.template
    cfo = cs.cfo_hz + ft.shift * NR_SCS
    g, ok = orx.extract_symbols(y, ft.start - NR_PAT[NR_SSB_SYM], 4, NR_NFFT, NR_PAT, cfo_hz=cfo, fs=fs,
                                first=NR_SSB_SYM, backoff=NR_BACKOFF, used_bins=NR_BINS)
    # SSS with the PSS as channel reference
    kc = xp.asarray(np.asarray(nr.PSS_K))
    hp = g[:, 0][:, kc] / nr.pss(to_host(n_id2), xp=xp)
    z = g[:, 2][:, kc] * xp.conj(hp) / xp.maximum(xp.abs(hp) ** 2, 1e-12)
    cand = nr.sss_all(xp=xp)[3 * xp.arange(336)[None, :] + n_id2[:, None]]          # (B, 336, 127)
    n_id1, sss_score, sss_second, _ = orx.match_sequences(z, cand, coherent=True)
    pci = 3 * n_id1 + n_id2
    # PBCH DM-RS: blind i_SSB over 8 hypotheses by pilot coherence, then LS + frequency interpolation
    pci_h = to_host(pci)
    l, k = nr.pbch_dmrs_positions(pci_h)
    l, k = xp.asarray(l), xp.asarray(k)
    hyp = xp.stack([nr.pbch_dmrs(pci_h, i, xp=xp) for i in range(8)], axis=1)        # (B, 8, 144)
    cols, vals = _by_symbol(l, k, hyp, xp)                                          # (B, 3, 60), (B, 8, 3, 60)
    coh = xp.stack([orx.pilot_coherence(*orx.ls_pilots(g, [1, 2, 3], cols, vals[:, i]), axis=-2)
                    for i in range(8)], axis=1)
    ibar = xp.argmax(coh, axis=1)
    sel = xp.take_along_axis(vals, ibar[:, None, None, None], axis=1)[:, 0]
    # channel from the full-band DM-RS of symbols 1 and 3, linear in time for symbol 2 (its DM-RS only sit beside
    # the SSS, so frequency interpolation there would bridge 148 subcarriers); linear extrapolation at the edges
    H, h_ls, okp = orx.channel_from_pilots(g, NR_BINS, [1, 3], cols[:, 0::2], sel[:, 0::2], edge="linear")
    xe, _ = orx.equalize(g, H)
    dm2 = orx.reference_quality(xp.take_along_axis(xe[:, 2], xp.maximum(cols[:, 1], 0), axis=-1), sel[:, 1],
                                valid=cols[:, 1] >= 0)                # symbol-2 DM-RS: an independent check
    ld, kd = nr.pbch_data_positions(pci_h)
    ld, kd = xp.asarray(ld), xp.asarray(kd)
    pb = xe.reshape(xe.shape[0], -1)
    pbch = xp.take_along_axis(pb, ld * 240 + kd, axis=1)
    return dict(cs=cs, ft=ft, n_id2=n_id2, cfo=cfo, pci=pci, sss_score=sss_score, ibar=ibar, coh=coh, H=H,
                xe=xe, ok=ok, pbch=pbch, ld=ld, kd=kd, dmrs2=dm2)


def test_nr_numerology_matches_catalog():
    num = nr.numerology(NR_SCS, NR_FS)
    assert NR_NFFT == 256 and NR_PAT == (22,) + (18,) * 13
    assert num["nfft"] == NR_NFFT and num["cp_first"] == 22 and num["cp_other"] == 18
    assert NR_SLOT == int(0.5e-3 * NR_FS)
    assert NR_BINS[0] == -120 and NR_BINS[-1] == 119


def test_nr_chain():
    B = 16
    y, t = nr_scene(B, 25.0, seed=5)
    r = nr_rx(y)
    assert np.array_equal(r["n_id2"], t["n_id2"])
    assert np.array_equal(r["pci"], t["pci"])
    assert np.array_equal(r["ibar"], t["ibar"])
    err = r["ft"].start - t["pss"]
    assert np.all((err >= -1) & (err <= 1)), err
    assert np.array_equal(r["ft"].shift, t["k_int"])
    assert np.all(np.abs(r["cfo"] - t["cfo"]) < 600.0), r["cfo"] - t["cfo"]
    assert r["ok"].all()
    tx = np.take_along_axis(t["ssb"].reshape(B, -1), _np(r["ld"]) * 240 + _np(r["kd"]), axis=1)
    assert _qpsk_errors(r["pbch"], tx, np.ones(tx.shape, bool)) == 0
    q = orx.reference_quality(r["pbch"], tx)
    assert np.all(q.snr_db > 12)
    assert np.all(r["dmrs2"].snr_db > 12) and np.all(r["dmrs2"].ncorr > 0.95)
    c = _np(r["coh"])
    assert np.all(c[np.arange(B), t["ibar"]] > 0.8)
    assert np.all(np.sort(c, axis=1)[:, -2] < 0.5)                      # wrong i_SSB hypotheses look like noise


# ============================================================================================ GPU equals NumPy
def _cmp_common(a, b, ints, floats, atol):
    for k in ints:
        assert np.array_equal(_np(a[k]), _np(b[k])), k
    for k, tol in floats:
        np.testing.assert_allclose(_np(a[k]), _np(b[k]), atol=tol * atol, rtol=1e-4, err_msg=k)


@pytest.mark.gpu
def test_gpu_wifi_chain(cp):
    n_data = 5
    y, t = wifi_scene(16, n_data, 25.0, seed=11)
    a, b = wifi_rx(y, n_data), wifi_rx(cp.asarray(y), n_data)
    assert np.array_equal(a["ft"].start, _np(b["ft"].start))
    assert np.array_equal(a["rs"].start, _np(b["rs"].start))
    np.testing.assert_allclose(a["cfo"], _np(b["cfo"]), atol=5.0)
    np.testing.assert_allclose(a["data"], _np(b["data"]), atol=2e-3)
    for x, z in zip(wifi_decisions(a, 1 + n_data), wifi_decisions(b, 1 + n_data)):
        assert np.array_equal(x, z)


@pytest.mark.gpu
def test_gpu_lte_chain(cp):
    y, t = lte_scene(12, 25.0, seed=12)
    a, b = lte_rx(y), lte_rx(cp.asarray(y))
    for k in ("n_id2", "pci", "sf0"):
        assert np.array_equal(_np(a[k]), _np(b[k])), k
    assert np.array_equal(a["ft"].shift, _np(b["ft"].shift))
    assert np.array_equal(a["cs"].start, _np(b["cs"].start))
    np.testing.assert_allclose(a["cfo"], _np(b["cfo"]), atol=2.0)
    np.testing.assert_allclose(a["xe"], _np(b["xe"]), atol=2e-3)
    X = t["X"][:, :, LTE_USED % LTE_NFFT]
    assert _qpsk_errors(a["xe"], X, t["data"]) == _qpsk_errors(b["xe"], X, t["data"]) == 0


@pytest.mark.gpu
def test_gpu_nr_chain(cp):
    y, t = nr_scene(12, 25.0, seed=13)
    a, b = nr_rx(y), nr_rx(cp.asarray(y))
    for k in ("n_id2", "pci", "ibar"):
        assert np.array_equal(_np(a[k]), _np(b[k])), k
    assert np.array_equal(a["ft"].start, _np(b["ft"].start)) and np.array_equal(a["ft"].shift, _np(b["ft"].shift))
    np.testing.assert_allclose(a["cfo"], _np(b["cfo"]), atol=2.0)
    np.testing.assert_allclose(a["pbch"], _np(b["pbch"]), atol=2e-3)
