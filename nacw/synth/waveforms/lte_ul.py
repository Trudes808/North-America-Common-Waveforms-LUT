"""Reference transmitter of the LTE uplink: one UE's PUSCH subframes (SC-FDMA) with their DM-RS, optional SRS.

Written from TS 36.211 V19.3.0 directly, not from the verifier's code path (only the two phase tables of 5.5.1.2,
checked against srsRAN, and the Gold sequence c(n) of 7.2 come from nacw.core):
  * 5.3.2 / 5.3.3: QPSK / 16QAM / 64QAM data symbols (Gray maps of 7.1), transform precoding
    z(k) = 1 / sqrt(M) sum_i d(i) exp(-j 2 pi i k / M) per SC-FDMA symbol;
  * 5.5.1 / 5.5.2.1: DM-RS in symbol 3 of each slot on the PUSCH subcarriers, r(n) = exp(j alpha n) rbar_{u,v}(n),
    ZC root q from qbar = N_ZC (u + 1) / 31 (written out here), u = (f_gh(ns) + f_ss) mod 30 with group hopping on in
    a quarter of the cases, sequence hopping (v = c(ns)) in some cases of >= 6 RB, alpha = 2 pi n_cs / 12,
    n_cs = (n_DMRS(1) + n_DMRS(2) + n_PN(ns)) mod 12;
  * 5.5.3: SRS in the last symbol of some subframes (comb 2, m_SRS a multiple of 4 RB inside the allocation, base
    sequence of length 6 m_SRS, PUSCH shortened);
  * 5.6: s_l(t) = sum_k a_k exp(j 2 pi (k + 1/2) df (t - N_CP Ts)) with N = 512 at 7.68 MSps (CP 40 / 36 samples),
    evaluated per symbol (the CP is NOT a copy of the tail: the half-subcarrier shift makes it the negated tail).
The carrier is 25 RB (5 MHz) centred on a 100 kHz raster point of band 12 / 17; the case is centred on the UE's
allocation (the detector box of a UE burst) and its SNR is per resource element (on-power over the allocation).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.lte.uplink import PHI_12, PHI_24
from ...core.seq.gold import gold_c
from ._base import Case, Synth, add_noise, frac_delay, on_power

FS = 7.68e6
NFFT = 512
CP = (40, 36)                                   # 160 / 144 Ts at 7.68 MSps
N_RB_UL = 25
CARRIER_HZ = 707.5e6                            # band 12 / 17 uplink, on the 100 kHz raster
WIDTHS_RB = (2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20)    # 1 RB: not verifiable (see the verifier)
N_DMRS1 = (0, 2, 3, 4, 6, 8, 9, 10)             # Table 5.5.2.1.1-2
N_DMRS2 = (0, 6, 3, 4, 2, 8, 10, 9)             # Table 5.5.2.1.1-1 (lambda = 0)


# ------------------------------------------------------------------------------------------ TS 36.211 written out
def _prime_below(m: int) -> int:
    n = m - 1
    while any(n % p == 0 for p in range(2, int(n ** 0.5) + 1)):
        n -= 1
    return n


def rbar(u: int, v: int, m: int) -> np.ndarray:
    """Base sequence rbar_{u,v}(n), n < m (5.5.1.1 / 5.5.1.2)."""
    if m == 12:
        return np.exp(1j * PHI_12[u] * np.pi / 4)
    if m == 24:
        return np.exp(1j * PHI_24[u] * np.pi / 4)
    nzc = _prime_below(m)
    qbar = nzc * (u + 1) / 31.0
    q = math.floor(qbar + 0.5) + v * (-1) ** math.floor(2 * qbar)
    n = np.arange(m)
    mm = n % nzc
    return np.exp(-1j * np.pi * q * mm * (mm + 1) / nzc)


def c_seq(c_init: int, n: int) -> np.ndarray:
    return np.asarray(gold_c(int(c_init), int(n))).astype(np.int64)


def hopping(pci: int, delta_ss: int = 0):
    """(f_gh(ns), n_PN(ns), v(ns)) for ns = 0..19 (5.5.1.3, 5.5.2.1.1, 5.5.1.4)."""
    f_ss = (pci + delta_ss) % 30
    c = c_seq(pci // 30, 160).reshape(20, 8)
    fgh = (c * (2 ** np.arange(8))).sum(axis=1) % 30
    c2 = c_seq((pci // 30) * 32 + f_ss, 8 * 7 * 20).reshape(20, 56)[:, :8]
    npn = (c2 * (2 ** np.arange(8))).sum(axis=1)
    v = c_seq((pci // 30) * 32 + f_ss, 20)
    return fgh, npn, v


def qam(bits: np.ndarray, order: int) -> np.ndarray:
    """TS 36.211 7.1 maps (unit average power)."""
    b = bits.reshape(-1, order)
    if order == 2:
        return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / math.sqrt(2)
    if order == 4:
        i = (1 - 2 * b[:, 0]) * (2 - (1 - 2 * b[:, 2]))
        q = (1 - 2 * b[:, 1]) * (2 - (1 - 2 * b[:, 3]))
        return (i + 1j * q) / math.sqrt(10)
    i = (1 - 2 * b[:, 0]) * (4 - (1 - 2 * b[:, 2]) * (2 - (1 - 2 * b[:, 4])))
    q = (1 - 2 * b[:, 1]) * (4 - (1 - 2 * b[:, 3]) * (2 - (1 - 2 * b[:, 5])))
    return (i + 1j * q) / math.sqrt(42)


def sc_fdma_symbol(a: np.ndarray, cp: int) -> np.ndarray:
    """5.6: one symbol of the 12 N_RB subcarriers a (k(-) = 0 the lowest), CP included, at FS."""
    n_sc = len(a)
    k = np.arange(n_sc) - n_sc // 2                        # k = k(-) - N_sc / 2
    t = np.arange(-cp, NFFT)                               # t - N_CP Ts in samples
    return (a[None, :] * np.exp(2j * np.pi * np.outer(t, k + 0.5) / NFFT)).sum(axis=1)


def subframe(pci: int, sf: int, rb0: int, n_rb: int, gh: bool, sh: bool, cs_cfg: int, n2: int, rng, order: int,
             srs: dict | None) -> tuple[np.ndarray, dict]:
    """One PUSCH subframe of the carrier (14 SC-FDMA symbols) and its DM-RS parameters."""
    M = 12 * n_rb
    fgh, npn, vh = hopping(pci)
    G = np.zeros((14, 12 * N_RB_UL), dtype=np.complex128)
    info = {"u": [], "v": [], "n_cs": []}
    for slot in range(2):
        ns = (2 * sf + slot) % 20
        u = ((fgh[ns] if gh else 0) + pci % 30) % 30
        v = int(vh[ns]) if (sh and not gh and n_rb >= 6) else 0
        n_cs = (N_DMRS1[cs_cfg] + n2 + int(npn[ns])) % 12
        r = np.exp(1j * 2 * np.pi * n_cs / 12 * np.arange(M)) * rbar(int(u), v, M)
        G[7 * slot + 3, 12 * rb0: 12 * rb0 + M] = r
        info["u"].append(int(u))
        info["v"].append(v)
        info["n_cs"].append(int(n_cs))
    for l in range(14):
        if l in (3, 10) or (srs is not None and l == 13):
            continue
        d = qam(rng.integers(0, 2, M * order), order)
        G[l, 12 * rb0: 12 * rb0 + M] = np.fft.fft(d) / math.sqrt(M)
    if srs is not None:
        m_srs, k_tc, rb_s, n_cs_srs = srs["m_rb"], srs["comb"], srs["rb0"], srs["n_cs"]
        L = 6 * m_srs
        u = ((fgh[(2 * sf + 1) % 20] if gh else 0) + pci % 30) % 30
        r = np.exp(1j * 2 * np.pi * n_cs_srs / 8 * np.arange(L)) * rbar(int(u), 0, L)
        G[13, 12 * rb_s + k_tc: 12 * rb_s + 12 * m_srs: 2] = r * math.sqrt(2)
    x = np.concatenate([sc_fdma_symbol(G[l], CP[0] if l % 7 == 0 else CP[1]) for l in range(14)])
    return x / math.sqrt(NFFT), info


class LteUlSynth(Synth):
    """One LTE UE on a 25 RB carrier: PUSCH in 2..6 of 20 subframes (some consecutive), one allocation
    (2..20 RB of 2^a 3^b 5^c, inside RB 1..23), QPSK / 16QAM / 64QAM, a random PCI and DM-RS configuration, SRS in
    some subframes, a static channel (gain + echo inside the CP). The case is centred on the allocation, box =
    allocation width, SNR per RE."""

    waveform_id = "lte_ul"
    fs = FS
    fc_hz = CARRIER_HZ
    bw_hz = 1.8e6                   # nominal box (10 RB): the noise-only and foreign cases use it
    max_f_off_hz = 300.0            # UE locked to its cell (0.1 ppm) + receiver offset
    max_t_off_s = 1e-3
    duration_s = 0.024
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        pci = int(rng.integers(0, 504))
        n_rb = int(rng.choice(WIDTHS_RB))
        rb0 = int(rng.integers(1, N_RB_UL - 1 - n_rb + 1))
        gh = bool(rng.random() < 0.25)
        sh = bool((not gh) and rng.random() < 0.3)
        cs_cfg, n2 = int(rng.integers(0, 8)), int(rng.choice(N_DMRS2))
        order = int(rng.choice([2, 4, 6]))
        n_sf = int(rng.integers(2, 7))
        first = int(rng.integers(0, 20 - n_sf))
        sfs = sorted(set([first] + list(rng.choice(np.arange(first, 20), n_sf - 1, replace=False))))
        sf_len = 2 * (CP[0] + 6 * CP[1] + 7 * NFFT)
        x = np.zeros(20 * sf_len + NFFT, dtype=np.complex128)
        info = []
        for sf in sfs:
            srs = None
            if n_rb >= 4 and rng.random() < 0.3:
                m = 4 * int(rng.integers(1, n_rb // 4 + 1))
                srs = {"m_rb": m, "comb": int(rng.integers(0, 2)), "rb0": rb0 + int(rng.integers(0, n_rb - m + 1)),
                       "n_cs": int(rng.integers(0, 8))}
            s, inf = subframe(pci, sf, rb0, n_rb, gh, sh, cs_cfg, n2, rng, order, srs)
            x[sf * sf_len: sf * sf_len + len(s)] += s
            info.append(dict(inf, subframe=sf, srs=srs is not None))
        # static channel: gain + an echo inside the CP
        g = np.exp(2j * np.pi * rng.random()) * rng.uniform(0.6, 1.0)
        dly = int(rng.integers(1, 9))
        h = np.zeros(dly + 1, dtype=np.complex128)
        h[0], h[dly] = g, g * rng.uniform(0.05, 0.3) * np.exp(2j * np.pi * rng.random())
        x = np.convolve(x, h)[: len(x)]
        # centre the allocation: subcarrier n at (n - 150 + 1/2) 15 kHz from the carrier
        f_alloc = (12 * rb0 + 6 * n_rb - 6 * N_RB_UL) * 15e3
        x = x * np.exp(-2j * np.pi * f_alloc * np.arange(len(x)) / FS)
        truth = {"pci": pci, "n_rb": n_rb, "rb0": rb0, "group_hopping": gh, "sequence_hopping": sh, "order": order,
                 "subframes": info, "sf_times": [sf * sf_len / FS for sf in sfs], "alloc_offset_hz": f_alloc,
                 "fc_hz": CARRIER_HZ + f_alloc, "occupied_bw_hz": 12 * n_rb * 15e3,
                 "u_set": sorted({u for i in info for u in i["u"]})}
        return x.astype(np.complex64), truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None) -> Case:
        """Synth.case with the box on the allocation (its centre and width) and the SNR per resource element."""
        x, truth = self.frames(rng)
        p_on = on_power(x)
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / self.fs)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        bw = truth["occupied_bw_hz"]
        return Case(add_noise(x, self.fs, bw, snr_db, rng, p_on), self.fs, truth["fc_hz"], bw, truth, snr_db)

    def check(self, truth, d):
        """The measured DM-RS group(s) and width match (never called on a confirmation: the ceiling is VERIFIED)."""
        f = d.fields
        return bool(f.get("n_rb") == truth["n_rb"] and set(f.get("u_seen", [])) <= set(truth["u_set"]))


SYNTH = LteUlSynth()
