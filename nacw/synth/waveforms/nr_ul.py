"""Reference transmitter of the 5G NR uplink: one UE's PUSCH slots, DFT-s-OFDM or CP-OFDM, at 15 or 30 kHz.

Written from TS 38.211 V19.5.0 directly, not from the verifier's code path (only the four phase tables of 5.2.2.2,
checked against srsRAN, and the Gold sequence c(n) of 5.2.1 come from nacw.core):
  * 6.3.1.4 transform precoding y(k) = 1 / sqrt(M) sum_i x(i) exp(-j 2 pi i k / M) (DFT-s-OFDM), or the QAM values
    straight onto the subcarriers (CP-OFDM); QPSK / 16QAM / 64QAM (5.1, the same Gray maps as LTE);
  * 6.4.1.1.1.2: DFT-s-OFDM DM-RS r(n) = rbar_{u,v}(n), n < M / 2 (low-PAPR type 1 of 5.2.2, written out here),
    u = (f_gh + n_ID) mod 30, n_ID = the cell id, group hopping f_gh = (sum_m 2^m c(8 (14 n_s + l) + m)) mod 30
    (c_init = floor(n_ID / 30)) in a fifth of the cases;
  * 6.4.1.1.1.1: CP-OFDM DM-RS r(m) = QPSK of c(n), c_init = (2^17 (14 n_s + l + 1)(2 N_ID + 1) + 2 N_ID) mod 2^31,
    indexed from subcarrier 0 of common resource block 0 (the carrier starts at CRB 0 here);
  * 6.4.1.1.3: configuration type 1, k = 4n + 2k' + Delta (CDM group 0, or 1 in some cases), the other comb empty
    (CDM groups without data = 2; DFT-s-OFDM never has data in a DM-RS symbol), beta = sqrt(2) on the DM-RS REs;
    mapping type A over the whole slot (d = 14), first DM-RS l0 = 2 or 3, dmrs-AdditionalPosition pos1 / pos2 / pos3
    (Table 6.4.1.1.3-3: {l0, 11}, {l0, 7, 11}, {2, 5, 8, 11});
  * 5.3.1: tone k at (k - N_sc / 2) SCS from the carrier centre (no half-subcarrier shift), N_CP = 144 kappa 2^-mu
    (+ 16 kappa on the first symbol of every 0.5 ms), N = 512 (7.68 MSps at 15 kHz, 15.36 MSps at 30 kHz).
Carriers: 25 RB at 15 kHz in band n71 (FDD uplink 663-698 MHz), or 24 RB at 30 kHz in band n41 (TDD; DFT-s-OFDM there:
the CP-OFDM comb is shared with the downlink PDSCH, see the verifier) or band n66 (FDD uplink, either waveform).
The case is centred on the allocation, box = allocation width, SNR per resource element.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.nr.uplink import CP_COMB_MIN_M, PHI
from ...core.seq.gold import gold_c
from ._base import Case, Synth, add_noise, frac_delay, on_power

NFFT = 512
WIDTHS_DFTS = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20)
# the verifier's scope: since the 2-RB rule (core.nr.uplink CP_COMB_MIN_M) a 1-RB allocation is never claimed (its 6 comb
# REs give no defensible bound; 1-RB DFT-s-OFDM has only the comb-only form). A draw of 1 RB becomes 2 (the random stream
# is unchanged): 1-RB draws made the detection curve the share of >= 2-RB draws per SNR step, 0.8-1.0 in no order.
MIN_RB = CP_COMB_MIN_M // 12
CARRIERS = {15e3: (25, 683.0e6), 30e3: (24, 1745.0e6)}      # n71 / n66 uplink centres (100 kHz raster)
TDD_CARRIER_HZ = 2593.5e6                                     # n41
DMRS_POS = {"pos1": (11,), "pos2": (7, 11), "pos3": (5, 8, 11)}


def _prime_below(m: int) -> int:
    n = m - 1
    while any(n % p == 0 for p in range(2, int(n ** 0.5) + 1)):
        n -= 1
    return n


def rbar(u: int, v: int, mz: int) -> np.ndarray:
    """Low-PAPR base sequence type 1 (5.2.2.1 / 5.2.2.2)."""
    if mz in PHI:
        return np.exp(1j * PHI[mz][u] * np.pi / 4)
    n = np.arange(mz)
    if mz == 30:
        return np.exp(-1j * np.pi * (u + 1) * (n + 1) * (n + 2) / 31)
    nzc = _prime_below(mz)
    qbar = nzc * (u + 1) / 31.0
    q = math.floor(qbar + 0.5) + v * (-1) ** math.floor(2 * qbar)
    m = n % nzc
    return np.exp(-1j * np.pi * q * m * (m + 1) / nzc)


def qam(bits: np.ndarray, order: int) -> np.ndarray:
    b = bits.reshape(-1, order)
    if order == 2:
        return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / math.sqrt(2)
    if order == 4:
        return ((1 - 2 * b[:, 0]) * (2 - (1 - 2 * b[:, 2])) + 1j * (1 - 2 * b[:, 1]) * (2 - (1 - 2 * b[:, 3]))) / math.sqrt(10)
    i = (1 - 2 * b[:, 0]) * (4 - (1 - 2 * b[:, 2]) * (2 - (1 - 2 * b[:, 4])))
    q = (1 - 2 * b[:, 1]) * (4 - (1 - 2 * b[:, 3]) * (2 - (1 - 2 * b[:, 5])))
    return (i + 1j * q) / math.sqrt(42)


def ofdm_symbol(a: np.ndarray, cp: int) -> np.ndarray:
    """5.3.1: one symbol of the carrier's subcarriers a (k = 0 the lowest), tone k at (k - N_sc / 2) SCS, CP included."""
    n_sc = len(a)
    k = np.arange(n_sc) - n_sc // 2
    t = np.arange(-cp, NFFT)
    return (a[None, :] * np.exp(2j * np.pi * np.outer(t, k) / NFFT)).sum(axis=1)


def slot_grid(waveform: str, n_rb_car: int, rb0: int, n_rb: int, pci: int, slot: int, l0: int, add: tuple, delta: int,
              gh: bool, order: int, rng):
    """(14, 12 n_rb_car) resource grid of one PUSCH slot and the DM-RS groups used."""
    M = 12 * n_rb
    G = np.zeros((14, 12 * n_rb_car), dtype=np.complex128)
    dmrs = (l0,) + tuple(add)
    groups = []
    for l in range(14):
        if l in dmrs:
            if waveform == "dft-s":
                fgh = 0
                if gh:
                    c = np.asarray(gold_c(pci // 30, 8 * (14 * slot + l) + 8)).astype(np.int64)[-8:]
                    fgh = int((c * (2 ** np.arange(8))).sum() % 30)
                u = (fgh + pci) % 30
                groups.append(u)
                r = rbar(u, 0, M // 2)
                G[l, 12 * rb0 + delta: 12 * rb0 + M: 2] = math.sqrt(2) * r
            else:
                c_init = (2 ** 17 * (14 * slot + l + 1) * (2 * pci + 1) + 2 * pci) % 2 ** 31
                ks = np.arange(12 * rb0 + delta, 12 * rb0 + M, 2)
                m = (ks - delta) // 2
                c = np.asarray(gold_c(c_init, 2 * int(m.max()) + 2)).astype(np.float64)
                r = ((1 - 2 * c[2 * m]) + 1j * (1 - 2 * c[2 * m + 1])) / math.sqrt(2)
                G[l, ks] = math.sqrt(2) * r
            continue
        d = qam(rng.integers(0, 2, M * order), order)
        G[l, 12 * rb0: 12 * rb0 + M] = np.fft.fft(d) / math.sqrt(M) if waveform == "dft-s" else d
    return G, groups


class NrUlSynth(Synth):
    """One NR UE: PUSCH in 2..6 of 20 slots, DFT-s-OFDM (allocation 2^a 3^b 5^c RB) or CP-OFDM (2..20 RB; MIN_RB), 15 kHz
    (n71) or 30 kHz (n66, or n41 for DFT-s-OFDM), DM-RS type A l0 2 / 3 with 1..3 additional symbols, a random cell id,
    a static channel (gain + echo inside the CP). The case is centred on the allocation, box = its width, SNR per RE."""

    waveform_id = "nr_ul"
    fs = 7.68e6
    fc_hz = 683.0e6
    bw_hz = 1.8e6
    max_f_off_hz = 300.0
    max_t_off_s = 1e-3
    duration_s = 0.024
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        scs = 15e3 if rng.random() < 0.65 else 30e3
        waveform = "dft-s" if rng.random() < 0.6 else "cp-ofdm"
        n_rb_car, fc = CARRIERS[scs]
        fs = NFFT * scs
        pci = int(rng.integers(0, 1008))
        n_rb = max(MIN_RB, int(rng.choice(WIDTHS_DFTS)) if waveform == "dft-s" else int(rng.integers(1, 21)))
        if scs == 30e3 and waveform == "dft-s" and n_rb >= 3 and rng.random() < 0.5:
            fc = TDD_CARRIER_HZ                  # (1-2 RB DFT-s-OFDM is not verifiable without the comb-only form)
        rb0 = int(rng.integers(0, n_rb_car - n_rb + 1))
        l0 = int(rng.choice([2, 3]))
        add_name = str(rng.choice(["pos1", "pos2"] + (["pos3"] if l0 == 2 else [])))
        add = DMRS_POS[add_name]
        delta = int(rng.random() < 0.2)
        gh = bool(waveform == "dft-s" and rng.random() < 0.2)
        order = int(rng.choice([2, 4, 6]))
        n_slots = int(rng.integers(2, 7))
        slots = sorted(int(s) for s in rng.choice(20, n_slots, replace=False))
        cps = [144 * NFFT // 2048 + (16 * NFFT // 2048 * (2 if scs == 30e3 else 1) if l % (7 if scs == 15e3 else 14) == 0 else 0)
               for l in range(14)]
        slot_len = sum(cps) + 14 * NFFT
        x = np.zeros(20 * slot_len + NFFT, dtype=np.complex128)
        info = []
        for sl in slots:
            G, groups = slot_grid(waveform, n_rb_car, rb0, n_rb, pci, sl % (10 if scs == 15e3 else 20), l0, add, delta, gh,
                                  order, rng)
            s = np.concatenate([ofdm_symbol(G[l], cps[l]) for l in range(14)]) / math.sqrt(NFFT)
            x[sl * slot_len: sl * slot_len + len(s)] += s
            info.append({"slot": sl, "u": groups})
        g = np.exp(2j * np.pi * rng.random()) * rng.uniform(0.6, 1.0)
        dly = int(rng.integers(1, 6))
        h = np.zeros(dly + 1, dtype=np.complex128)
        h[0], h[dly] = g, g * rng.uniform(0.05, 0.3) * np.exp(2j * np.pi * rng.random())
        x = np.convolve(x, h)[: len(x)]
        M = 12 * n_rb
        f_alloc = (12 * rb0 + (M - 1) / 2 - 6 * n_rb_car) * scs
        x = x * np.exp(-2j * np.pi * f_alloc * np.arange(len(x)) / fs)
        truth = {"scs_hz": scs, "waveform": waveform, "pci": pci, "n_rb": n_rb, "rb0": rb0, "l0": l0, "additional": add_name,
                 "comb": delta, "group_hopping": gh, "order": order, "slots": info, "fs": fs, "carrier_hz": fc,
                 "fc_hz": fc + f_alloc, "occupied_bw_hz": M * scs, "u_set": sorted({u for i in info for u in i["u"]}),
                 "slot_times": [sl * slot_len / fs for sl in slots]}
        return x.astype(np.complex64), truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None) -> Case:
        x, truth = self.frames(rng)
        fs = truth["fs"]
        p_on = on_power(x)
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / fs)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        bw = truth["occupied_bw_hz"]
        return Case(add_noise(x, fs, bw, snr_db, rng, p_on), fs, truth["fc_hz"], bw, truth, snr_db)

    def check(self, truth, d):
        f = d.fields
        return bool(f.get("n_rb") == truth["n_rb"] and f.get("scs_hz") == truth["scs_hz"])


SYNTH = NrUlSynth()
