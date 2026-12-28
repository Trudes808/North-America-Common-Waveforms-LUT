"""5G NR uplink reference signals and the PUSCH DM-RS search (TS 38.211 clauses 5.2.2, 5.3.1, 6.4.1.1).

Sequences (TS 38.211 V19.5.0):
  * 5.2.2 low-PAPR sequences type 1: r_{u,v}^(alpha, delta)(n) = e^(j alpha n) rbar_{u,v}(n), length M_ZC = m 12 / 2^delta;
    for M_ZC >= 36 the same Zadoff-Chu construction as LTE (x_q(n mod N_ZC), q from qbar = N_ZC (u + 1) / 31; v = 0, 1
    for M_ZC >= 72), for M_ZC = 30 rbar(n) = exp(-j pi (u + 1)(n + 1)(n + 2) / 31), for M_ZC in {6, 12, 18, 24}
    exp(j phi(n) pi / 4) with Tables 5.2.2.2-1..-4. These four tables differ from LTE's length-12 / 24 tables; they were
    read from the standard's text and are equal, entry for entry, to srsRAN_4G zc_sequence.c (zc_sequence_nr_phi_M_sc_6 /
    12 / 18 / 24; checked 2026-12-19). srsRAN has no M_ZC = 30 case; the formula above is the standard's.
  * 6.4.1.1.1.2 (transform precoding): the PUSCH DM-RS is r_{u,v}^(alpha, delta = 1)(n), n < M_sc / 2, sequence group
    u = (f_gh + n_ID^RS) mod 30 (n_ID^RS = the cell id unless nPUSCH-Identity is configured), mapped by 6.4.1.1.3 to
    k = 4n + 2k' + Delta (a comb of every 2nd subcarrier; Delta = 0 / 1 for CDM group 0 / 1) of the scheduled RBs, with
    no data in the DM-RS symbols.
  * 6.4.1.1.1.1 (CP-OFDM): QPSK of the Gold sequence, c_init = (2^17 (14 n_s + l + 1)(2 N_ID + 1) + 2 N_ID + n_SCID)
    mod 2^31 (single CDM group, lambda-bar = 0), indexed from subcarrier 0 of common resource block 0: not searchable
    blind (the cell id, the slot and point A are unknown); the comb with the other comb empty ("CDM groups without
    data" = 2, always the case for DCI format 0_0) is what a blind receiver sees.
  * 6.4.1.1.3 Tables 6.4.1.1.3-3 (single-symbol DM-RS, no intra-slot hopping): mapping type A, first DM-RS l0 = 2 or 3
    (dmrs-TypeA-Position), duration d = 8..14: pos1 {l0, 7 | 9 | 11}, pos2 {l0, 6, 9 | l0, 7, 11}, pos3 {l0, 5, 8, 11};
    mapping type B relative to the PUSCH start: {0, 4 | 6 | 8 | 10}, {0, 3, 6 | 0, 4, 8 | 0, 5, 10}, {0, 3, 6, 9}.
    As offsets from the first DM-RS symbol (the slot start is not known): PATTERNS below.
  * 5.3.1: N_CP = 144 kappa 2^-mu Tc (+ 16 kappa Tc on the first symbol of every 0.5 ms); no half-subcarrier shift
    (unless frequencyShift7p5khz, an LTE-coexistence option of some FDD bands).

Search (`search_pusch`): for SCS 15 and 30 kHz, the uplink engine's symbol grid, allocation hypotheses, and per
symbol: the comb test (one comb holds the energy, the other is empty: F test) on both combs, and the low-PAPR test
on the comb (phase-only IDFT, 60 labels j = 2u + v, M_ZC = M / 2). A DM-RS symbol of DFT-s-OFDM needs both (comb
p <= 0.01 and sequence p <= 0.01); the evidence of a slot is the sum of the sequence -ln p over the symbols of one
pattern (same group u, v free per symbol; or, group hopping, any label per symbol). In an FDD uplink band, where no
downlink exists, CP-OFDM is also recognised: the comb -ln p summed over the pattern (the downlink's PDSCH DM-RS has
the same comb, so not in TDD bands). Bound: per pattern length k, N_k = sum over segments, start symbols and
patterns of prod (2 combs x allocation hypotheses of the symbol) x labels (30 x 2^k for one group, 60^k with group
hopping, 1 for the comb form); log10 Pfa = min over the classes (numerology, form, k) of log10 N_k + log10
P(Erlang(k) > the class's best statistic), + log10(number of classes searched) (Bonferroni: up to 2 x 3 x 3 = 18).

Phase 5F: the bound is `classes_bound` over the pattern matches of the search (`NrSearch.records`: every (segment,
first DM-RS symbol, pattern, form) whose statistic is positive, with its class, its DM-RS span and its allocation)
and the size of the whole search (`NrSearch.size`: N_k of every class searched, in search order), so the bound of any
subset of the matches (a track's own slots) comes from the same code with the penalty of the whole search; over all
the matches it is the search's bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..lte import uplink_rx as rx

SCS_LIST = (15e3, 30e3)
N_GROUPS = 30
N_LABELS = 60
MAX_RB = 273
CP_COMB_MIN_M = 24                                        # the CP-OFDM comb form: at least 2 RB (W2-B coordinator)
ALLOWED_M = tuple(12 * n for n in range(1, MAX_RB + 1))   # CP-OFDM: any width; DFT-s-OFDM: 2^a 3^b 5^c (all tested)
PATTERNS = ((0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9), (0, 10),
            (0, 3, 6), (0, 4, 7), (0, 4, 8), (0, 5, 9), (0, 5, 10), (0, 3, 6, 9))
SYMBOL_P = 1e-3            # each DM-RS symbol of a pattern passes on its own, its hypotheses counted
COMB_GATE_P = 0.01         # DFT-s-OFDM: the sequence counts only on a symbol whose other comb is empty at this p
BALANCE = 0.25             # each DM-RS symbol of a pattern holds at least this share of the mean evidence
SLOT_SYMBOLS = 14
# US FDD uplink bands (no downlink transmits there): n71, n12, n13 / n14 UL, n5 / n26, n66 / n70, n25 / n2, WCS UL
FDD_UL_BANDS_HZ = ((663e6, 698e6), (698e6, 716e6), (777e6, 798e6), (814e6, 849e6), (1695e6, 1780e6), (1850e6, 1915e6),
                   (2305e6, 2315e6))

PHI_6_ROWS = (
    "-3 -1 3 3 -1 -3",
    "-3 3 -1 -1 3 -3",
    "-3 -3 -3 3 1 -3",
    "1 1 1 3 -1 -3",
    "1 1 1 -3 -1 3",
    "-3 1 -1 -3 -3 -3",
    "-3 1 3 -3 -3 -3",
    "-3 -1 1 -3 1 -1",
    "-3 -1 -3 1 -3 -3",
    "-3 -3 1 -3 3 -3",
    "-3 1 3 1 -3 -3",
    "-3 -1 -3 1 1 -3",
    "1 1 3 -1 -3 3",
    "1 1 3 3 -1 3",
    "1 1 1 -3 3 -1",
    "1 1 1 -1 3 -3",
    "-3 -1 -1 -1 3 -1",
    "-3 -3 -1 1 -1 -3",
    "-3 -3 -3 1 -3 -1",
    "-3 1 1 -3 -1 -3",
    "-3 3 -3 1 1 -3",
    "-3 1 -3 -3 -3 -1",
    "1 1 -3 3 1 3",
    "1 1 -3 -3 1 -3",
    "1 1 3 -1 3 3",
    "1 1 -3 1 3 3",
    "1 1 -1 -1 3 -1",
    "1 1 -1 3 -1 -1",
    "1 1 -1 3 -3 -1",
    "1 1 -3 1 -1 -1",
)
PHI_12_ROWS = (
    "-3 1 -3 -3 -3 3 -3 -1 1 1 1 -3",
    "-3 3 1 -3 1 3 -1 -1 1 3 3 3",
    "-3 3 3 1 -3 3 -1 1 3 -3 3 -3",
    "-3 -3 -1 3 3 3 -3 3 -3 1 -1 -3",
    "-3 -1 -1 1 3 1 1 -1 1 -1 -3 1",
    "-3 -3 3 1 -3 -3 -3 -1 3 -1 1 3",
    "1 -1 3 -1 -1 -1 -3 -1 1 1 1 -3",
    "-1 -3 3 -1 -3 -3 -3 -1 1 -1 1 -3",
    "-3 -1 3 1 -3 -1 -3 3 1 3 3 1",
    "-3 -1 -1 -3 -3 -1 -3 3 1 3 -1 -3",
    "-3 3 -3 3 3 -3 -1 -1 3 3 1 -3",
    "-3 -1 -3 -1 -1 -3 3 3 -1 -1 1 -3",
    "-3 -1 3 -3 -3 -1 -3 1 -1 -3 3 3",
    "-3 1 -1 -1 3 3 -3 -1 -1 -3 -1 -3",
    "1 3 -3 1 3 3 3 1 -1 1 -1 3",
    "-3 1 3 -1 -1 -3 -3 -1 -1 3 1 -3",
    "-1 -1 -1 -1 1 -3 -1 3 3 -1 -3 1",
    "-1 1 1 -1 1 3 3 -1 -1 -3 1 -3",
    "-3 1 3 3 -1 -1 -3 3 3 -3 3 -3",
    "-3 -3 3 -3 -1 3 3 3 -1 -3 1 -3",
    "3 1 3 1 3 -3 -1 1 3 1 -1 -3",
    "-3 3 1 3 -3 1 1 1 1 3 -3 3",
    "-3 3 3 3 -1 -3 -3 -1 -3 1 3 -3",
    "3 -1 -3 3 -3 -1 3 3 3 -3 -1 -3",
    "-3 -1 1 -3 1 3 3 3 -1 -3 3 3",
    "-3 3 1 -1 3 3 -3 1 -1 1 -1 1",
    "-1 1 3 -3 1 -1 1 -1 -1 -3 1 -1",
    "-3 -3 3 3 3 -3 -1 1 -3 3 1 -3",
    "1 -1 3 1 1 -1 -1 -1 1 3 -3 1",
    "-3 3 -3 3 -3 -3 3 -1 -1 1 3 -3",
)
PHI_18_ROWS = (
    "-1 3 -1 -3 3 1 -3 -1 3 -3 -1 -1 1 1 1 -1 -1 -1",
    "3 -3 3 -1 1 3 -3 -1 -3 -3 -1 -3 3 1 -1 3 -3 3",
    "-3 3 1 -1 -1 3 -3 -1 1 1 1 1 1 -1 3 -1 -3 -1",
    "-3 -3 3 3 3 1 -3 1 3 3 1 -3 -3 3 -1 -3 -1 1",
    "1 1 -1 -1 -3 -1 1 -3 -3 -3 1 -3 -1 -1 1 -1 3 1",
    "3 -3 1 1 3 -1 1 -1 -1 -3 1 1 -1 3 3 -3 3 -1",
    "-3 3 -1 1 3 1 -3 -1 1 1 -3 1 3 3 -1 -3 -3 -3",
    "1 1 -3 3 3 1 3 -3 3 -1 1 1 -1 1 -3 -3 -1 3",
    "-3 1 -3 -3 1 -3 -3 3 1 -3 -1 -3 -3 -3 -1 1 1 3",
    "3 -1 3 1 -3 -3 -1 1 -3 -3 3 3 3 1 3 -3 3 -3",
    "-3 -3 -3 1 -3 3 1 1 3 -3 -3 1 3 -1 3 -3 -3 3",
    "-3 -3 3 3 3 -1 -1 -3 -1 -1 -1 3 1 -3 -3 -1 3 -1",
    "-3 -1 -3 -3 1 1 -1 -3 -1 -3 -1 -1 3 3 -1 3 1 3",
    "1 1 -3 -3 -3 -3 1 3 -3 3 3 1 -3 -1 3 -1 -3 1",
    "-3 3 -1 -3 -1 -3 1 1 -3 -3 -1 -1 3 -3 1 3 1 1",
    "3 1 -3 1 -3 3 3 -1 -3 -3 -1 -3 -3 3 -3 -1 1 3",
    "-3 -1 -3 -1 -3 1 3 -3 -1 3 3 3 1 -1 -3 3 -1 -3",
    "-3 -1 3 3 -1 3 -1 -3 -1 1 -1 -3 -1 -1 -1 3 3 1",
    "-3 1 -3 -1 -1 3 1 -3 -3 -3 -1 -3 -3 1 1 1 -1 -1",
    "3 3 3 -3 -1 -3 -1 3 -1 1 -1 -3 1 -3 -3 -1 3 3",
    "-3 1 1 -3 1 1 3 -3 -1 -3 -1 3 -3 3 -1 -1 -1 -3",
    "1 -3 -1 -3 3 3 -1 -3 1 -3 -3 -1 -3 -1 1 3 3 3",
    "-3 -3 1 -1 -1 1 1 -3 -1 3 3 3 3 -1 3 1 3 1",
    "3 -1 -3 1 -3 -3 -3 3 3 -1 1 -3 -1 3 1 1 3 3",
    "3 -1 -1 1 -3 -1 -3 -1 -3 -3 -1 -3 1 1 1 -3 -3 3",
    "-3 -3 1 -3 3 3 3 -1 3 1 1 -3 -3 -3 3 -3 -1 -1",
    "-3 -1 -1 -3 1 -3 3 -1 -1 -3 3 3 -3 -1 3 -1 -1 -1",
    "-3 -3 3 3 -3 1 3 -1 -3 1 -1 -3 3 -3 -1 -1 -1 3",
    "-1 -3 1 -3 -3 -3 1 1 3 3 -3 3 3 -3 -1 3 -3 1",
    "-3 3 1 -1 -1 -1 -1 1 -1 3 3 -3 -1 1 3 -1 3 -1",
)
PHI_24_ROWS = (
    "-1 -3 3 -1 3 1 3 -1 1 -3 -1 -3 -1 1 3 -3 -1 -3 3 3 3 -3 -3 -3",
    "-1 -3 3 1 1 -3 1 -3 -3 1 -3 -1 -1 3 -3 3 3 3 -3 1 3 3 -3 -3",
    "-1 -3 -3 1 -1 -1 -3 1 3 -1 -3 -1 -1 -3 1 1 3 1 -3 -1 -1 3 -3 -3",
    "1 -3 3 -1 -3 -1 3 3 1 -1 1 1 3 -3 -1 -3 -3 -3 -1 3 -3 -1 -3 -3",
    "-1 3 -3 -3 -1 3 -1 -1 1 3 1 3 -1 -1 -3 1 3 1 -1 -3 1 -1 -3 -3",
    "-3 -1 1 -3 -3 1 1 -3 3 -1 -1 -3 1 3 1 -1 -3 -1 -3 1 -3 -3 -3 -3",
    "-3 3 1 3 -1 1 -3 1 -3 1 -1 -3 -1 -3 -3 -3 -3 -1 -1 -1 1 1 -3 -3",
    "-3 1 3 -1 1 -1 3 -3 3 -1 -3 -1 -3 3 -1 -1 -1 -3 -1 -1 -3 3 3 -3",
    "-3 1 -3 3 -1 -1 -1 -3 3 1 -1 -3 -1 1 3 -1 1 -1 1 -3 -3 -3 -3 -3",
    "1 1 -1 -3 -1 1 1 -3 1 -1 1 -3 3 -3 -3 3 -1 -3 1 3 -3 1 -3 -3",
    "-3 -3 -3 -1 3 -3 3 1 3 1 -3 -1 -1 -3 1 1 3 1 -1 -3 3 1 3 -3",
    "-3 3 -1 3 1 -1 -1 -1 3 3 1 1 1 3 3 1 -3 -3 -1 1 -3 1 3 -3",
    "3 -3 3 -1 -3 1 3 1 -1 -1 -3 -1 3 -3 3 -1 -1 3 3 -3 -3 3 -3 -3",
    "-3 3 -1 3 -1 3 3 1 1 -3 1 3 -3 3 -3 -3 -1 1 3 -3 -1 -1 -3 -3",
    "-3 1 -3 -1 -1 3 1 3 -3 1 -1 3 3 -1 -3 3 -3 -1 -1 -3 -3 -3 3 -3",
    "-3 -1 -1 -3 1 -3 -3 -1 -1 3 -1 1 -1 3 1 -3 -1 3 1 1 -1 -1 -3 -3",
    "-3 -3 1 -1 3 3 -3 -1 1 -1 -1 1 1 -1 -1 3 -3 1 -3 1 -1 -1 -1 -3",
    "3 -1 3 -1 1 -3 1 1 -3 -3 3 -3 -1 -1 -1 -1 -1 -3 -3 -1 1 1 -3 -3",
    "-3 1 -3 1 -3 -3 1 -3 1 -3 -3 -3 -3 -3 1 -3 -3 1 1 -3 1 1 -3 -3",
    "-3 -3 3 3 1 -1 -1 -1 1 -3 -1 1 -1 3 -3 -1 -3 -1 -1 1 -3 3 -1 -3",
    "-3 -3 -1 -1 -1 -3 1 -1 -3 -1 3 -3 1 -3 3 -3 3 3 1 -1 -1 1 -3 -3",
    "3 -1 1 -1 3 -3 1 1 3 -1 -3 3 1 -3 3 -1 -1 -1 -1 1 -3 -3 -3 -3",
    "-3 1 -3 3 -3 1 -3 3 1 -1 -3 -1 -3 -3 -3 -3 1 3 -1 1 3 3 3 -3",
    "-3 -1 1 -3 -1 -1 1 1 1 3 3 -1 1 -1 1 -1 -1 -3 -3 -3 3 1 -1 -3",
    "-3 3 -1 -3 -1 -1 -1 3 -1 -1 3 -3 -1 3 -3 3 -3 -1 3 1 1 -1 -3 -3",
    "-3 1 -1 -3 -3 -1 1 -3 -1 -3 1 1 -1 1 1 3 3 3 -1 1 -1 1 -1 -3",
    "-1 3 -1 -1 3 3 -1 -1 -1 3 -1 -3 1 3 1 1 -3 -3 -3 -1 -3 -1 -3 -3",
    "3 -3 -3 -1 3 3 -3 -1 3 1 1 1 3 -1 3 -3 -1 3 -1 3 1 -1 -3 -3",
    "-3 1 -3 1 -3 1 1 3 1 -3 -3 -1 1 3 -1 -3 3 1 -1 -3 -3 -3 -3 -3",
    "3 -3 -1 1 3 -1 -1 -3 -1 3 -1 -3 -1 -3 3 -1 3 1 1 -3 3 -3 -3 -3",
)
PHI = {n: np.array([[int(v) for v in r.split()] for r in rows], dtype=np.int8)
       for n, rows in ((6, PHI_6_ROWS), (12, PHI_12_ROWS), (18, PHI_18_ROWS), (24, PHI_24_ROWS))}
for _a in PHI.values():
    _a.setflags(write=False)


def in_fdd_uplink_band(fc_hz: float) -> bool:
    return any(lo <= fc_hz <= hi for lo, hi in FDD_UL_BANDS_HZ)


# ============================================================================================ sequences
def _prime_below(m: int) -> int:
    n = int(m) - 1
    while any(n % p == 0 for p in range(2, int(math.isqrt(n)) + 1)):
        n -= 1
    return n


@lru_cache(maxsize=4096)
def base_sequence(u: int, v: int, m_zc: int) -> np.ndarray:
    """rbar_{u,v}(n), n < m_zc (TS 38.211 5.2.2.1 / 5.2.2.2): complex128, read-only."""
    u, v, m_zc = int(u), int(v), int(m_zc)
    if m_zc in PHI:
        r = np.exp(1j * np.pi / 4 * PHI[m_zc][u].astype(np.float64))
    elif m_zc == 30:
        n = np.arange(30)
        r = np.exp(-1j * np.pi * (u + 1) * (n + 1) * (n + 2) / 31)
    elif m_zc >= 36:
        if v and m_zc < 72:
            raise ValueError("v = 1 exists only for M_ZC >= 72")
        nzc = _prime_below(m_zc)
        num = nzc * (u + 1)
        q = (2 * num + 31) // 62 + v * (-1) ** ((2 * num) // 31)
        m = np.arange(m_zc) % nzc
        r = np.exp(-1j * np.pi * ((q * m * (m + 1)) % (2 * nzc)) / nzc)
    else:
        raise ValueError(f"no NR low-PAPR sequence of length {m_zc}")
    r.setflags(write=False)
    return r


@lru_cache(maxsize=256)
def comb_bank(m_sc: int):
    """DFT-s-OFDM DM-RS templates of an allocation of m_sc subcarriers: (T, m_sc / 2) complex64 and labels 2u + v."""
    mz = int(m_sc) // 2
    vs = (0, 1) if mz >= 72 else (0,)
    lab = np.array([2 * u + v for u in range(N_GROUPS) for v in vs], dtype=np.int64)
    tpl = np.stack([base_sequence(j // 2, j % 2, mz) for j in lab]).astype(np.complex64)
    tpl.setflags(write=False)
    lab.setflags(write=False)
    return tpl, lab


def pusch_dmrs_gold_c_init(n_id: int, slot: int, l: int, n_scid: int = 0, symbols_per_slot: int = 14) -> int:
    """c_init of the CP-OFDM PUSCH DM-RS (6.4.1.1.1.1, lambda-bar = 0)."""
    return (2 ** 17 * (symbols_per_slot * slot + l + 1) * (2 * n_id + 1) + 2 * n_id + n_scid) % 2 ** 31


# ============================================================================================ search
@dataclass
class NrSearch:
    log10_pfa: float = 0.0
    scs: float = 0.0
    form: str = ""
    best: dict = field(default_factory=dict)
    slots: list = field(default_factory=list)          # every slot passing on its own (dicts)
    per_scs: dict = field(default_factory=dict)        # scs -> (fe, hyp, sc0, sc1, lam_comb) for the demodulator
    counts: dict = field(default_factory=dict)
    records: list = field(default_factory=list)        # every pattern match entering the bound (match_records)
    size: dict = field(default_factory=dict)           # the size of the whole search (classes_bound)
    places: dict = field(default_factory=dict)         # class -> places a comb of lines was looked for (add_contrast)


def class_key(scs: float, name: str, k: int) -> str:
    """The name of one class of the bound: numerology, form and pattern length."""
    return f"{scs / 1e3:g}kHz/{name}/{int(k)}"


CP_LEAST = -1.5             # log10 p of the cyclic prefix under a comb alone: 10^-2.3 and better for slots that verify at 4 dB, 10^-0.9 and worse for keyed trains
UNTESTED = -3.0             # the term of a match that was not tested against lines (its noise term is above the verified level)


def _noise_term(r, classes: dict) -> float:
    """The class's places x the Erlang tail of the match's statistic; of a comb alone (CP-OFDM), divided by what the comb test gives on the same subcarriers in the symbols between
    ("held", add_contrast: 1 for independent carriers)."""
    return math.log10(classes[r["cls"]]) + rx.log10_gamma_tail(int(r["k"]), float(r["x"]) / float(r.get("held") or 1.0))


def add_contrast(searches: list) -> None:
    """The matches that would verify against noise are tested against lines that are always there (uplink_rx.contrast_many,
    TS 38.211 6.4.1.1.3): "xc" of their records and `size["contrast"]`, for many searches with one read. Under that
    alternative one allocation and one comb serve every symbol, so the places counted are segments x first symbols x
    patterns x 2 x the allocations of the first DM-RS symbol (NrSearch.places)."""
    jobs, back = [], []
    for out in searches:
        classes = out.size.get("classes") or {}
        lim = VERIFY_LOG10 - math.log10(max(len(classes), 1))
        by_scs: dict = {}
        for r in out.records:
            if r["x"] > 0 and r["cls"] in classes and _noise_term(r, classes) <= lim:
                by_scs.setdefault(r["scs"], []).append(r)
        if by_scs:
            out.size["contrast"] = dict(out.places)
        for scs, rs in by_scs.items():
            jobs.append((out.per_scs[scs][0], [(r["b"], r["s0"], r["pattern"], r["k0"], r["M"], r["comb"]) for r in rs]))
            back.append(rs)
    comb_jobs, combs = jobs, back
    for rs, res in zip(back, rx.contrast_many(jobs) if jobs else []):
        for r, (lp, r1, r2, held) in zip(rs, res):
            r["xc"], r["r_data"], r["r_dmrs"] = lp, round(r1, 3), round(r2, 3)
            r["held"] = round(held, 3) if r["form"].startswith("cp-ofdm") else 1.0
    # a comb alone says nothing of OFDM: the symbols from its first DM-RS to its last have to begin with a copy of their ends (uplink_rx.cp_evidence_many)
    jobs, back = [], []
    for fe, rs in ((j[0], rs) for j, rs in zip(comb_jobs, combs)):
        by_n: dict = {}
        for r in rs:
            if r["form"].startswith("cp-ofdm") and "y" in fe.meta:          # (a front end handed in without its samples: not tested)
                by_n.setdefault(int(r["pattern"][-1]) + 1, []).append(r)
        for n, group in by_n.items():
            a = lambda k: np.array([r[k] for r in group], dtype=np.int64)  # noqa: E731, B023
            jobs.append((fe, a("b"), a("s0"), n, a("k0"), a("M"), np.arange(len(group))))
            back.append(group)
    for group, (lp, rho) in zip(back, rx.cp_evidence_many(jobs) if jobs else []):
        for r, p, c in zip(group, lp, rho):
            r["cp"], r["cp_rho"] = round(float(p), 2), round(float(c), 3)
    for out in searches:                                               # the samples have served: a result keeps the grid only
        for per in out.per_scs.values():
            per[0].meta.pop("y", None)


VERIFY_LOG10 = -4.0         # stage2_verify.base.VERIFY_MAX_LOG10_PFA


def classes_bound(records, size: dict):
    """The bound of `search_pusch` over a set of pattern-match records (NrSearch.records, or the `stats` of the
    verifier's events: "cls" the class, "k" the DM-RS symbols of the pattern, "x" its statistic) and the size of the
    WHOLE search (`size["classes"]`: {class: N_k} of every class searched, in search order): per class with a match,
    log10 N_k + log10 P(Erlang(k) > the class's best statistic); the minimum over the classes, + log10(classes
    searched), capped at 0. Over every match of the search it is the search's bound. Returns (log10 Pfa, the
    un-penalised class term, the best record), (None, None, None) without a match.

    Phase 17V: that is the bound for noise. A match also has to be a slot against lines that are there all the time (a
    clock, a comb): "xc" = log10 p of its contrast (add_contrast), with the places such lines were looked for,
    `size["contrast"]` {class: N}. The match's term is the weaker of the two. "held" (2026-12-28): what the statistic of a comb alone is
    divided by, the comb test's own figure on this signal where no DM-RS is; "cp": log10 p of its cyclic prefix, a condition (CP_LEAST). A match without "xc" was not tested, as
    its noise term alone does not verify; it keeps a term above that level."""
    classes = size.get("classes") or {}
    nc = size.get("contrast")
    top: dict = {}
    for r in records:
        if r["cls"] not in classes or not r["x"] > 0:
            continue
        lp = _noise_term(r, classes)
        if nc is not None:
            lp = max(lp, math.log10(max(nc.get(r["cls"], 1.0), 1.0)) + float(r["xc"])) if r.get("xc") is not None else max(lp, UNTESTED)
        if r.get("cp") is not None and r["cp"] > CP_LEAST:                   # a comb without a cyclic prefix
            lp = max(lp, UNTESTED)
        if r["cls"] not in top or (lp, -r["x"]) < (top[r["cls"]][0], -top[r["cls"]][1]["x"]):
            top[r["cls"]] = (lp, r)
    best = None
    for cls in classes:                                            # search order: the first of equal terms
        if cls in top and (best is None or top[cls][0] < best[0]):
            best = top[cls]
    if best is None:
        return None, None, None
    return min(0.0, best[0] + math.log10(max(len(classes), 1))), best[0], best[1]


def _symbol_tables(fe, hyp, sc, lam_comb, comb_ok_lambda):
    """Per symbol (B, S): best sequence -ln p per label with the comb gate (B, S, 60), argmax hypothesis/comb, best
    comb -ln p (B, S) and its hypothesis, and the hypotheses per symbol."""
    H = len(hyp)
    B, S = fe.B, fe.S
    lam_seq = np.zeros((H, 2, N_LABELS))
    for c in (0, 1):
        gate = lam_comb[:, c] >= comb_ok_lambda
        lam_seq[:, c] = np.where(gate[:, None], sc[c].lam, 0.0)
    flat = lam_seq.reshape(H * 2, N_LABELS)
    key = np.repeat(hyp.b * S + hyp.s, 2)
    Lam, arg = rx.keyed_max(key, flat, B * S)                     # phase 8F2: array operations, the loop's result exactly
    # the comb-only (CP-OFDM) form needs >= CP_COMB_MIN_M subcarriers: with 1 RB (6 REs per comb) a 15 kHz OFDM data
    # symbol seen on the 30 kHz grid passed the comb test (one false verification in the 189 synthetic captures)
    lc = np.where(np.repeat(hyp.M >= CP_COMB_MIN_M, 2), lam_comb.reshape(-1), 0.0)
    Lc, argc = rx.keyed_max(key, lc, B * S)
    return Lam.reshape(B, S, N_LABELS), arg.reshape(B, S, N_LABELS), Lc.reshape(B, S), argc.reshape(B, S)


def _balanced(parts, X):
    """Every symbol of the pattern carries at least BALANCE of the mean evidence (a pattern is not one strong symbol
    plus chance: an SRS or a stray RS next to noise)."""
    k = len(parts)
    return np.all([p >= BALANCE * X / k for p in parts], axis=0)


def _pattern_eval(fe, hyp, Lam, Lc, comb_form: bool):
    """Best statistic and the summed counts per pattern length, for the three forms (same group, group hopping, comb
    only); plus the per-slot candidates. A symbol takes part only when it passes on its own, its own hypotheses
    counted: comb -ln p >= ln(2 n_h / SYMBOL_P), sequence -ln p >= ln(2 n_h 60 / SYMBOL_P)."""
    B, S = fe.B, fe.S
    nh = 2 * hyp.n_per_symbol.astype(np.float64)                  # 2 combs x allocations
    g_comb = np.log(np.maximum(nh, 1) / SYMBOL_P)
    g_seq = np.log(np.maximum(nh, 1) * N_LABELS / SYMBOL_P)
    L2 = Lam.reshape(B, S, N_GROUPS, 2)
    Lu = L2.max(axis=3)                                            # (B, S, 30)
    Lu = np.where(Lu >= g_seq[:, :, None], Lu, 0.0)
    Lany = Lu.max(axis=2)
    Lcw = np.where(Lc >= g_comb, Lc, 0.0)
    stats = {}
    cands = []
    for R in PATTERNS:
        span = R[-1]
        if S <= span:
            continue
        k = len(R)
        idx = [slice(r, S - span + r) for r in R]
        cnt = np.prod([nh[:, sl] for sl in idx], axis=0)            # (B, S - span)
        ok = np.all([nh[:, sl] > 0 for sl in idx], axis=0)
        # same group, v free per symbol
        pu = [Lu[:, sl] for sl in idx]
        Xu = np.sum(pu, axis=0)                                     # (B, S - span, 30)
        allu = np.all([p > 0 for p in pu], axis=0) & _balanced(pu, Xu)
        Xs = np.where(allu & ok[:, :, None], Xu, 0.0).max(axis=2)
        pa = [Lany[:, sl] for sl in idx]
        Xa = np.sum(pa, axis=0)
        Xh = np.where(np.all([p > 0 for p in pa], axis=0) & _balanced(pa, Xa) & ok, Xa, 0.0)
        forms = [("dft-s same u", Xs, cnt * N_GROUPS * 2 ** k), ("dft-s group hopping", Xh, cnt * N_LABELS ** k)]
        if comb_form:
            pc = [Lcw[:, sl] for sl in idx]
            Xc0 = np.sum(pc, axis=0)
            Xc = np.where(np.all([p > 0 for p in pc], axis=0) & _balanced(pc, Xc0) & ok, Xc0, 0.0)
            forms.append(("cp-ofdm comb", Xc, cnt))
        for name, X, c in forms:
            key = (name, k)
            tot = float(c[ok].sum()) if ok.any() else 0.0
            st = stats.setdefault(key, [0.0, 0.0, None, 0.0])
            st[0] += tot
            st[3] += float(nh[:, idx[0]][ok].sum()) if ok.any() else 0.0        # one allocation and comb for every symbol
            if X.size and X.max() > st[1]:
                b, s0 = np.unravel_index(int(np.argmax(X)), X.shape)
                st[1], st[2] = float(X.max()), (int(b), int(s0), R)
            for b, s0 in zip(*np.nonzero(X > 0)):
                cands.append((name, int(b), int(s0), R, float(X[b, s0]), float(c[b, s0])))
    return stats, cands, Lu


def search_pusch(iq, fs: float, band_hz: float, fc_hz: float = 0.0, scs_list=SCS_LIST, comb_form: bool | None = None,
                 max_segments: int = rx.MAX_SEGMENTS, fronts: dict | None = None, local_max_log10: float = -5.0,
                 spans=None) -> NrSearch:
    """The NR PUSCH DM-RS search of one band at every numerology of scs_list (see the module docstring). `fronts`:
    {scs: UlFront} computed already (the LTE search shares its 15 kHz front end). `spans`: sample intervals of iq the
    segments are taken in (file mode: the track's own time; N_k and the classes are then those of the search inside
    them)."""
    comb_form = in_fdd_uplink_band(fc_hz) if comb_form is None else bool(comb_form)
    out = NrSearch()
    classes: dict = {}
    for scs in scs_list:
        fe = (fronts or {}).get(scs) or rx.front_end(iq, fs, band_hz, scs, max_segments=max_segments, spans=spans, keep_samples=True)
        if fe is None:
            continue
        hyp = rx.allocation_hypotheses(fe, ALLOWED_M, min_run=6)
        if len(hyp) == 0:
            continue
        sc = [rx.rs_scores(fe, hyp, comb_bank, N_LABELS, spacing=2, offset=c) for c in (0, 1)]
        lam_comb, ratio = rx.comb_scores(fe, hyp)
        Lam, arg, Lc, argc = _symbol_tables(fe, hyp, sc, lam_comb, -math.log(COMB_GATE_P))
        stats, cands, Lu = _pattern_eval(fe, hyp, Lam, Lc, comb_form)
        out.per_scs[scs] = (fe, hyp, sc, lam_comb, ratio, arg, argc)
        for (name, k), (N, x, where, places) in stats.items():
            if N <= 0:
                continue
            classes[class_key(scs, name, k)] = float(N)
            out.places[class_key(scs, name, k)] = places
            if x > 0:
                out.counts[(scs, name, k)] = (N, x)
        out.records += match_records(fe, hyp, Lam, arg, argc, cands, scs, fc_hz)
        # per-slot detections (own counts), for the measurements
        for name, b, s0, R, x, c in cands:
            lp = math.log10(max(c, 1.0)) + rx.log10_gamma_tail(len(R), x) + math.log10(len(PATTERNS) * 3)
            if lp <= local_max_log10:
                out.slots.append(_slot(fe, hyp, sc, arg, argc, Lu, name, b, s0, R, x, lp, fc_hz, scs))
    # every (numerology, form, pattern length) class has its own statistic: Bonferroni over the classes searched
    out.size = {"classes": classes}
    add_contrast([out])
    return _finish_search(out, fc_hz)


def search_pusch_many(items: list, scs_list=SCS_LIST, local_max_log10: float = -5.0) -> list[NrSearch]:
    """search_pusch of many bands at once (phase 8F2): items [(iq, fs, band_hz, fc_hz, comb_form, spans)]. Every band's
    front ends (both numerologies) and allocation hypotheses are its own; the comb low-PAPR and comb tests of every band
    and numerology run in one rs_scores_many / comb_scores_many pass each (each hypothesis with the magnitudes it gets
    alone); each band's pattern search and bound are its own. Each result equals search_pusch on that band alone."""
    prep = []                                                         # per item: [(scs, fe, hyp)]
    jobs = []
    for iq, fs, band, fc_hz, comb_form, spans in items:
        per = []
        for scs in scs_list:
            fe = rx.front_end(iq, fs, band, scs, max_segments=rx.MAX_SEGMENTS, spans=spans, keep_samples=True)
            if fe is None:
                continue
            hyp = rx.allocation_hypotheses(fe, ALLOWED_M, min_run=6)
            if len(hyp) == 0:
                continue
            per.append((scs, fe, hyp))
            jobs.append((fe, hyp))
        prep.append(per)
    sc0 = iter(rx.rs_scores_many(jobs, comb_bank, N_LABELS, spacing=2, offset=0))
    sc1 = iter(rx.rs_scores_many(jobs, comb_bank, N_LABELS, spacing=2, offset=1))
    cb = iter(rx.comb_scores_many(jobs))
    out = []
    for (iq, fs, band, fc_hz, comb_form, spans), per in zip(items, prep):
        comb_form = in_fdd_uplink_band(fc_hz) if comb_form is None else bool(comb_form)
        res = NrSearch()
        classes: dict = {}
        for scs, fe, hyp in per:
            _search_scs(res, classes, fe, hyp, [next(sc0), next(sc1)], next(cb), scs, fc_hz, comb_form, local_max_log10)
        res.size = {"classes": classes}
        out.append(res)
    add_contrast(out)
    return [_finish_search(res, item[3]) for res, item in zip(out, items)]


def _search_scs(out, classes, fe, hyp, sc, comb, scs, fc_hz, comb_form, local_max_log10):
    """search_pusch's body for one numerology, from its scores."""
    lam_comb, ratio = comb
    Lam, arg, Lc, argc = _symbol_tables(fe, hyp, sc, lam_comb, -math.log(COMB_GATE_P))
    stats, cands, Lu = _pattern_eval(fe, hyp, Lam, Lc, comb_form)
    out.per_scs[scs] = (fe, hyp, sc, lam_comb, ratio, arg, argc)
    for (name, k), (N, x, where, places) in stats.items():
        if N <= 0:
            continue
        classes[class_key(scs, name, k)] = float(N)
        out.places[class_key(scs, name, k)] = places
        if x > 0:
            out.counts[(scs, name, k)] = (N, x)
    out.records += match_records(fe, hyp, Lam, arg, argc, cands, scs, fc_hz)
    for name, b, s0, R, x, c in cands:
        lp = math.log10(max(c, 1.0)) + rx.log10_gamma_tail(len(R), x) + math.log10(len(PATTERNS) * 3)
        if lp <= local_max_log10:
            out.slots.append(_slot(fe, hyp, sc, arg, argc, Lu, name, b, s0, R, x, lp, fc_hz, scs))


def _finish_search(out, fc_hz):
    """search_pusch's end: the bound over the classes searched and the best slot."""
    bound, lp, r = classes_bound(out.records, out.size)
    if r is None:
        return out
    scs, name, k, b, s0, R, x = r["scs"], r["form"], r["k"], r["b"], r["s0"], tuple(r["pattern"]), r["x"]
    out.log10_pfa = bound
    fe, hyp, sc, lam_comb, ratio, arg, argc = out.per_scs[scs]
    out.scs, out.form = scs, f"{name}, {k} DM-RS symbols"
    out.best = _slot(fe, hyp, sc, arg, argc, None, name, b, s0, R, x, lp, fc_hz, scs)
    out.slots = _dedupe(out.slots)
    return out


def match_records(fe, hyp, Lam, arg, argc, cands, scs: float, fc_hz: float) -> list[dict]:
    """One record per pattern match of one numerology (the `cands` of _pattern_eval, in search order): what
    `classes_bound` reads ("cls", "k", "x"), the match ("scs", "form", "b", "s0", "pattern"), its own p ("log10_p": its
    hypotheses x labels, the Erlang(k) tail, x 13 patterns x 3 forms, as a slot's) and where its energy is ("t0_s",
    "t1_s": from the CP start of the first DM-RS symbol to the end of the last, s from the start of the band - the part
    of the slot the pattern pins down, the slot's start is not known; "f_lo_hz", "f_hi_hz": the outer edges of the
    allocated subcarriers of its DM-RS symbols, absolute, at each symbol's best hypothesis)."""
    num = fe.num
    jbest = Lam.argmax(axis=2)                                             # best label of every symbol
    hseq = np.take_along_axis(arg, jbest[:, :, None], axis=2)[:, :, 0]    # its (hypothesis, comb) index, -1: none
    out = []
    for name, b, s0, R, x, c in cands:
        comb = name.startswith("cp-ofdm")
        edges, first = [], None
        for r in R:
            i = int(argc[b, s0 + r]) if comb else int(hseq[b, s0 + r])
            if i < 0:
                i = int(argc[b, s0 + r])
            if i < 0:
                continue
            h = i // 2
            first = first or (int(hyp.k0[h]), int(hyp.M[h]), i % 2)
            f0 = fc_hz + float(fe.bins[int(hyp.k0[h])]) * scs + float(fe.cfo_hz[b])     # lowest subcarrier centre
            edges += [f0 - 0.5 * scs, f0 + (int(hyp.M[h]) - 0.5) * scs]
        cp0 = num.cp[0] if int(fe.pat_idx[s0]) == 0 else num.cp[1]
        t0 = float(fe.sym_t[b, s0]) - cp0 / fe.fs
        t1 = float(fe.sym_t[b, s0 + R[-1]]) + num.nfft / fe.fs
        out.append({"cls": class_key(scs, name, len(R)), "k": len(R), "x": float(x), "scs": scs, "form": name, "b": int(b),
                    "s0": int(s0), "pattern": list(R), "k0": first[0] if first else 0, "M": first[1] if first else 0, "comb": first[2] if first else 0,
                    "log10_p": math.log10(max(c, 1.0)) + rx.log10_gamma_tail(len(R), x) + math.log10(len(PATTERNS) * 3),
                    "t0_s": t0, "t1_s": t1, "f_lo_hz": min(edges) if edges else fc_hz - 6 * scs,
                    "f_hi_hz": max(edges) if edges else fc_hz + 6 * scs})
    return out


def _slot(fe, hyp, sc, arg, argc, Lu, name, b, s0, R, x, lp, fc_hz, scs):
    """One NR slot: DM-RS symbols, allocation, comb, label."""
    syms = []
    for r in R:
        s = s0 + r
        if name.startswith("cp-ofdm"):
            i = int(argc[b, s])
            j = -1
        else:
            row = np.zeros(N_LABELS)
            for jj in range(N_LABELS):
                ii = int(arg[b, s, jj])
                if ii >= 0:
                    row[jj] = sc[ii % 2].lam[ii // 2, jj]
            j = int(np.argmax(row))
            i = int(arg[b, s, j])
        h, comb = i // 2, i % 2
        k0, M = int(hyp.k0[h]), int(hyp.M[h])
        syms.append({"t_s": round(float(fe.sym_t[b, s]), 7), "k0": k0, "n_rb": M // 12, "comb": comb,
                     "f_lo_hz": round(fc_hz + float(fe.bins[k0]) * scs + float(fe.cfo_hz[b]), 1),
                     "u": (j // 2) if j >= 0 else None, "v": (j % 2) if j >= 0 else None, "hyp": h})
    return {"form": name, "segment": int(b), "scs_hz": scs, "pattern": list(R), "lambda": round(x, 2),
            "log10_p": round(lp, 2), "symbols": syms, "n_rb": syms[0]["n_rb"], "k0": syms[0]["k0"],
            "f_lo_hz": syms[0]["f_lo_hz"], "u": syms[0]["u"], "t_s": syms[0]["t_s"]}


def _dedupe(slots):
    """One entry per slot: the strongest of the candidates whose first DM-RS symbols are within one slot."""
    out = []
    for d in sorted(slots, key=lambda d: d["log10_p"]):
        span = SLOT_SYMBOLS / d["scs_hz"]
        if all(abs(d["t_s"] - o["t_s"]) >= 0.9 * span or o["scs_hz"] != d["scs_hz"] for o in out):
            out.append(d)
    return sorted(out, key=lambda d: d["t_s"])
