"""LTE uplink reference signals and the PUSCH DM-RS search (SC-FDMA, TS 36.211 clause 5), plus the per-subframe
detection list the LTE-M uplink test builds on.

Sequences (TS 36.211 V19.3.0):
  * 5.5.1: r_{u,v}^(alpha)(n) = e^(j alpha n) rbar_{u,v}(n); groups u = 0..29; for M_sc >= 3 x 12 rbar(n) =
    x_q(n mod N_ZC), x_q(m) = exp(-j pi q m (m + 1) / N_ZC), N_ZC the largest prime < M_sc, q = floor(qbar + 1/2) +
    v (-1)^floor(2 qbar), qbar = N_ZC (u + 1) / 31 (5.5.1.1); v = 0, 1 for M_sc >= 6 x 12, else v = 0; for M_sc =
    12 and 24 rbar(n) = exp(j phi(n) pi / 4) with phi from Tables 5.5.1.2-1 / 5.5.1.2-2 (5.5.1.2). The tables were
    read from the standard's text and are equal, entry for entry, to srsRAN_4G lib/src/phy/common/zc_sequence.c
    (zc_sequence_lte_phi_M_sc_12 / _24; checked 2026-12-19, tests/engines/test_uplink.py).
  * 5.5.1.3: u = (f_gh(ns) + f_ss) mod 30, f_gh(ns) = (sum_{i<8} c(8 ns + i) 2^i) mod 30 with c_init = floor(n_ID / 30)
    when group hopping is enabled; f_ss(PUSCH) = (N_ID_cell + Delta_ss) mod 30 (Delta_ss = 0 unless configured).
  * 5.5.1.4: v = c(ns) with c_init = floor(n_ID / 30) 2^5 + f_ss(PUSCH) when sequence hopping is enabled (>= 6 RB).
  * 5.5.2.1.1: alpha = 2 pi n_cs / 12, n_cs = (n_DMRS(1) + n_DMRS(2) + n_PN(ns)) mod 12, n_PN(ns) = sum_{i<8}
    c(8 x 7 ns + i) 2^i with c_init = floor(N_ID / 30) 2^5 + ((N_ID + Delta_ss) mod 30); n_DMRS(1) from Table
    5.5.2.1.1-2 (cyclicShift 0..7 -> 0 2 3 4 6 8 9 10), n_DMRS(2) from Table 5.5.2.1.1-1 (0 6 3 4 2 8 10 9). srsRAN
    refsignal_ul.c computes c_init and n_PN the same way.
  * 5.5.2.1.2: the PUSCH DM-RS occupies symbol l = 3 of each slot (normal CP), i.e. symbols 3 and 10 of the subframe,
    on exactly the PUSCH subcarriers. 5.5.2.2.2 Table 5.5.2.2.2-1: PUCCH DM-RS in symbols 2, 3, 4 (formats 1 / 1a / 1b)
    or 1, 5 (formats 2 / 3); the other PUCCH symbols also carry cyclically shifted base sequences of length 12.
  * 5.6: subcarrier k of the allocation at (k + 1/2) 15 kHz from the carrier centre (k counted from -N_sc / 2), CP
    160 / 144 Ts; 5.3.3 / 36.213 8.1: the PUSCH width is 12 x 2^a 3^b 5^c subcarriers.

Search (`search_pusch`): the uplink engine (nacw.core.lte.uplink_rx) gives, for every OFDM symbol of every active
segment and every allocation hypothesis, lambda = -ln p0 of the full-band DM-RS test against the 60 labels j = 2u + v
(30 for widths below 6 RB). A PUSCH subframe is two symbols exactly one slot (7 symbols) apart that both pass, with
the same label (group hopping off: one u for the subframe) or any labels (group hopping on). Symbols whose
neighbours pass the same label too (every symbol a base sequence: PUCCH formats 1 / 2, NR PUCCH format 1) are not
PUSCH DM-RS and are excluded (counted as `pucch_like`). The bound of the best evidence, the union over everything
searched (`pusch_bound`):

    same u, K disjoint subframes:  log10(60 x C(P, K) x c_max^K) + log10 P(Erlang(2K) > sum of the K best pairs)
    group hopping, one subframe:   log10(60^2 x sum_pairs c) + log10 P(Erlang(2) > best pair)

with P the pairs tested, c the (allocation hypotheses of one symbol) x (of the other) of each pair, the minimum over
K <= 16 and the two forms plus log10(2 x 16). With a paired downlink PCI the group u = PCI mod 30 (Delta_ss = 0) is
tried with 4 label pairs instead of 120 and the smaller bound kept (+ log10 3 for the three forms).

Phase 5F: the bound is computed by `pairs_bound` over a list of slot-pair records (`PuschSearch.pairs`: every pair (s,
s + 7) whose same-group statistic X_u or group-hopping statistic is positive, with its DM-RS symbol times, its
subframe span and its allocation) and the size of the whole search (`PuschSearch.size`: P, sum c, max c, the hinted
groups), so the bound of any subset of the pairs (a track's own subframes) comes from the same code with the penalty
of the whole search; over all the pairs it is the search's bound.

The cell from the uplink alone (`pci_from_hopping`): with group hopping on, the group of every slot is
(f_gh(ns) + PCI mod 30) mod 30 with f_gh from c_init = floor(PCI / 30); the detected slots' groups and times select
the PCI (17 x 20 x 30 hypotheses, bounded like a pattern match). On air (700 MHz uplink, 2026-11-10) it returns PCI 208
with every slot explained (40 of 40, log10 p -55), the cell the downlink verifier confirmed by its MIB at 739 MHz.

Limits: a 1-RB allocation (12 values) cannot pass the per-symbol gate (see uplink_rx: the Rayleigh randomisation
that makes the null exact caps the evidence of 12 values near p = 1e-4); consecutive subframes of one group leave
the slot parity of a pair ambiguous (t_subframe_s may be one slot early); ul-DMRS-IFDMA (comb DM-RS) and sTTI are not
searched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..seq.gold import gold_c
from . import uplink_rx as rx

SCS = 15e3
SLOT_SYMBOLS = 7
DMRS_SYMBOL = 3                          # in each slot, normal CP
N_GROUPS = 30
N_LABELS = 60                            # j = 2 u + v
MAX_RB = 110
ALLOWED_M = rx.allowed_widths(MAX_RB)
N_DMRS1 = (0, 2, 3, 4, 6, 8, 9, 10)      # Table 5.5.2.1.1-2, cyclicShift -> n_DMRS(1)
N_DMRS2 = (0, 6, 3, 4, 2, 8, 10, 9)      # Table 5.5.2.1.1-1, cyclic shift field 000..111 -> n_DMRS,0(2)
PUCCH_DMRS_SYMBOLS = {"1": (2, 3, 4), "2": (1, 5), "3": (1, 5), "4": (3,)}
K_MAX = 16                               # subframes combined at most in the bound
NEIGHBOUR_P = 1e-5                       # a neighbour symbol passing the same label below this p: not PUSCH
SYMBOL_P = 1e-3                          # each DM-RS symbol of a pair passes on its own (its hypotheses counted)
BALANCE = 0.25                           # ... and holds at least this share of the pair's mean evidence
COMB_RATIO = 4.0                         # a full-band DM-RS symbol: energy ratio of the two combs within 1/4..4
TWIN_RATIO = 0.5                         # ... and no twin peak half the taps away (a comb-2 signal has one)

PHI_12_ROWS = (
    "-1 1 3 -3 3 3 1 1 3 1 -3 3",
    "1 1 3 3 3 -1 1 -3 -3 1 -3 3",
    "1 1 -3 -3 -3 -1 -3 -3 1 -3 1 -1",
    "-1 1 1 1 1 -1 -3 -3 1 -3 3 -1",
    "-1 3 1 -1 1 -1 -3 -1 1 -1 1 3",
    "1 -3 3 -1 -1 1 1 -1 -1 3 -3 1",
    "-1 3 -3 -3 -3 3 1 -1 3 3 -3 1",
    "-3 -1 -1 -1 1 -3 3 -1 1 -3 3 1",
    "1 -3 3 1 -1 -1 -1 1 1 3 -1 1",
    "1 -3 -1 3 3 -1 -3 1 1 1 1 1",
    "-1 3 -1 1 1 -3 -3 -1 -3 -3 3 -1",
    "3 1 -1 -1 3 3 -3 1 3 1 3 3",
    "1 -3 1 1 -3 1 1 1 -3 -3 -3 1",
    "3 3 -3 3 -3 1 1 3 -1 -3 3 3",
    "-3 1 -1 -3 -1 3 1 3 3 3 -1 1",
    "3 -1 1 -3 -1 -1 1 1 3 1 -1 -3",
    "1 3 1 -1 1 3 3 3 -1 -1 3 -1",
    "-3 1 1 3 -3 3 -3 -3 3 1 3 -1",
    "-3 3 1 1 -3 1 -3 -3 -1 -1 1 -3",
    "-1 3 1 3 1 -1 -1 3 -3 -1 -3 -1",
    "-1 -3 1 1 1 1 3 1 -1 1 -3 -1",
    "-1 3 -1 1 -3 -3 -3 -3 -3 1 -1 -3",
    "1 1 -3 -3 -3 -3 -1 3 -3 1 -3 3",
    "1 1 -1 -3 -1 -3 1 -1 1 3 -1 1",
    "1 1 3 1 3 3 -1 1 -1 -3 -3 1",
    "1 -3 3 3 1 3 3 1 -3 -1 -1 3",
    "1 3 -3 -3 3 -3 1 -1 -1 3 -1 -3",
    "-3 -1 -3 -1 -3 3 1 -1 1 3 -3 -3",
    "-1 3 -3 3 -1 3 3 -3 3 3 -1 -1",
    "3 -3 -3 -1 -1 -3 -1 3 -3 3 1 -1",
)
PHI_24_ROWS = (
    "-1 3 1 -3 3 -1 1 3 -3 3 1 3 -3 3 1 1 -1 1 3 -3 3 -3 -1 -3",
    "-3 3 -3 -3 -3 1 -3 -3 3 -1 1 1 1 3 1 -1 3 -3 -3 1 3 1 1 -3",
    "3 -1 3 3 1 1 -3 3 3 3 3 1 -1 3 -1 1 1 -1 -3 -1 -1 1 3 3",
    "-1 -3 1 1 3 -3 1 1 -3 -1 -1 1 3 1 3 1 -1 3 1 1 -3 -1 -3 -1",
    "-1 -1 -1 -3 -3 -1 1 1 3 3 -1 3 -1 1 -1 -3 1 -1 -3 -3 1 -3 -1 -1",
    "-3 1 1 3 -1 1 3 1 -3 1 -3 1 1 -1 -1 3 -1 -3 3 -3 -3 -3 1 1",
    "1 1 -1 -1 3 -3 -3 3 -3 1 -1 -1 1 -1 1 1 -1 -3 -1 1 -1 3 -1 -3",
    "-3 3 3 -1 -1 -3 -1 3 1 3 1 3 1 1 -1 3 1 -1 1 3 -3 -1 -1 1",
    "-3 1 3 -3 1 -1 -3 3 -3 3 -1 -1 -1 -1 1 -3 -3 -3 1 -3 -3 -3 1 -3",
    "1 1 -3 3 3 -1 -3 -1 3 -3 3 3 3 -1 1 1 -3 1 -1 1 1 -3 1 1",
    "-1 1 -3 -3 3 -1 3 -1 -1 -3 -3 -3 -1 -3 -3 1 -1 1 3 3 -1 1 -1 3",
    "1 3 3 -3 -3 1 3 1 -1 -3 -3 -3 3 3 -3 3 3 -1 -3 3 -1 1 -3 1",
    "1 3 3 1 1 1 -1 -1 1 -3 3 -1 1 1 -3 3 3 -1 -3 3 -3 -1 -3 -1",
    "3 -1 -1 -1 -1 -3 -1 3 3 1 -1 1 3 3 3 -1 1 1 -3 1 3 -1 -3 3",
    "-3 -3 3 1 3 1 -3 3 1 3 1 1 3 3 -1 -1 -3 1 -3 -1 3 1 1 3",
    "-1 -1 1 -3 1 3 -3 1 -1 -3 -1 3 1 3 1 -1 -3 -3 -1 -1 -3 -3 -3 -1",
    "-1 -3 3 -1 -1 -1 -1 1 1 -3 3 1 3 3 1 -1 1 -3 1 -3 1 1 -3 -1",
    "1 3 -1 3 3 -1 -3 1 -1 -3 3 3 3 -1 1 1 3 -1 -3 -1 3 -1 -1 -1",
    "1 1 1 1 1 -1 3 -1 -3 1 1 3 -3 1 -3 -1 1 1 -3 -3 3 1 1 -3",
    "1 3 3 1 -1 -3 3 -1 3 3 3 -3 1 -1 1 -1 -3 -1 1 3 -1 3 -3 -3",
    "-1 -3 3 -3 -3 -3 -1 -1 -3 -1 -3 3 1 3 -3 -1 3 -1 1 -1 3 -3 1 -1",
    "-3 -3 1 1 -1 1 -1 1 -1 3 1 -3 -1 1 -1 1 -1 -1 3 3 -3 -1 1 -3",
    "-3 -1 -3 3 1 -1 -3 -1 -3 -3 3 -3 3 -3 -1 1 3 1 -3 1 3 3 -1 -3",
    "-1 -1 -1 -1 3 3 3 1 3 3 -3 1 3 -1 3 -1 3 3 -3 3 1 -1 3 3",
    "1 -1 3 3 -1 -3 3 -3 -1 -1 3 -1 3 -1 -1 1 1 1 1 -1 -1 -3 -1 3",
    "1 -1 1 -1 3 -1 3 1 1 -1 -1 -3 1 1 -3 1 3 -3 1 1 -3 -3 -1 -1",
    "-3 -1 1 3 1 1 -3 -1 -1 -3 3 -3 3 1 -3 3 -3 1 -1 1 -3 1 1 1",
    "-1 -3 3 3 1 1 3 -1 -3 -1 -1 -1 3 1 -3 -3 -1 3 -3 -1 -3 -1 -3 -1",
    "-1 -3 -1 -1 1 -3 -1 -1 1 -1 -3 1 1 -3 1 -3 -3 3 1 1 -1 3 -1 -1",
    "1 1 -1 -1 -3 -1 3 -1 3 -1 1 3 1 -1 3 1 3 -3 -3 1 -1 -1 1 3",
)
PHI_12 = np.array([[int(v) for v in r.split()] for r in PHI_12_ROWS], dtype=np.int8)
PHI_24 = np.array([[int(v) for v in r.split()] for r in PHI_24_ROWS], dtype=np.int8)
for _a in (PHI_12, PHI_24):
    _a.setflags(write=False)


# ============================================================================================ sequences
def largest_prime_below(m: int) -> int:
    n = int(m) - 1
    while n > 1:
        if all(n % p for p in range(2, int(math.isqrt(n)) + 1)):
            return n
        n -= 1
    raise ValueError("no prime below m")


def zc_q(u: int, v: int, n_zc: int) -> int:
    """q = floor(qbar + 1/2) + v (-1)^floor(2 qbar), qbar = N_ZC (u + 1) / 31, in exact integer arithmetic."""
    num = int(n_zc) * (int(u) + 1)
    return (2 * num + 31) // 62 + int(v) * (-1) ** ((2 * num) // 31)


@lru_cache(maxsize=4096)
def base_sequence(u: int, v: int, m_sc: int) -> np.ndarray:
    """rbar_{u,v}(n), n < m_sc (TS 36.211 5.5.1.1 / 5.5.1.2): complex128, read-only."""
    u, v, m_sc = int(u), int(v), int(m_sc)
    if m_sc == 12:
        r = np.exp(1j * np.pi / 4 * PHI_12[u].astype(np.float64))
    elif m_sc == 24:
        r = np.exp(1j * np.pi / 4 * PHI_24[u].astype(np.float64))
    elif m_sc >= 36:
        if v and m_sc < 72:
            raise ValueError("v = 1 exists only for >= 6 RB")
        n_zc = largest_prime_below(m_sc)
        q = zc_q(u, v, n_zc)
        m = np.arange(m_sc) % n_zc
        r = np.exp(-1j * np.pi * ((q * m * (m + 1)) % (2 * n_zc)) / n_zc)
    else:
        raise ValueError(f"no LTE base sequence of length {m_sc}")
    r.setflags(write=False)
    return r


@lru_cache(maxsize=256)
def bank(m_sc: int):
    """(templates (T, m_sc) complex64, labels j = 2u + v (T,)) of every base sequence of this width."""
    vs = (0, 1) if m_sc >= 72 else (0,)
    lab = np.array([2 * u + v for u in range(N_GROUPS) for v in vs], dtype=np.int64)
    tpl = np.stack([base_sequence(j // 2, j % 2, m_sc) for j in lab]).astype(np.complex64)
    tpl.setflags(write=False)
    lab.setflags(write=False)
    return tpl, lab


def _c(c_init: int, n: int) -> np.ndarray:
    return np.asarray(gold_c(int(c_init), int(n))).astype(np.int64)


def f_gh(n_id: int) -> np.ndarray:
    """Group-hopping pattern f_gh(ns), ns = 0..19 (5.5.1.3, enabled), c_init = floor(n_ID / 30)."""
    c = _c(int(n_id) // 30, 8 * 20)
    return (c.reshape(20, 8) @ (1 << np.arange(8))) % 30


def n_pn(n_id: int, delta_ss: int = 0) -> np.ndarray:
    """n_PN(ns), ns = 0..19 (5.5.2.1.1): c_init = floor(N_ID / 30) 2^5 + ((N_ID + Delta_ss) mod 30)."""
    c = _c((int(n_id) // 30) * 32 + (int(n_id) + int(delta_ss)) % 30, 8 * SLOT_SYMBOLS * 20)
    return c.reshape(20, 8 * SLOT_SYMBOLS)[:, :8] @ (1 << np.arange(8))


def v_hop(n_id: int, delta_ss: int = 0) -> np.ndarray:
    """Sequence-hopping v(ns), ns = 0..19 (5.5.1.4): c_init = floor(n_ID / 30) 2^5 + f_ss(PUSCH)."""
    return _c((int(n_id) // 30) * 32 + (int(n_id) + int(delta_ss)) % 30, 20)


def group_of(pci: int, ns: int, group_hopping: bool = False, delta_ss: int = 0) -> int:
    """PUSCH DM-RS sequence group u in slot ns."""
    fgh = int(f_gh(pci)[ns % 20]) if group_hopping else 0
    return (fgh + (int(pci) + int(delta_ss)) % 30) % 30


# ============================================================================================ PUSCH search
@dataclass
class PuschSearch:
    fe: object                         # uplink_rx.UlFront (or None)
    hyp: object                        # uplink_rx.Hypotheses
    sc: object                         # uplink_rx.RsScores
    log10_pfa: float = 0.0
    form: str = ""                     # "same-u x K" / "group hopping" / "PCI hint"
    pairs_tested: int = 0
    count_sum: int = 0
    best: list = field(default_factory=list)          # the subframes behind the bound (dicts)
    detections: list = field(default_factory=list)    # every subframe passing on its own (dicts), time order
    pucch_like: int = 0
    labels_hint: tuple = ()
    pairs: list = field(default_factory=list)         # every slot pair entering the bound (pair_records), time order
    size: dict = field(default_factory=dict)          # the size of the whole search (pairs_bound)


def full_band_lambda(sc, comb_ratio):
    """-ln p0 of the full-band test, zeroed where the symbol is not a full-band one: one comb holding 4 times the energy
    of the other (`comb_ratio` (H,) = odd / even), or a twin peak half the taps away (both mark a comb-2 RS: an NR
    DM-RS or an SRS, not an LTE PUSCH DM-RS)."""
    full = (comb_ratio >= 1.0 / COMB_RATIO) & (comb_ratio <= COMB_RATIO)
    return np.where(full[:, None] & (sc.twin < TWIN_RATIO * sc.frac), sc.lam, 0.0)


def _pair_tables(fe, hyp, lam):
    """Per symbol: best -ln p0 of every label (B, S, 60) and of every group (max over v, (B, S, 30)); per pair (s,
    s + 7): the group sum X, the pair validity, the hypothesis count and the per-side exclusions (a neighbour symbol
    passing the same group: PUCCH-like; the side not passing on its own)."""
    Lam, arg = rx.best_per_symbol(fe, hyp, lam)                           # (B, S, 60)
    nh = hyp.n_per_symbol
    B, S, T = Lam.shape
    L2 = Lam.reshape(B, S, N_GROUPS, 2)
    Lu, vbest = L2.max(axis=3), L2.argmax(axis=3)
    D = SLOT_SYMBOLS
    if S <= D:
        z = np.zeros((B, 0, N_GROUPS))
        zb = np.zeros((B, 0, N_GROUPS), bool)
        return Lam, arg, Lu, vbest, z, np.zeros((B, 0), bool), np.zeros((B, 0)), zb, zb
    nb = np.zeros_like(Lu)
    nb[:, 1:] = np.maximum(nb[:, 1:], Lu[:, :-1])
    nb[:, :-1] = np.maximum(nb[:, :-1], Lu[:, 1:])
    thr = -math.log(NEIGHBOUR_P)
    weak = np.log(np.maximum(nh, 1) * N_LABELS / SYMBOL_P)[:, :, None]   # the symbol passes on its own, all counted
    X = Lu[:, :-D] + Lu[:, D:]
    exA = (nb[:, :-D] > thr) | (Lu[:, :-D] < weak[:, :-D])
    exB = (nb[:, D:] > thr) | (Lu[:, D:] < weak[:, D:])
    valid = (nh[:, :-D] > 0) & (nh[:, D:] > 0)
    cnt = (nh[:, :-D] * nh[:, D:]).astype(np.float64)
    return Lam, arg, Lu, vbest, X, valid, cnt, exA, exB


def _describe(fe, hyp, sc, arg, b, s, jA, jB, lam_pair, log10_p_local, fc_hz):
    """One PUSCH subframe: times, allocation of both slots, labels, cyclic shifts."""
    out = {"segment": int(b), "u": int(jA) // 2, "v": [int(jA) % 2, int(jB) % 2], "lambda": round(float(lam_pair), 2),
           "log10_p": round(float(log10_p_local), 2)}
    if jB // 2 != jA // 2:
        out["u_slot1"] = int(jB) // 2
    num = fe.num
    slots = []
    for ss, j in ((s, jA), (s + SLOT_SYMBOLS, jB)):
        h = int(arg[b, ss, j])
        k0, M = int(hyp.k0[h]), int(hyp.M[h])
        L, W = int(sc.L[h]), int(sc.W[h])
        centre = -(int(sc.tap[h, j]) + 0.5 * (W - 1)) * 12.0 / L          # ifft puts e^(j alpha n) at tap -alpha L / 2 pi
        f_lo = fc_hz + float(fe.bins[k0]) * num.scs + float(fe.cfo_hz[b])
        slots.append({"t_s": round(float(fe.sym_t[b, ss]), 7), "k0": k0, "n_rb": M // 12, "n_cs": int(round(centre)) % 12,
                      "f_lo_hz": round(f_lo, 1), "frac": round(float(sc.frac[h, j]), 3), "hyp": h, "label": int(j)})
    t_dmrs = slots[0]["t_s"]
    out["t_subframe_s"] = round(t_dmrs - (num.cp[0] + DMRS_SYMBOL * num.nfft + DMRS_SYMBOL * num.cp[1]) / fe.fs, 7)
    out["slots"] = slots
    out["n_rb"] = slots[0]["n_rb"]
    out["k0"] = slots[0]["k0"]
    out["f_lo_hz"] = slots[0]["f_lo_hz"]
    out["n_cs"] = [slots[0]["n_cs"], slots[1]["n_cs"]]
    out["hopping_rb"] = slots[0]["k0"] != slots[1]["k0"] or slots[0]["n_rb"] != slots[1]["n_rb"]
    return out


def add_structure_evidence(results: list) -> None:
    """What a PUSCH subframe has and a chirp or an FM carrier has not, whatever their phases on the subcarriers do, for
    the CP_PAIRS best pairs of every search that would verify against noise (one device read for all):
      * the cyclic prefix of its 14 symbols (TS 36.211 5.6): uplink_rx.cp_evidence_many, "cp_rho" the coherence;
      * a base sequence in the two DM-RS symbols only (TS 36.211 5.5.2.1.2: the other 12 hold data). Where every symbol
        looks a little like one, the evidence -ln p of the symbols (net of what was tried) is exponential with one scale,
        unknown and at least 1: the pair's sum against the mean of the 12 others is F(4, 24) ("seq", log10 p).
    The two are independent; "cp" of a pair is log10 p of both (Fisher: the Erlang(2) tail of the sum of their -ln p), and
    size["cp_n"] the places: slot pairs x the symbol timings that were chosen among (a symbol holds about 15 prefixes)."""
    from scipy import special
    jobs, back = [], []
    for res in results:
        if res.fe is None or not res.pairs or res.log10_pfa > VERIFY_LOG10:
            continue
        rs = sorted(res.pairs, key=lambda r: r["log10_p"])[:CP_PAIRS]
        a = lambda k: np.array([r[k] for r in rs], dtype=np.int64)  # noqa: E731
        two = lambda x, y: np.concatenate([x, y])  # noqa: E731                    the two slots, each with its own allocation
        jobs.append((res.fe, two(a("b"), a("b")), two(a("s") - DMRS_SYMBOL, a("s") - DMRS_SYMBOL + SLOT_SYMBOLS), SLOT_SYMBOLS,
                     two(a("k0"), a("k0b")), two(a("M"), a("Mb")), np.tile(np.arange(len(rs)), 2)))
        back.append((res, rs))
    for (res, rs), (lp, rho) in zip(back, rx.cp_evidence_many(jobs) if jobs else []):
        fe, nh = res.fe, res.hyp.n_per_symbol
        lam = rx.best_per_symbol(fe, res.hyp, res.sc.lam)[0].max(axis=2)                                   # any label, comb or not
        for r, p, c in zip(rs, lp, rho):
            b, s = r["b"], r["s"]
            ss = [x for x in range(s - DMRS_SYMBOL, s - DMRS_SYMBOL + 2 * SLOT_SYMBOLS) if 0 <= x < fe.S and x not in (s, s + SLOT_SYMBOLS) and nh[b, x] > 0]
            seq = 0.0
            if len(ss) >= SLOT_SYMBOLS:
                rest = max(1.0, float(np.mean(np.maximum(lam[b, ss] - math.log(N_LABELS), 0.0))))
                x = max(max(r["x"].values(), default=0.0), r["xh"]) - math.log(N_LABELS * nh[b, s]) - math.log(N_LABELS * nh[b, s + SLOT_SYMBOLS])
                n, f = len(ss), max(x, 0.0) / 2.0 / rest
                seq = math.log10(max(float(special.betainc(n, 2.0, n / (n + 2.0 * f))), 1e-300))
            r["seq"], r["cp_rho"] = round(seq, 2), round(float(c), 3)
            r["cp"] = rx.log10_gamma_tail(2, -(float(p) + seq) * math.log(10))
        num = fe.num
        res.size["cp_n"] = float(res.size["pairs"] * -(-num.sym_len // num.cp[1]))
    for res in results:                                                    # the samples have served: a result keeps the grid only
        if res.fe is not None:
            res.fe.meta.pop("y", None)


VERIFY_LOG10 = -4.0                      # stage2_verify.base.VERIFY_MAX_LOG10_PFA
CP_PAIRS = 64                            # slot pairs of a search whose subframe is measured (the best ones)
CP_MIN_LOG10 = -2.0                      # a pair counts when its subframe is there at this level on its own


def pairs_bound(pairs, size: dict) -> dict:
    """The bound of `pusch_bound` over a set of slot-pair records (PuschSearch.pairs, or the `stats` of the verifier's
    events: "x" {u: X_u > 0}, "xh" the group-hopping statistic, "t" the two DM-RS symbol times, "key" the pair's place
    in the search, for ties) and the size of the WHOLE search (`size`: "pairs" P, "count_sum" sum c, "count_max" max c,
    "groups_hint", "min_sep_s"): same u over the K best disjoint pairs of one group, group hopping over the best pair,
    the hinted groups, + log10(forms) (module docstring). Over every pair of the search it is the search's bound.
    Returns {"log10_pfa", "form", "witness" ((u, [records]) of the same-u / hint forms), "hop" (the best hopping
    record or None), "b_hop"}.

    Phase 17V: that is the bound for noise. The pairs also have to be subframes against chirps and FM (add_structure_evidence):
    with `size["cp_n"]`, the places such a signal was looked at, only the pairs that show the cyclic prefix and data around
    the DM-RS (their "cp", log10 p of both, <= CP_MIN_LOG10) count, and the result is the weaker of their bound for noise and of the Poisson form
    over their "cp" terms ("cp_log10")."""
    if size.get("cp_n"):
        kept = [r for r in pairs if (r.get("cp") or 0.0) <= CP_MIN_LOG10]
        if not kept:
            return {"log10_pfa": 0.0, "form": "no subframe around the DM-RS", "witness": None, "hop": None, "b_hop": 0.0, "cp_log10": 0.0}
        out = pairs_bound(kept, {k: v for k, v in size.items() if k != "cp_n"})
        lcp, ln, acc = 0.0, math.log10(float(size["cp_n"])), 0.0
        for k, p in enumerate(sorted(float(r["cp"]) for r in kept), start=1):
            acc += p
            lcp = min(lcp, k * ln + acc - math.lgamma(k + 1) / math.log(10))
        out["cp_log10"] = lcp
        out["log10_pfa"] = max(out["log10_pfa"], lcp)
        return out
    P, csum, cmax = int(size["pairs"]), float(size["count_sum"]), float(size["count_max"])
    min_sep = float(size["min_sep_s"])
    hint = tuple(size.get("groups_hint") or ())
    n_per_group = 4                                                        # v of each slot
    by_u: dict = {}
    for r in pairs:
        for u, x in r["x"].items():
            by_u.setdefault(int(u), []).append((float(x), r))

    def same_u(groups):
        n_lab = n_per_group * len(groups)
        best = (0.0, None)
        for u in groups:
            cand = sorted(by_u.get(u, ()), key=lambda xr: (-xr[0], -xr[1]["key"]))[: 4 * K_MAX]
            chosen = rx.disjoint_greedy(cand, lambda xr: xr[1]["t"], min_sep)[:K_MAX]
            acc = 0.0
            for K, (x, r) in enumerate(chosen, start=1):
                acc += x
                if K == 1:
                    bnd = math.log10(n_lab * csum) + rx.log10_gamma_tail(2, acc)
                else:
                    bnd = math.log10(n_lab) + rx.log10_comb(P, K) + K * math.log10(cmax) + rx.log10_gamma_tail(2 * K, acc)
                if bnd < best[0]:
                    best = (bnd, (u, [r for _, r in chosen[:K]]))
        return best

    b_same, w_same = same_u(range(N_GROUPS))
    b_same = min(0.0, b_same + math.log10(K_MAX))
    hop = max(pairs, key=lambda r: (r["xh"], -r["key"]), default=None)
    xh = float(hop["xh"]) if hop is not None else 0.0
    b_hop = min(0.0, math.log10(N_LABELS ** 2 * csum) + rx.log10_gamma_tail(2, xh))
    forms = [(b_same, "same u", w_same), (b_hop, "group hopping", None)]
    if hint:
        b_hint, w_hint = same_u(hint)
        forms.append((min(0.0, b_hint + math.log10(K_MAX)), "PCI hint", w_hint))
    bnd, form, w = min(forms, key=lambda f: f[0])
    return {"log10_pfa": min(0.0, bnd + math.log10(len(forms))), "form": form, "witness": w,
            "hop": hop if xh > 0 else None, "b_hop": b_hop}


def pusch_bound(fe, hyp, sc, comb_ratio, groups_hint=(), fc_hz: float = 0.0, local_max_log10: float = -5.0) -> PuschSearch:
    """The PUSCH DM-RS pairs of a front end and their false-alarm bound (see the module docstring). `comb_ratio`:
    (H,) odd / even comb energy of every hypothesis (uplink_rx.comb_scores); `groups_hint`: sequence groups u to try
    first (a paired downlink's PCI mod 30). The bound is `pairs_bound` over every pair record (`res.pairs`)."""
    res, finish = _pusch_pairs(fe, hyp, sc, comb_ratio, groups_hint, fc_hz, local_max_log10)
    add_structure_evidence([res])
    return finish()


def _pusch_pairs(fe, hyp, sc, comb_ratio, groups_hint, fc_hz: float, local_max_log10: float = -5.0):
    """(PuschSearch, finish): the pairs of a front end with their bound for noise, and the function that gives them their
    bound, best subframes and detections once the pairs carry their cyclic-prefix evidence (add_structure_evidence)."""
    res = PuschSearch(fe, hyp, sc)
    Lam, arg, Lu, vbest, X, valid, cnt, exA, exB = _pair_tables(fe, hyp, full_band_lambda(sc, comb_ratio))
    if X.shape[1] == 0 or not valid.any():
        return res, lambda: res
    D = SLOT_SYMBOLS
    P = int(valid.sum())
    csum = float(cnt[valid].sum())
    cmax = float(cnt[valid].max())
    res.pairs_tested, res.count_sum = P, int(csum)
    unbal = (Lu[:, :-D] < BALANCE * 0.5 * X) | (Lu[:, D:] < BALANCE * 0.5 * X)
    excl = exA | exB | unbal
    Xe = np.where(valid[:, :, None] & ~excl, X, 0.0)
    weak = -math.log(SYMBOL_P)
    pucch = valid[:, :, None] & excl & (Lu[:, :-D] >= weak) & (Lu[:, D:] >= weak) & (X > 2 * -math.log(1e-6))
    res.pucch_like = int(np.sum(pucch.any(axis=2)))
    sym_len_s = fe.num.sym_len / fe.fs
    n_per_group = 4                                                        # v of each slot

    def pair_times(item):
        b, s = item[0], item[1]
        return (fe.sym_t[b, s], fe.sym_t[b, s + D])

    def labels(b, s, u):
        return 2 * u + int(vbest[b, s, u]), 2 * u + int(vbest[b, s + D, u])

    def hop_labels(b, s):
        uA = int(np.argmax(np.where(exA[b, s], 0.0, Lu[b, s])))
        uB = int(np.argmax(np.where(exB[b, s], 0.0, Lu[b, s + D])))
        return 2 * uA + int(vbest[b, s, uA]), 2 * uB + int(vbest[b, s + D, uB])

    # group hopping: the best label of each DM-RS symbol on its own (60 x 60 label pairs)
    A = np.where(exA, 0.0, Lu[:, :-D]).max(axis=2)
    Bq = np.where(exB, 0.0, Lu[:, D:]).max(axis=2)
    bal = (np.minimum(A, Bq) >= BALANCE * 0.5 * (A + Bq))
    Xh = np.where(valid & bal, np.where((A > 0) & (Bq > 0), A + Bq, 0.0), 0.0)
    # every pair with a positive statistic: what the bound is made of (and the verifier's events)
    ubest = Xe.argmax(axis=2)
    xbest = np.take_along_axis(Xe, ubest[:, :, None], axis=2)[:, :, 0]
    res.size = {"pairs": P, "count_sum": csum, "count_max": cmax, "groups_hint": [int(u) for u in groups_hint],
                "min_sep_s": 0.5 * sym_len_s}
    res.pairs = pair_records(fe, hyp, arg, Xe, Xh, xbest, ubest, cnt, valid, labels, hop_labels, fc_hz)
    res.log10_pfa = pairs_bound(res.pairs, res.size)["log10_pfa"]

    def finish():
        out = pairs_bound(res.pairs, res.size)
        if groups_hint:
            res.labels_hint = tuple(groups_hint)
        res.log10_pfa, form, w = out["log10_pfa"], out["form"], out["witness"]
        res.form = form
        if w is not None and form != "group hopping":
            u, chosen = w
            res.best = [_describe(fe, hyp, sc, arg, r["b"], r["s"], *labels(r["b"], r["s"], u), r["x"][u],
                                  math.log10(n_per_group * N_GROUPS * cnt[r["b"], r["s"]]) + rx.log10_gamma_tail(2, r["x"][u]), fc_hz)
                        for r in chosen]
            res.form = f"{form}, {len(chosen)} subframe(s)"
        elif out["hop"] is not None:
            r = out["hop"]
            res.best = [_describe(fe, hyp, sc, arg, r["b"], r["s"], *hop_labels(r["b"], r["s"]), r["xh"], out["b_hop"], fc_hz)]
        # every subframe that passes on its own (its own pair count), for the measurements and the LTE-M helper
        items = [(r["b"], r["s"], r["log10_p"], r["same"]) for r in res.pairs if r["log10_p"] <= local_max_log10]
        items.sort(key=lambda t: t[2])
        keep = rx.disjoint_greedy(items, pair_times, 0.5 * sym_len_s)
        dets = []
        for b, s, lp, same in keep:
            if same:
                jA, jB = labels(b, s, int(ubest[b, s]))
                x = xbest[b, s]
            else:
                jA, jB = hop_labels(b, s)
                x = Xh[b, s]
            dets.append(_describe(fe, hyp, sc, arg, b, s, jA, jB, x, lp, fc_hz))
        res.detections = sorted(dets, key=lambda d: d["t_subframe_s"])
        return res
    return res, finish


def pair_records(fe, hyp, arg, Xe, Xh, xbest, ubest, cnt, valid, labels, hop_labels, fc_hz: float) -> list[dict]:
    """One record per slot pair (s, s + 7) with a positive same-group statistic (some X_u) or group-hopping statistic,
    in search order: what `pairs_bound` reads ("x" {u: X_u}, "xh", "t" the DM-RS symbol times, "key"), its own
    per-subframe p ("log10_p": 4 x 30 [or 60^2] x c labels and hypotheses of the pair, Erlang(2) tail, x 2 forms; "same":
    the same-group form is the better), where its energy is ("t0_s", "t1_s": the subframe, from 3 symbols before the
    first DM-RS to 3 symbols after the second, s from the start of the band; "f_lo_hz", "f_hi_hz": the outer edges of
    the allocated subcarriers of both slots, absolute, at the pair's best labels) and "u" (the best group, -1 for a
    group-hopping pair)."""
    D = SLOT_SYMBOLS
    num = fe.num
    n_per_group = 4
    pre = (num.cp[0] + DMRS_SYMBOL * num.nfft + DMRS_SYMBOL * num.cp[1]) / fe.fs        # slot start -> DM-RS useful start
    post = ((SLOT_SYMBOLS - DMRS_SYMBOL) * num.nfft + (SLOT_SYMBOLS - DMRS_SYMBOL - 1) * num.cp[1]) / fe.fs
    Sx = Xe.shape[1]
    out = []
    for b, s in zip(*np.nonzero(valid & ((xbest > 0) | (Xh > 0)))):
        b, s = int(b), int(s)
        c = cnt[b, s]
        lp_same = math.log10(n_per_group * N_GROUPS * c) + rx.log10_gamma_tail(2, xbest[b, s]) if xbest[b, s] > 0 else 0.0
        lp_hop = math.log10(N_LABELS ** 2 * c) + rx.log10_gamma_tail(2, Xh[b, s]) if Xh[b, s] > 0 else 0.0
        same = lp_same <= lp_hop
        xs = {int(u): float(Xe[b, s, u]) for u in np.flatnonzero(Xe[b, s] > 0)}
        jA, jB = labels(b, s, int(ubest[b, s])) if xs else hop_labels(b, s)
        edges, hs = [], []
        for ss, j in ((s, jA), (s + D, jB)):
            h = int(arg[b, ss, j])
            hs.append(h)
            f0 = fc_hz + float(fe.bins[int(hyp.k0[h])]) * num.scs + float(fe.cfo_hz[b])      # lowest subcarrier centre
            edges += [f0 - 0.5 * num.scs, f0 + (int(hyp.M[h]) - 0.5) * num.scs]
        ta, tb = float(fe.sym_t[b, s]), float(fe.sym_t[b, s + D])
        out.append({"b": b, "s": s, "key": b * Sx + s, "x": xs, "xh": float(Xh[b, s]), "t": (ta, tb),
                    "log10_p": min(lp_same, lp_hop) + math.log10(2), "same": bool(same),
                    "u": int(ubest[b, s]) if xs else -1, "k0": int(hyp.k0[hs[0]]), "M": int(hyp.M[hs[0]]),
                    "k0b": int(hyp.k0[hs[1]]), "Mb": int(hyp.M[hs[1]]), "t0_s": ta - pre, "t1_s": tb + post,
                    "f_lo_hz": min(edges), "f_hi_hz": max(edges)})
    return out


def search_pusch(iq, fs: float, band_hz: float, fc_hz: float = 0.0, pci_hint=None, max_segments: int = rx.MAX_SEGMENTS,
                 fe=None, spans=None) -> PuschSearch:
    """Front end at 15 kHz (or the given one), allocation hypotheses, the DM-RS test against every LTE base
    sequence, and the PUSCH pairs with their bound. `pci_hint`: PCIs of the paired LTE downlink (u = PCI mod 30).
    `spans`: sample intervals of iq the segments are taken in (file mode: the track's own time; the bound's P and
    hypothesis counts are then those of the pairs inside them)."""
    if fe is None:
        fe = rx.front_end(iq, fs, band_hz, SCS, max_segments=max_segments, spans=spans, keep_samples=True)
    if fe is None:
        return PuschSearch(None, None, None)
    hyp = rx.allocation_hypotheses(fe, ALLOWED_M)
    sc = rx.rs_scores(fe, hyp, bank, N_LABELS)
    _, ratio = rx.comb_scores(fe, hyp)
    groups = tuple(sorted({int(p) % 30 for p in pci_hint})) if pci_hint else ()
    return pusch_bound(fe, hyp, sc, ratio[:, 0], groups, fc_hz)


def search_pusch_many(items: list) -> list:
    """search_pusch of many bands at once (phase 8F2): items [(iq, fs, band_hz, fc_hz, pci_hint, spans)]. Each band's
    front end and allocation hypotheses are its own (as alone); the DM-RS tests of every band run in one
    rs_scores_many / comb_scores_many pass (each hypothesis with the magnitudes it gets alone); each band's pairs and
    bound are its own. Each result equals search_pusch on that band alone."""
    fes = [rx.front_end(iq, fs, band, SCS, max_segments=rx.MAX_SEGMENTS, spans=spans, keep_samples=True) for iq, fs, band, _, _, spans in items]
    jobs = [(fe, rx.allocation_hypotheses(fe, ALLOWED_M)) for fe in fes if fe is not None]
    scs = iter(rx.rs_scores_many(jobs, bank, N_LABELS))
    combs = iter(rx.comb_scores_many(jobs))
    it = iter(jobs)
    out = []
    for (iq, fs, band, fc_hz, pci_hint, spans), fe in zip(items, fes):
        if fe is None:
            out.append(PuschSearch(None, None, None))
            continue
        _, hyp = next(it)
        sc = next(scs)
        _, ratio = next(combs)
        groups = tuple(sorted({int(p) % 30 for p in pci_hint})) if pci_hint else ()
        out.append(_pusch_pairs(fe, hyp, sc, ratio[:, 0], groups, fc_hz))
    add_structure_evidence([o[0] for o in out if isinstance(o, tuple)])
    return [o[1]() if isinstance(o, tuple) else o for o in out]


def pusch_transmissions(iq, fs: float, band_hz: float | None = None, fc_hz: float = 0.0, pci_hint=None,
                        max_log10_p: float = -5.0, max_segments: int = rx.MAX_SEGMENTS) -> list[list[dict]]:
    """LTE-M helper: the PUSCH subframes of every emission of a batch.

    iq: (N,) or (E, N) complex baseband at fs, centred at fc_hz (NumPy or CuPy); band_hz defaults to 0.9 fs. Returns,
    per emission, a list (time order) of dicts, one per detected subframe:
      t_subframe_s   start of the subframe (s from the row's first sample; the DM-RS of slot 0 minus 3 symbols)
      k0, n_rb       first subcarrier (column of the 15 kHz grid of the row, see `grid_bins`) and RBs of slot 0
      rb_start       (k0 - rb_phase) // 12, RBs counted from the lowest whole RB of the row's grid (rb_phase = k0 mod 12
                     of the strongest detection of the row: one RB numbering per row)
      f_lo_hz        absolute frequency of the lowest allocated subcarrier (fc_hz + bin x 15 kHz + grid offset)
      u, v           DM-RS sequence group / base sequence number (same label in both slots)
      n_cs           [slot 0, slot 1] cyclic shift estimate (0..11, relative to the CP timing)
      slots          per slot: t_s, k0, n_rb, n_cs, f_lo_hz, frac (energy fraction in the RS window)
      lambda         -ln of the product of the two symbol p-values; log10_p its Erlang(2) tail x 60 x the pair's
                     allocation hypotheses (a per-subframe statistic, NOT the search-wide bound of `pusch_bound`)
    Only subframes with log10_p <= max_log10_p. Every row is an emission of its own (phase 8F2; it was one front end
    over the segments of all rows, which pooled the noise floor, keyed the Rayleigh magnitudes by the batch's chunks,
    capped the segments at max_segments x E and padded every segment to the batch's longest): each row's segments,
    floor, front end, hypotheses, magnitudes and pairs are its own, the DM-RS tests of all rows run in one
    rs_scores_many / comb_scores_many pass, so a row gives what it gives alone."""
    xp_iq = iq if iq.ndim == 2 else iq[None, :]
    E = int(xp_iq.shape[0])
    band = 0.9 * fs if band_hz is None else band_hz
    fes = [rx.front_end(xp_iq[e], fs, band, SCS, max_segments=max_segments, keep_samples=True) for e in range(E)]
    jobs = [(fe, rx.allocation_hypotheses(fe, ALLOWED_M)) for fe in fes if fe is not None]
    scs = iter(rx.rs_scores_many(jobs, bank, N_LABELS))
    combs = iter(rx.comb_scores_many(jobs))
    it = iter(jobs)
    groups = tuple(sorted({int(p) % 30 for p in (pci_hint or ())}))
    out: list[list[dict]] = [[] for _ in range(E)]
    for e, fe in enumerate(fes):
        if fe is None:
            continue
        _, hyp = next(it)
        _, ratio = next(combs)
        res = pusch_bound(fe, hyp, next(scs), ratio[:, 0], groups, fc_hz, local_max_log10=max_log10_p)
        out[e] = list(res.detections)
    for e, dets in enumerate(out):
        if not dets:
            continue
        ref = min(dets, key=lambda d: d["log10_p"])
        phase = ref["k0"] % 12
        for d in dets:
            d["rb_start"] = (d["k0"] - phase) // 12
            d["rb_phase"] = phase
    return out


# ============================================================================================ the cell from group hopping
@lru_cache(maxsize=1)
def _fgh_table() -> np.ndarray:
    """f_gh(ns) of the 17 hopping patterns (c_init = floor(PCI / 30) = 0..16), (17, 20)."""
    return np.stack([f_gh(30 * g) for g in range(17)])


def pci_from_hopping(detections: list[dict], delta_ss: int = 0, slot_s: float = 0.5e-3, top: int = 3) -> dict | None:
    """The PCI a UE's DM-RS group sequence implies when group hopping is on (TS 36.211 5.5.1.3: u(ns) = (f_gh(ns) +
    (PCI + Delta_ss) mod 30) mod 30, f_gh from c_init = floor(PCI / 30)): every detected slot gives (time, u); for
    each of the 17 patterns and 20 slot numbers of the first slot, the f_ss explaining most slots. 17 x 20 x 30 =
    10 200 hypotheses; log10_p = log10(10 200) + log10 P(Bin(n, 1/30) >= matches) bounds a chance fit. The slot
    numbers come from the slot times (one cell's UEs: timing-advance differences above 0.25 ms would misplace a slot)."""
    from math import comb, log10
    obs = [(sl["t_s"], sl["label"] // 2) for d in detections for sl in d.get("slots", [])]
    if len(obs) < 4:
        return None
    t0 = min(t for t, _ in obs)
    n = np.array([int(round((t - t0) / slot_s)) for t, _ in obs])
    u = np.array([x for _, x in obs])
    keep = {}
    for i, (ni, ui) in enumerate(zip(n, u)):
        keep.setdefault(ni, ui)                         # one observation per slot (overlapping boxes repeat slots)
    n = np.array(list(keep.keys()))
    u = np.array(list(keep.values()))
    F = _fgh_table()
    cands = []
    for g in range(17):
        for ns0 in range(20):
            fss = (u - F[g, (ns0 + n) % 20]) % 30
            cnt = np.bincount(fss, minlength=30)
            f = int(np.argmax(cnt))
            pci = 30 * g + (f - delta_ss) % 30
            if pci < 504:
                cands.append((int(cnt[f]), pci, ns0))
    cands.sort(key=lambda c: -c[0])
    N, m = len(n), cands[0][0]
    tail = sum(comb(N, k) * (1 / 30) ** k * (29 / 30) ** (N - k) for k in range(m, N + 1))
    return {"slots": N, "best": [{"pci": p, "matches": k, "slot_of_first": ns} for k, p, ns in cands[:top]],
            "log10_p": round(min(0.0, log10(17 * 20 * 30) + log10(max(tail, 1e-300))), 1)}
