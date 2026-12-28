"""LTE-V2X sidelink (PC5, transmission modes 3 and 4): the search and the control / broadcast decode of a band.

What a subframe holds (3GPP TS 36.211 V15.14.0 clause 9; symbols l = 0..13 of the subframe, normal cyclic prefix, the last one a guard):
  control channel (PSCCH)   two resource blocks; reference symbols l = 2, 5, 8, 11 (9.8): the LTE base sequence of 24 subcarriers with u = f_ss = 8, no hopping, one cyclic
                            shift of {0, 3, 6, 9} for all four (Table 9.8-2), orthogonal sequence + + + +: the same 24 values four times, three symbols apart, whoever sends;
                            ten QPSK symbols (the last not sent), scrambled with c_init = 510 (9.4.1), carrying SCI format 1: 32 bits + CRC-16 (no mask), tail-biting
                            convolutional code, 480 bits after rate matching, interleaved time first over C_mux = 10 columns (TS 36.212 V15.12.0 5.4.3)
  shared channel (PSSCH)    right above it in a pool with adjacent resource blocks (TS 36.213 V15.13.0 14.1.1.4C): 2^a 3^b 5^c resource blocks, the same four reference symbols, their
                            sequences drawn from n_X = the CRC of this subframe's control block (Table 9.8-1). NEVER decoded: only its width is measured, by those sequences
  synchronisation           PSSS in l = 1, 2 (Zadoff-Chu 63, root 26 or 37), SSSS in l = 11, 12 (the subframe-5 form; modes 1 and 2, device to device, send the
                            subframe-0 form: both are tried, and where that one fits better nothing is claimed), PSBCH on the 72 subcarriers around, reference symbols
                            l = 4, 6, 9, QPSK in l = 0, 3, 5, 7, 8, 10 (13 not sent), c_init = N_ID_SL, 48 bits + CRC-16 (5.4.1)

The search (`search`) runs on the uplink front end (uplink_rx.front_end: active segments, cyclic-prefix timing, symbol grid). Every symbol is a possible start and every subcarrier a
possible place; places whose reference symbols do not resemble one another are not tested further but are COUNTED. One symbol's test is uplink_rx's: the values are reduced to their
phases, given independent Rayleigh magnitudes (so that any input with independent uniform phases becomes circular Gaussian exactly), multiplied by the conjugate sequence and
transformed to delay; the energy fraction in W taps is Beta(W, L - W). The four symbols are independent and share one delay. The bound rests on the THREE WEAKEST of them, whose sum of
-ln p lies below an Erlang(3) variable, times the L delays: an emission of the family with one symbol that really carries the sequence (an LTE uplink of a cell with group 8 has two, seven
symbols apart) proves nothing by it.

A decoded word and its CRC stay in the process: the demodulator (nacw/stage3_demod/waveforms/cv2x_pc5.py) reads the modulation and coding index and the sub-channel arithmetic from them and
lets nothing else out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..dsp._util import fft_of
from ..dsp.ofdm_rx import extract_symbols
from ..fec.convcode import lte_conv_rate_dematch
from ..fec.gf2 import crc_value
from ..fec.viterbi_batch import viterbi_tailbiting
from ..seq.gold import gold_c
from ..seq.lte import sss_all
from ..seq.zc import zadoff_chu
from . import uplink_rx as rx
from .uplink import base_sequence

SCS = 15e3
TS = 1.0 / 30.72e6
M_CTL, U_CTL, CTL_SHIFTS = 24, 8, (0, 3, 6, 9)
CTL_RS, CTL_DATA = (2, 5, 8, 11), (0, 1, 3, 4, 6, 7, 9, 10, 12)      # of the subframe; 13 is counted in the mapping and not sent
M_SYNC, M_PSBCH = 62, 72
ROOTS = (26, 37)
BCH_RS, BCH_DATA = (4, 6, 9), (0, 3, 5, 7, 8, 10)
SCI_BITS, MIB_BITS = 32, 48
SCRAMBLE_CTL = 510
SUBFRAME_S = 1e-3
ON_AIR_S = (30720 - 2192) * TS                 # the last symbol is a guard (TS 36.211 9.2.5)
MAX_SEGMENTS = 128
COH_CTL, COH_SYNC = 0.33, 0.30                 # resemblance of the reference symbols below which a place is counted but not tested
MIN_LAM, SHARE, CONTRAST = 1.0, 0.2, 2.5       # each reference symbol counts (p <= 0.37, a fifth of the mean evidence), and their mean stands above the data symbols' by this factor
LISTED = -3.0                                  # log10 of the expected number of chance finds of a whole search at which one is listed
SURE = -12.0
MAX_TESTS = 1 << 17
N_RAY = 509
# TS 36.331 V15.13.0 SL-CommResourcePoolV2X-r14: numSubchannel-r14, and the values of sizeSubchannel-r14 where control and shared channel are adjacent
N_SUBCH = (1, 3, 5, 8, 10, 15, 20)
SUBCH_RB = (5, 6, 10, 15, 20, 25, 50, 75, 100)
BANDWIDTH_RB = (6, 15, 25, 50, 75, 100)        # sl-Bandwidth-r14
WIDTHS_RB = tuple(sorted(2 ** a * 3 ** b * 5 ** c for a in range(7) for b in range(5) for c in range(3) if 2 ** a * 3 ** b * 5 ** c <= 100))


def symbol_start_ts(l: int) -> int:
    """Ts from the start of the subframe to the useful part of symbol l (TS 36.211 Table 5.6-1)."""
    return (l // 7) * 15360 + 160 + (l % 7) * (2048 + 144)


# ============================================================================================ one symbol's test
@lru_cache(maxsize=64)
def _magnitudes(L: int) -> np.ndarray:
    r = np.random.default_rng([36211, int(L)])
    return np.sqrt(r.exponential(1.0, (N_RAY, L))).astype(np.float32)


def _lambda(F, W: int, L: int):
    """-ln P(Beta(W, L - W) > F), the binomial sum (uplink_rx.log_beta_sf without the lgamma tables of the host)."""
    xp = xp_of(F)
    F = xp.clip(F.astype(xp.float64), 1e-12, 1.0 - 1e-12)
    s = sum(math.comb(L - 1, i) * (F / (1.0 - F)) ** i for i in range(W))
    return -((L - 1) * xp.log1p(-F) + xp.log(s))


def delay_fraction(Y, ref, rows, W: int):
    """Y (H, n, L) received values, ref broadcastable to it, rows (H, n) int: the energy fraction in the W taps from each delay, (H, n, L)."""
    xp = xp_of(Y)
    L = Y.shape[-1]
    R = xp.asarray(_magnitudes(L))[xp.asarray(rows) % N_RAY]
    Z = fft_of(Y).ifft(Y / (xp.abs(Y) + np.float32(1e-20)) * R * xp.conj(ref), axis=-1)
    P = (Z.real ** 2 + Z.imag ** 2).astype(xp.float32)
    c = xp.cumsum(xp.concatenate([xp.zeros(P.shape[:-1] + (1,), P.dtype), P, P[..., : W - 1]], axis=-1), axis=-1, dtype=xp.float64)
    return (c[..., W:] - c[..., :-W]) / xp.maximum(c[..., L: L + 1], 1e-30)


def delay_lambda(Y, ref, rows, W: int):
    """-ln p of delay_fraction, (H, n, L)."""
    return _lambda(delay_fraction(Y, ref, rows, W), W, Y.shape[-1])


def log10_erlang(k: int, x):
    """log10 P(sum of k unit exponentials > x), arrays."""
    xp = xp_of(x)
    s = sum(x ** i / math.factorial(i) for i in range(k))
    return (-x + xp.log(s)) / math.log(10.0)


# ============================================================================================ sequences
@lru_cache(maxsize=1)
def _control_ref() -> np.ndarray:
    return np.asarray(base_sequence(U_CTL, 0, M_CTL)).astype(np.complex64)


@lru_cache(maxsize=1)
def _psss() -> np.ndarray:
    return np.stack([np.delete(np.asarray(zadoff_chu(u, 63)), 31) for u in ROOTS]).astype(np.complex64)


@lru_cache(maxsize=2)
def _ssss(i_root: int) -> np.ndarray:
    """(336, 62) for N_ID2 = floor(N / 168) = i_root: the subframe-5 form (transmission modes 3 and 4) of the 168 identities, then their subframe-0 form (modes 1 and 2, device to device;
    TS 36.211 9.7.2.1)."""
    return np.concatenate([np.asarray(sss_all(form))[3 * np.arange(168) + int(i_root)] for form in (5, 0)]).astype(np.float32)


def _ssss_lambda(Y, rows, taps, i_root: int, W: int):
    """Y (H, 2, 62) the two SSSS symbols of each place, rows (H, 2), taps (H,): -ln p of the energy fraction in the W taps from the place's own delay against every row of _ssss,
    (H, 2, 336). delay_lambda at one delay only."""
    xp = xp_of(Y)
    x = Y / (xp.abs(Y) + np.float32(1e-20)) * xp.asarray(_magnitudes(M_SYNC))[xp.asarray(rows) % N_RAY]
    turn = np.exp(2j * np.pi / M_SYNC * (np.asarray(taps)[:, None, None] + np.arange(W)[None, :, None]) * np.arange(M_SYNC)).astype(np.complex64)
    Z = (x[:, :, None, :] * xp.asarray(turn)[:, None]) @ xp.asarray(_ssss(i_root).T.astype(np.complex64))
    F = (Z.real ** 2 + Z.imag ** 2).sum(axis=2) / (M_SYNC * xp.maximum((x.real ** 2 + x.imag ** 2).sum(axis=-1), 1e-30))[:, :, None]
    return _lambda(F, W, M_SYNC)


def broadcast_refs(n_sl: int) -> list:
    """The PSBCH reference sequences of l = 4, 6, 9 (Table 9.8-3)."""
    w = (1, 1, 1) if n_sl % 2 == 0 else (1, -1, 1)
    r = base_sequence((n_sl // 16) % 30, 0, M_PSBCH) * np.exp(2j * np.pi * ((n_sl // 2) % 8) / 12 * np.arange(M_PSBCH))
    return [a * r for a in w]


def shared_groups(n_x: int) -> np.ndarray:
    """(10, 4): the base-sequence group u of the four PSSCH reference symbols for each subframe number k mod 10 of the pool (Table 9.8-1; f_gh of 5.5.1.3 with c_init =
    floor(n_X / 30) at n_s = 2 n_ss, 2 n_ss + 1, n_ss = 2 (k mod 10) + i)."""
    c = np.asarray(gold_c(int(n_x) // 30, 8 * 40)).astype(np.int64).reshape(40, 8)
    f = (c << np.arange(8)).sum(axis=1) % 30
    return ((f + (int(n_x) // 16) % 30) % 30).reshape(10, 4)


# ============================================================================================ the search
@dataclass
class Found:
    """One subframe found: control block or synchronisation."""
    kind: str                      # "control" | "sync"
    b: int
    s0: int                        # grid column of the subframe's symbol 0 (may be negative: not inside the segment)
    k0: int                        # first subcarrier column of the 24 / 62
    t0: float                      # s from the start of the cut
    tap: int
    log10_p: float
    root: int = 0
    n_sl: int = -1
    rb: int = 2                    # resource blocks from k0 up that belong to it (measured)
    snr_db: float = 0.0
    lam: tuple = ()
    grid: object = None            # (14, K) the subframe's own symbols, cut on its own slot structure (_own_grids)
    valid: np.ndarray = None       # (14,) those inside the segment


@dataclass
class Search:
    fe: object
    found: list = field(default_factory=list)
    n: float = 0.0                 # places searched: segments x start symbols x subcarriers, control and synchronisation
    tested: int = 0


def _moving(a, w: int):
    """Sum of w neighbours along the last axis: (..., K - w + 1)."""
    xp = xp_of(a)
    c = xp.cumsum(a, axis=-1, dtype=xp.complex128 if a.dtype.kind == "c" else xp.float64)
    c = xp.concatenate([xp.zeros(c.shape[:-1] + (1,), c.dtype), c], axis=-1)
    return c[..., w:] - c[..., :-w]


def _alike(G, E, lag: int, w: int):
    """|coherence| of symbol s and s + lag over the w subcarriers from each k: (B, S - lag, K - w + 1)."""
    xp = xp_of(G)
    e = _moving(E, w)
    return xp.abs(_moving(G[:, :-lag] * xp.conj(G[:, lag:]), w)) / xp.sqrt(xp.maximum(e[:, :-lag] * e[:, lag:], 1e-300))


def _pick(score, thr: float):
    """Host (b, s, k) of the places at or above thr, at most MAX_TESTS, the most alike first."""
    idx = np.argwhere(to_host(score >= thr))
    if len(idx) > MAX_TESTS:
        sc = to_host(score)[tuple(idx.T)]
        idx = idx[np.sort(np.argsort(-sc, kind="stable")[:MAX_TESTS])]
    return idx.T if len(idx) else (np.zeros(0, np.int64),) * 3


def _values(G, b, s, k0, lags, L: int):
    """(H, n, L) grid values of symbols s + lags on the L subcarriers from k0."""
    xp = xp_of(G)
    B, S, K = G.shape
    flat = G.reshape(-1)
    base = (b[:, None] * S + s[:, None] + np.asarray(lags)[None, :]) * K + k0[:, None]
    return flat[xp.asarray(base)[:, :, None] + xp.arange(L)[None, None, :]]


def _chunks(n: int, step: int = 1 << 14):
    return [(a, min(a + step, n)) for a in range(0, n, step)]


def _control(fe, out: list) -> float:
    G = fe.grid
    xp = xp_of(G)
    B, S, K = G.shape
    if S < 10 or K < M_CTL:
        return 0.0
    v = fe.valid
    ok = v[:, :-9] & v[:, 3:-6] & v[:, 6:-3] & v[:, 9:]
    n = float(ok.sum()) * (K - M_CTL + 1)
    if not n:
        return 0.0
    E = (G.real ** 2 + G.imag ** 2).astype(xp.float32)
    a = _alike(G, E, 3, M_CTL)
    score = (a[:, :-6] + a[:, 3:-3] + a[:, 6:]) / 3.0 * xp.asarray(ok)[:, :, None]
    b, s, k = _pick(score, COH_CTL)
    ref = xp.asarray(_control_ref())
    log10_n = math.log10(n)
    for i, j in _chunks(len(b)):
        rows = (b[i:j, None] * 131 + (s[i:j, None] + np.array([0, 3, 6, 9])) * 17 + k[i:j, None]).astype(np.int64)
        lam = delay_lambda(_values(G, b[i:j], s[i:j], k[i:j], (0, 3, 6, 9), M_CTL), ref, rows, 2)
        tot = lam.sum(axis=1) - lam.max(axis=1)
        tap = xp.argmax(tot, axis=-1)
        lp = math.log10(M_CTL) + log10_erlang(3, xp.take_along_axis(tot, tap[:, None], axis=-1)[:, 0])
        lp, tap = to_host(lp), to_host(tap)
        go = np.flatnonzero(lp + log10_n <= LISTED)
        if not len(go):
            continue
        lh = to_host(lam[xp.asarray(go), :, xp.asarray(tap[go])])
        # the six data symbols between them, against the same sequence at the same delay
        d = to_host(delay_lambda(_values(G, b[i:j][go], s[i:j][go], k[i:j][go], (1, 2, 4, 5, 7, 8), M_CTL), ref,
                                 rows[go][:, :1] + np.arange(1, 7), 2)[xp.arange(len(go)), :, xp.asarray(tap[go])])
        keep = (lh.min(axis=1) >= np.maximum(MIN_LAM, SHARE * lh.mean(axis=1))) & (lh.mean(axis=1) >= CONTRAST * np.maximum(d.mean(axis=1), 1.0))
        for g, l4 in zip(go[keep], lh[keep]):
            bb, ss = int(b[i + g]), int(s[i + g])
            out.append(Found("control", bb, ss - 2, int(k[i + g]), float(fe.sym_t[bb, ss]) - symbol_start_ts(2) * TS, int(tap[g]), float(lp[g]), lam=tuple(l4)))
    return n


def _sync(fe, out: list) -> float:
    G = fe.grid
    xp = xp_of(G)
    B, S, K = G.shape
    if S < 12 or K < M_PSBCH:
        return 0.0
    v = fe.valid
    ok = v[:, :-11] & v[:, 1:-10] & v[:, 10:-1] & v[:, 11:]
    n = float(ok.sum()) * (K - M_SYNC + 1)
    if not n:
        return 0.0
    E = (G.real ** 2 + G.imag ** 2).astype(xp.float32)
    a = _alike(G, E, 1, M_SYNC)
    score = xp.minimum(a[:, :-10], a[:, 10:]) * xp.asarray(ok)[:, :, None]
    b, s, k = _pick(score, COH_SYNC)
    log10_n, W = math.log10(n), 3
    for i, j in _chunks(len(b), 1 << 12):
        rows = (b[i:j, None] * 131 + (s[i:j, None] + np.array([0, 1])) * 17 + k[i:j, None]).astype(np.int64)
        Y = _values(G, b[i:j], s[i:j], k[i:j], (0, 1), M_SYNC)
        for ir in range(2):
            lam = delay_lambda(Y, xp.asarray(_psss()[ir]), rows, W)
            tot = lam.sum(axis=1)
            tap = to_host(xp.argmax(tot, axis=-1))
            lp1 = to_host(math.log10(2 * M_SYNC) + log10_erlang(2, tot.max(axis=-1)))
            go = np.flatnonzero(lp1 <= -4.0)                       # (a chance pass here costs time only: the joint bound below counts everything)
            go = go[np.argsort(lp1[go], kind="stable")[:2000]]
            for u, w in _chunks(len(go), 256):
                g = go[u:w]
                l2 = to_host(_ssss_lambda(_values(G, b[i + g], s[i + g], k[i + g], (10, 11), M_SYNC), rows[g] + 7, tap[g], ir, W))
                l1 = to_host(lam[xp.asarray(g), :, xp.asarray(tap[g])])
                best = l2.sum(axis=1).argmax(axis=1)
                for r, h in enumerate(g):
                    l4 = np.concatenate([l1[r], l2[r, :, best[r]]])
                    lp = math.log10(2 * M_SYNC * 336) + float(log10_erlang(3, np.float64(l4.sum() - l4.max())))
                    lp2 = math.log10(336) + float(log10_erlang(2, np.float64(l4[2:].sum())))
                    if lp + log10_n <= LISTED and lp2 <= -3.0 and l4.min() >= MIN_LAM:
                        bb, ss = int(b[i + h]), int(s[i + h])
                        out.append(Found("sync" if best[r] < 168 else "other mode", bb, ss - 1, int(k[i + h]), float(fe.sym_t[bb, ss]) - symbol_start_ts(1) * TS, int(tap[h]), lp,
                                         root=ROOTS[ir], n_sl=168 * ir + int(best[r]) % 168, rb=6, lam=tuple(l4)))
    return n


def _distinct(found: list) -> list:
    """The best of each place: two finds are one when they overlap in time and band (a piece of a long run repeats 0.6 ms of the one before it). A synchronisation
    subframe of modes 1 and 2 (its subframe-0 form fits better) takes its place and says nothing: that is another format."""
    keep: list = []
    wide = {"control": M_CTL, "sync": M_PSBCH, "other mode": M_PSBCH}
    for f in sorted(found, key=lambda f: f.log10_p):
        if all(abs(f.t0 - g.t0) > 0.9e-3 or f.k0 >= g.k0 + wide[g.kind] or g.k0 >= f.k0 + wide[f.kind] for g in keep):
            keep.append(f)
    return sorted((f for f in keep if f.kind != "other mode"), key=lambda f: (f.t0, f.k0))


def _own_grids(fe, found: list) -> None:
    """The 14 symbols of every subframe found, cut again where the slot structure of the subframe itself puts them. The front end's timing leaves open which symbol of a slot has the
    longer cyclic prefix (16 Ts more): a wrong one shifts some windows by 0.5 us against the others, which turns a subcarrier 3 MHz from the centre by more than a whole turn."""
    y, useful = fe.meta["y"], fe.meta["useful"]
    xp = xp_of(y)
    num, bo = fe.num, int(fe.num.cp[1]) // 2
    nominal = np.array([int(round(symbol_start_ts(l) * TS * fe.fs)) for l in range(14)])
    pad, need = 2 * bo, 2 * num.period + 4 * bo
    for i, j in _chunks(len(found), 64):
        X = xp.zeros((j - i, need), dtype=xp.complex64)
        at = []
        for r, f in enumerate(found[i:j]):
            ls = CTL_RS if f.kind == "control" else (1, 2, 11, 12)
            s0 = int(round(float(np.mean([useful[f.b, f.s0 + l] - nominal[l] for l in ls]))))
            a, b = max(0, s0 - pad), min(y.shape[1], s0 - pad + need)
            X[r, a - (s0 - pad): b - (s0 - pad)] = y[f.b, a:b]
            at.append(s0)
        G, _ = extract_symbols(X, np.full(j - i, pad), 14, num.nfft, num.cp, cfo_hz=fe.cfo_hz[[f.b for f in found[i:j]]], fs=fe.fs, first=0, backoff=bo, used_bins=fe.bins)
        end = np.round((fe.seg_t1 - fe.seg_t0) * fe.fs)
        for r, f in enumerate(found[i:j]):
            u = at[r] + nominal
            f.grid, f.valid = G[r], (u - bo >= 0) & (u + num.nfft <= end[f.b] + 1)
            f.t0 = float(fe.seg_t0[f.b]) + at[r] / fe.fs


def _width(fe, f: Found, tops: list) -> None:
    """Resource blocks from the control block up that hold energy in this subframe, to the next control block at most (a pool with adjacent resource blocks), and the SNR per
    resource element of the control block."""
    s, _ = _symbols(f, 0, 1, CTL_DATA)
    if not s:
        return
    top = min([k for k in tops if k > f.k0] + [fe.K])
    _, y = _symbols(f, f.k0, top - f.k0, CTL_DATA)
    p = to_host((y.real ** 2 + y.imag ** 2).mean(axis=0)) / fe.floor
    p = p[: len(p) // 12 * 12].reshape(-1, 12).mean(axis=1)
    thr = max(1.0 + 4.0 / math.sqrt(12 * len(s)), 0.05 * float(p[:2].mean()))
    rb = 2
    while rb < len(p) and (p[rb] > thr or (rb + 1 < len(p) and p[rb + 1] > thr)):
        rb += 1
    f.rb, f.snr_db = rb, 10 * math.log10(max(float(p[:2].mean()) - 1.0, 1e-3))


def search(iq, fs: float, band_hz: float, spans=None) -> Search:
    """Every control block and synchronisation subframe of one band (complex baseband at fs, the band around 0 Hz)."""
    fe = rx.front_end(iq, fs, band_hz, SCS, max_segments=MAX_SEGMENTS, spans=spans, keep_samples=True)
    if fe is None:
        return Search(None)
    found: list = []
    n = _control(fe, found)
    n += _sync(fe, found)
    found = _distinct(found)
    if found:
        _own_grids(fe, found)
    fe.meta.pop("y", None)
    for f in found:
        if f.kind == "control":
            _width(fe, f, [g.k0 for g in found if g is not f and g.b == f.b and abs(g.t0 - f.t0) < 0.5e-3])
    return Search(fe, found, n, len(found))


def place_hz(fe, f: Found) -> tuple:
    """(f_lo, f_hi) of a found subframe about the centre of the cut."""
    k0 = f.k0 - (5 if f.kind == "sync" else 0)
    lo = (float(fe.bins[0]) + k0 - 0.5) * SCS + float(fe.cfo_hz[f.b])
    return lo, lo + 12 * f.rb * SCS


# ============================================================================================ control and broadcast blocks
def _symbols(f: Found, k0: int, M: int, ls):
    """(those of ls that lie in the segment, their (n, M) grid values)."""
    ls = [l for l in ls if f.valid[l]]
    return ls, f.grid[xp_of(f.grid).asarray(ls, dtype=np.int64), k0: k0 + M]


def _turns(z) -> float:
    return float(np.angle(complex(to_host(z)))) / (2 * math.pi)


def _equalise(fe, f: Found, k0: int, M: int, rs: tuple, refs: list, data: tuple, per_symbol: float | None = None):
    """Soft QPSK symbols (alternatives, len(data), M) of the data symbols after channel equalisation and de-spreading (TS 36.211 5.3.3 inverted), zeros where one lies outside the
    segment; None without all reference symbols.
    Phase: every symbol of a transmitter starts at phase 0, whatever its place in the grid, so against a grid cut about another centre the phase advances by a constant amount per
    symbol and by one more step where the slot changes (its first cyclic prefix is 16 Ts longer). Both come from the reference symbols; three symbols apart they leave the advance open by a
    third of a turn (three alternatives), unless `per_symbol` (turns) is known. The channel: the mean of the reference symbols' delay taps around zero."""
    xp, F = xp_of(fe.grid), fft_of(fe.grid)
    if k0 < 0 or k0 + M > fe.K:
        return None
    ls, Y = _symbols(f, k0, M, rs)
    if len(ls) < len(rs):
        return None
    h = F.ifft(Y * xp.asarray(np.conj(np.stack(refs)).astype(np.complex64)), axis=1)
    m = np.zeros(M, dtype=np.float32)
    m[: max(2, math.ceil(4.0e-6 * M * SCS)) + 1] = 1.0
    m[-max(1, math.ceil(2.0e-6 * M * SCS)):] = 1.0
    noise = float((xp.abs(h) ** 2 * xp.asarray(1.0 - m)[None, :]).sum()) / (len(ls) * float((1.0 - m).sum())) * M
    H = F.fft(h * xp.asarray(m)[None, :], axis=1)
    Q = to_host(H @ xp.conj(H).T)                                  # Q[i, j] = sum over the subcarriers of H_i conj(H_j)
    l = np.array(ls)
    if per_symbol is None:
        adv = _turns(Q[1, 0] + Q[3, 2]) / 3.0
        alts = [adv, adv + 1 / 3, adv - 1 / 3]
    else:
        alts = [per_symbol]
    slot = l >= 7
    out = np.zeros((len(alts), len(data), M), dtype=np.complex64)
    dl, D = _symbols(f, k0, M, data)
    at = [data.index(x) for x in dl]
    for i, r in enumerate(alts):
        c = np.exp(-2j * np.pi * r * l)
        step = _turns((Q * c[:, None] * np.conj(c)[None, :])[np.ix_(slot, ~slot)].sum())
        turn = lambda x: np.exp(-2j * np.pi * (r * np.asarray(x) + step * (np.asarray(x) >= 7))).astype(np.complex64)  # noqa: E731
        Hm = (H * xp.asarray(turn(l))[:, None]).mean(axis=0)
        z = F.ifft(D * xp.asarray(turn(dl))[:, None] * xp.conj(Hm) / (xp.abs(Hm) ** 2 + np.float32(noise + 1e-30)), axis=1) * math.sqrt(M)
        out[i, at] = to_host(z)
    return out


def _block(sym: np.ndarray, c_init: int, n_info: int):
    """Equalised symbols (alternatives, C, M), a row per column of the interleaver -> (the n_info bits, the CRC as an integer) where the CRC-16 passes and the word is not constant, else
    None. The alternative is chosen by the decoder's path metric, before the CRC is looked at: one check is made."""
    A, C, M = sym.shape
    soft = np.stack([sym.real, sym.imag], axis=-1).reshape(A, -1)
    soft = soft * (1.0 - 2.0 * np.asarray(gold_c(int(c_init), soft.shape[1])).astype(np.float32))
    e = np.ascontiguousarray(soft.reshape(A, C, M, 2).transpose(0, 2, 1, 3)).reshape(A, -1)
    if not np.any(e):
        return None
    bits, metric = viterbi_tailbiting(lte_conv_rate_dematch(e.astype(np.float32), n_info + 16))
    w = np.asarray(bits)[int(np.argmax(np.asarray(metric)))].astype(np.uint8)
    a, p = w[:n_info], w[n_info:]
    if a.min() == a.max():                                         # the all-zero word passes a CRC that starts from zero: a constant word is refused
        return None
    crc = int(crc_value(a[None], 0x1021, 16)[0])
    return (a, crc) if crc == int((p.astype(np.int64) << np.arange(15, -1, -1)).sum()) else None


def decode_control(fe, f: Found):
    """(32 bits, CRC) of a control block, or None. One check: the cyclic shift is the one of four nearest to the delay found (the four lie 16.7 us apart, the timing is known to a
    fraction of the cyclic prefix)."""
    n_cs = CTL_SHIFTS[int(np.argmin([min((f.tap + 0.5 + 2 * c) % M_CTL, (-2 * c - f.tap - 0.5) % M_CTL) for c in CTL_SHIFTS]))]
    ref = _control_ref() * np.exp(2j * np.pi * n_cs / 12 * np.arange(M_CTL))
    y = _equalise(fe, f, f.k0, M_CTL, CTL_RS, [ref] * 4, CTL_DATA)
    if y is None:
        return None
    r = _block(np.concatenate([y, np.zeros((len(y), 1, M_CTL), np.complex64)], axis=1), SCRAMBLE_CTL, SCI_BITS)
    if r is None or int((r[0][3:7].astype(np.int64) << np.arange(3, -1, -1)).sum()) > 12:          # reservation 13..15 is reserved (TS 36.213 Table 14.2.1-2)
        return None
    return r


def decode_broadcast(fe, f: Found):
    """(48 bits, CRC) of a synchronisation subframe's broadcast block, or None. The phase per symbol comes from the synchronisation signals, each sent twice in adjacent symbols."""
    xp = xp_of(fe.grid)
    ls, Y = _symbols(f, f.k0, M_SYNC, (1, 2, 11, 12))
    if len(ls) < 4 or f.k0 < 5:
        return None
    adv = _turns((Y[1] * xp.conj(Y[0])).sum() + (Y[3] * xp.conj(Y[2])).sum())
    y = _equalise(fe, f, f.k0 - 5, M_PSBCH, BCH_RS, broadcast_refs(f.n_sl), BCH_DATA, adv)
    return None if y is None else _block(np.concatenate([y, np.zeros((len(y), 1, M_PSBCH), np.complex64)], axis=1), f.n_sl, MIB_BITS)


def broadcast_bandwidth(a: np.ndarray) -> int:
    """Resource blocks of the carrier (sl-Bandwidth-r14, the first three bits of MasterInformationBlock-SL-V2X), 0 where the value is not one."""
    i = int(a[0]) * 4 + int(a[1]) * 2 + int(a[2])
    return BANDWIDTH_RB[i] if i < 6 else 0


def _shared_refs(n_x: int, M: int) -> np.ndarray:
    """(10, 4, M) the reference sequences of a shared channel of M subcarriers, a row per subframe number of the pool; the signs of Table 9.8-1 are left out (each symbol is judged alone)."""
    us = shared_groups(n_x)
    return (np.stack([base_sequence(int(u), 0, M) for u in us.reshape(-1)]).reshape(10, 4, M) * np.exp(2j * np.pi * ((int(n_x) // 2) % 8) / 12 * np.arange(M))).astype(np.complex64)


def shared_width(fe, f: Found, n_x: int) -> tuple:
    """(resource blocks, log10 p) of the shared channel right above a control block, from its reference symbols alone: their sequences follow from the control block's CRC. 0 where no
    width fits at 10^-4 with every width, subframe number and delay counted. The widths are tried from the one the energy suggests outwards, to the first that fits at SURE."""
    xp = xp_of(f.grid)
    l, Y = _symbols(f, 0, fe.K, CTL_RS)
    k = f.k0 + M_CTL
    widths = [w for w in WIDTHS_RB if k + 12 * w <= fe.K]
    if len(l) < 4 or not widths:
        return 0, 0.0
    best = (0, 0.0)
    for w in sorted(widths, key=lambda w: (abs(w - (f.rb - 2)), w)):
        M = 12 * w
        y = Y[:, k: k + M]
        W = rx.rs_window(M, 1, SCS)
        F = delay_fraction(xp.broadcast_to(y, (10, 4, M)), xp.asarray(_shared_refs(n_x, M)), np.broadcast_to(np.arange(4), (10, 4)), W)
        near = xp.asarray(np.r_[0: W + 1, M - W - 1: M])          # the sequence's own cyclic shift is known: the delay is the timing's
        F = F[:, :, near]
        r, t = divmod(int(xp.argmax(F.sum(axis=1))), len(near))   # the best place by its energy; its p is what counts, against every place
        x = float(_lambda(F[r, :, t], W, M).sum())
        lp = math.log10(10 * len(widths) * M) + float(log10_erlang(4, np.float64(x)))
        if lp < best[1]:
            best = (w, lp)
        if lp <= SURE:
            break
    return best if best[1] <= -4.0 else (0, 0.0)


# ============================================================================================ the fields of SCI format 1
def riv_bits(n: int) -> int:
    return math.ceil(math.log2(n * (n + 1) / 2)) if n > 1 else 0


def riv_length(riv: int, n: int):
    """(sub-channels, first of the other transmission) of a resource indication value (TS 36.213 14.1.1.4C), None where no allocation has it."""
    for length in range(1, n + 1):
        for start in range(n - length + 1):
            v = n * (length - 1) + start if length - 1 <= n / 2 else n * (n - length + 1) + (n - 1 - start)
            if v == riv:
                return length, start
    return None


def largest_width(rb: int) -> int:
    """The largest 2^a 3^b 5^c at most rb."""
    return max((w for w in WIDTHS_RB if w <= rb), default=0)


def sci_fields(a: np.ndarray, n: int):
    """{"mcs", "length", "retransmission"} of a control word in a pool of n sub-channels, None where the word does not fit such a pool (no such allocation, a reserved bit set)."""
    q = riv_bits(n)
    val = lambda i, m: int((a[i: i + m].astype(np.int64) << np.arange(m - 1, -1, -1)).sum()) if m else 0  # noqa: E731
    r = riv_length(val(7, q), n)
    mcs, end = val(7 + q + 4, 5), 7 + q + 10
    if r is None or mcs > 28 or a[end + 1:].any():               # (bit `end` may be the transmission format of release 15)
        return None
    return {"mcs": mcs, "length": r[0], "retransmission": int(a[end - 1])}


def modulation_order(mcs: int) -> int:
    """Bits per symbol of a modulation and coding index of the uplink table (TS 36.213 Table 8.6.1-1, as 14.1.1 takes it)."""
    return 2 if mcs <= 10 else 4 if mcs <= 20 else 6


def pools(blocks: list) -> list:
    """The (sub-channels, resource blocks of one) pools every control block fits: blocks = [(32 bits, shared channel's resource blocks or 0, first resource block, from any origin)]. In a
    pool with adjacent resource blocks a control block begins a sub-channel (TS 36.213 14.2.4), so any two lie a whole number of sub-channels apart, fewer than there are, and an allocation
    does not reach past the last one."""
    out = []
    first = min((p for _, _, p in blocks), default=0)
    for n in N_SUBCH:
        fs = [sci_fields(a, n) for a, _, _ in blocks]
        if any(x is None for x in fs):
            continue
        for size in SUBCH_RB:
            at = [(p - first) / size for _, _, p in blocks]
            if (n * size <= 100 and any(w for _, w, _ in blocks) and all(w == 0 or largest_width(x["length"] * size - 2) == w for x, (_, w, _) in zip(fs, blocks))
                    and all(abs(q - round(q)) < 0.1 and round(q) + x["length"] <= n for q, x in zip(at, fs))):
                out.append((n, size))
    return out
