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

"Independent" is a property of the signal (2026-12-28). Noise, or anything else, that repeats every three symbols shows the four reference symbols one content: one chance match counts three times, and
where it repeats with the subframe as well, once more in each (51 of 200 pieces of such noise verified, down to 10^-102; one was confirmed). Of the sidelink only the reference symbols are alike; the
data symbols beside them at the same distances are not. So these are compared (`_repeats`): where they are alike too, the four symbols count as one; and a subframe whose data symbols are those
of a better one is a copy, listed but not counted.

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
    s = sum(float(math.comb(L - 1, i)) * (F / (1.0 - F)) ** i for i in range(W))      # (float: a device array takes no integer beyond 64 bits)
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
    repeats: float = 0.0           # likeness of its data symbols at the distances of its reference symbols (_repeats)
    copy: bool = False             # its data symbols are those of a better find
    lam: tuple = ()
    grid: object = None            # (14, K) the subframe's own symbols, cut on its own slot structure (_own_grids)
    valid: np.ndarray = None       # (14,) those inside the segment
    power: np.ndarray = None       # (K,) mean power of its data symbols (host)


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


@dataclass
class _Places:
    """The places of one band to be tested, and the finds."""
    fe: object
    n: float                       # places searched (tested or passed over)
    b: np.ndarray
    s: np.ndarray
    k: np.ndarray
    out: list


def _control_places(fe, out: list) -> _Places | None:
    """Where the symbols s, s + 3, s + 6, s + 9 of 24 subcarriers resemble one another."""
    G = fe.grid
    xp = xp_of(G)
    B, S, K = G.shape
    if S < 10 or K < M_CTL:
        return None
    v = fe.valid
    ok = v[:, :-9] & v[:, 3:-6] & v[:, 6:-3] & v[:, 9:]
    n = float(ok.sum()) * (K - M_CTL + 1)
    if not n:
        return None
    a = _alike(G, (G.real ** 2 + G.imag ** 2).astype(xp.float32), 3, M_CTL)
    return _Places(fe, n, *_pick((a[:, :-6] + a[:, 3:-3] + a[:, 6:]) / 3.0 * xp.asarray(ok)[:, :, None], COH_CTL), out)


def _sync_places(fe, out: list) -> _Places | None:
    """Where the symbols s, s + 1 and s + 10, s + 11 of 62 subcarriers resemble one another in pairs."""
    G = fe.grid
    xp = xp_of(G)
    B, S, K = G.shape
    if S < 12 or K < M_PSBCH:
        return None
    v = fe.valid
    ok = v[:, :-11] & v[:, 1:-10] & v[:, 10:-1] & v[:, 11:]
    n = float(ok.sum()) * (K - M_SYNC + 1)
    if not n:
        return None
    a = _alike(G, (G.real ** 2 + G.imag ** 2).astype(xp.float32), 1, M_SYNC)
    return _Places(fe, n, *_pick(xp.minimum(a[:, :-10], a[:, 10:]) * xp.asarray(ok)[:, :, None], COH_SYNC), out)


class _Pool:
    """The places of many bands in one list, in the bands' order: what a test needs of place i does not depend on the others (its random magnitudes follow from its own segment, symbol and
    subcarrier), so many bands go through one call."""

    def __init__(self, places: list):
        self.places = [p for p in places if p is not None and len(p.b)]
        cat = lambda f: np.concatenate([f(p) for p in self.places]) if self.places else np.zeros(0, np.int64)  # noqa: E731
        self.b, self.s, self.k = (cat(lambda p, a=a: getattr(p, a)) for a in "bsk")
        self.j = np.repeat(np.arange(len(self.places)), [len(p.b) for p in self.places])
        self.log10_n = np.array([math.log10(p.n) for p in self.places])[self.j] if self.places else np.zeros(0)

    def rows(self, i, lags) -> np.ndarray:
        return (self.b[i, None] * 131 + (self.s[i, None] + np.asarray(lags)) * 17 + self.k[i, None]).astype(np.int64)

    def values(self, i, lags, L: int):
        """(len(i), n, L) grid values of the places i (ascending)."""
        parts = [_values(self.places[j].fe.grid, self.b[g], self.s[g], self.k[g], lags, L) for j in np.unique(self.j[i]) for g in [i[self.j[i] == j]]]
        return parts[0] if len(parts) == 1 else xp_of(parts[0]).concatenate(parts)

    def found(self, i: int, kind: str, first: int, **kw) -> None:
        """Lists place i, whose symbol s is symbol `first` of the subframe."""
        p, b, s = self.places[self.j[i]], int(self.b[i]), int(self.s[i])
        p.out.append(Found(kind, b, s - first, int(self.k[i]), float(p.fe.sym_t[b, s]) - symbol_start_ts(first) * TS, **kw))


def _control(places: list) -> None:
    P, lags = _Pool(places), (0, 3, 6, 9)
    for u, w in _chunks(len(P.b)):
        i = np.arange(u, w)
        rows, Y = P.rows(i, lags), P.values(i, lags, M_CTL)
        xp = xp_of(Y)
        ref = xp.asarray(_control_ref())
        lam = delay_lambda(Y, ref, rows, 2)
        tot = lam.sum(axis=1) - lam.max(axis=1)
        tap = xp.argmax(tot, axis=-1)
        lp = math.log10(M_CTL) + log10_erlang(3, xp.take_along_axis(tot, tap[:, None], axis=-1)[:, 0])
        lp, tap = to_host(lp), to_host(tap)
        go = np.flatnonzero(lp + P.log10_n[i] <= LISTED)
        if not len(go):
            continue
        at = xp.asarray(tap[go])
        lh = to_host(lam[xp.asarray(go), :, at])
        # the six data symbols between them, against the same sequence at the same delay
        d = to_host(delay_lambda(P.values(i[go], (1, 2, 4, 5, 7, 8), M_CTL), ref, rows[go][:, :1] + np.arange(1, 7), 2)[xp.arange(len(go)), :, at])
        keep = (lh.min(axis=1) >= np.maximum(MIN_LAM, SHARE * lh.mean(axis=1))) & (lh.mean(axis=1) >= CONTRAST * np.maximum(d.mean(axis=1), 1.0))
        for g, l4 in zip(go[keep], lh[keep]):
            P.found(i[g], "control", 2, tap=int(tap[g]), log10_p=float(lp[g]), lam=tuple(l4))


def _sync(places: list) -> None:
    P, W = _Pool(places), 3
    for u, w in _chunks(len(P.b), 1 << 12):
        i = np.arange(u, w)
        rows, Y = P.rows(i, (0, 1)), P.values(i, (0, 1), M_SYNC)
        xp = xp_of(Y)
        for ir in range(2):
            lam = delay_lambda(Y, xp.asarray(_psss()[ir]), rows, W)
            tot = lam.sum(axis=1)
            tap = to_host(xp.argmax(tot, axis=-1))
            go = np.flatnonzero(to_host(math.log10(2 * M_SYNC) + log10_erlang(2, tot.max(axis=-1))) <= -4.0)      # (a chance pass costs time only: the joint bound counts everything)
            for a, z in _chunks(len(go), 256):
                g = go[a:z]
                l2 = to_host(_ssss_lambda(P.values(i[g], (10, 11), M_SYNC), rows[g] + 7, tap[g], ir, W))
                l1 = to_host(lam[xp.asarray(g), :, xp.asarray(tap[g])])
                best = l2.sum(axis=1).argmax(axis=1)
                l4 = np.concatenate([l1, l2[np.arange(len(g)), :, best]], axis=1)
                lp = math.log10(2 * M_SYNC * 336) + log10_erlang(3, l4.sum(axis=1) - l4.max(axis=1))
                lp2 = math.log10(336) + log10_erlang(2, l4[:, 2:].sum(axis=1))
                for r in np.flatnonzero((lp + P.log10_n[i[g]] <= LISTED) & (lp2 <= -3.0) & (l4.min(axis=1) >= MIN_LAM)):
                    P.found(i[g[r]], "sync" if best[r] < 168 else "other mode", 1, tap=int(tap[g[r]]), log10_p=float(lp[r]), root=ROOTS[ir], n_sl=168 * ir + int(best[r]) % 168, rb=6,
                            lam=tuple(l4[r]))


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
        E = to_host((G.real ** 2 + G.imag ** 2).astype(xp.float64)[:, xp.asarray(CTL_DATA)])
        for r, f in enumerate(found[i:j]):
            u = at[r] + nominal
            f.grid, f.valid = G[r], (u - bo >= 0) & (u + num.nfft <= end[f.b] + 1)
            f.t0 = float(fe.seg_t0[f.b]) + at[r] / fe.fs
            on = f.valid[list(CTL_DATA)]
            f.power = E[r][on].mean(axis=0) if on.any() else None


def _width(fe, f: Found, tops: list) -> None:
    """Resource blocks from the control block up that hold energy in this subframe, to the next control block at most (a pool with adjacent resource blocks), and the SNR per
    resource element of the control block."""
    if f.power is None:
        return
    top = min([k for k in tops if k > f.k0] + [fe.K])
    p = f.power[f.k0: top] / fe.floor
    p = p[: len(p) // 12 * 12].reshape(-1, 12).mean(axis=1)
    thr = max(1.0 + 4.0 / math.sqrt(12 * int(f.valid[list(CTL_DATA)].sum())), 0.05 * float(p[:2].mean()))
    rb = 2
    while rb < len(p) and (p[rb] > thr or (rb + 1 < len(p) and p[rb + 1] > thr)):
        rb += 1
    f.rb, f.snr_db = rb, 10 * math.log10(max(float(p[:2].mean()) - 1.0, 1e-3))


REPEATS = 0.3                                  # likeness (0 .. 1) from which data symbols are one content: different ones give 0.10 +- 0.03, a repetition s / (s + n)
DATA_PAIRS = {"control": ((0, 3), (1, 4), (3, 6), (4, 7), (6, 9), (7, 10), (9, 12)),          # data symbols as far apart as the reference symbols: 3; and as PSSS and SSSS: 1
              "sync": ((3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10))}


def _likeness(a, b) -> float:
    """Of two host arrays (symbols, subcarriers): the coherence, 12 subcarriers at a time (a common delay of a few microseconds costs nothing)."""
    m = a.shape[1] // 12 * 12
    c = (a[:, :m] * np.conj(b[:, :m])).reshape(len(a), -1, 12).sum(axis=(0, 2))
    e = np.sqrt((np.abs(a[:, :m]) ** 2).sum() * (np.abs(b[:, :m]) ** 2).sum())
    return float(np.abs(c).sum() / max(float(e), 1e-30))


def _repeats(found: list) -> None:
    """Whether the four symbols of a find, and the finds among themselves, are different contents (module docstring); takes back what was counted twice."""
    if not found:
        return
    G = to_host(xp_of(found[0].grid).stack([f.grid for f in found]))
    kept: list = []
    for i in sorted(range(len(found)), key=lambda i: found[i].log10_p):
        f, g = found[i], G[i]
        k0, w = (f.k0, 12 * f.rb) if f.kind == "control" else (max(f.k0 - 5, 0), M_PSBCH)
        own = slice(f.k0, f.k0 + (M_CTL if f.kind == "control" else M_SYNC))
        pairs = [(a, b) for a, b in DATA_PAIRS[f.kind] if f.valid[a] and f.valid[b]]
        if pairs:
            a, b = np.array(pairs).T
            f.repeats = _likeness(g[a][:, own], g[b][:, own])
        if f.repeats >= REPEATS:                       # one symbol's evidence, at the best of the delays (and roots and identities)
            tot, ways = sum(f.lam) - max(f.lam), M_CTL if f.kind == "control" else 2 * M_SYNC * 336
            f.log10_p = max(f.log10_p, min(0.0, math.log10(ways) - tot / 3.0 / math.log(10.0)))
        ls = np.array([l for l in CTL_DATA if f.valid[l]], dtype=np.int64)
        for h, j in kept:
            if h.kind == f.kind and h.k0 == f.k0:
                m = np.array([l for l in ls if h.valid[l]], dtype=np.int64)
                n = min(w, 12 * h.rb if h.kind == "control" else M_PSBCH)
                if len(m) and _likeness(g[m][:, k0: k0 + n], G[j][m][:, k0: k0 + n]) >= REPEATS:
                    f.copy = True
                    break
        if not f.copy:
            kept.append((f, i))


def search(iq, fs: float, band_hz: float, spans=None) -> Search:
    """Every control block and synchronisation subframe of one band (complex baseband at fs, the band around 0 Hz)."""
    return search_many([(iq, fs, band_hz, spans)])[0]


def search_many(jobs: list) -> list:
    """`search` of many bands (iq, fs, band_hz, spans): every band's segments, timing, grid and count of places are its own, the sequence tests of all run together."""
    fes = [rx.front_end(iq, fs, band, SCS, max_segments=MAX_SEGMENTS, spans=spans, keep_samples=True) for iq, fs, band, spans in jobs]
    found: list = [[] for _ in jobs]
    ctl = [_control_places(fe, out) if fe is not None else None for fe, out in zip(fes, found)]
    syn = [_sync_places(fe, out) if fe is not None else None for fe, out in zip(fes, found)]
    _control(ctl)
    _sync(syn)
    res = []
    for fe, c, y, out in zip(fes, ctl, syn, found):
        if fe is None:
            res.append(Search(None))
            continue
        fs_ = _distinct(out)
        if fs_:
            _own_grids(fe, fs_)
        fe.meta.pop("y", None)
        for f in fs_:
            if f.kind == "control":
                _width(fe, f, [g.k0 for g in fs_ if g is not f and g.b == f.b and abs(g.t0 - f.t0) < 0.5e-3])
        _repeats(fs_)
        res.append(Search(fe, fs_, sum(p.n for p in (c, y) if p is not None), len(fs_)))
    return res


def place_hz(fe, f: Found) -> tuple:
    """(f_lo, f_hi) of a found subframe about the centre of the cut."""
    k0 = f.k0 - (5 if f.kind == "sync" else 0)
    lo = (float(fe.bins[0]) + k0 - 0.5) * SCS + float(fe.cfo_hz[f.b])
    return lo, lo + 12 * f.rb * SCS


# ============================================================================================ control and broadcast blocks
def _turns(z):
    return np.angle(z) / (2 * math.pi)


def _equalise(items: list, M: int, rs: tuple, data: tuple):
    """Soft QPSK symbols (items, alternatives, len(data), M) of the data symbols after channel equalisation and de-spreading (TS 36.211 5.3.3 inverted), zeros where one lies outside its
    segment. items: (subframe, first subcarrier, reference sequences (len(rs), M), turns per symbol or None), all with or all without the last, every reference symbol inside.
    Phase: every symbol of a transmitter starts at phase 0, whatever its place in the grid, so against a grid cut about another centre the phase advances by a constant amount per
    symbol and by one more step where the slot changes (its first cyclic prefix is 16 Ts longer). Both come from the reference symbols; three symbols apart they leave the advance open by a
    third of a turn (three alternatives), unless the turns per symbol are known. The channel: the mean of the reference symbols' delay taps around zero."""
    xp, F = xp_of(items[0][0].grid), fft_of(items[0][0].grid)
    l, dl = np.array(rs), np.array(data)
    X = xp.stack([f.grid[:, k0: k0 + M] for f, k0, _, _ in items])
    h = F.ifft(X[:, xp.asarray(l)] * xp.asarray(np.conj(np.stack([np.stack(r) for _, _, r, _ in items])).astype(np.complex64)), axis=2)
    m = np.zeros(M, dtype=np.float32)
    m[: max(2, math.ceil(4.0e-6 * M * SCS)) + 1] = 1.0
    m[-max(1, math.ceil(2.0e-6 * M * SCS)):] = 1.0
    noise = (xp.abs(h) ** 2 * xp.asarray(1.0 - m)).sum(axis=(1, 2)) / (len(l) * float((1.0 - m).sum())) * M
    H = F.fft(h * xp.asarray(m), axis=2)
    Q = to_host(H @ xp.conj(H).swapaxes(1, 2)).astype(np.complex128)      # Q[i, a, b] = sum over the subcarriers of H_a conj(H_b)
    if items[0][3] is None:
        adv = _turns(Q[:, 1, 0] + Q[:, 3, 2]) / 3.0
        r = np.stack([adv, adv + 1 / 3, adv - 1 / 3], axis=1)
    else:
        r = np.array([[t] for _, _, _, t in items])
    c = np.exp(-2j * np.pi * r[:, :, None] * l)                            # (items, alternatives, reference symbols)
    slot = l >= 7
    step = _turns(np.einsum("iab,ira,irb->ir", Q[:, slot][:, :, ~slot], c[:, :, slot], np.conj(c[:, :, ~slot])))
    turn = lambda x: xp.asarray(np.exp(-2j * np.pi * (r[:, :, None] * x + step[:, :, None] * (x >= 7))).astype(np.complex64))  # noqa: E731
    Hm = (H[:, None] * turn(l)[..., None]).mean(axis=2)                    # (items, alternatives, M)
    z = X[:, None, xp.asarray(dl)] * turn(dl)[..., None] * xp.conj(Hm)[:, :, None] / (xp.abs(Hm) ** 2 + (noise.astype(xp.float32) + np.float32(1e-30))[:, None, None])[:, :, None]
    on = np.stack([f.valid[dl] for f, _, _, _ in items]).astype(np.float32)
    return F.ifft(z, axis=3) * np.float32(math.sqrt(M)) * xp.asarray(on)[:, None, :, None]


def _blocks(sym, c_init, n_info: int) -> list:
    """Equalised symbols (items, alternatives, C, M), a row per column of the interleaver, and the scrambling's c_init of each -> per item (the n_info bits, the CRC as an integer) where the
    CRC-16 passes and the word is not constant, else None. The alternative is chosen by the decoder's path metric, before the CRC is looked at: one check is made."""
    xp = xp_of(sym)
    I, A, C, M = sym.shape
    soft = xp.stack([sym.real, sym.imag], axis=-1).reshape(I, A, 2 * C * M)
    sign = 1.0 - 2.0 * np.asarray(gold_c(np.asarray(c_init, dtype=np.int64), 2 * C * M)).astype(np.float32)
    soft = soft * xp.asarray(sign)[:, None]
    e = xp.ascontiguousarray(soft.reshape(I, A, C, M, 2).transpose(0, 1, 3, 2, 4)).reshape(I * A, -1).astype(xp.float32)
    bits, metric = viterbi_tailbiting(lte_conv_rate_dematch(e, n_info + 16))
    pick = to_host(metric).reshape(I, A).argmax(axis=1)
    w = to_host(bits).reshape(I, A, -1)[np.arange(I), pick].astype(np.uint8)
    a = w[:, :n_info]
    crc = np.asarray(crc_value(a, 0x1021, 16)).astype(np.int64)
    got = (w[:, n_info:].astype(np.int64) << np.arange(15, -1, -1)).sum(axis=1)
    # the all-zero word passes a CRC that starts from zero: a constant word is refused
    return [(a[i], int(crc[i])) if crc[i] == got[i] and a[i].min() != a[i].max() else None for i in range(I)]


DECODE_AT_ONCE = 256


def _decode(items: list, M: int, rs: tuple, data: tuple, c_init: list, n_info: int) -> list:
    out: list = []
    for i, j in _chunks(len(items), DECODE_AT_ONCE):
        y = _equalise(items[i:j], M, rs, data)
        xp = xp_of(y)
        out += _blocks(xp.concatenate([y, xp.zeros(y.shape[:2] + (1, M), y.dtype)], axis=2), c_init[i:j], n_info)      # (the last symbol is counted and not sent)
    return out


def decode_controls(found: list) -> list:
    """Per control block found: (32 bits, CRC), or None. One check each: the cyclic shift is the one of four nearest to the delay found (the four lie 16.7 us apart, the timing is known to a
    fraction of the cyclic prefix)."""
    out: list = [None] * len(found)
    go, items = [], []
    for i, f in enumerate(found):
        if f.k0 + M_CTL > f.grid.shape[1] or not f.valid[list(CTL_RS)].all():
            continue
        n_cs = CTL_SHIFTS[int(np.argmin([min((f.tap + 0.5 + 2 * c) % M_CTL, (-2 * c - f.tap - 0.5) % M_CTL) for c in CTL_SHIFTS]))]
        go.append(i)
        items.append((f, f.k0, [_control_ref() * np.exp(2j * np.pi * n_cs / 12 * np.arange(M_CTL))] * 4, None))
    for i, r in zip(go, _decode(items, M_CTL, CTL_RS, CTL_DATA, [SCRAMBLE_CTL] * len(items), SCI_BITS)):
        if r is not None and int((r[0][3:7].astype(np.int64) << np.arange(3, -1, -1)).sum()) <= 12:      # reservation 13..15 is reserved (TS 36.213 Table 14.2.1-2)
            out[i] = r
    return out


def decode_broadcasts(found: list) -> list:
    """Per synchronisation subframe found: (48 bits, CRC) of its broadcast block, or None. The phase per symbol comes from the synchronisation signals, each sent twice in adjacent symbols."""
    out: list = [None] * len(found)
    go, items = [], []
    for i, f in enumerate(found):
        if f.k0 < 5 or f.k0 - 5 + M_PSBCH > f.grid.shape[1] or not f.valid[[1, 2, 11, 12, *BCH_RS]].all():
            continue
        Y = f.grid[:, f.k0: f.k0 + M_SYNC]
        xp = xp_of(Y)
        adv = _turns(complex(to_host((Y[2] * xp.conj(Y[1])).sum() + (Y[12] * xp.conj(Y[11])).sum())))
        go.append(i)
        items.append((f, f.k0 - 5, broadcast_refs(f.n_sl), adv))
    for i, r in zip(go, _decode(items, M_PSBCH, BCH_RS, BCH_DATA, [f.n_sl for f, _, _, _ in items], MIB_BITS)):
        out[i] = r
    return out


def broadcast_bandwidth(a: np.ndarray) -> int:
    """Resource blocks of the carrier (sl-Bandwidth-r14, the first three bits of MasterInformationBlock-SL-V2X), 0 where the value is not one."""
    i = int(a[0]) * 4 + int(a[1]) * 2 + int(a[2])
    return BANDWIDTH_RB[i] if i < 6 else 0


def _shared_refs(n_x: int, M: int) -> np.ndarray:
    """(10, 4, M) the reference sequences of a shared channel of M subcarriers, a row per subframe number of the pool; the signs of Table 9.8-1 are left out (each symbol is judged alone)."""
    us = shared_groups(n_x)
    return (np.stack([base_sequence(int(u), 0, M) for u in us.reshape(-1)]).reshape(10, 4, M) * np.exp(2j * np.pi * ((int(n_x) // 2) % 8) / 12 * np.arange(M))).astype(np.complex64)


def shared_widths(blocks: list) -> list:
    """Per (control block, its CRC): (resource blocks, log10 p) of the shared channel right above it, from its reference symbols alone: their sequences follow from the control block's CRC. 0
    where no width fits at 10^-4 with every width, subframe number and delay counted. The widths are tried from the one the energy suggests outwards, to the first that fits at SURE; the blocks
    that try one width at one time go together."""
    best: list = [(0, 0.0)] * len(blocks)
    todo, count = {}, {}
    for i, (f, _) in enumerate(blocks):
        ws = [w for w in WIDTHS_RB if f.k0 + M_CTL + 12 * w <= f.grid.shape[1]] if f.valid[list(CTL_RS)].all() else []
        if ws:
            todo[i], count[i] = sorted(ws, key=lambda w: (abs(w - (f.rb - 2)), w)), len(ws)
    while todo:
        turn: dict = {}
        for i, ws in todo.items():
            turn.setdefault(ws.pop(0), []).append(i)
        for w, ids in turn.items():
            M = 12 * w
            W = rx.rs_window(M, 1, SCS)
            near = np.r_[0: W + 1, M - W - 1: M]                  # the sequence's own cyclic shift is known: the delay is the timing's
            for u, v in _chunks(len(ids), max(1, (1 << 21) // (40 * M))):
                part = ids[u:v]
                g0 = blocks[part[0]][0].grid
                xp = xp_of(g0)
                l = xp.asarray(CTL_RS)
                y = xp.stack([blocks[i][0].grid[l, blocks[i][0].k0 + M_CTL: blocks[i][0].k0 + M_CTL + M] for i in part])
                ref = xp.asarray(np.stack([_shared_refs(blocks[i][1], M) for i in part]))
                F = delay_fraction(xp.broadcast_to(y[:, None], (len(part), 10, 4, M)), ref, np.broadcast_to(np.arange(4), (len(part), 10, 4)), W)[..., xp.asarray(near)]
                k = xp.argmax(F.sum(axis=2).reshape(len(part), -1), axis=1)      # the best place by its energy; its p is what counts, against every place
                x = to_host(_lambda(F[xp.arange(len(part)), k // len(near), :, k % len(near)], W, M).sum(axis=1))
                for i, q in zip(part, x):
                    lp = math.log10(10 * count[i] * M) + float(log10_erlang(4, np.float64(q)))
                    if lp < best[i][1]:
                        best[i] = (w, lp)
                    if lp <= SURE or not todo[i]:
                        del todo[i]
    return [b if b[1] <= -4.0 else (0, 0.0) for b in best]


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
