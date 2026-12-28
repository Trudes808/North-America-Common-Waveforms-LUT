"""A licensed-assisted LTE carrier (frame structure type 3): one synchronisation signal names the cell, the cell reference signal over the whole carrier proves it.

A carrier in band 46 is a secondary cell. It sends bursts of up to 8 or 10 ms after listening, without a broadcast channel (TS 36.211 6.6), so neither lte_downlink's fold
over many half-frames nor the MIB is there. What is there, in every subframe sent: the cell reference signal (CRS) of the cell's identity, 200 known QPSK values in each of
four symbols; and in subframes 0 and 5, or in a discovery signal in any subframe, one primary and one secondary synchronisation signal before it.

find(x23, fs23, x192, fs192, offsets): x23 (n,) is the carrier's cut at 23.04 MSps, x192 (O, m) its middle at 1.92 MSps for each raster offset. The steps:
  1. normalised correlation with 15 PSS templates (3 roots x 5 carrier offsets); the PICKS best places of every 5 ms;
  2. at each, the carrier offset from the PSS's halves and the SSS decoded against the PSS channel (lte_downlink's sequences and windows): the N_SSS best of 336;
  3. for each, the CRS of that cell in the same subframe over the 100 resource blocks: `crs_stat`;
  4. a cell found so is looked for in every subframe of the record on its own clock: the bursts.

The bound (`crs_log10_p`). Y_k are the received values at the 200 places of one symbol, r_k the cell's QPSK values. Neighbours are multiplied: w_k = Y_{k+1} conj(Y_k),
rho_k = r_{k+1} conj(r_k), D = sum w_k conj(rho_k) over the symbols of a subframe. A delay or a phase is common to all k and leaves |D| alone. For a signal that does not
hold this cell's reference sequence, however strong, periodic or structured it is, the w_k are given numbers and the rho_k, ratios of the values of a pseudo-random QPSK
sequence, are independent and uniform on {1, j, -1, -j}. For such a term E exp(t Re(w rho)) <= exp(t^2 |w|^2 / 4), so P(Re(D e^{ja}) >= s) <= exp(-s^2 / E),
E = sum |w_k|^2, for one direction a; eight directions leave |D| cos(pi / 8) at least: P(|D|^2 / E >= T) <= 8 exp(-cos^2(pi / 8) T),
and 6 times that for the best of six weightings of the four symbols (`crs_stat`). No assumption on the signal is made, noise
or not; what is assumed is that the sequence is as good as random against it. The search counted is every place of the 1.92 MSps record at every raster offset, for all 504
identities and 10 subframe numbers, though the PSS and the SSS have thrown nearly all of them out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ...stage2_verify.waveforms.lte_downlink import (FRAME_TO_PSS, LTE_FS, LTE_N, LTE_SYM, PSS_BINS, _smooth_matrix, _sss_bank, lte_pss_freq,
                                                     lte_pss_time)
from ..backend import to_host, xp_of
from ..dsp.correlate import xcorr_bank
from ..fec.lte_bch import gold_sequence

FS_CRS, N_CRS = 23.04e6, 1536               # the rate the carrier is read at: 15 kHz bins, 1200 of them used
TS = 1.0 / 30.72e6
N_RB = 100
N_RB_MAX = 110
CFO_GRID_HZ = (-14e3, -7e3, 0.0, 7e3, 14e3)      # 3.4 parts in a million at 5.2 GHz, 0.8 dB lost between two
PICKS = 2                                   # PSS places tried in every 5 ms, beside the raster offsets
BLOCK = 9600
N_SSS = 2                                   # identities tried at a place
MIN_C2 = 0.10                               # a PSS place below this correlation power is not read (chance peaks of a 128-sample window reach it)
BACKOFF_S = 1.0e-6                          # FFT windows start this early, inside the cyclic prefix
SYMBOLS = (0, 4, 7, 11)                     # the symbols of a subframe that carry the CRS of ports 0 and 1
COS2 = math.cos(math.pi / 8) ** 2
FORMS = 6                                   # the ways crs_stat weighs the symbols: the best is taken
LOG10_TRIES = math.log10(8.0 * FORMS)
FOUND_LOG10 = -8.0                          # a subframe of a known cell counts as sent below this: 170 subframes x 10 numbers leave 10^-4.8
REF_MIN = 6.0                               # one reference symbol's own statistic (chance: about e^-T) from which it counts as sent
PREFIX_S, PREFIX_LATE_S, PREFIX_MIN = 3.6e-6, 0.4e-6, 0.15      # of the 4.7 us of a cyclic prefix, clear of the clock's error; the least likeness that counts
MAX_CELLS = 4
IDENTITIES, NUMBERS = 504, 10
SYM_USEFUL = np.array([160 + s * (2048 + 144) + (16 if s >= 7 else 0) for s in range(14)]) * TS            # start of each symbol's useful part in its subframe
SYM_EDGE = np.concatenate([[0.0], SYM_USEFUL[1:] - np.where(np.arange(1, 14) == 7, 160, 144) * TS, [1e-3]])      # where each symbol begins, prefix included


def crs_shift(pci: int, port: int, s: int) -> int:
    """First subcarrier (0..5) of the CRS of port 0 or 1 in symbol s of a subframe (TS 36.211 6.10.1.2)."""
    return ((0 if (s % 7 == 0) == (port == 0) else 3) + pci % 6) % 6


def crs_positions(pci: int, n_rb: int, port: int, s: int) -> np.ndarray:
    return 6 * np.arange(2 * n_rb) + crs_shift(pci, port, s)


@lru_cache(maxsize=256)
def crs_ratios(pci: int) -> np.ndarray:
    """conj(rho): (10 subframe numbers, 4 symbols, 199) complex64, the conjugate ratios of neighbouring CRS values (TS 36.211 6.10.1.1, normal cyclic prefix)."""
    out = np.zeros((NUMBERS, 4, 2 * N_RB - 1), dtype=np.complex64)
    m = np.arange(2 * N_RB) + N_RB_MAX - N_RB
    for sf in range(NUMBERS):
        for j, s in enumerate(SYMBOLS):
            c = gold_sequence(1024 * (7 * (2 * sf + s // 7 + 1) + s % 7 + 1) * (2 * pci + 1) + 2 * pci + 1, 4 * N_RB_MAX).astype(np.float64)
            r = ((1 - 2 * c[2 * m]) + 1j * (1 - 2 * c[2 * m + 1])) / math.sqrt(2.0)
            out[sf, j] = np.conj(r[1:] * np.conj(r[:-1]))
    return out


def crs_log10_p(T: float) -> float:
    """log10 of the bound on P(|D|^2 / E >= T) for one identity, one subframe number and one place (module docstring)."""
    return min(0.0, LOG10_TRIES - COS2 * float(T) / math.log(10))


@dataclass
class Burst:
    t0: float                                # s in the record, first to last symbol sent
    t1: float
    log10_p: float                           # the best subframe's own term
    subframes: int                           # in which the CRS was found
    synced: bool                             # it holds a synchronisation signal that was found


@dataclass
class Cell:
    pci: int
    offset_hz: float                         # raster offset from the Wi-Fi channel's centre
    cfo_hz: float
    log10_p: float                           # the CRS term of the subframe that named it
    c2: float
    sss: float                               # the SSS correlation (0..1)
    n_rb: int = 0
    syncs: int = 0
    clock: float = 0.0                       # s in the record: where a subframe with a synchronisation signal begins
    bursts: list = field(default_factory=list)


def _symbols(x, fs: float, starts, f_hz):
    """FFTs of the windows of one symbol starting at `starts` (s, any shape) with the carrier at f_hz (same shape) taken to 0: (..., 1200) subcarriers, lowest first;
    windows off the record are zero."""
    xp = xp_of(x)
    st = xp.rint(xp.asarray(starts) * fs).astype(xp.int64)
    ok = (st >= 0) & (st + N_CRS <= len(x))
    idx = xp.clip(st, 0, max(len(x) - N_CRS, 0))[..., None] + xp.arange(N_CRS)
    w = x[idx] * xp.exp(-2j * np.pi * xp.asarray(f_hz)[..., None] * (idx / fs)).astype(xp.complex64)
    Y = xp.fft.fft(w, axis=-1)
    k = xp.asarray(np.concatenate([np.arange(-6 * N_RB, 0), np.arange(1, 6 * N_RB + 1)]) % N_CRS)
    return xp.where(ok[..., None], Y[..., k], 0)


def _products(Y4, pci: int):
    """w: (M, 4, 199) products of neighbouring pilots of port 0 in the four symbols of M subframes; Y4 (M, 4, 1200)."""
    xp = xp_of(Y4)
    k = xp.asarray(np.stack([crs_positions(pci, N_RB, 0, s) for s in SYMBOLS]))
    p = Y4[:, xp.arange(4)[:, None], k]
    return p[..., 1:] * xp.conj(p[..., :-1])


def crs_stat(w, ratios):
    """(T, (M, S, 4)): T (M, S) of (M, 4, 199) products against (S, 4, 199) conjugate ratios, the best of the FORMS ways to weigh the four symbols: as received; each at the same
    energy (another emission that is strong in some of them drowns the sum otherwise); each alone (a subframe of which one was sent). And each symbol's own |D|^2 / E.
    Weights taken from the received values alone leave the bound as it is; the choice of the form is counted in it."""
    xp = xp_of(w)
    R = xp.asarray(ratios)
    D = xp.stack([w[:, s] @ R[:, s].T for s in range(4)], axis=2)                    # (M, S, 4)
    E = (xp.abs(w) ** 2).sum(axis=2)[:, None, :]
    there = E > 0
    E1 = xp.where(there, E, 1.0)
    each = xp.abs(D) ** 2 / E1
    plain = xp.abs(D.sum(axis=2)) ** 2 / xp.maximum(E.sum(axis=2), 1e-30)
    even = xp.abs((D / xp.sqrt(E1)).sum(axis=2)) ** 2 / xp.maximum(there.sum(axis=2), 1)
    return xp.maximum(xp.maximum(plain, even), each.max(axis=2)), each


def _places(x192, fs: float) -> list:
    """(c2, offset row, template, place) of the best PSS places of every 5 ms, strongest first. x192 (O, m)."""
    xp = xp_of(x192)
    O, m = x192.shape
    if m < LTE_N + 1:
        return []
    j = np.arange(LTE_N)
    bank = np.array([lte_pss_time(r) * np.exp(2j * np.pi * f * j / fs) for r in range(3) for f in CFO_GRID_HZ], dtype=np.complex64)
    c = xcorr_bank(x192, xp.asarray(bank))
    c = (c * c).reshape(O * c.shape[1], -1)
    W = int(c.shape[1])
    nb = -(-W // BLOCK)
    best, row = xp.full(nb * BLOCK, -1.0, dtype=xp.float32), xp.zeros(nb * BLOCK, dtype=xp.int64)
    best[:W], row[:W] = c.max(axis=0), c.argmax(axis=0)
    B = best.reshape(nb, BLOCK)
    out = []
    for _ in range(PICKS):
        i = B.argmax(axis=1)
        at = xp.arange(nb) * BLOCK + i
        out.append(xp.stack([B[xp.arange(nb), i].astype(xp.float64), row[at].astype(xp.float64), at.astype(xp.float64)]))
        B[xp.arange(nb)[:, None], xp.clip(i[:, None] + xp.arange(-12, 13), 0, BLOCK - 1)] = -1.0
    h = to_host(xp.concatenate(out, axis=1)).T
    h = h[h[:, 0] >= MIN_C2]
    T = 3 * len(CFO_GRID_HZ)
    return [(float(v), int(r) // T, int(r) % T, int(p)) for v, r, p in h[np.argsort(-h[:, 0], kind="stable")]]


def _identities(x192, fs: float, places: list):
    """For every place: (carrier offset, [(correlation, half 0 / 1, nid1)] of the N_SSS best SSS), read against the PSS's own channel one symbol later."""
    xp = xp_of(x192)
    row = xp.asarray(np.array([p[1] for p in places]))
    nid2 = np.array([p[2] // len(CFO_GRID_HZ) for p in places])
    pos = np.array([p[3] for p in places])
    ok = pos - LTE_SYM - 2 >= 0
    j = xp.arange(LTE_N)
    f0 = np.array([CFO_GRID_HZ[p[2] % len(CFO_GRID_HZ)] for p in places])
    pt = xp.asarray(np.conj(np.stack([lte_pss_time(n) * np.exp(2j * np.pi * f * np.arange(LTE_N) / fs) for n, f in zip(nid2, f0)])))
    v = x192[row[:, None], xp.asarray(pos)[:, None] + j] * pt
    cfo = xp.asarray(f0) + xp.angle(v[:, 64:].sum(axis=1) * xp.conj(v[:, :64].sum(axis=1))) * fs / (2 * np.pi * 64)
    kb = xp.asarray(PSS_BINS % LTE_N)

    def win(start):
        idx = xp.asarray(np.maximum(start - 2, 0))[:, None] + j
        return xp.fft.fft(x192[row[:, None], idx] * xp.exp(-2j * np.pi * cfo[:, None] * idx / fs), axis=1)[:, kb]
    M, den = _smooth_matrix()
    H = (win(pos) * xp.asarray(np.conj(np.stack([lte_pss_freq(n) for n in nid2])))) @ xp.asarray(M).T / xp.asarray(den)
    s = win(pos - LTE_SYM) * xp.conj(H)
    bank = xp.asarray(np.stack([_sss_bank(n).reshape(336, 62) for n in range(3)]))[xp.asarray(nid2)]
    c = (bank @ xp.real(s)[..., None])[..., 0] / xp.maximum(xp.sqrt((xp.abs(s) ** 2).sum(axis=1) * 62), 1e-30)[:, None]
    order = xp.argsort(-c, axis=1)[:, :N_SSS]
    h = to_host(xp.concatenate([cfo[:, None], order.astype(xp.float64), xp.take_along_axis(c, order, axis=1)], axis=1))
    return [(float(r[0]), [(float(r[1 + N_SSS + i]), int(r[1 + i]) // 168, int(r[1 + i]) % 168) for i in range(N_SSS)] if ok[n] else []) for n, r in enumerate(h)]


def hypotheses(n192: int, n_offsets: int) -> float:
    """Places x raster offsets x identities x subframe numbers: what a cell's bound is multiplied by."""
    return float(max(n192, 1)) * n_offsets * IDENTITIES * NUMBERS


def find(x23, fs23: float, x192, fs192: float, offsets) -> list:
    """The cells of one record (module docstring), strongest first; `max_log10` of a cell's own term is the caller's to judge: here log10(hypotheses) + term <= -4."""
    xp = xp_of(x23)
    limit = -4.0 - math.log10(hypotheses(x192.shape[1], len(offsets)))
    places = _places(x192, fs192)
    if not places:
        return []
    ids = _identities(x192, fs192, places)
    sf_t = np.array([(p[3] - FRAME_TO_PSS["FDD"]) / fs192 for p in places])                 # where the subframe of each place begins
    f = np.array([offsets[p[1]] + i[0] for p, i in zip(places, ids)])
    use = np.array(SYMBOLS)
    Y = _symbols(x23, fs23, sf_t[:, None] + SYM_USEFUL[use] - BACKOFF_S, np.repeat(f[:, None], 4, axis=1))
    T, tag = [], []
    for n, (p, (_, best)) in enumerate(zip(places, ids)):
        for corr, half, nid1 in best:
            pci = 3 * nid1 + p[2] // len(CFO_GRID_HZ)
            T.append(crs_stat(_products(Y[n: n + 1], pci), crs_ratios(pci)[5 * half][None])[0][0, 0])
            tag.append((n, pci, corr))
    if not T:
        return []
    T = to_host(xp.stack(T))
    cells: list = []
    syncs: dict = {}
    for i in np.argsort(-T, kind="stable"):
        n, pci, corr = tag[i]
        lp = crs_log10_p(T[i])
        if lp > limit:
            break
        syncs.setdefault(pci, []).append(float(sf_t[n]))
        if all(c.pci != pci for c in cells) and len(cells) < MAX_CELLS:
            cells.append((Cell(pci, float(offsets[places[n][1]]), float(ids[n][0]), lp, places[n][0], corr)))
    if cells:
        for c in cells:
            c.syncs, c.clock = len(syncs[c.pci]), syncs[c.pci][0]
            _bursts(x23, fs23, c, syncs[c.pci])
    return [c for c in cells if c.bursts]


def follow(x23, fs23: float, cell: Cell, clock: float) -> Cell | None:
    """The bursts of a cell found in another record on its clock (s in this record, before or after it) where none of its synchronisation signals was found."""
    c = replace(cell, bursts=[], syncs=0, clock=clock)
    _bursts(x23, fs23, c, [clock])
    for b in c.bursts:
        b.synced = False
    return c if c.bursts else None


def _prefix(x, fs: float, t_sf, f_hz: float):
    """(M, 14): how alike the cyclic prefix of each symbol of the subframes beginning at t_sf (s) is to the symbol's end: near S / (S + N) where this carrier's symbol is, near 0
    under noise and under anything without 15 kHz subcarriers on this clock. Symbols off the record: 0."""
    xp = xp_of(x)
    n = int(PREFIX_S * fs)
    st = xp.rint(xp.asarray(t_sf[:, None] + SYM_USEFUL - PREFIX_S - PREFIX_LATE_S) * fs).astype(xp.int64)
    ok = (st >= 0) & (st + n + N_CRS <= len(x))
    i = xp.clip(st, 0, max(len(x) - N_CRS - n, 0))[..., None] + xp.arange(n)
    a, b = x[i], x[i + N_CRS]
    c = xp.real((a * xp.conj(b)).sum(axis=-1) * np.exp(2j * np.pi * f_hz * N_CRS / fs))
    return xp.where(ok, c / xp.maximum(0.5 * ((xp.abs(a) ** 2).sum(axis=-1) + (xp.abs(b) ** 2).sum(axis=-1)), 1e-30), 0.0)


def _bursts(x, fs: float, cell: Cell, syncs: list) -> None:
    """Every subframe of the record on the cell's clock in which its CRS is found, cut into bursts at the symbols that were not sent."""
    xp = xp_of(x)
    n = len(x)
    t = syncs[0] - math.floor((syncs[0] + 1e-3) / 1e-3) * 1e-3                      # the first subframe that reaches into the record
    m = np.arange(int(math.ceil((n / fs - t) / 1e-3)))
    t_sf = t + m * 1e-3
    f = cell.offset_hz + cell.cfo_hz
    use = np.array(SYMBOLS)
    w = xp.concatenate([_products(_symbols(x, fs, t_sf[a: a + 64, None] + SYM_USEFUL[use] - BACKOFF_S, np.full((len(t_sf[a: a + 64]), 4), f)), cell.pci)
                        for a in range(0, len(t_sf), 64)])
    R = crs_ratios(cell.pci)
    T, each = crs_stat(w, R)
    outer = np.abs(np.arange(2 * N_RB - 1) - (N_RB - 1)) > N_RB // 2 + 2                 # pilots outside the middle 50 resource blocks
    To = crs_stat(w[:, :, xp.asarray(outer)], R[:, :, outer])[0]
    best = T.argmax(axis=1)
    each = each[xp.arange(len(best)), best]                                         # (M, 4): each reference symbol's own statistic
    e = np.clip(np.rint((t_sf[:, None] + SYM_EDGE) * fs), 0, n).astype(np.int64)
    cum = xp.concatenate([xp.zeros(1), xp.cumsum(xp.abs(x).astype(xp.float64) ** 2)])
    P = xp.diff(cum[xp.asarray(e)], axis=1) / xp.maximum(xp.asarray(np.diff(e, axis=1)), 1)
    h = to_host(xp.concatenate([T.max(axis=1)[:, None], To.max(axis=1)[:, None], each, _prefix(x, fs, t_sf, f), P], axis=1))
    T, To, each, cp, P = h[:, 0], h[:, 1], h[:, 2:6], h[:, 6:20], h[:, 20:]
    lp = np.array([crs_log10_p(v) for v in T])
    found = lp <= FOUND_LOG10
    if not found.any():
        return
    cell.n_rb = 100 if crs_log10_p(To[found].max()) <= -4.0 - math.log10(NUMBERS * len(T)) else 50
    # which symbols were sent is asked of the carrier's own structure, never of the power: what follows a burst at once may be somebody else's
    ref = each >= np.maximum(REF_MIN, 0.15 * each.max(axis=1))[:, None]
    like = np.array([np.median(c[use][r]) if r.any() else np.inf for c, r in zip(cp, ref)])
    on = cp >= np.maximum(PREFIX_MIN, 0.5 * like)[:, None]
    on[:, use] = ref
    for k in range(len(on)):                                                        # from the reference symbols sent outwards, and no further than the first that was not
        r = use[ref[k]] if found[k] else use[:0]
        if not len(r):
            on[k] = False
            continue
        i, j = int(r[0]), int(r[-1])
        while i > 0 and on[k, i - 1]:
            i -= 1
        while j < 13 and on[k, j + 1]:
            j += 1
        on[k] = (np.arange(14) >= i) & (np.arange(14) <= j)                         # (a discovery signal's symbols between its reference signals are empty)
    # up to half a subframe missing between two that were sent, at no less power: another emission lies over them, nothing stopped
    on, P = on.reshape(-1), P.reshape(-1)
    d = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    for a, b in zip(d[1:-1:2], d[2::2]):
        if b - a <= 7 and P[a: b].min() > 0.3 * min(P[a - 1], P[b]):
            on[a: b] = True
    flat = np.concatenate([[0], on.reshape(-1).astype(np.int8), [0]])
    d = np.diff(flat)
    at = {int(round((s - t) / 1e-3)) for s in syncs}
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a < 2:
            continue                                                                # (a symbol on its own is an edge, not a transmission)
        sf = np.arange(a // 14, (b - 1) // 14 + 1)
        cell.bursts.append(Burst(float(max(t_sf[a // 14] + SYM_EDGE[a % 14], 0.0)), float(min(t_sf[(b - 1) // 14] + SYM_EDGE[(b - 1) % 14 + 1], n / fs)),
                                 float(lp[sf].min()), int(found[sf].sum()), bool(at & set(sf.tolist()))))
