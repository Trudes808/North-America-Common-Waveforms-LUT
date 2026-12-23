"""The NR SS/PBCH block averaged over every period a recording holds (phase 14N), NumPy or CuPy.

    fs = band_centres(3700e6, 3980e6)                  # the synchronisation raster positions of a band
    for r in search_band(y, fs, fc, centres): ...      # one Averaged per centre: the best block there, its bound

The ordinary search (nacw.core.nr.ssb) needs each block to stand out by itself in 0.1 s. A cell sends the same block again and again (TS
38.213 clause 4.1: the period is 5, 10, 20, 40, 80 or 160 ms), and its PSS, SSS and PBCH DM-RS do not change from one time to the next: 50
blocks averaged in phase stand 17 dB higher over the noise than one. The PBCH's own data change with the frame number, so what is averaged
here verifies a cell; it does not decode one.

One raster position, 30 kHz subcarriers (case C, the numerology of the two bands this is used in):
  1. the matched filter of each of the three PSS (TS 38.211 7.4.2.2) at 3.84 MSps, normalised by the energy under it and capped, is folded at each
     of the six periods and each of the clock offsets CLOCK_PPM between the cell and the receiver. The TOP best places per PSS and period are the
     candidates. This only selects, as in the ordinary search: no p-value comes from it.
  2. a candidate's blocks (4 symbols, 240 subcarriers) are cut at 7.68 MSps in every period and averaged in phase. The phase runs by the carrier
     offset between them; the line is measured on the PSS symbol alone, so the weights know nothing of the SSS and the DM-RS.
  3. SSS and PBCH DM-RS of the averaged block are tested with the statistics and exact tails of nacw.core.nr.ssb.refine.

Why averages and not sums of energies. Added up over the periods, |correlation|^2 has a Gamma tail under noise, but not under anything that repeats
itself: a control channel, a reference signal or the skirt of a strong cell gives the same small correlation 50 times, and its "p-value" falls
without end (measured on two recordings: log10 p of -64 two rasters beside a strong cell). The averaged block is one block. Its statistics are
normalised over its subcarriers, so what repeats and is no SS/PBCH block is a draw of the same Beta tails as noise (same recordings: nothing below
-5.2 at 400 positions without a block).

The bound: log10 of the per-block p-value plus log10 of the candidates (every PSS, period and place refined); the caller pays for the raster
positions. Both halves of the periods (every other one), averaged alone, must name the same cell: no credit is taken for that.

Every raster position is worked on alone, so its result does not depend on the others in the call. Device memory: the band's transform (16 bytes a
sample and as much again while it is made: 1.6 GB for 1 s at 50 MSps) and about 0.6 GB per second of recording for the position in work; at most
MAX_SECONDS of a recording are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..backend import to_host, xp_of
from ..dsp._util import fft_of
from ..seq import nr
from . import ssb as S

SCS = 30e3
FS = 7.68e6                                     # 256 x 30 kHz: holds the block's 7.2 MHz
NFFT, CP = 256, 18                              # TS 38.211 5.3.1: 144 kappa Tc x 2^-1 at 7.68 MSps; no case C block holds the long prefix (4.1)
BACKOFF = 4                                     # samples of the prefix the symbol's transform starts early
UNIT_S = 5e-3                                   # the shortest period; every other one is a multiple (TS 38.213 clause 4.1)
PERIODS = (1, 2, 4, 8, 16, 32)                  # x UNIT_S: 5, 10, 20, 40, 80, 160 ms
CLOCK_PPM = tuple(0.25 * k for k in range(-8, 9))         # sample clock against the cell's: +-2 ppm (a base station keeps 0.05 to 0.1 ppm, TS 38.104 6.5.1)
TOP = 4                                         # places refined per PSS and period
MIN_PERIODS = 4                                 # a fold of fewer is not made
CAP = 12.0                                      # one block's matched filter counts for at most this much (noise: mean 1), so that no single burst makes a place
SPOT = 64                                       # samples at 3.84 MSps (17 us) that count as one place
MIN_SECONDS, MAX_SECONDS = 0.2, 1.3             # shorter recordings gain nothing over the ordinary search; of longer ones the first part: CLOCK_PPM's steps and
                                                # one phase line fit no more, and it bounds the memory
VERIFY_LOG10 = -4.0


def band_centres(lo: float, hi: float) -> list[float]:
    """The SS/PBCH block centres (SS_REF) of the synchronisation raster whose whole block lies in [lo, hi]. TS 38.101-1 5.4.3.1: 3000 MHz + 1.44 MHz N from
    3 GHz on; below, those of band n41 at 30 kHz: 1.2 MHz N + 150 kHz (M = 3; Table 5.4.3.3-1: GSCN 6252 - <3> - 6714)."""
    half = 0.5 * S.SSB_SC * SCS
    if lo >= 3e9:
        step, off = 1.44e6, 3e9
    else:
        step, off = 1.2e6, 150e3
    a, b = math.ceil((lo + half - off) / step - 1e-9), math.floor((hi - half - off) / step + 1e-9)
    if lo < 3e9:
        a, b = max(a, 6252 // 3), min(b, 6714 // 3)                 # GSCN = 3 N at M = 3
    return [off + k * step for k in range(a, b + 1)]


@dataclass
class Averaged:
    """The best block of one raster position."""

    fc: float
    log10_pfa: float | None                     # the bound over this position's candidates
    agree: bool                                 # both halves of the periods name the cell
    n_cand: int
    pci: int = -1
    ibar: int = -1                              # i_SSB' (L_max 8: the SSB index)
    period_s: float = 0.0
    periods: int = 0
    t0: float = 0.0                             # the first block's PSS symbol (its prefix), s from the start of the band
    t1: float = 0.0                             # the end of the last block
    clock_ppm: float = 0.0
    log10_p_sss: float = 0.0
    log10_p_dmrs: float = 0.0
    halves: tuple = ()

    @property
    def verified(self) -> bool:
        return self.log10_pfa is not None and self.log10_pfa <= VERIFY_LOG10 and self.agree


def whole_units(n: int, fs: float) -> int:
    """How many whole UNIT_S of a band of n samples are used: the most whose only prime factors are 2, 3, 5 and 7 (at most 8 % fewer than it holds from
    0.2 s on; a transform of 199 units takes four times one of 196). 0 when a unit is no whole number of samples at fs."""
    u = fs * UNIT_S
    k = int(n // round(u)) if abs(u - round(u)) < 1e-6 else 0
    while k > 0 and 210 ** 12 % k:
        k -= 1
    return k


@lru_cache(maxsize=2)
def _templates(n: int) -> np.ndarray:
    """(3, n) complex64: the conjugate spectra of the three PSS symbols (128 samples at 3.84 MSps, unit energy) at n points."""
    T = np.zeros((3, NFFT // 2), dtype=complex)
    k = (np.arange(S.PSS_LEN) + S.K_SSB_PSS - S.SSB_SC // 2) % (NFFT // 2)
    T[:, k] = np.asarray(nr.pss(np.arange(3)), dtype=float)
    t = np.fft.ifft(T, axis=1)
    t /= np.sqrt((np.abs(t) ** 2).sum(axis=1, keepdims=True))
    from scipy.fft import fft
    return np.conj(fft(t.astype(np.complex64), n=n, axis=1)).astype(np.complex64)


def _cut(X, n: int, df: float, f: float, fs: float):
    """The n bins of the spectrum X (FFT order, bins of df) around the offset f, as a spectrum in FFT order at the rate n x df."""
    xp = xp_of(X)
    c = int(round(f / df))
    return X[(xp.fft.fftfreq(n, 1.0 / n).astype(xp.int64) + c) % X.shape[0]]


def _matched(half, xp, F, templates):
    """(3, n) float32: |matched filter|^2 of each PSS over the noise-like share of the energy under it (mean 1 for noise), capped."""
    n = half.shape[0]
    y = F.ifft(half)
    e = xp.concatenate([xp.zeros(1), xp.cumsum((y.real ** 2 + y.imag ** 2).astype(xp.float64))])
    N = NFFT // 2
    E = xp.empty(n, dtype=xp.float64)
    E[: n - N + 1] = e[N:] - e[: n - N + 1]
    E[n - N + 1:] = xp.inf                                          # a block that runs past the end is none
    E = (xp.maximum(E, 1e-3 * N * e[-1] / n) + 1e-30).astype(xp.float32) / N
    out = xp.empty((3, n), dtype=xp.float32)
    for i in range(3):
        c = F.ifft(half * templates[i])
        out[i] = xp.minimum((c.real ** 2 + c.imag ** 2) / E, CAP)
    return out


_FOLD = None


def _fold(q, shifts, u: int, m: int, xp):
    """(clocks, m u) float32: q summed over its stretches of m units, unit k read `shifts`[clock, k] samples later. One kernel on CuPy; the sums are made
    in the same order as NumPy's, period by period."""
    n = shifts.shape[1]
    if xp is np:
        j = np.arange(u)[None, :]
        return np.stack([q[np.clip((np.arange(n) * u + sh)[:, None] + j, 0, len(q) - 1)].reshape(n // m, m * u).sum(axis=0) for sh in shifts])
    global _FOLD
    if _FOLD is None:
        _FOLD = xp.ElementwiseKernel("raw float32 q, raw int32 sh, int32 u, int32 m, int32 n, int32 last", "float32 s", """
            int c = (int)(i / ((long long)m * u)), j = (int)(i % ((long long)m * u)), k0 = j / u, r = j % u;
            float a = 0;
            for (int k = k0; k < n; k += m) { int at = k * u + sh[c * n + k] + r; a += q[at < 0 ? 0 : at > last ? last : at]; }
            s = a;""", "nacw_nr_fold")
    return _FOLD(q, xp.asarray(shifts.astype(np.int32)).reshape(-1), u, m, n, q.shape[0] - 1, xp.empty((len(shifts), m * u), dtype=xp.float32))


def _folds(q, nb: int, xp) -> list[tuple]:
    """[(PSS, period in units, clock index, place)] of the TOP best places of every PSS and period over all clocks."""
    u = q.shape[1] // nb
    ms = [m for m in PERIODS if nb // m >= MIN_PERIODS]
    n = nb // ms[-1] * ms[-1]                                       # units folded at the longest period; the shorter ones are folds of that fold
    shifts = np.rint(np.outer(np.asarray(CLOCK_PPM) * 1e-6, np.arange(n) * u)).astype(np.int64)
    keys, rows = [], []
    for i in range(3):
        s = _fold(q[i], shifts, u, ms[-1], xp)
        for m in reversed(ms):
            if m != ms[-1]:
                s = s[:, : m * u] + s[:, m * u:]
            k = m * u // SPOT
            t, c = s.max(axis=0), xp.argmax(s, axis=0)
            at = xp.argmax(t[: k * SPOT].reshape(k, SPOT), axis=1) + xp.arange(k) * SPOT
            o = xp.argsort(-t[at], kind="stable")[:TOP]
            keys.append((i, m))
            rows.append(xp.stack([at[o].astype(xp.int64), c[at[o]].astype(xp.int64)]))
    H = to_host(xp.stack(rows))
    return [(i, m, int(H[k, 1, t]), int(H[k, 0, t])) for k, (i, m) in enumerate(keys) for t in range(H.shape[2])]


def _average(x, cands: list[tuple], nb: int, xp, F):
    """The candidates' averaged blocks: (3, C, 4, 240) complex64 (all periods; the even ones; the odd ones), and host (C, periods) starts, -1 for a
    period that is not whole. `cands` share one period."""
    m, u = cands[0][1], x.shape[0] // nb
    P, C = nb // m, len(cands)
    k = np.arange(P) * m
    ppm = np.asarray(CLOCK_PPM)[[c[2] for c in cands]][:, None] * 1e-6
    st = 2 * (np.asarray([c[3] for c in cands])[:, None] + k[None, :] * (u // 2) + np.rint(ppm * k * (u // 2)).astype(np.int64))
    ok = (st >= CP) & (st + 3 * (NFFT + CP) + NFFT <= x.shape[0])
    st = np.where(ok, st, CP)
    idx = xp.asarray(st)[:, :, None, None] + (xp.arange(4) * (NFFT + CP))[None, None, :, None] + xp.arange(NFFT)[None, None, None, :] - BACKOFF
    bins = xp.asarray((np.arange(S.SSB_SC) - S.SSB_SC // 2) % NFFT)
    Y = F.fft(x[idx], axis=-1)[..., bins] * xp.asarray(ok.astype(np.float32))[:, :, None, None]                       # (C, P, 4, 240)
    d = xp.asarray(np.asarray(nr.pss(np.arange(3)), dtype=np.float32))[xp.asarray([c[0] for c in cands])]
    h = F.ifft(Y[:, :, 0, S.K_SSB_PSS: S.K_SSB_PSS + S.PSS_LEN] * d[:, None, :], axis=-1)                                # the channel in each period
    nf = 4 << int(math.ceil(math.log2(P)))
    G = F.fft(h, n=nf, axis=1)
    e = (G.real ** 2 + G.imag ** 2).astype(xp.float32)
    w = e.copy()
    for t in range(1, S.W_TAPS):                                                                                       # W_TAPS taps from each on
        w += xp.roll(e, -t, axis=2)
    line = to_host(xp.argmax(w.max(axis=2), axis=1))
    W = np.exp(-2j * np.pi * np.outer(line, np.arange(P)) / nf).astype(np.complex64)
    out = []
    for keep in (slice(0, None), slice(0, None, 2), slice(1, None, 2)):
        V = np.zeros_like(W)
        V[:, keep] = W[:, keep]
        out.append(xp.matmul(xp.asarray(V)[:, None, :], Y.reshape(C, P, -1))[:, 0, :].reshape(C, 4, S.SSB_SC))
    return xp.stack(out).astype(xp.complex64), np.where(ok, st, -1)


def _position(X, df: float, f: float, fc: float, nb: int, templates) -> Averaged:
    """The best averaged block at the offset f of the band's spectrum X."""
    xp, F = xp_of(X), fft_of(X)
    n = int(round(FS * UNIT_S)) * nb
    x = F.ifft(_cut(X, n, df, f, FS))
    q = _matched(_cut(X, n // 2, df, f, 0.5 * FS), xp, F, templates)
    cands = _folds(q, nb, xp)
    del q
    Ys, starts, order = [], [], []
    for m in sorted({c[1] for c in cands}):
        cs = [c for c in cands if c[1] == m]
        Y, st = _average(x, cs, nb, xp, F)
        Ys.append(Y)
        starts += list(st)
        order += cs
    Y = xp.concatenate(Ys, axis=1)
    C = len(order)
    one = xp.arange(3 * C, dtype=xp.int64)
    nid2 = xp.asarray(np.tile([c[0] for c in order], 3).astype(np.int64))
    r = S.refine(SimpleNamespace(Y=Y.reshape(3 * C, 4, S.SSB_SC)),
                 S.Candidates(one, xp.zeros_like(one), xp.full_like(one, S.K_SSB_PSS), nid2, xp.zeros(3 * C, dtype=xp.float32)))
    lp = np.array([S.log10_product_p(a, b) for a, b in zip(r.log10_p_sss, r.log10_p_dmrs)]).reshape(3, C)
    n1 = r.nid1.reshape(3, C)
    agree = (n1[0] == n1[1]) & (n1[0] == n1[2])
    i = min(range(C), key=lambda c: (not agree[c], lp[0, c]) if lp[0, c] <= VERIFY_LOG10 else (True, lp[0, c]))
    st = starts[i][starts[i] >= 0]
    if not len(st) or not math.isfinite(lp[0, i]):
        return Averaged(fc, None, False, C)
    return Averaged(fc, min(0.0, float(lp[0, i]) + math.log10(C)), bool(agree[i]), C, 3 * int(n1[0, i]) + order[i][0], int(r.ibar[i]), order[i][1] * UNIT_S, len(st),
                    (int(st[0]) - CP) / FS, (int(st[-1]) + 3 * (NFFT + CP) + NFFT) / FS, CLOCK_PPM[order[i][2]], float(r.log10_p_sss[i]),
                    float(r.log10_p_dmrs[i]), (float(lp[1, i]), float(lp[2, i])))


def search_band(y, fs: float, fc: float, centres: list[float]) -> list[Averaged]:
    """One Averaged per centre (absolute Hz) from one band y (n,) at fs around fc, NumPy or CuPy. The band has to hold FS around each centre."""
    xp, F = xp_of(y), fft_of(y)
    nb = whole_units(min(y.shape[-1], int(MAX_SECONDS * fs)), fs)
    if nb * UNIT_S < MIN_SECONDS - 1e-9 or not centres:
        return [Averaged(f, None, False, 0) for f in centres]
    n = nb * int(round(fs * UNIT_S))
    X = F.fft(y[:n].astype(xp.complex64, copy=False))
    if not bool(to_host(xp.any(X != 0))):
        return [Averaged(f, None, False, 0) for f in centres]
    df = 1.0 / (nb * UNIT_S)
    T = xp.asarray(_templates(int(round(FS * UNIT_S)) * nb // 2))
    return [_position(X, df, f - fc, f, nb, T) for f in centres]


__all__ = ["Averaged", "band_centres", "search_band", "whole_units", "MIN_SECONDS", "MAX_SECONDS", "PERIODS", "CLOCK_PPM", "VERIFY_LOG10", "FS"]
