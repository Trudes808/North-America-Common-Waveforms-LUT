"""Known OFDM symbols in bursts, found by their time-domain shape (wave 3J: the links of small unmanned aircraft).

    hits = search_rows(X, nv, fs, bank)          # one list of Hit per row, best first
    p = log10_p(hit, bank)                       # chance that one window of anything else fits the symbol so well

A `Bank` holds the symbol(s) of one waveform at its canonical rate, each also shifted by a few carrier offsets. A row is cut into pieces of a power of two (canonical samples)
that overlap by one hit with its surroundings; every piece is resampled, limited to the symbol's band and correlated in one pass of transforms:

    rho = |<window, symbol>|^2 / (|window|^2 |symbol|^2)     the share of the window's energy that is this symbol, at every sample

Before that, lines are cut down: a transform bin more than LINE times the median of its 100 kHz is set to that level (a receiver's own carrier in the middle of the band would
otherwise be most of a window). With `level` the 100 kHz pieces are also brought to one level (raised by 25 dB at most), so that a receiver's filter edge or a narrow neighbour does not
decide for the band.

Chance. A window whose carriers are independent has rho ~ Beta(1, D - 1): P(rho > r) = (1 - r)^(D - 1). D is not taken for granted: it is measured on the window itself, from its power
over the carriers (`effective`) and over time, so a window that is filled in a part of the band or of the symbol counts for that part only. A caller pays for every position, symbol and offset (`trials`), and counts only its best
symbol: noise that repeats would bring a chance match back.

Everything runs on the backend of X; the hits and the samples around them are moved to the host in one transfer per batch of pieces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ._util import device_const, fft_of

LINE = 12.0
LINE_HZ = 100e3
LIFT = 10 ** -2.5
RATE_ERROR = 1e-4
PIECE = 1 << 19                       # canonical samples of a piece, at most
BATCH_BYTES = 1 << 30                 # complex samples of the pieces transformed at once


@dataclass(frozen=True)
class Bank:
    """`symbols` (S, N): one period of each known symbol, no cyclic prefix. `half`: the outermost carrier used. `names`: one per symbol."""

    key: str
    fs: float
    symbols: np.ndarray
    names: tuple
    half: int
    offsets_hz: tuple = (0.0,)
    min_rho: float = 0.05
    pre: int = 0                      # canonical samples kept on the host before and after the symbol
    post: int = 0
    level: bool = False               # bring the 100 kHz pieces of the band to one level (module notes)

    guard: int = 0                    # carriers beyond `half` that the kept samples still hold (the search does not see them)

    @property
    def n(self) -> int:
        return self.symbols.shape[1]

    @property
    def band(self) -> float:
        return (self.half + 1.0) * self.fs / self.n

    def spectra(self, m: int, xp):
        """(S x offsets, m) conjugate transforms of the unit-energy templates."""
        def make():
            t = np.arange(self.n) / self.fs
            out = [s * np.exp(2j * np.pi * f * t) for s in self.symbols for f in self.offsets_hz]
            out = np.array([np.fft.fft(o / np.linalg.norm(o), m).conj() for o in out], dtype=np.complex64)
            return out
        return make() if xp is np else device_const((self.key, m), make)


@dataclass
class Hit:
    pos: float                        # canonical samples from the start of the row
    k: int                            # symbol
    offset_hz: float                  # of the template that fitted best
    rho: float
    snip: np.ndarray = field(repr=False)      # [pos - pre, pos + N + post) at the canonical rate, zeros outside the row


def symbol_of(carriers: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """One period of the OFDM symbol with `values` on `carriers` (0 is the centre)."""
    X = np.zeros(n, dtype=np.complex128)
    X[np.asarray(carriers) % n] = values
    return np.fft.ifft(X)


@lru_cache(maxsize=None)
def _smooth() -> np.ndarray:
    out = [a * b * c * d for a in (1 << i for i in range(22)) for b in (3 ** i for i in range(6)) for c in (5 ** i for i in range(4)) for d in (1, 7, 11, 13, 49, 77) if 512 <= a * b * c * d <= 1 << 22]
    return np.array(sorted(set(out)), dtype=np.int64)


@lru_cache(maxsize=4096)
def sizes(least: int, ratio: float) -> tuple[int, int]:
    """(canonical samples m >= least, input samples n) of one piece, n / m within RATE_ERROR of `ratio` = input rate over canonical rate, both lengths a transform likes. The small error in rate moves
    nothing: a symbol is short, and places are counted with the true n / m."""
    v = _smooth()
    m = v[(v >= least) & (v <= 1.35 * least)]
    j = np.searchsorted(v, m * ratio)
    best = None
    for d in (-1, 0):
        n = v[np.clip(j + d, 0, len(v) - 1)]
        err = np.abs(n / (m * ratio) - 1)
        for i in np.flatnonzero(err <= RATE_ERROR)[:1]:
            if best is None or m[i] < best[0]:
                best = (int(m[i]), int(n[i]))
    return best if best is not None else (int(m[0]), int(round(m[0] * ratio)))


def _pieces(nv: int, fs: float, bank: Bank) -> list[tuple[int, int, int]]:
    """[(first input sample, input samples, canonical samples)] of the pieces of one row."""
    need = bank.pre + bank.n + bank.post
    total = nv * bank.fs / fs
    if total < bank.n:
        return []
    m, n_in = sizes(int(max(4096, min(1.05 * (total + 2 * need), PIECE))), fs / bank.fs)
    hop = m - 2 * need if m >= 4 * need else m // 2
    out, i = [], 0
    while True:
        s = i * hop - bank.pre                                   # canonical
        out.append((int(round(s * fs / bank.fs)), n_in, m))
        if s + m - bank.post >= total:
            return out
        i += 1


def _gather(X, nv, plan, xp):
    """The pieces [(row, start, length)] as one array, zeros outside the rows."""
    L = plan[0][2]
    out = xp.zeros((len(plan), L), dtype=xp.complex64)
    for i, (r, s, _) in enumerate(plan):
        a, b = max(s, 0), min(s + L, int(nv[r]))
        if b > a:
            out[i, a - s: b - s] = X[r][a:b]
    return out


def _band_spectrum(x, m: int, fs_in: float, fs: float, band: float, level: bool, xp):
    """Spectrum (pieces, m) at the canonical rate of the input pieces, limited to |f| < band, lines cut down, pieces levelled."""
    F = fft_of(x)
    n = x.shape[1]
    X = F.fft(x, axis=1)
    h = min(m, n) // 2
    out = xp.zeros((x.shape[0], m), dtype=xp.complex64)
    out[:, :h] = X[:, :h]
    out[:, m - h:] = X[:, n - h:]
    del X
    df = fs_in / n
    keep = int(min(band / df, h - 1))
    out[:, keep + 1: m - keep] = 0
    w = max(32, int(round(LINE_HZ / df)))
    parts = [(lo, k) for lo, k in ((0, (keep + 1) // w), (m - keep, keep // w)) if k]
    if not parts:
        return out * np.float32(m / n)
    cuts, powers, mids = [], [], []
    for lo, k in parts:
        cut = out[:, lo: lo + k * w].reshape(len(out), k, w)
        p = cut.real ** 2 + cut.imag ** 2
        cuts.append(cut)
        powers.append(p)
        mids.append(xp.median(p, axis=2, keepdims=True))
    every = xp.sort(xp.concatenate(mids, axis=1), axis=1)
    ref = every[:, int(0.75 * (every.shape[1] - 1))][:, None]
    for (lo, k), cut, p, mid in zip(parts, cuts, powers, mids):
        gain = xp.minimum(1.0, LINE * mid / xp.maximum(p, 1e-30))
        gain = xp.sqrt(gain * ref / xp.maximum(mid, xp.maximum(ref * LIFT, 1e-30)) if level else gain)
        out[:, lo: lo + k * w] = (cut * gain.astype(xp.float32)).reshape(len(out), k * w)
    for lo, hi in ((parts[0][0] + parts[0][1] * w, keep + 1), (m - keep + (parts[-1][1] * w if parts[-1][0] else 0), m)):      # what is left over beside the middle and the edge
        if level and 0 < hi - lo < w:
            out[:, lo: hi] *= xp.sqrt(ref[:, 0, 0] / xp.maximum(xp.median(out[:, lo: hi].real ** 2 + out[:, lo: hi].imag ** 2, axis=1), xp.maximum(ref[:, 0, 0] * LIFT, 1e-30)))[:, None].astype(xp.float32)
    return out * np.float32(m / n)


def _free(near: dict, r: int, at: float, spacing: int) -> bool:
    """No place kept in row r lies within `spacing` of `at`; if so, it is kept."""
    c = int(at // spacing)
    if any(abs(at - q) < spacing for d in (-1, 0, 1) for q in near.get((r, c + d), ())):
        return False
    near.setdefault((r, c), []).append(at)
    return True


def search_rows(X, nv, fs: float, bank: Bank, max_hits: int = 64, spacing: int | None = None) -> list[list[Hit]]:
    """The best places of the bank's symbols in every row: at most max_hits, at least `spacing` canonical samples apart (default half a symbol), rho >= bank.min_rho."""
    xp = xp_of(X[0])
    N = bank.n
    spacing = N // 2 if spacing is None else spacing
    plans: dict = {}
    for r in range(len(X)):
        for s, n_in, m in _pieces(int(nv[r]), fs, bank):
            plans.setdefault((n_in, m), []).append((r, s, n_in))
    found: list[list] = [[] for _ in X]
    T, nf = len(bank.symbols) * len(bank.offsets_hz), len(bank.offsets_hz)
    for (n_in, m), plan in plans.items():
        step = max(1, int(BATCH_BYTES // (8 * (n_in + 3 * m))))
        H = bank.spectra(m, xp)
        for i in range(0, len(plan), step):
            part = plan[i: i + step]
            S = _band_spectrum(_gather(X, nv, part, xp), m, fs, bank.fs, bank.band + bank.guard * bank.fs / N, bank.level, xp)
            F = fft_of(S)
            wide = None
            if bank.guard:
                wide = S
                S = S.copy()
                cut = int(bank.band / bank.fs * m)
                S[:, cut + 1: m - cut] = 0
            y = F.ifft(S, axis=1)
            c = xp.concatenate([xp.zeros((len(part), 1)), xp.cumsum((y.real ** 2 + y.imag ** 2).astype(xp.float64), axis=1)], axis=1)
            e = c[:, N:] - c[:, :-N]
            e = xp.maximum(e, 1e-6 * e.max(axis=1, keepdims=True) + 1e-30).astype(xp.float32)
            del c
            nb = e.shape[1] // (N // 4)
            best = []
            for t in range(T):
                q = F.ifft(S * H[t], axis=1)[:, : e.shape[1]]
                q = (q.real ** 2 + q.imag ** 2) / e
                b = q[:, : nb * (N // 4)].reshape(len(part), nb, N // 4)
                best.append((b.max(axis=2), b.argmax(axis=2)))
            val, arg = xp.stack([b[0] for b in best]), xp.stack([b[1] for b in best])
            tt, pp, bb = xp.nonzero(val >= bank.min_rho)
            if not len(tt):
                continue
            v, a, tt, pp, bb = (to_host(q) for q in (val[tt, pp, bb], arg[tt, pp, bb], tt, pp, bb))
            pos = bb * (N // 4) + a
            keep: list = []
            near: dict = {}                                       # (row, position // spacing) -> positions kept there
            order = np.argsort(-v, kind="stable")
            for j in order[: 40 * max_hits * len({p[0] for p in part})]:
                r, s, _ = part[pp[j]]
                at = (pos[j] * (n_in / m) + s) * bank.fs / fs
                if at < -0.5 or at + N > nv[r] * bank.fs / fs + 0.5 or not _free(near, r, at, spacing):
                    continue
                keep.append((r, at, int(pp[j]), int(pos[j]), int(tt[j]), float(v[j])))
                if len(keep) >= max_hits * len({p[0] for p in part}):
                    break
            if keep:
                L = bank.pre + N + bank.post
                idx = np.array([k[3] - bank.pre for k in keep])[:, None] + np.arange(L)
                ok = (idx >= 0) & (idx < m)
                y = y if wide is None else F.ifft(wide, axis=1)
                w = to_host(y[xp.asarray(np.array([k[2] for k in keep]))[:, None], xp.asarray(np.clip(idx, 0, m - 1))]) * ok
                for k, z in zip(keep, w):
                    found[k[0]].append(Hit(k[1], k[4] // nf, bank.offsets_hz[k[4] % nf], min(k[5], 1.0), z))
    out = []
    for hs in found:
        hs.sort(key=lambda h: (-h.rho, h.pos))
        kept: list[Hit] = []
        near = {}
        for h in hs:
            if len(kept) >= max_hits:
                break
            if _free(near, 0, h.pos, spacing):
                kept.append(h)
        out.append(kept)
    return out


def trials(nv: int, fs: float, bank: Bank) -> float:
    """Positions x symbols x offsets one row was searched at."""
    return max(1.0, nv * bank.fs / fs) * len(bank.symbols) * len(bank.offsets_hz)


def effective(power: np.ndarray, smooth: int = 9) -> float:
    """The number of independent carriers a window holds, from its power over them: (sum s)^2 / sum s^2 of the power smoothed over `smooth` carriers. 0.9 of them for white noise."""
    s = np.convolve(power, np.ones(smooth) / smooth, mode="same")
    t = float((s ** 2).sum())
    return float(s.sum()) ** 2 / t if t > 0 else 0.0


def carriers_of(z: np.ndarray, bank: Bank, offset_hz: float = 0.0) -> np.ndarray:
    """The used carriers (-half .. half) of one window of N samples, its carrier offset taken off."""
    X = np.fft.fft(z[: bank.n] * np.exp(-2j * np.pi * offset_hz * np.arange(bank.n) / bank.fs))
    return np.concatenate([X[-bank.half:], X[: bank.half + 1]])


def log10_p(h: Hit, bank: Bank, carriers: int | None = None) -> float:
    """log10 P(a window of independent carriers fits this symbol as well): (1 - rho)^(D - 1). `carriers`: how many the symbol uses (default 2 half)."""
    used = 2 * bank.half if carriers is None else carriers
    z = h.snip[bank.pre: bank.pre + bank.n]
    d = effective(np.abs(carriers_of(z, bank)) ** 2) * used / (2 * bank.half + 1)
    b = np.add.reduceat(np.abs(z) ** 2, np.arange(0, bank.n, bank.n // 16))
    d *= float(b.sum()) ** 2 / max(len(b) * float((b ** 2).sum()), 1e-30)            # a burst that fills a part of the window has that part of the independent samples
    return max(d - 1.0, 0.0) * math.log10(max(1.0 - h.rho, 1e-12))
