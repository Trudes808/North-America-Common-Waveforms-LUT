"""The ATSC 3.0 bootstrap (A/321): four symbols of 0.5 ms, 4.5 MHz wide, in front of every frame.

Each symbol is one 2048-point transform at 6.144 MSps of a Zadoff-Chu sequence (root 137, length 1499) times pseudo-noise signs
mirrored about the centre, with parts of it repeated: C-A-B in symbol 0, B-C-A in symbols 1 to 3 (C the last 520 samples of A, B 504
samples of A moved by one carrier). Symbols 1 to 3 are shifted cyclically against the one before by 4 + 8 j samples; the
8 bits of j, Gray coded, are the signalling. The last symbol is inverted.

search(x, fs)   (B, N) complex baseband with the 6 MHz channel at 0 Hz ->
  1. one transform per row: the 4.5 MHz of the bootstrap, whitened by the row's own spectrum in 2 kHz steps (a pilot, a carrier line or
     a sloping channel then weighs no more than its bandwidth), at 6.144 MSps;
  2. correlation with symbol 0 over all 3072 samples at every sample and 13 frequency offsets (+-3 kHz), in blocks;
  3. at the 64 best places of a row, symbols 1 to 3 against all 256 allowed shifts each, all 3072 samples of each.

Statistic of one symbol: rho = |<x, s>|^2 / (|x|^2 |s|^2) over its 3072 samples, which hold D = 2250 independent numbers (4.5 MHz x 0.5 ms).
For noise, or anything that does not know the sequence, P(rho > r) = (1 - r)^(D - 1), so e = -(D - 1) ln(1 - rho) is exponential; the four of a
bootstrap use different sequences and different samples. For their sum P(e0 + e1 + e2 + e3 > s) = exp(-s) (1 + s + s^2/2 + s^3/6), times
everything tried, counted as independent trials (log10_hypotheses): places (one per independent sample of the 4.5 MHz, 4.5 million a
second) x 8 frequency cells (4 independent in +-3 kHz, doubled) x 256^3 shifts. One bootstrap carries the bound; that others follow at the frame period is
reported, not counted: a signal that repeats would bring a chance match back in every period.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from .tables import FS_BOOT, lfsr, tables

NFFT, NC, NB, NSYM = 2048, 520, 504, 3072
LENGTH_S = 4 * NSYM / FS_BOOT                      # 2 ms
HALF = 749                                          # carriers either side of the centre
BAND_HZ = 1499 * FS_BOOT / NFFT
DOF = 4.5e6 * NSYM / FS_BOOT                        # 2250 independent complex numbers in a symbol
CFO_HZ = tuple(500.0 * k for k in range(-6, 7))     # the template loses 0.2 dB half a step away
CFO_CELLS = 2 * 3000.0 * NSYM / FS_BOOT + 1         # independent frequencies in that span (one per 1 / 0.5 ms), rounded up below
BLOCK = 1 << 16
KEEP = 64                                            # places of a row whose symbols 1 to 3 are looked at
SHIFTS = 256
GHOST_DB = 12.0                                      # a strong bootstrap cut off by the end of the row, or taken at another time and frequency at once (a Zadoff-Chu
                                                     # sequence trades one for the other), looks like a weak one: this far below the row's strongest it is not listed ...
GHOST_TOP_DB = 6.0                                   # ... which counts as no more than this: above it half a sample of timing decides the figure


@lru_cache(maxsize=32)
def carriers(major: int = 0, minor: int = 0) -> np.ndarray:
    """(4, 2048) the four symbols' carriers before their shift, transform order."""
    t = tables()
    root, seed = t["zc_root"][str(major)], t["pn_seed"][str(major)][minor]
    n = np.arange(1499)
    zc = np.exp(-1j * np.pi * ((root * n * (n + 1)) % 2998) / 1499)
    pn = 1.0 - 2.0 * lfsr(seed, (0, 1, 14, 15, 16), 15, 4 * HALF).reshape(4, HALF)
    out = np.zeros((4, NFFT), dtype=np.complex128)
    for k in range(4):
        out[k, (n - HALF) % NFFT] = zc * np.concatenate([pn[k], [0.0], pn[k][::-1]])
    out.setflags(write=False)
    return out


def shift_of(bits: int) -> int:
    """The relative cyclic shift that signals 8 bits (first signalled bit highest): 4 + 8 Gray(bits, reversed order)."""
    m, p = 4, 0
    for i in range(8):                               # bit 10 - i of the shift: the parity of the first i + 1 signalled bits
        p ^= bits >> (7 - i) & 1
        m |= p << (10 - i)
    return m


@lru_cache(maxsize=1)
def bits_of() -> dict:
    return {shift_of(b): b for b in range(256)}


@lru_cache(maxsize=1)
def _moved():
    """Phase of the B part of symbols 1 to 3 (one carrier down) and of symbol 0 (one carrier up)."""
    n = np.arange(NB)
    return np.exp(2j * np.pi * (n + NC) / NFFT), np.exp(-2j * np.pi * (n - NC) / NFFT)


@lru_cache(maxsize=8)
def template(major: int = 0, minor: int = 0) -> np.ndarray:
    """(3072,) symbol 0 as sent, unit energy."""
    a = np.fft.ifft(carriers(major, minor)[0])
    s = np.concatenate([a[-NC:], a, a[-NB:] * _moved()[0]])
    return s / np.sqrt(np.sum(np.abs(s) ** 2))


# ============================================================================================ resampling by one transform
@lru_cache(maxsize=1)
def _smooth() -> np.ndarray:
    v = [1]
    for p in (2, 3, 5, 7, 11, 13):
        w = []
        for a in v:
            while a <= 1 << 25:
                w.append(a)
                a *= p
        v = w
    return np.unique(np.array(v, dtype=np.int64))


@lru_cache(maxsize=256)
def lengths(n: int, ratio: float) -> tuple[int, int]:
    """(transform length in, out) with out / in = ratio to better than a few 1e-6, in >= n, both products of small primes."""
    s = _smooth()
    a = s[(s >= n) & (s <= 1.2 * n + 256)]
    b = s[(s >= 0.98 * n * ratio) & (s <= 1.25 * n * ratio + 256)]
    j = np.clip(np.searchsorted(b, a * ratio), 1, len(b) - 1)
    j = np.where(np.abs(b[j - 1] - a * ratio) < np.abs(b[j] - a * ratio), j - 1, j)
    err = np.abs(b[j] / (a * ratio) - 1)
    ok = np.nonzero(err < 4e-6)[0]
    i = int(ok[0]) if len(ok) else int(np.argmin(err))
    if err[i] < 2e-5:
        return int(a[i]), int(b[j[i]])
    k = np.arange(n, n + 4000)                        # short pieces: any length whose image is nearly whole
    e = np.abs(k * ratio - np.round(k * ratio)) / (k * ratio)
    i = int(np.argmin(e))
    return int(k[i]), int(round(k[i] * ratio))


def whitened(x, fs: float, band_hz: float, fs_out: float, step_hz: float = 2e3, white: bool = True, background: bool = False):
    """(B, N) at fs -> (y (B, M), rate): the inner band_hz at close to fs_out, its spectrum flattened in steps of step_hz. `background`: also (B,), the part of the band's power that
    its median step would make of the whole band."""
    import scipy.fft as sf
    xp = xp_of(x)
    if xp is not np:
        import cupyx.scipy.fft as sf                 # noqa: F811
    n = x.shape[-1]
    ni, no = lengths(n + int(1e-4 * fs), fs_out / fs)
    X = sf.fft(x.astype(xp.complex64), ni, axis=-1)
    h = min(int(0.5 * band_hz / fs * ni), no // 2 - 1, ni // 2 - 1)
    S = xp.concatenate([X[:, -h:], X[:, : h + 1]], axis=1)
    del X
    if white:
        w = max(32, int(step_hz / fs * ni))
        m = S.shape[1] // w
        P = (xp.abs(S[:, : m * w]) ** 2).reshape(S.shape[0], m, w).mean(axis=2)
        part = xp.median(P, axis=1) / xp.maximum(P.mean(axis=1), 1e-30)
        P = xp.maximum(P, 1e-9 * P.max(axis=1, keepdims=True) + 1e-30)
        g = 1.0 / xp.sqrt(P)
        g = xp.concatenate([xp.repeat(g, w, axis=1), xp.repeat(g[:, -1:], S.shape[1] - m * w, axis=1)], axis=1)
        S = S * g.astype(xp.float32)
    Y = xp.zeros((S.shape[0], no), dtype=xp.complex64)
    Y[:, -h:] = S[:, :h]
    Y[:, : h + 1] = S[:, h:]
    y = sf.ifft(Y, axis=-1, overwrite_x=True)
    rate = fs * no / ni
    return (y[:, : int(n * no / ni)], rate, part) if background else (y[:, : int(n * no / ni)], rate)


# ============================================================================================ search
@dataclass
class Bootstrap:
    """One bootstrap of a row."""
    t: float                          # s from the row's start to its first sample
    cfo_hz: float
    e: tuple                          # (e0, e1, e2, e3), natural units
    shifts: tuple                     # relative shifts of symbols 1 to 3
    log10_p: float                    # chance of this sum at one place, frequency and set of shifts
    snr_db: float                     # power over the rest inside the bootstrap's band, from the four symbols
    fields: dict = field(default_factory=dict)


def fields_of(shifts) -> dict:
    b = [bits_of()[int(s)] for s in shifts]
    return {"wake_up": (b[0] >> 7) << 1 | b[1] >> 7, "min_time_to_next": b[0] >> 2 & 31, "system_bandwidth": b[0] & 3,
            "bsr_coefficient": b[1] & 127, "preamble_structure": b[2]}


def log10_tail(s: float) -> float:
    """log10 of P(sum of four unit exponentials > s)."""
    return (-s + math.log1p(s + s * s / 2 + s ** 3 / 6)) / math.log(10) if s > 0 else 0.0


def log10_hypotheses(n_samples: float) -> float:
    """Places (one per independent sample of the 4.5 MHz, at least one) x frequencies x shifts of a search over n_samples at 6.144 MSps."""
    return math.log10(max(1.0, n_samples * 4.5e6 / FS_BOOT) * math.ceil(CFO_CELLS) * 2 * float(SHIFTS) ** 3)


def _e(rho, xp):
    return -(DOF - 1) * xp.log1p(-xp.minimum(rho, 1 - 1e-6))


def _first(y, xp, sf):
    """e0 of symbol 0 at every sample: (value (B, L), index of the best frequency (B, L))."""
    B, n = y.shape
    L = n - NSYM + 1
    hop = BLOCK - NSYM + 1
    nb = -(-L // hop)
    pad = xp.concatenate([y, xp.zeros((B, nb * hop + NSYM - 1 - n), dtype=y.dtype)], axis=1) if nb * hop + NSYM - 1 > n else y
    s = template()
    t = np.arange(NSYM) / FS_BOOT
    bank = xp.asarray(np.conj(np.fft.fft(np.stack([s * np.exp(2j * np.pi * f * t) for f in CFO_HZ]), BLOCK, axis=1)).astype(np.complex64))
    pw = xp.cumsum(xp.abs(y).astype(xp.float64) ** 2, axis=1)
    pw = xp.concatenate([xp.zeros((B, 1)), pw], axis=1)
    pw = (pw[:, NSYM:] - pw[:, :-NSYM]).astype(xp.float32)
    pw = xp.maximum(pw, 1e-6 * pw.max(axis=1, keepdims=True) + 1e-30)
    best = xp.zeros((B, nb * hop), dtype=xp.float32)
    arg = xp.zeros((B, nb * hop), dtype=xp.int8)
    idx = xp.arange(BLOCK)
    step = 64 if xp is not np else 8
    for b in range(B):
        for i in range(0, nb, step):
            m = min(step, nb - i)
            Z = sf.fft(pad[b][(xp.arange(i, i + m) * hop)[:, None] + idx[None, :]], axis=1)
            for k in range(len(CFO_HZ)):
                c = xp.abs(sf.ifft(Z * bank[k], axis=1)[:, :hop]).reshape(-1) ** 2
                a = slice(i * hop, (i + m) * hop)
                up = c > best[b, a]
                best[b, a] = xp.where(up, c, best[b, a])
                arg[b, a] = xp.where(up, xp.int8(k), arg[b, a])
    return _e(best[:, :L] / pw, xp), arg[:, :L]


def _rest(y, row, at, cfo, xp, sf):
    """Symbols 0 to 3 at (K,) places: e (K, 4), relative shifts (K, 3), complex amplitudes (K, 4)."""
    K = len(row)
    n = y.shape[1]
    ix = at[:, None] + xp.arange(4 * NSYM)[None, :]
    z = xp.where(ix < n, y[row[:, None], xp.minimum(ix, n - 1)], 0).astype(xp.complex64)
    z = z * xp.exp(-2j * np.pi * cfo[:, None] * xp.arange(4 * NSYM)[None, :] / FS_BOOT).astype(xp.complex64)
    z = z.reshape(K, 4, NSYM)
    up, down = (xp.asarray(np.conj(v).astype(np.complex64)) for v in _moved())
    A = xp.concatenate([z[:, :1, NC: NC + NFFT], z[:, 1:, NC + NB:]], axis=1)
    A = A.copy()                                                     # the repeated parts added where they were taken from
    A[:, 0, -NC:] += z[:, 0, :NC]
    A[:, 0, -NB:] += z[:, 0, NC + NFFT:] * up
    A[:, 1:, -NC:] += z[:, 1:, NB: NB + NC]
    A[:, 1:, NFFT - NC: NFFT - NC + NB] += z[:, 1:, :NB] * down
    F = xp.asarray(np.conj(carriers()).astype(np.complex64))
    c = sf.ifft(sf.fft(A, axis=2) * F[None], axis=2) * NFFT          # <x, symbol shifted by the lag>, symbol = ifft x 2048
    es = 1498.0 * NFFT * NSYM / NFFT                                   # energy of a symbol with its repeats, that scaling
    ex = xp.maximum((xp.abs(z) ** 2).sum(axis=2), 1e-30)
    e = xp.zeros((K, 4), dtype=xp.float32)
    rel = xp.zeros((K, 3), dtype=xp.int64)
    amp = xp.zeros((K, 4), dtype=xp.complex64)
    amp[:, 0] = c[:, 0, 0]
    e[:, 0] = _e(xp.abs(c[:, 0, 0]) ** 2 / (es * ex[:, 0]), xp)
    lag = xp.zeros(K, dtype=xp.int64)
    allowed = 4 + 8 * xp.arange(SHIFTS)
    r = xp.arange(K)
    for k in range(1, 4):
        pos = (lag[:, None] - allowed[None, :]) % NFFT
        v = xp.take_along_axis(c[:, k], pos, axis=1)
        j = xp.argmax(xp.abs(v), axis=1)
        rel[:, k - 1] = allowed[j]
        lag = pos[r, j]
        amp[:, k] = v[r, j]
        e[:, k] = _e(xp.abs(v[r, j]) ** 2 / (es * ex[:, k]), xp)
    return e, rel, amp


def search(x, fs: float, keep: int = KEEP) -> list[dict]:
    """Every row of (B, N): {"found": [Bootstrap, ...] by time, "best": the strongest candidate or None, "log10_hyp", "n"}.
    `found` holds the bootstraps whose own bound over the whole search is below 10^-4, and those with the fields of the best of them whose
    sum would be a one in 10^4 chance anywhere in the row with these fields given."""
    import scipy.fft as sf
    xp = xp_of(x)
    if xp is not np:
        import cupyx.scipy.fft as sf                                   # noqa: F811
    y, rate = whitened(x, fs, BAND_HZ, FS_BOOT)
    B, n = y.shape
    if n < 4 * NSYM:
        return [{"found": [], "best": None, "log10_hyp": log10_hypotheses(1), "n": n} for _ in range(B)]
    e0, arg = _first(y, xp, sf)
    e0 = e0[:, : n - 4 * NSYM + 1]                                      # whole bootstraps only
    w = 256
    m = -(-e0.shape[1] // w)
    q = xp.concatenate([e0, xp.zeros((B, m * w - e0.shape[1]), dtype=e0.dtype)], axis=1).reshape(B, m, w)
    top = q.max(axis=2)
    pos = q.argmax(axis=2) + w * xp.arange(m)[None, :]
    z = xp.zeros((B, 1), dtype=top.dtype)
    peak = (top >= xp.concatenate([z, top[:, :-1]], axis=1)) & (top > xp.concatenate([top[:, 1:], z], axis=1))
    k = min(keep, m)
    o = xp.argsort(xp.where(peak, top, 0), axis=1)[:, ::-1][:, :k]
    at = xp.take_along_axis(pos, o, axis=1).reshape(-1)
    row = xp.repeat(xp.arange(B), k)
    cf = xp.asarray(np.array(CFO_HZ))[xp.take_along_axis(arg, at.reshape(B, k), axis=1).reshape(-1)]
    e, rel, amp = _rest(y, row, at, cf, xp, sf)
    turn = (amp[:, 1:] * xp.conj(amp[:, :-1]) * xp.asarray(np.array([1, 1, -1]))[None, :]).sum(axis=1)       # the last symbol is inverted
    fine = xp.angle(turn) / (2 * np.pi * NSYM / FS_BOOT)
    h = to_host(xp.concatenate([at[:, None], (cf + fine)[:, None], e.astype(xp.float64), rel], axis=1).astype(xp.float64)).reshape(B, k, 9)
    H = log10_hypotheses(n)
    out = []
    for b in range(B):
        c = []
        for v in h[b]:
            s = float(v[2:6].sum())
            rho = 1 - math.exp(-s / 4 / (DOF - 1))
            rho = max(rho - 1 / DOF, 1e-6)
            c.append(Bootstrap(float(v[0] / rate), float(v[1]), tuple(round(float(u), 2) for u in v[2:6]), tuple(int(u) for u in v[6:9]),
                               log10_tail(s), 10 * math.log10(rho / (1 - rho))))
        c.sort(key=lambda u: u.log10_p)
        best = c[0] if c else None
        found = [u for u in c if u.log10_p + H < -4]
        if found:
            G = H - 3 * math.log10(SHIFTS)                              # the fields given: no shifts to choose
            found += [u for u in c if u not in found and u.shifts[1:] == best.shifts[1:] and u.log10_p + G < -4]
        found = [u for u in found if u.snr_db > min(max(v.snr_db for v in found), GHOST_TOP_DB) - GHOST_DB]
        for u in found + ([best] if best is not None else []):
            u.fields = fields_of(u.shifts)
        out.append({"found": sorted(_apart(found), key=lambda u: u.t), "best": best, "log10_hyp": H, "n": n})
    return out


def _apart(found: list) -> list:
    """The strongest of any that overlap (echoes, the next sample block)."""
    out = []
    for u in sorted(found, key=lambda u: u.log10_p):
        if all(abs(u.t - v.t) > LENGTH_S for v in out):
            out.append(u)
    return out


def period_of(found: list) -> dict | None:
    """The frame spacing of a row's bootstraps: the least whole-number grid all of them stand on, from the shortest gap."""
    t = np.array([u.t for u in found])
    if len(t) < 2:
        return None
    d = np.diff(t)
    T = float(d.min())
    k = np.round((t - t[0]) / T)
    if np.any(np.abs(t - t[0] - k * T) > 20e-6 + 5e-6 * k):
        return {"period_s": T, "on_grid": False, "index": k.astype(int).tolist()}
    if k[-1] > 0:
        T = float(np.polyfit(k, t, 1)[0])
    return {"period_s": T, "on_grid": True, "index": k.astype(int).tolist()}
