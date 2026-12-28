"""Carriers of the VHF navigation aids (VOR, ILS localizer: 108 to 117.95 MHz) and the tones on them, for many rows at once on NumPy or CuPy.

    c = carriers(X, fs, ...)           # X (B, N): the strongest lines of every row, brought to 0 Hz and divided by their own carrier: z = 1 + modulation
    vor_subcarrier(c)                  # the 9960 Hz subcarrier against its own frequency modulation (30 Hz, deviation ratio 16), block by block
    localizer_tones(c)                 # the 90 and 150 Hz tones against everything else below 250 Hz, block by block
    morse_ident(c, r)                  # the 1020 Hz identification, where the row is long enough to hold it whole

`nacw.core.dsp.am` divides by a carrier read over +-75 Hz, which would hold the 30 Hz modulation these aids live on. Here the carrier is what lies within
8 to 20 Hz of the line (the mean of a row shorter than 0.15 s): the stations hold 0.002 % (14 CFR 171.7, 171.47) and stay on.

Both tests are the same one. In a block a template family is laid over the modulation; r is the share of the block's energy that its best member explains. For white
noise in place of the modulation the direction of the block's sample vector is uniform on the sphere, so that P(r > x) of one template is exact:

    one complex template in D complex dimensions      (1 - x)^(D - 1)
    four real ones (two tones) in D real dimensions   (1 - x)^b (1 + b x), b = (D - 4) / 2

and every template, frequency, block and line that was evaluated is counted by the caller. Everything a row gives comes from its own samples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

CARRIER_HZ = (8.0, 20.0)          # the carrier: what lies this close to the line (taper)
TRACK_MIN_S = 0.15                # a shorter row has one carrier phase and level
F_SUB, F_NAV, RATIO = 9960.0, 30.0, 16.0
RATIOS = (15.3, 16.0, 16.7)       # deviation ratios laid over a block: 15 to 17 lose less than 3 % between them
PHASES = 96                       # of the 30 Hz modulation
SUB_HALF_HZ = (750.0, 900.0)      # the band about 9960 Hz: 480 Hz of deviation, 30 Hz of its rate, 100 Hz of the subcarrier's own tolerance
SUB_REACH_HZ = 110.0
SUB_BLOCK_S = 1.0 / F_NAV
TONES = (90.0, 150.0)
LOW_HZ = 250.0
LOC_BLOCK_S = 0.2                 # six periods of 30 Hz: 60, 90, 120, 150 and 180 Hz are orthogonal over it
SCALES = tuple(1.0 + 0.005 * k for k in range(-5, 6))      # both tones +- 2.5 % (Annex 10 Vol I 3.1.3.5.3 a), locked to each other (3.1.3.5.3.3)
COMB = tuple(range(2, 9))         # the multiples of 30 Hz from 60 to 240: what repeats every 1/30 s has nothing else below 250 Hz (30 Hz itself is taken out)
SLOW_HZ = tuple(5.0 * k for k in range(1, 9))              # 5 to 40 Hz: fading and a VOR's own 30 Hz, taken out before the test
F_IDENT = 1020.0


@dataclass
class Carriers:
    """R = rows x lines carriers of a call."""
    row: np.ndarray               # (R,) row of X
    f0: np.ndarray                # (R,) Hz from the cut's centre
    line_db: np.ndarray           # (R,) line over the noise around it
    Z: object                     # (R, Nf) spectrum of z = 1 + modulation (device), zero-padded
    n: int                        # samples of the row
    fs: float

    @property
    def seconds(self) -> float:
        return self.n / self.fs


def carriers(X, fs: float, reach_hz: float, n_lines: int = 2, sep_hz: float = 3.6e3, min_db: float = 10.0, max_s: float | None = None) -> Carriers:
    """The `n_lines` strongest lines within reach_hz of every row's centre (sep_hz apart), each mixed to 0 Hz and divided by its own carrier."""
    xp = xp_of(X)
    if max_s is not None and X.shape[1] > max_s * fs:
        X = X[:, : int(max_s * fs)]
    B, N = X.shape
    Fm = fft_of(X)
    Nf = fft_len(2 * N)
    df = fs / Nf
    k = np.arange(-int(reach_hz / df), int(reach_hz / df) + 1)
    w = xp.asarray(np.hanning(N).astype(np.float32))
    P = xp.abs(Fm.fft(X * w, Nf, axis=1)) ** 2
    med = to_host(xp.median(P[:, xp.asarray(np.arange(-int(0.4 * Nf), int(0.4 * Nf)) % Nf)], axis=1)).astype(np.float64) / math.log(2.0)
    P = to_host(P[:, xp.asarray(k % Nf)]).astype(np.float64)
    row, f0, db = [], [], []
    for b in range(B):
        q = P[b].copy()
        for _ in range(n_lines):
            i = int(q.argmax())
            if med[b] <= 0 or q[i] <= med[b] * 10 ** (min_db / 10):
                break
            d = 0.0
            if 0 < i < len(k) - 1:
                a, m, c = np.log(np.maximum(P[b, i - 1: i + 2], 1e-30))
                d = 0.5 * (a - c) / min(a - 2 * m + c, -1e-12)
            row.append(b), f0.append((k[i] + min(max(d, -0.5), 0.5)) * df), db.append(10 * math.log10(q[i] / med[b]))
            q[np.abs(k - k[i]) * df < sep_hz] = 0.0
    row, f0, db = np.array(row, dtype=np.int64), np.array(f0, dtype=float), np.array(db, dtype=float)
    if not len(row):
        return Carriers(row, f0, db, xp.zeros((0, Nf), dtype=xp.complex64), N, fs)
    n = xp.arange(N)
    y = X[xp.asarray(row)] * xp.exp(-2j * np.pi * xp.asarray(f0 / fs)[:, None] * n[None, :])
    h = N // 2
    a, b = y[:, :h].mean(axis=1), y[:, N - h:].mean(axis=1)            # what is left of the offset: the phase of one half against the other
    df0 = to_host(xp.angle(b * xp.conj(a))).astype(np.float64) / (2 * np.pi * (N - h) / fs)
    y = y * xp.exp(-2j * np.pi * xp.asarray(df0 / fs)[:, None] * n[None, :])
    m = y.mean(axis=1, keepdims=True)
    if N >= TRACK_MIN_S * fs:                                           # the slow part of the row, less its mean (which has no edge to ring at)
        f = xp.abs(xp.asarray(np.fft.fftfreq(Nf, 1.0 / fs)))
        g = xp.clip((CARRIER_HZ[1] - f) / (CARRIER_HZ[1] - CARRIER_HZ[0]), 0, 1)
        m = m + Fm.ifft(Fm.fft(y - m, Nf, axis=1) * g, axis=1)[:, :N]
    p = xp.abs(m) ** 2
    z = y * xp.conj(m) / xp.maximum(p, 0.05 * p.mean(axis=1, keepdims=True) + 1e-30)
    return Carriers(row, f0 + df0, db, Fm.fft((z - 1.0).astype(xp.complex64), Nf, axis=1), N, fs)


def _band(c: Carriers, f_c: float, half: tuple):
    """(in-phase, quadrature part of the modulation about f_c as complex envelopes (R, M), their rate): the upper side band and the mirrored lower one, half their sum and
    half their difference."""
    xp = xp_of(c.Z)
    Nf = c.Z.shape[1]
    df = c.fs / Nf
    M = fft_len(int(math.ceil(2 * half[1] / df)))
    kc = int(round(f_c / df))
    kk = np.arange(M) - M // 2
    g = xp.asarray(np.clip((half[1] - np.abs(kk) * df) / max(half[1] - half[0], 1e-9), 0, 1).astype(np.float32))
    up, lo = c.Z[:, xp.asarray((kc + kk) % Nf)], xp.conj(c.Z[:, xp.asarray(-(kc + kk) % Nf)])
    Fm, r = fft_of(c.Z), M * df
    back = lambda S: Fm.ifft(xp.fft.ifftshift(S * g, axes=1), axis=1)[:, : int(c.n / Nf * M)] * (M / Nf)            # noqa: E731
    return back(0.5 * (up + lo)), back(0.5 * (up - lo)), r, kc * df


@dataclass
class Subcarrier:
    """Per carrier and block (R, K) unless said otherwise."""
    r: np.ndarray                 # share of the in-phase energy about 9960 Hz the best template holds
    log10_p: np.ndarray           # of one template in noise
    f_sub: np.ndarray             # Hz
    ratio: np.ndarray             # deviation ratio of the best template
    phase: np.ndarray             # of the 30 Hz modulation at the start of the row, turns
    depth: np.ndarray             # modulation of the carrier by the subcarrier (in phase)
    mirror_db: np.ndarray         # the template's power in phase over that in quadrature
    tried: int                    # templates x frequencies evaluated per block
    block_s: float
    pooled: dict | None = None    # all blocks together (K >= POOL_MIN), arrays (R,): see _pool


POOL_MIN = 4
NAV_RATES = tuple(5e-4 * k for k in range(-20, 21))      # the 30 Hz of a station within 1 %: over a second this decides which phase each block has
REPEAT_LAGS = 10


def _pool(a2, en, s, q, W, D: float, block_s: float, fd: float, f_c: float, nf: int, j) -> dict:
    """The blocks taken together. In white noise -(D - 1) ln(1 - r) of one template is exponential with mean 1 and the blocks are independent, so their sum over K blocks is a gamma variable,
    exactly. One hypothesis is one template, one frequency and one rate of the 30 Hz for all blocks (the phase of block k follows from the first's). Blocks that repeat each other are not independent:
    `repeat` is the largest correlation, over lags of 1 to REPEAT_LAGS blocks (half of them at most), of what the template leaves (0.02 to 0.1 for noise)."""
    xp = xp_of(a2)
    R, K, n = s.shape
    J = len(j)
    L = -(D - 1) * xp.log1p(-xp.minimum(a2.reshape(R * K, -1) / xp.maximum(n * en[:, None], 1e-30), 1 - 1e-9)).reshape(R, K, len(RATIOS), PHASES, J)
    top, arg, at = np.full(R, -1.0), np.zeros(R, np.int64), np.zeros(R, np.int64)
    turns = np.array([[int(round((F_NAV * (1 + e) * k * block_s % 1.0) * PHASES)) % PHASES for k in range(K)] for e in NAV_RATES])
    for i, sh in enumerate(turns):
        T = xp.zeros((R, len(RATIOS), PHASES, J), dtype=L.dtype)
        for k in range(K):
            T += xp.roll(L[:, k], -int(sh[k]), axis=2)
        T = T.reshape(R, -1)
        b = T.argmax(axis=1)
        v, b = to_host(T[xp.arange(R), b]).astype(np.float64), to_host(b).astype(np.int64)
        better = v > top
        top, arg, at = np.where(better, v, top), np.where(better, b, arg), np.where(better, i, at)
    u, p0, jj = np.unravel_index(arg, (len(RATIOS), PHASES, J))
    ph = (p0[:, None] + turns[at]) % PHASES                                                          # (R, K) phase of each block
    w = W[:, xp.asarray(((u[:, None] * PHASES + ph) * J + jj[:, None]).reshape(-1))].T.reshape(R, K, n).astype(xp.complex128)
    a_i, a_q = (s * w).sum(axis=2), (q * w).sum(axis=2)
    rest = s - (a_i / n)[:, :, None] * xp.conj(w)
    e0 = xp.maximum((xp.abs(rest) ** 2).sum(axis=(1, 2)) / K, 1e-30)
    rep = [xp.abs((rest[:, g:] * xp.conj(rest[:, :-g])).sum(axis=2).mean(axis=1)) / e0 for g in range(1, min(REPEAT_LAGS, K // 2) + 1)]
    parts = -(D - 1) * xp.log1p(-xp.minimum(xp.abs(a_i) ** 2 / xp.maximum(n * en.reshape(R, K), 1e-30), 1 - 1e-9))
    parts, a_i, a_q = (to_host(v) for v in (parts, a_i, a_q))
    pi, pq = (np.abs(a_i) ** 2).sum(axis=1), (np.abs(a_q) ** 2).sum(axis=1)
    h = K // 2
    return {"sum": parts.sum(axis=1), "blocks": K, "f_sub": f_c + np.asarray(j)[jj] * fd / nf, "ratio": np.array(RATIOS)[u], "rate_hz": F_NAV * (1 + np.array(NAV_RATES)[at]), "depth": 2 * np.sqrt(pi / K) / n,
            "mirror_db": 10 * np.log10(np.maximum(pi, 1e-30) / np.maximum(pq, 1e-30)), "half": np.minimum(parts[:, :h].sum(axis=1), parts[:, K - h:].sum(axis=1)) / np.maximum(parts.sum(axis=1), 1e-30),
            "repeat": to_host(xp.stack(rep).max(axis=0)).astype(np.float64), "tried": L[0, 0].size * len(NAV_RATES)}


def vor_subcarrier(c: Carriers) -> Subcarrier:
    """Every block of 1/30 s (the whole of a shorter row) against exp(j R sin(2 pi 30 t + phase)) at 9960 Hz +- 110 Hz."""
    xp = xp_of(c.Z)
    s, q, fd, f_c = _band(c, F_SUB, SUB_HALF_HZ)
    n = min(int(round(SUB_BLOCK_S * fd)), s.shape[1])
    K = max(1, s.shape[1] // n)
    R = s.shape[0]
    s, q = s[:, : K * n].reshape(R, K, n), q[:, : K * n].reshape(R, K, n)
    D = max(2.0, 2 * SUB_HALF_HZ[0] * n / fd)
    t = np.arange(n) / fd
    ph = np.arange(PHASES) / PHASES
    T = np.exp(-1j * np.array(RATIOS)[:, None, None] * np.sin(2 * np.pi * (F_NAV * t[None, None, :] + ph[None, :, None]))).reshape(-1, n).astype(np.complex64)
    nf = 2 * fft_len(n)
    j = np.arange(-int(SUB_REACH_HZ * nf / fd), int(SUB_REACH_HZ * nf / fd) + 1)
    E = xp.asarray(np.exp(-2j * np.pi * np.outer(np.arange(n), j) / nf).astype(np.complex64))      # few frequencies: a product is no dearer than a transform
    Tx, jx = xp.asarray(T), len(j)
    W = (Tx[:, :, None] * E[None, :, :]).transpose(1, 0, 2).reshape(n, -1)                         # (n, templates x frequencies)
    A = s.reshape(R * K, n) @ W
    a2 = xp.abs(A) ** 2
    best = a2.argmax(axis=1)
    w = W[:, best].T.astype(xp.complex128)                             # the choice is made in single precision, its figures in double: a row in a batch gives what it gives alone
    pk = xp.abs((s.reshape(R * K, n) * w).sum(axis=1)) ** 2
    en = (xp.abs(s.astype(xp.complex128)) ** 2).sum(axis=2).reshape(-1)
    pooled = _pool(a2, en, s, q, W, D, n / fd, fd, f_c, nf, j) if K >= POOL_MIN else None
    aq = xp.abs((q.reshape(R * K, n) * w).sum(axis=1)) ** 2
    pk, en, aq, best = (to_host(v).astype(np.float64) for v in (pk, en, aq, best))
    best = best.astype(np.int64)
    r = np.clip(pk / np.maximum(n * en, 1e-30), 0, 1 - 1e-9)
    tpl, jj = best // jx, best % jx
    k = np.tile(np.arange(K), R)
    turn = (ph[tpl % PHASES] - F_NAV * k * n / fd) % 1.0
    sh = lambda v: np.asarray(v).reshape(R, K)                                                     # noqa: E731
    return Subcarrier(sh(r), sh((D - 1) * np.log10(1 - r)), sh(f_c + j[jj] * fd / nf), sh(np.array(RATIOS)[tpl // PHASES]), sh(turn), sh(2 * np.sqrt(pk) / n),
                      sh(10 * np.log10(np.maximum(pk, 1e-30) / np.maximum(aq, 1e-30))), W.shape[1], n / fd, pooled)


def tone_depth(c: Carriers, f: float) -> np.ndarray:
    """(R,) depth of the in-phase modulation at f over the whole row."""
    xp = xp_of(c.Z)
    z = fft_of(c.Z).ifft(c.Z, axis=1)[:, : c.n].real
    e = xp.exp(-2j * np.pi * f / c.fs * xp.arange(c.n))
    return 2 * to_host(xp.abs((z * e[None, :]).mean(axis=1))).astype(np.float64)


@dataclass
class Tones:
    """Per carrier and block (R, K)."""
    r: np.ndarray                 # share of the in-phase energy below 250 Hz (less the slow part) in the two tones
    log10_p: np.ndarray           # of one pair in noise, or in noise that repeats every 1/30 s: the larger
    comb: np.ndarray              # share of the pair in all energy on the multiples of 30 Hz, in phase and in quadrature
    scale: np.ndarray             # both tones over 90 and 150 Hz
    d90: np.ndarray               # depths
    d150: np.ndarray
    other: np.ndarray             # the deepest other line (45 to 245 Hz, 10 Hz or more away from both)
    mirror_db: np.ndarray         # the tones' power in phase over that in quadrature
    tried: int
    block_s: float


def localizer_tones(c: Carriers) -> Tones:
    """Every block of 0.2 s (the whole of a shorter row): the least-squares pair at 90 and 150 Hz, both scaled by -2.5 to +2.5 %.

    White noise is not the only alternative: noise that repeats every 1/30 s has seven lines below 250 Hz, two of which are the pair's. There the pair is four of 28 real dimensions (seven lines, two phases, in phase
    and in quadrature), so its share of the energy on those lines exceeds x with probability (1 - x)^12 (1 + 12 x), exactly. The larger of the two probabilities is returned."""
    xp = xp_of(c.Z)
    Nf = c.Z.shape[1]
    df = c.fs / Nf
    M = fft_len(int(math.ceil(2 * LOW_HZ / df)))
    kk = np.arange(M) - M // 2
    y = fft_of(c.Z).ifft(xp.fft.ifftshift(c.Z[:, xp.asarray(kk % Nf)], axes=1), axis=1)[:, : int(c.n / Nf * M)] * (M / Nf)
    fd = M * df
    n = min(int(round(LOC_BLOCK_S * fd)), y.shape[1])
    K, R = max(1, y.shape[1] // n), y.shape[0]
    y = y[:, : K * n].reshape(R * K, n)
    t = np.arange(n) / fd
    cs = lambda fr: np.concatenate([[np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)] for f in fr]) if len(fr) else np.zeros((0, n))            # noqa: E731
    Q0 = np.linalg.qr(np.concatenate([np.ones((1, n)), cs(SLOW_HZ)]).T)[0]
    keep = np.eye(n) - Q0 @ Q0.T
    x = xp.concatenate([y.real, y.imag]).astype(xp.float64) @ xp.asarray(keep)                                                                       # in phase, then in quadrature
    en = (x[: R * K] ** 2).sum(axis=1)
    fits = []
    for a in SCALES:
        G = keep @ cs([a * f for f in TONES]).T
        fits.append((np.linalg.qr(G)[0], np.linalg.pinv(G), np.linalg.qr(keep @ cs([a * F_NAV * k for k in COMB]).T)[0]))
    ex = xp.stack([((x @ xp.asarray(q)) ** 2).sum(axis=1) for q, _, _ in fits])                                                                         # (scales, 2 R K)
    b = to_host(ex[:, : R * K].argmax(axis=0)).astype(np.int64)
    e_i, e_q, en = to_host(ex).astype(np.float64)[b, np.arange(R * K)], to_host(ex).astype(np.float64)[b, R * K + np.arange(R * K)], to_host(en).astype(np.float64)
    r = np.clip(e_i / np.maximum(en, 1e-30), 0, 1 - 1e-12)
    on = to_host(xp.stack([((x @ xp.asarray(q)) ** 2).sum(axis=1) for _, _, q in fits])).astype(np.float64)
    on = on[b, np.arange(R * K)] + on[b, R * K + np.arange(R * K)]
    rc, hc = np.clip(e_i / np.maximum(on, 1e-30), 0, 1 - 1e-12), 0.5 * (4 * len(COMB) - 4)
    xh = to_host(x[: R * K]).astype(np.float64)
    co = np.stack([fits[b[i]][1] @ xh[i] for i in range(R * K)]) if R * K else np.zeros((0, 4))
    rest = xh - np.stack([(keep @ cs([SCALES[b[i]] * f for f in TONES]).T) @ co[i] for i in range(R * K)]) if R * K else xh
    fo = np.array([f for f in np.arange(45.0, 246.0, 5.0) if min(abs(f - g) for g in TONES) >= 10.0])
    other = 2 * np.abs(rest @ np.exp(-2j * np.pi * np.outer(t, fo))).max(axis=1) / n if R * K else np.zeros(0)
    D = n - Q0.shape[1]
    h = 0.5 * (D - 4)
    sh = lambda v: np.asarray(v).reshape(R, K)                                                                                                       # noqa: E731
    return Tones(sh(r), sh(np.maximum(h * np.log10(1 - r) + np.log10(1 + h * r), hc * np.log10(1 - rc) + np.log10(1 + hc * rc))), sh(rc), sh(np.array(SCALES)[b]), sh(np.hypot(co[:, 0], co[:, 1])), sh(np.hypot(co[:, 2], co[:, 3])),
                 sh(other), sh(10 * np.log10(np.maximum(e_i, 1e-30) / np.maximum(e_q, 1e-30))), len(SCALES), n / fd)


def aid_on(X, fs: float, reach_hz: float = 9e3) -> list:
    """"VOR", "localizer" or "" for every row of X: whose navigation tones stand on a carrier of the row in its middle block. For a waveform that shares the carrier (speech on an aid is speech all the
    same); the aids' own verifiers bound what they claim. In noise the middle block's share is 0.15 to 0.2 for a VOR's templates and 0.05 for a localizer's pair."""
    c = carriers(X, fs, reach_hz, max_s=1.0)
    out = [""] * X.shape[0]
    if not len(c.row):
        return out
    if c.seconds >= LOC_BLOCK_S:
        t = localizer_tones(c)
        weak = np.minimum(t.d90, t.d150)
        for i in np.flatnonzero((np.median(t.r, axis=1) >= 0.6) & (np.median(weak, axis=1) >= np.maximum(0.05, np.median(t.other, axis=1))) & (np.median(t.mirror_db, axis=1) >= 6.0)):
            out[int(c.row[i])] = "localizer"
    if fs >= 2 * (F_SUB + SUB_HALF_HZ[1]):
        s = vor_subcarrier(c)
        for i in np.flatnonzero((np.median(s.r, axis=1) >= 0.3) & (np.median(s.mirror_db, axis=1) >= 3.0)):
            out[int(c.row[i])] = "VOR"
    return out


# ------------------------------------------------------------------------------------------------ the identification
MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N",
         "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z"}
IDENT_RATE = 250.0                # samples a second of the tone's envelope
UNIT_S = np.arange(0.08, 0.2, 0.0025)
IDENT_CONTRAST_DB = 8.0


def morse_ident(c: Carriers, r: int) -> tuple[list, float]:
    """(groups of letters keyed on the 1020 Hz tone of carrier r and heard whole, between two silences; seconds of the tone's envelope read). Host arithmetic on 250
    samples a second. A group with a mark or a space that is no dot, dash or gap, or with a letter Morse does not have, is left out."""
    s, _, fd, _ = _band(Carriers(c.row[r: r + 1], c.f0[r: r + 1], c.line_db[r: r + 1], c.Z[r: r + 1], c.n, c.fs), F_IDENT, (60.0, 80.0))
    s = to_host(s)[0]
    S = np.abs(np.fft.fft(s * np.hanning(len(s)))) ** 2                # the tone is 1020 Hz +- 50 (3.1.3.9.2)
    f = np.fft.fftfreq(len(s), 1 / fd)
    s = s * np.exp(-2j * np.pi * f[int(np.where(np.abs(f) <= 55, S, 0).argmax())] * np.arange(len(s)) / fd)
    m = int(round(0.06 * fd)) | 1
    e = np.abs(np.convolve(s, np.ones(m) / m, mode="same"))
    t = np.arange(0, len(e) / fd, 1 / IDENT_RATE)
    e = np.interp(t, np.arange(len(e)) / fd, e)
    hi, lo = np.percentile(e, 95), np.percentile(e, 10)
    if hi <= 0 or 20 * math.log10(hi / max(lo, 1e-9)) < IDENT_CONTRAST_DB:
        return [], len(t) / IDENT_RATE
    on = e > 0.5 * hi
    ed = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    if len(ed) < 4:
        return [], len(t) / IDENT_RATE
    runs = [(bool(on[a]), (b - a) / IDENT_RATE) for a, b in zip(ed[:-1], ed[1:])]                                   # whole runs only: what the window cuts is not one
    marks, gaps = np.array([d for q, d in runs if q]), np.array([d for q, d in runs if not q])

    def misfit(u):
        g = gaps[gaps < 5 * u] / u
        a = np.minimum(np.abs(marks / u - 1), np.abs(marks / u - 3))
        return float(np.mean(np.concatenate([a, np.minimum(np.abs(g - 1), np.abs(g - 3))]) ** 2)) + 0.02 * u        # (ties: the shorter unit)
    u = float(min(UNIT_S, key=misfit))
    groups, word, code, whole, clean = [], "", "", not on[0] and ed[0] / IDENT_RATE >= 5 * u, True

    def close():
        if whole and clean and word and code:
            w = word + MORSE.get(code, "?")
            if 2 <= len(w) <= 4 and "?" not in w:
                groups.append(w)
    for q, d in runs:
        d /= u
        if q:
            clean &= min(abs(d - 1), abs(d - 3)) <= 0.45
            code += "." if d < 2 else "-"
        elif d >= 5:
            close()
            word, code, whole, clean = "", "", True, True
        elif d >= 2:
            word, code = word + MORSE.get(code, "?"), ""
    if not on[-1] and (len(on) - ed[-1]) / IDENT_RATE >= 5 * u:                                                     # the last mark ended inside: a silence follows it
        close()
    return groups, len(t) / IDENT_RATE


__all__ = ["Carriers", "Subcarrier", "Tones", "aid_on", "carriers", "localizer_tones", "morse_ident", "tone_depth", "vor_subcarrier"]
