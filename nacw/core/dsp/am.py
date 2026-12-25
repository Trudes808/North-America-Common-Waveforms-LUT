"""Double-sideband AM with full carrier (A3E, A2D): the carrier line of a channel, its keyed stretches, and what modulates it, for many rows
at once on NumPy or CuPy (air-band voice and ACARS).

    a = am_rows(X, fs, ...)            # X (B, N): the strongest lines of every row, each brought to 0 Hz and divided by its own carrier
    s = sidebands(a)                   # per keyed stretch: the in-phase and the quadrature spectrum of the modulation

The sidebands of an amplitude-modulated carrier mirror each other: after division by the carrier the modulation is real. Whatever is not
amplitude modulation of that carrier is not: noise, and other lines beside a line, fall in phase and in quadrature with equal probability at
every audio frequency; phase or frequency modulation of small index falls in quadrature.

Everything a row gives comes from its own samples: transforms have the length of the rows, which the caller groups by length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

LINE_FRAME_S = 0.04               # frames of the line search: 25 Hz apart
TRACK_HZ = (75.0, 125.0)          # the carrier: what lies this close to the line (taper)
TRACK_RATE = 200.0                # samples a second of the carrier's level on the host


@dataclass
class AmRows:
    """R = rows x lines carriers of a call."""
    row: np.ndarray               # (R,) row of X
    f0: np.ndarray                # (R,) Hz from the cut's centre
    line_db: np.ndarray           # (R,) line over the noise in 25 Hz
    z: object                     # (R, M) y / carrier: 1 + modulation (device)
    fa: float
    stretches: list               # per carrier [(t0, t1), ...] s, keyed
    level: np.ndarray             # (R,) carrier power (90th percentile)
    noise: np.ndarray             # (R,) noise power per Hz
    track: np.ndarray             # (R, T) its power at track_rate
    track_rate: float


def _frames(x, L: int, H: int):
    n = (x.shape[-1] - L) // H + 1
    xp = xp_of(x)
    return x[..., (H * xp.arange(n))[:, None] + xp.arange(L)[None, :]]


def am_rows(X, fs: float, reach_hz: float = 9e3, half_hz: float = 6e3, n_lines: int = 2, sep_hz: float = 3.6e3, min_s: float = 0.3,
            gap_s: float = 0.03, min_db: float = 9.0, trim: bool = True) -> AmRows:
    """The `n_lines` strongest lines within reach_hz of every row's centre (at least sep_hz apart), each mixed to 0 Hz, cut to +- half_hz and
    divided by its own carrier; the stretches of at least min_s for which the carrier stands (`trim`: without the ends, where the carrier filter still rises)."""
    xp = xp_of(X)
    B, N = X.shape
    Fm = fft_of(X)
    L = int(round(LINE_FRAME_S * fs))
    w = xp.asarray(np.hanning(L).astype(np.float32))
    P = xp.zeros((B, L), dtype=xp.float32)
    fr = _frames(X, L, L // 2)
    P = (xp.abs(Fm.fft(fr * w, axis=-1)) ** 2).mean(axis=1)
    P = to_host(xp.fft.fftshift(P, axes=1)).astype(np.float64)
    f = (np.arange(L) - L // 2) * fs / L
    med = np.median(P[:, np.abs(f) <= min(12.5e3, 0.45 * fs)], axis=1) / math.log(2.0)
    n0 = med / (float((np.hanning(L) ** 2).sum()) * fs)               # noise power per Hz
    Q = np.where(np.abs(f)[None, :] <= reach_hz, P, 0.0)
    row, fc, db = [], [], []
    for _ in range(n_lines):
        k = Q.argmax(axis=1)
        v = Q[np.arange(B), k]
        for b in range(B):
            if med[b] > 0 and v[b] > med[b] * 10 ** (min_db / 10):
                row.append(b), fc.append(f[k[b]]), db.append(10 * math.log10(v[b] / med[b]))
        Q = np.where(np.abs(f[None, :] - f[k][:, None]) < sep_hz, 0.0, Q)
    R = len(row)
    row, fc, db = np.array(row, dtype=np.int64), np.array(fc, dtype=float), np.array(db, dtype=float)
    if not R:
        return AmRows(row, fc, db, xp.zeros((0, 0), dtype=xp.complex64), 1.0, [], np.zeros(0), np.zeros(0), np.zeros((0, 0)), TRACK_RATE)
    Nf = fft_len(N)
    S = Fm.fft(X, Nf, axis=1)
    df = fs / Nf
    k0 = np.round(fc / df).astype(np.int64)                            # the line in the transform of the whole row: the strongest bin within 40 Hz
    d = np.arange(-int(40 / df) - 1, int(40 / df) + 2)
    r_x = xp.asarray(row)
    near = xp.abs(S[r_x[:, None], xp.asarray((k0[:, None] + d[None, :]) % Nf)])
    k0 = k0 + d[to_host(near.argmax(axis=1))]
    M = fft_len(int(math.ceil(2 * half_hz / df)))
    fa = M * df
    kk = np.arange(M) - M // 2
    Y = S[r_x[:, None], xp.asarray((k0[:, None] + kk[None, :]) % Nf)]
    fk = np.abs(kk * df)
    keep = np.clip((1.04 * half_hz - fk) / (0.08 * half_hz), 0, 1)     # flat to 0.96 of the half width
    trk = np.clip((TRACK_HZ[1] - fk) / (TRACK_HZ[1] - TRACK_HZ[0]), 0, 1)
    sh = xp.fft.ifftshift
    y = Fm.ifft(sh(Y * xp.asarray(keep.astype(np.float32)), axes=1), axis=1) * (M / Nf)
    c = Fm.ifft(sh(Y * xp.asarray(trk.astype(np.float32)), axes=1), axis=1) * (M / Nf)
    n = int(N / Nf * M)                                                # samples of the row itself (the rest is padding)
    y, c = y[:, :n], c[:, :n]
    p = xp.abs(c) ** 2
    step = max(1, int(round(fa / TRACK_RATE)))
    m = n // step
    pt = to_host(p[:, : m * step].reshape(R, m, step).mean(axis=2)).astype(np.float64)
    level = np.percentile(pt, 90, axis=1)
    noise = n0[row]
    thr = np.maximum(0.1 * level, 8.0 * noise * (TRACK_HZ[0] + TRACK_HZ[1]))
    out = []
    ts = step / fa
    for r in range(R):
        on = pt[r] > thr[r]
        e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
        segs = [[a, b] for a, b in zip(e[::2], e[1::2])]
        j = 0
        while j + 1 < len(segs):
            if (segs[j + 1][0] - segs[j][1]) * ts < gap_s:
                segs[j][1] = segs.pop(j + 1)[1]
            else:
                j += 1
        q = 1.5 / (TRACK_HZ[0] + TRACK_HZ[1]) if trim else 0.0                          # the carrier filter rises before the key and falls after it
        cuts = [(a * ts + (q if a else 0.0), b * ts - (q if b < m else 0.0)) for a, b in segs]
        out.append([(a, b) for a, b in cuts if b - a >= min_s])
    z = (y * xp.conj(c) / xp.maximum(p, xp.asarray(1e-3 * thr[:, None] + 1e-30, dtype=p.dtype))).astype(xp.complex64)
    return AmRows(row, k0 * df, db, z, fa, out, level, noise, pt, 1.0 / ts)


@dataclass
class Sidebands:
    """One entry per keyed stretch."""
    carrier: np.ndarray           # (S,) index into the AmRows
    t0: np.ndarray
    t1: np.ndarray
    f: np.ndarray                 # (K,) audio frequencies, Hz
    pi: np.ndarray                # (S, K) mean in-phase power per bin over the stretch's frames, relative to the carrier's (noise included)
    pq: np.ndarray                # (S, K) quadrature
    frames: np.ndarray            # (S,) frames in the mean
    ei: list                      # per stretch: in-phase power in AUDIO_HZ of every BLOCK_S
    eq: list
    steady: np.ndarray            # (S,) share of the stretch in which the carrier stays within 3 dB of its median: about 0.46 for noise
    audio: object                 # (S, M) the modulation as an analytic signal in AUDIO_HZ, 0 outside the stretch (device)
    fa: float


BAND_FRAME_S = 0.16               # 6.25 Hz apart: a line reaches 12.5 Hz to either side
BLOCK_S = 0.04
AUDIO_HZ = (300.0, 3000.0)


def sidebands(a: AmRows) -> Sidebands:
    """In-phase and quadrature spectra of the modulation of every keyed stretch (Hann frames of BAND_FRAME_S, half overlapping), its level in
    blocks, and the modulation itself as an analytic signal."""
    xp = xp_of(a.z)
    L = int(round(BAND_FRAME_S * a.fa))
    f = np.arange(L // 2) * a.fa / L
    car = np.array([r for r, s in enumerate(a.stretches) for _ in s], dtype=np.int64)
    if not len(car):
        e = np.zeros((0, len(f)))
        return Sidebands(car, np.zeros(0), np.zeros(0), f, e, e, np.zeros(0), [], [], np.zeros(0), a.z, a.fa)
    spans = np.array([s for q in a.stretches for s in q], dtype=float)
    M = a.z.shape[1]
    i0, i1 = np.ceil(spans[:, 0] * a.fa).astype(np.int64), np.minimum(np.floor(spans[:, 1] * a.fa).astype(np.int64), M)
    n = xp.arange(M)[None, :]
    on = (n >= xp.asarray(i0)[:, None]) & (n < xp.asarray(i1)[:, None])
    m = xp.where(on, a.z[xp.asarray(car)] - 1.0, 0).astype(xp.complex64)      # the modulation: real where it is amplitude modulation
    Fm = fft_of(m)
    # whole frames of each stretch, counted from its own start
    H, J = L // 2, max(1, (int((i1 - i0).max()) - L) // (L // 2) + 1)
    nf = np.maximum((i1 - i0 - L) // H + 1, 0)
    win = np.hanning(L).astype(np.float32)
    si, sq = xp.zeros((len(car), L // 2), dtype=xp.float64), xp.zeros((len(car), L // 2), dtype=xp.float64)
    base, r_x = xp.asarray(i0)[:, None], xp.arange(len(car))[:, None]
    neg = (-xp.arange(L // 2)) % L
    for j in range(J):
        ok = xp.asarray((j < nf).astype(np.float32))[:, None]
        Z = Fm.fft(m[r_x, xp.minimum(base + j * H + xp.arange(L)[None, :], M - 1)] * xp.asarray(win), axis=1)
        p, q = Z[:, : L // 2], xp.conj(Z[:, neg])
        si += ok * xp.abs(0.5 * (p + q)) ** 2                          # transforms of the real and of the imaginary part
        sq += ok * xp.abs(0.5 * (p - q)) ** 2
    g = 1.0 / (float((win ** 2).sum()) * np.maximum(nf, 1))[:, None]
    nfft = fft_len(M)
    ff = np.fft.fftfreq(nfft, 1.0 / a.fa)
    sel = xp.asarray(((ff >= AUDIO_HZ[0]) & (ff <= AUDIO_HZ[1])).astype(np.float32) * 2.0)
    s_i = Fm.ifft(Fm.fft(m.real, nfft, axis=1) * sel, axis=1)[:, :M]
    s_q = Fm.ifft(Fm.fft(m.imag, nfft, axis=1) * sel, axis=1)[:, :M]
    K = int(round(BLOCK_S * a.fa))
    pc = xp.cumsum(xp.concatenate([xp.zeros((2 * len(car), 1)), xp.abs(xp.concatenate([s_i, s_q])).astype(xp.float64) ** 2 / 2], axis=1), axis=1)
    e = to_host(pc)
    ei, eq = [], []
    for s in range(len(car)):
        k = i0[s] + K * np.arange(max((i1[s] - i0[s]) // K, 1) + 1)
        k = np.minimum(k, M)
        ei.append(np.diff(e[s][k]) / K), eq.append(np.diff(e[len(car) + s][k]) / K)
    st = np.zeros(len(car))
    for s, r in enumerate(car):
        v = a.track[r][int(math.ceil(spans[s, 0] * a.track_rate)): max(int(spans[s, 1] * a.track_rate), int(math.ceil(spans[s, 0] * a.track_rate)) + 1)]
        st[s] = float(np.mean(np.abs(10 * np.log10(np.maximum(v, 1e-30) / max(float(np.median(v)), 1e-30))) < 3.0)) if len(v) else 0.0
    return Sidebands(car, spans[:, 0], spans[:, 1], f, to_host(si) * g, to_host(sq) * g, nf, ei, eq, st, s_i, a.fa)


MIN_OVER_NOISE = 1.0


def mirrored_bands(s: Sidebands, i: int, lo: float = 300.0, hi: float = 2500.0, width: float = 50.0, within_db: float = 30.0) -> tuple[int, int]:
    """(bands whose in-phase power exceeds the quadrature power, bands counted): every `width` of audio is one toss of a fair coin for noise
    around a line and for lines at unrelated phases. Which bands are tossed is decided by the sum of the two powers, which says nothing about the
    outcome: a band more than within_db below the strongest holds nothing but another band's leakage, one less than MIN_OVER_NOISE above the
    quadrature floor nothing but noise."""
    n = int(round((hi - lo) / width))
    k = ((s.f - lo) // width).astype(int)
    u = (s.f - lo) % width
    m = (s.f >= lo) & (s.f < hi) & (u >= 0.1 * width) & (u <= 0.9 * width)      # a line on the border of two bands is neither's
    a, b = np.bincount(k[m], s.pi[i][m], n), np.bincount(k[m], s.pq[i][m], n)
    floor = float(np.median(b[b > 0])) if (b > 0).any() else 0.0
    use = (a + b > 10 ** (-within_db / 10) * (a + b).max()) & (a + b > 2 * MIN_OVER_NOISE * floor)
    return int((use & (a > b)).sum()), int(use.sum())


def data_tones_db(s: Sidebands, tones=(1200.0, 2400.0)) -> np.ndarray:
    """Minimum-shift keying between two tones as the modulation (ACARS): squared, it has a steady line at twice each tone. (S,) dB of the weaker of
    the two lines over the spectrum around it; 0 for no stretch long enough."""
    xp = xp_of(s.audio)
    if not len(s.carrier):
        return np.zeros(0)
    q = s.audio.astype(xp.complex64) ** 2
    n = q.shape[1]
    nfft = 2 * fft_len(n)
    P = xp.abs(fft_of(q).fft(q, nfft, axis=1)) ** 2
    df = s.fa / nfft
    out = []
    for t in tones:
        c, a, b = 2 * t, int(round(30 / df)), int(round(300 / df))
        k = int(round(c / df))
        pk = P[:, k - max(2, int(0.002 * c / df)): k + max(2, int(0.002 * c / df)) + 1].max(axis=1)
        ref = xp.median(xp.concatenate([P[:, k - b: k - a], P[:, k + a: k + b]], axis=1), axis=1) / math.log(2.0)
        out.append(pk / xp.maximum(ref, 1e-30))
    return 10 * np.log10(np.maximum(to_host(xp.minimum(*out)).astype(np.float64), 1e-3))
