"""Narrowband FM channels: when a carrier is keyed, where it lies, and the audio it carries, for many rows at once on NumPy or CuPy (land-mobile voice,
packet radio and signalling bursts at audio rate).

    a = nbfm_rows(X, fs)            # X (B, N): one stretch per keyed transmission of every row, its audio at a.fa samples a second
    v = voiced(a)                   # per stretch: frames of 50 ms whose audio repeats at a pitch

Everything a row gives comes from its own samples: transforms have the length of the rows, which the caller groups by length (ble.rows.by_length).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_len, fft_of

HALF_HZ = 8.0e3                       # the channel: 5 kHz of deviation and 3 kHz of audio (16K0F3E)
NOISE_HZ = 14.5e3                     # the noise is read inside this, beside the channel
AUDIO_HZ = 4.5e3
OFF_HZ = 7.0e3                        # a carrier farther from the centre belongs to the next channel (12.5 kHz away)
GROUP_HZ = 100.0
TRACK_S = 5e-3
ON_DB, FADE_DB = 4.0, 17.0            # keyed: this far above the noise of the channel, and no more than this below the row's level


@dataclass
class NbfmRows:
    """S stretches (keyed transmissions) of a call."""
    row: np.ndarray                   # (S,) row of X
    t0: np.ndarray                    # (S,) s
    t1: np.ndarray
    carrier: np.ndarray               # (S,) Hz from the cut's centre: the mean frequency of the stretch
    cnr_db: np.ndarray                # (S,) carrier over the noise in 2 x HALF_HZ
    kurt: np.ndarray                  # (S,) <p^2> / <p>^2 of the power in the channel, the median over pieces of 10 ms: 1 for a constant envelope, 2 for noise
    audio: object                     # (S, M) Hz of deviation about the carrier at fa, zero outside the stretch (device)
    fa: float
    sub: list | None = None           # what subaudible() found per stretch, once a stage has asked

    def __len__(self) -> int:
        return len(self.row)


def _groups(p, f: np.ndarray, width: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(centres, (B, G) means) of the spectrum p (B, K; f ascending) in groups of `width` Hz within +-reach."""
    xp = xp_of(p)
    c = max(1, int(round(width / (f[1] - f[0]))))
    a = int(np.searchsorted(f, -reach))
    n = (int(np.searchsorted(f, reach)) - a) // c
    return f[a: a + n * c].reshape(n, c).mean(axis=1), to_host(p[:, a: a + n * c].reshape(p.shape[0], n, c).mean(axis=2, dtype=xp.float64))


def stretches(p: np.ndarray, thr: float, min_n: int, gap_n: int) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.concatenate([[0], (p > thr).astype(np.int8), [0]])))
    out: list[list[int]] = []
    for a, b in zip(e[::2], e[1::2]):
        if out and a - out[-1][1] < gap_n:
            out[-1][1] = int(b)
        else:
            out.append([int(a), int(b)])
    return [(a, b) for a, b in out if b - a >= min_n]


def nbfm_rows(X, fs: float, min_s: float = 0.1, gap_s: float = 0.04, half_hz: float = HALF_HZ, audio_hz: float = AUDIO_HZ, grow_s: float = 0.0) -> NbfmRows:
    """grow_s: the audio is kept this much beyond both ends of a stretch as the power track places it (in steps of TRACK_S; what is left of a row past its last whole step is lost else)."""
    xp = xp_of(X)
    B, N = X.shape
    F = fft_of(X)
    Nf = fft_len(N)
    df = fs / Nf
    S = xp.fft.fftshift(F.fft(X, Nf, axis=1), axes=1)
    f = (np.arange(Nf) - Nf // 2) * df
    reach = min(NOISE_HZ, 0.45 * fs)
    g, P = _groups(S.real ** 2 + S.imag ** 2, f, GROUP_HZ, reach)
    P = P / (N * fs)                                                   # power per Hz
    n0 = np.percentile(P, 10, axis=1)
    ex = np.maximum(P - 2 * n0[:, None], 0.0) * (np.abs(g) <= OFF_HZ + 1e3)
    fc = (ex * g).sum(axis=1) / np.maximum(ex.sum(axis=1), 1e-300)
    k0 = np.round(fc / df).astype(np.int64)
    M = fft_len(int(math.ceil(3 * half_hz / df)))
    fy = M * df
    kk = np.arange(M) - M // 2
    keep = np.clip((1.1 * half_hz - np.abs(kk * df)) / (0.2 * half_hz), 0, 1).astype(np.float32)
    at = Nf // 2 + k0[:, None] + kk[None, :]
    ok = (at >= 0) & (at < Nf)
    Y = xp.where(xp.asarray(ok), S[xp.arange(B)[:, None], xp.asarray(np.clip(at, 0, Nf - 1))], 0) * xp.asarray(keep)
    del S
    n = int(N / Nf * M)
    y = F.ifft(xp.fft.ifftshift(Y, axes=1), axis=1)[:, :n] * np.float32(M / Nf)
    p = y.real ** 2 + y.imag ** 2
    step = max(1, int(round(TRACK_S * fy)))
    m = n // step
    q = p[:, : m * step].reshape(B, m, step)
    mean, sq = (to_host(v).astype(np.float64) for v in (q.mean(axis=2, dtype=xp.float64), (q.astype(xp.float64) ** 2).mean(axis=2)))
    ts = step / fy
    noise = n0 * 2 * half_hz
    row, a0, a1, cnr, kurt = [], [], [], [], []
    for b in range(B):
        if not m or not np.isfinite(noise[b]):
            continue
        level = np.percentile(mean[b], 95)
        thr = max(noise[b] * (1 + 10 ** (ON_DB / 10)), level * 10 ** (-FADE_DB / 10))
        if not thr > 0:
            continue
        for a, e in stretches(mean[b], thr, max(1, int(round(min_s / ts))), max(1, int(round(gap_s / ts)))):
            k = (e - a) // 2 * 2
            mm, ss = mean[b, a: a + k].reshape(-1, 2).mean(axis=1), sq[b, a: a + k].reshape(-1, 2).mean(axis=1)
            row.append(b), a0.append(a * step), a1.append(e * step)
            cnr.append(10 * math.log10(max(float(np.median(mean[b, a:e])) / max(noise[b], 1e-300) - 1, 1e-3)))
            kurt.append(float(np.median(ss / np.maximum(mm, 1e-300) ** 2)) if k else 2.0)
    R = len(row)
    row, a0, a1 = np.array(row, dtype=np.int64), np.array(a0, dtype=np.int64), np.array(a1, dtype=np.int64)
    if not R:
        return NbfmRows(row, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), xp.zeros((0, 0), dtype=xp.float32), 2 * audio_hz)
    z = y[:, 1:] * xp.conj(y[:, :-1])
    d = (xp.arctan2(z.imag, z.real) * np.float32(fy / (2 * math.pi)))[xp.asarray(row)]
    i = xp.arange(n - 1)[None, :]
    on = (i >= xp.asarray(a0)[:, None]) & (i < xp.asarray(a1 - 1)[:, None])
    dc = xp.where(on, d, 0).sum(axis=1, dtype=xp.float64) / xp.maximum(on.sum(axis=1), 1)
    if grow_s:
        a0, a1 = np.maximum(a0 - int(round(grow_s * fy)), 0), np.minimum(a1 + int(round(grow_s * fy)), n)
        on = (i >= xp.asarray(a0)[:, None]) & (i < xp.asarray(a1 - 1)[:, None])
    d = xp.where(on, d - dc[:, None].astype(xp.float32), 0).astype(xp.float32)
    # the audio: 0 to audio_hz, at 8/3 of it
    nf = fft_len(n)
    dfa = fy / nf
    D = F.rfft(d, nf, axis=1)
    K = fft_len(int(math.ceil(audio_hz * 8 / 3 / dfa)), real=True)
    K += K % 2
    h = np.clip((1.05 * audio_hz - np.arange(K // 2 + 1) * dfa) / (0.1 * audio_hz), 0, 1).astype(np.float32)
    A = F.irfft(D[:, : K // 2 + 1] * xp.asarray(h), K, axis=1) * np.float32(K / nf)
    carrier = k0[row] * df + to_host(dc)
    near = np.flatnonzero(np.abs(carrier) <= OFF_HZ)
    A = A[:, : int(n / nf * K)].astype(xp.float32)
    return NbfmRows(row[near], a0[near] / fy, a1[near] / fy, carrier[near], np.array(cnr)[near], np.array(kurt)[near], A if len(near) == R else A[xp.asarray(near)], K * dfa)


def deviation(a: NbfmRows) -> np.ndarray:
    """(S,) the 99th percentile of |audio| over each stretch (Hz)."""
    if not len(a):
        return np.zeros(0)
    xp = xp_of(a.audio)
    N = a.audio.shape[1]
    v = xp.sort(xp.abs(a.audio), axis=1)
    n = np.maximum(np.minimum(np.round((a.t1 - a.t0) * a.fa).astype(np.int64), N), 1)      # the zeros outside the stretch sort first
    return to_host(v[xp.arange(len(a)), xp.asarray(N - 1 - n // 100)]).astype(np.float64)


# ------------------------------------------------------------------------------------------ speech
FRAME_S = 0.05
PITCH_HZ = (75.0, 330.0)
VOICED_R = 0.60                       # normalised autocorrelation at the pitch
SPEECH_HZ = (250.0, 1800.0)           # the band whose repetition is looked for: above the sub-audible signalling


@dataclass
class Voiced:
    frames: np.ndarray                # (S,) frames of the stretch that are loud enough to judge
    voiced: list                      # per stretch: (frame number, pitch in Hz) of the voiced ones
    level: list                       # per stretch: rms (Hz) of every whole frame of it


def voiced(a: NbfmRows) -> Voiced:
    """Frames of FRAME_S, side by side, whose audio in SPEECH_HZ repeats itself after 1 / PITCH_HZ s: the largest local maximum of the normalised
    autocorrelation there."""
    S = len(a)
    if not S:
        return Voiced(np.zeros(0, int), [], [])
    xp = xp_of(a.audio)
    F = fft_of(a.audio)
    L = int(round(FRAME_S * a.fa))
    n = a.audio.shape[1] // L
    if n < 1:
        return Voiced(np.zeros(S, int), [[] for _ in range(S)], [np.zeros(0) for _ in range(S)])
    x = a.audio[:, : n * L].reshape(S, n, L)
    x = (x - x.mean(axis=2, keepdims=True)) * xp.asarray(np.hanning(L).astype(np.float32))
    nf = fft_len(2 * L, real=True)
    X = F.rfft(x, nf, axis=2)
    f = np.fft.rfftfreq(nf, 1 / a.fa)
    G = (X.real ** 2 + X.imag ** 2) * xp.asarray(((f >= SPEECH_HZ[0]) & (f <= SPEECH_HZ[1])).astype(np.float32))
    r = F.irfft(G, nf, axis=2)
    w = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(L), nf)) ** 2, nf)
    lo, hi = int(math.floor(a.fa / PITCH_HZ[1])), int(math.ceil(a.fa / PITCH_HZ[0]))
    lag = np.arange(lo - 1, hi + 2)
    c = r[:, :, xp.asarray(lag)] / xp.maximum(r[:, :, :1], 1e-20) * xp.asarray((w[0] / w[lag]).astype(np.float32))
    c, e = to_host(c).astype(np.float64), np.sqrt(np.maximum(to_host(r[:, :, 0]).astype(np.float64), 0) / float((np.hanning(L) ** 2).sum()))
    peak = (c[:, :, 1:-1] >= c[:, :, :-2]) & (c[:, :, 1:-1] >= c[:, :, 2:])
    v = np.where(peak, c[:, :, 1:-1], -1.0)
    # the shortest period within a tenth of the best: multiples of a period fit as well as the period itself
    best = v.max(axis=2)
    first = (v >= 0.9 * best[:, :, None]).argmax(axis=2)
    pitch = a.fa / lag[1:-1][first]
    frames, out, level = np.zeros(S, int), [], []
    for s in range(S):
        a0, a1 = int(math.ceil(a.t0[s] / FRAME_S + 0.1)), int(math.floor(a.t1[s] / FRAME_S - 0.1))
        k = np.arange(a0, min(a1, n))
        lv = e[s, k]
        level.append(lv)
        loud = k[lv >= 0.15 * np.percentile(lv, 90)] if len(k) else k
        frames[s] = len(loud)
        out.append([(int(i), float(pitch[s, i])) for i in loud if best[s, i] >= VOICED_R])
    return Voiced(frames, out, level)
