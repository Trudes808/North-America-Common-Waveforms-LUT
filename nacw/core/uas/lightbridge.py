"""DJI Lightbridge 2: the preamble of the video downlink (10 MHz) and the cyclic prefix of the hopping control uplink (1.2 MHz).

OFDM with the numbers of WiMAX: 10.9375 kHz between carriers (1024 carriers at 11.2 MHz), a cyclic prefix of an eighth, so 102.86 us a symbol. That Lightbridge is derived from WiMAX is public
(o-gs/dji-firmware-tools wiki, P3X OFDM receiver board, GPL-3.0). **No public description gives its frame.** What follows was measured on the tuning files of DroneDetect V2 (docs/dev/reports,
wave 3J), an Inspire 2 and a Phantom 4, and holds in both:

    downlink   864 carriers. A burst begins with one period of 1024 samples without a prefix, carrying BPSK on the 432 even carriers: the bits of x^11 + x^2 + 1 from ones (the pilot generator
               of IEEE 802.16, x^11 + x^9 + 1, read backwards), from the fifth on, over the even carriers in rising order, a 1 as +1. Channels 10 MHz apart from 2406.5 MHz.
    uplink     about 109 carriers (1.19 MHz), bursts of 0.35 to 3 ms, one hop at a time, 1.7 MHz (Inspire 2) or 2 MHz (Phantom 4) apart on rasters that differ in their offset.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..dsp.known_symbol import Bank, effective, search_rows, symbol_of  # noqa: F401  (search_rows: re-exported for the verifier)
from ..seq.lfsr import recurrence

SCS = 10.9375e3
HALF = 432
DL_CHANNELS_HZ = tuple(2406.5e6 + 10e6 * k for k in range(8))
UL_CHANNELS_HZ = tuple(2402e6 + 1e6 * k for k in range(80))
UL_WIDTH = 1.2e6


def preamble(n: int = 1024) -> np.ndarray:
    b = recurrence((0, 9), (1,) * 11, 436)[4:]
    k = np.concatenate([np.arange(-HALF, 0, 2), np.arange(2, HALF + 1, 2)])
    return symbol_of(k, 2.0 * b - 1.0, n)


@lru_cache(maxsize=None)
def downlink_bank() -> Bank:
    return Bank("lightbridge_dl", 1024 * SCS, preamble()[None], ("preamble",), HALF, offsets_hz=(-7.5e3, -2.5e3, 2.5e3, 7.5e3), min_rho=0.05, pre=64, post=2 * 1152, level=True)


# ------------------------------------------------------------------------------------------------ the uplink: its cyclic prefix
FS_UL = 256 * SCS                      # 2.8 MHz
N_UL, G_UL = 256, 32
P_UL = N_UL + G_UL
RUN = 4                                # symbols judged together: 0.41 ms, the shortest bursts seen hold as many
TAKEN = 28                             # samples of each prefix used


@dataclass
class Hop:
    start: float                       # seconds from the start of the row
    stop: float
    log10_p: float
    coherence: float                   # of the prefix with the end of its symbol, 1 without noise
    between: float                     # the same measured in the middle of the symbols
    offset_hz: float                   # carrier offset from the prefix, modulo one carrier
    spread: float                      # <|z|^4> / <|z|^2>^2 : 2 for a sum of many carriers, 1 for a constant envelope
    lo_hz: float                       # the emission's edges relative to the row's centre
    hi_hz: float


def _comb(v, xp):
    """Sums of TAKEN samples, RUN times P_UL apart, along the last axis (host precision)."""
    c = xp.concatenate([xp.zeros(v.shape[:-1] + (1,), dtype=v.dtype), xp.cumsum(v, axis=-1)], axis=-1)
    m = c[..., TAKEN:] - c[..., :-TAKEN]
    L = m.shape[-1] - (RUN - 1) * P_UL
    return sum(m[..., i * P_UL: i * P_UL + L] for i in range(RUN))


def uplink_search(x, fs: float, width: float = UL_WIDTH, min_coherence: float = 0.5) -> tuple[list[Hop], float]:
    """(the runs of RUN symbols whose prefixes repeat after 91.43 us, joined into bursts, places tried) of one row at any rate of 2 MHz or more. The row is resampled by transforms, a piece of 0.19 s at a time."""
    from ..dsp.known_symbol import _band_spectrum, _free, sizes
    from ..dsp._util import fft_of
    xp = xp_of(x)
    need = RUN * P_UL + N_UL
    m, n_in = sizes(1 << 19, fs / FS_UL)
    hops: list[Hop] = []
    places = 0
    n = int(x.shape[0])
    if n / fs < (RUN * P_UL + N_UL) / FS_UL:
        return [], 0.0
    if n < n_in // 2:
        m, n_in = sizes(max(4096, int(n * FS_UL / fs * 1.02)), fs / FS_UL)
    step = int(round((m - need) * fs / FS_UL))
    for s in range(0, max(n - int(need * fs / FS_UL), 1), step):
        z = x[s: s + n_in]
        if len(z) < n_in:
            z = xp.concatenate([z, xp.zeros(n_in - len(z), dtype=z.dtype)])
        S = _band_spectrum(z[None].astype(xp.complex64), m, fs, FS_UL, 0.49 * FS_UL, False, xp)
        wide = S
        S = S.copy()
        keep = int(0.62 * width / FS_UL * m)
        S[:, keep + 1: m - keep] = 0
        y = fft_of(S).ifft(S, axis=1)[0]
        got = min(m, int((n - s) * FS_UL / fs))
        y = y[:got]
        if got < need + 8:
            continue
        a, b = y[:-N_UL], y[N_UL:]
        c = (a.conj() * b).astype(xp.complex128)
        p = (a.real ** 2 + a.imag ** 2).astype(xp.float64)
        q = (b.real ** 2 + b.imag ** 2).astype(xp.float64)
        C, Pa, Pb = _comb(c, xp), _comb(p, xp), _comb(q, xp)
        floor = 1e-6 * xp.maximum(Pa.max(), 1e-30)
        g = xp.abs(C) / xp.sqrt(xp.maximum(Pa, floor) * xp.maximum(Pb, floor))
        places += len(g)
        k = len(g) // 72
        if k == 0:
            continue
        blk = g[: k * 72].reshape(k, 72)
        val, at = to_host(blk.max(axis=1)), to_host(blk.argmax(axis=1))
        taken: list = []
        near: dict = {}
        for i in np.argsort(-val, kind="stable"):
            if val[i] < min_coherence or len(taken) >= 80:
                break
            j = int(i * 72 + at[i])
            if _free(near, 0, j, P_UL * RUN):
                taken.append(j)
        if taken:
            wide = fft_of(wide).ifft(wide, axis=1)[0]
        for j in taken:
            h = _judge(to_host(y[j: j + RUN * P_UL + N_UL]), to_host(wide[j: j + RUN * P_UL]), (s + j * n_in / m) / fs)
            if h is not None:
                hops.append(h)
    return hops, float(places)


def _judge(w: np.ndarray, z: np.ndarray, t: float) -> Hop | None:
    """One run: `w` in the band searched, `z` in the whole 2.7 MHz of the cut (for the edges)."""
    def coherence(o):
        c = p = q = 0.0
        for i in range(RUN):
            a, b = w[o + i * P_UL: o + i * P_UL + TAKEN], w[o + i * P_UL + N_UL: o + i * P_UL + N_UL + TAKEN]
            if len(b) < TAKEN:
                return None
            c, p, q = c + np.vdot(a, b), p + float((np.abs(a) ** 2).sum()), q + float((np.abs(b) ** 2).sum())
        return c / max(np.sqrt(p * q), 1e-30)
    on = coherence(0)
    if on is None:
        return None
    off = [coherence(o) for o in (72, 108, 144, 180)]
    off = np.sqrt(np.mean([abs(v) ** 2 for v in off if v is not None])) if any(v is not None for v in off) else 1.0
    f = np.fft.fftshift(np.fft.fftfreq(len(z), 1 / FS_UL))
    X = np.fft.fftshift(np.abs(np.fft.fft(w[: RUN * P_UL])) ** 2)
    d = effective(X, 9) / len(X) * FS_UL                    # the width that is filled in the band searched, Hz
    s = np.convolve(np.fft.fftshift(np.abs(np.fft.fft(z * np.hanning(len(z)))) ** 2), np.ones(33) / 33, mode="same")
    band = np.flatnonzero(s > np.sqrt(np.percentile(s, 90) * max(np.percentile(s, 5), 1e-3 * np.percentile(s, 90))))      # halfway, in dB, between the emission and what is beside it
    lo, hi = float(f[band[0]]), float(f[band[-1]])
    e = np.array([float((np.abs(w[i * P_UL: i * P_UL + TAKEN]) ** 2).sum()) for i in range(RUN)])
    share = float(e.sum()) ** 2 / max(RUN * float((e ** 2).sum()), 1e-30)      # a run that is on for one prefix of the four holds a quarter of the evidence
    D = RUN * TAKEN * d / FS_UL * share
    q = np.abs(w[: RUN * P_UL]) ** 2
    spread = float((q ** 2).mean() / max(float(q.mean()) ** 2, 1e-30))
    lp = max(D - 1.0, 0.0) * np.log10(max(1.0 - abs(on) ** 2, 1e-12))
    return Hop(t, t + (RUN * P_UL) / FS_UL, float(lp), float(abs(on)), float(off), float(np.angle(on)) / (2 * np.pi) * SCS, spread, lo, hi)
