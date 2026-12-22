"""Chirp spread spectrum (LoRa CSS) front end: dechirp channels at two samples per chip, fold the pre- and post-wrap
halves of every symbol, score each symbol window, find runs of scored windows; batched over rows (emissions) on NumPy or
CuPy, nothing leaving the device but what the caller transfers at the end.

    z, fz = to_chip_rate(x, fs, f_off, bw)           # (R, N) rows, per-row carrier offsets -> (R, Nz) at 2 x bw
    P = folded_spectra(z, sf, starts, rows)          # (n, 2^sf) power of the windows at z[rows, starts:]
    am, lp = window_scores(P)                        # argmax and log10 p of each window under noise
    pur = window_purity(P, am, var[rows])            # share of the window's signal power in the peak bin +-1
    r, a, b, s = runs(mask, val, min_len)            # runs of True along the last axis, with sums of val

A LoRa symbol of value s is the base up-chirp (from -bw/2, slope bw^2 / 2^sf) cyclically shifted by s chips. Multiplied
by the conjugate base chirp and sampled at fs = 2 bw, the part before the wrap becomes a tone at s bw / 2^sf and the part
after it a tone at s bw / 2^sf - bw: FFT bins s and s + 2^sf of a 2^(sf+1)-point FFT. Adding their powers (`fold`) puts the
whole symbol in one of 2^sf bins whatever the fractional timing (at one sample per chip the two halves alias onto one bin
with a phase step that a fractional timing error turns into a partial cancellation; seen on air, 0.29-0.72 of the
energy in the peak instead of ~0.7).

Under white Gaussian noise the 2^(sf+1) FFT bins are i.i.d. exponential, so each folded bin is Gamma(2) and the window
statistic x = P_max / mean(other folded bins) has, for one bin, P(X > x) = (1 + u)^(-2(M-1)) (1 + 2x / (1 + u)),
u = x / (M - 1), M = 2^sf (the ratio of a Gamma(2) to the mean of M - 1 independent Gamma(2)); `log10_p_window` takes
the union over the M bins.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import on_gpu, xp_of
from ._util import device_const, fft_of
from .resample import fft_resample, mix

OS = 2                                  # samples per chip of the dechirp


def _rows(x):
    return x if x.ndim == 2 else x[None, :]


def to_chip_rate(x, fs: float, f_off, bw: float):
    """Rows of `x` (complex, (R, N) or (N,), at fs >= 2 bw) with the carrier at f_off (scalar or (R,)) moved to 0 Hz and
    resampled to exactly OS x bw (Fourier resampling: flat to the band edge). Returns (z (R, Nz), fs_out)."""
    x = _rows(x)
    xp = xp_of(x)
    y = mix(x, -xp.asarray(f_off, dtype=xp.float64) if not np.isscalar(f_off) else -float(f_off), fs)
    from fractions import Fraction
    ratio = Fraction(OS * bw / fs).limit_denominator(1 << 20)
    N = x.shape[-1]
    if abs(float(ratio) - OS * bw / fs) < 1e-12 * OS * bw / fs:
        # the exact rate: zero-pad the rows to a multiple of the ratio's denominator (a rounded output length would
        # leave the chip rate off by up to 1 / (2 N); over a long packet that drifts the symbol timing by a fraction of
        # a sample and decodes differently by row length)
        Np = -(-N // ratio.denominator) * ratio.denominator
        if Np > N:
            y = xp.concatenate([y, xp.zeros((y.shape[0], Np - N), dtype=y.dtype)], axis=1)
        return fft_resample(y, Np * ratio.numerator // ratio.denominator), OS * bw
    n_out = int(round(N * OS * bw / fs))
    return fft_resample(y, n_out), OS * bw


def to_chip_rate_rows(x, fs: float, f_off, bw: float, n_valid):
    """to_chip_rate of rows of x (R, N) whose first n_valid[r] (host) samples are the row: each row resampled over its own
    length (a Fourier resampling is periodic in the length it is given, so a row padded to a longer one would change in
    the sixth digit), the rows of one length together, zeros after them. Returns (z (R, Nz), fs_out)."""
    x = _rows(x)
    xp = xp_of(x)
    nv = np.asarray(n_valid, dtype=np.int64)
    if len(np.unique(nv)) == 1 and int(nv[0]) == x.shape[-1]:
        return to_chip_rate(x, fs, f_off, bw)
    f_off = xp.broadcast_to(xp.asarray(f_off, dtype=xp.float64), (x.shape[0],))
    parts = []
    for n in np.unique(nv):
        ids = np.flatnonzero(nv == n)
        rows = xp.asarray(ids)
        parts.append((rows,) + to_chip_rate(x[rows, : int(n)], fs, f_off[rows], bw))
    z = xp.zeros((x.shape[0], max(p[1].shape[-1] for p in parts)), dtype=parts[0][1].dtype)
    for rows, zr, _ in parts:
        z[rows, : zr.shape[-1]] = zr
    return z, parts[0][2]


def chirp_phase(sf: int, frac=0.0):
    """Phase (radians) of the base up-chirp at OS samples per chip with a carrier of `frac` bins (scalar -> (N,);
    (n,) -> (n, N)), host float64."""
    M = 1 << sf
    t = np.arange(OS * M) / OS
    f = np.asarray(frac, dtype=np.float64)
    return 2 * np.pi * (-0.5 * t + t * t / (2 * M) + f[..., None] * t / M) if f.ndim else \
        2 * np.pi * (-0.5 * t + t * t / (2 * M) + float(f) * t / M)


def base_downchirp(sf: int, xp, frac=0.0):
    """Conjugate of the base up-chirp at OS samples per chip (frequency -1/2 .. +1/2 of bw over the symbol), with a
    carrier correction of `frac` bins: (N,) for a scalar, (n, N) for per-window values (device arrays allowed)."""
    M = 1 << sf
    if hasattr(frac, "shape") and getattr(frac, "ndim", 0):
        fr = xp.asarray(frac, dtype=xp.float64)
        if on_gpu(fr):
            return _down_gpu(fr, M)
        t = xp.arange(OS * M, dtype=xp.float64) / OS
        ph = 2 * np.pi * (-0.5 * t[None, :] + t[None, :] ** 2 / (2 * M) + fr[:, None] * t[None, :] / M)
        return xp.exp(-1j * ph).astype(xp.complex64)
    if xp is not np:                                     # made once per (sf, frac) and kept on the device
        return device_const(("css down", sf, float(frac)), lambda: np.exp(-1j * chirp_phase(sf, float(frac))).astype(np.complex64), 64)
    return xp.asarray(np.exp(-1j * chirp_phase(sf, float(frac))).astype(np.complex64))


def base_upchirp_ref(sf: int, xp):
    """The reference that dechirps a DOWN-chirp (the SFD): the base up-chirp itself."""
    return xp.conj(base_downchirp(sf, xp))


def folded_spectra(z, sf: int, starts, rows=None, ref=None):
    """(n, 2^sf) folded power of the windows of OS * 2^sf samples starting at `starts` (n,) of rows `rows` (n,) of z
    ((R, Nz), or (Nz,) with rows None); windows reaching past the end are zero-padded. `ref`: (N,) or (n, N) reference
    (default the base down-chirp)."""
    z2 = _rows(z)
    xp = xp_of(z2)
    M = 1 << sf
    N = OS * M
    st = xp.asarray(starts, dtype=xp.int64).reshape(-1)
    rw = xp.zeros_like(st) if rows is None else xp.asarray(rows, dtype=xp.int64).reshape(-1)
    if on_gpu(z2):
        return _folded_gpu(z2, sf, st, rw, base_downchirp(sf, xp) if ref is None else ref)
    idx = st[:, None] + xp.arange(N, dtype=xp.int64)[None, :]
    ok = (idx >= 0) & (idx < z2.shape[-1])
    seg = xp.where(ok, z2[rw[:, None], xp.clip(idx, 0, z2.shape[-1] - 1)], 0)
    d = base_downchirp(sf, xp) if ref is None else ref
    X = fft_of(z2).fft(seg * (d[None, :] if d.ndim == 1 else d), axis=-1)
    P = (X.real ** 2 + X.imag ** 2).astype(xp.float32)
    return P[:, :M] + P[:, M:]


def window_scores(P):
    """argmax (n,) and log10 p (n,) of folded windows: p bounds the chance that noise puts so much power in one bin."""
    xp = xp_of(P)
    M = P.shape[-1]
    if on_gpu(P):
        return _scores_gpu(P)
    am = xp.argmax(P, axis=-1)
    pk = xp.max(P, axis=-1)
    rest = (xp.sum(P, axis=-1) - pk) / (M - 1)
    x = pk / xp.maximum(rest, 1e-30)
    return am, log10_p_window(x, M)


def log10_p_window(x, M: int):
    """log10 of M (1 + u)^(-2(M-1)) (1 + 2x / (1 + u)), u = x / (M - 1), capped at 0 (module docstring)."""
    xp = xp_of(x)
    u = x / (M - 1)
    lp = math.log10(M) - 2 * (M - 1) * xp.log10(1 + u) + xp.log10(1 + 2 * x / (1 + u))
    return xp.minimum(lp, 0.0)


def noise_variance(z, nfft: int = 256, n_valid=None):
    """Per-sample noise power of each row: the 30th percentile over frequency of its time-averaged periodogram (a signal
    that holds fewer than 70 % of the bins does not move it; one that holds more raises it, which only makes
    `window_purity` stricter). (R,) on the device; `n_valid` (R,) limits each row to its valid samples."""
    z2 = _rows(z)
    xp = xp_of(z2)
    R, n = z2.shape[0], (z2.shape[-1] // nfft) * nfft
    if n < nfft:
        return xp.mean(xp.abs(z2) ** 2, axis=-1)
    X = fft_of(z2).fft(z2[:, :n].reshape(R, -1, nfft), axis=-1)
    P = X.real ** 2 + X.imag ** 2                                       # (R, blocks, nfft)
    if n_valid is not None:
        nb = xp.asarray(n_valid, dtype=xp.int64) // nfft
        w = (xp.arange(P.shape[1])[None, :] < nb[:, None]).astype(P.dtype)
        P = P * w[:, :, None]
        Pm = P.sum(axis=1) / xp.maximum(nb, 1)[:, None] / nfft
    else:
        Pm = P.mean(axis=1) / nfft
    return xp.percentile(Pm, 30, axis=-1)


def window_purity(P, am, var):
    """Share of a window's signal power (its power over the noise of its 2^sf folded bins, each 2 x OS x 2^sf x var) that
    lies in the peak bin and its two neighbours: about 0.5-0.9 for a LoRa symbol whatever the SNR (one tone, split by the
    wrap into two partial tones), well under that for a signal whose dechirped power spreads over many bins (a strong FSK,
    FM or pulsed signal that only partly follows the chirp). 0 when the window holds no power over the noise. `var`
    scalar or per window (n,)."""
    xp = xp_of(P)
    M = P.shape[-1]
    nf = 2.0 * OS * M * xp.asarray(var, dtype=xp.float32)
    r = xp.arange(P.shape[0])
    am = xp.asarray(am)
    pk = P[r, am] + P[r, (am - 1) % M] + P[r, (am + 1) % M] - 3.0 * nf
    ex = xp.sum(P, axis=-1) - M * nf
    return xp.where(ex > 0, pk / xp.where(ex > 0, ex, 1.0), 0.0)


# ------------------------------------------------------------------------------------------ fused device kernels
# The device branch of folded_spectra, window_scores and base_downchirp: the same float32 arithmetic in two or three
# kernels around one FFT instead of about thirty launches and an index array of 8 bytes per sample (phase 8F5/6: LoRa's
# search calls them for 26 hypotheses, its frame sync and decoder a few times per (bw, sf)).
def _k(name, *spec):
    from .fsk_rows import kernel
    return kernel("css_" + name, *spec)


def _down_gpu(frac, M: int):
    import cupy as cp
    N = OS * M
    d = cp.empty((frac.shape[0], N), dtype=cp.complex64)
    _k("down", "raw float64 fr, int64 N, float64 M, float64 os", "complex64 d", """
        long long r = i / N;
        double t = (double)(i - r * N) / os, s, c;
        sincos(6.283185307179586 * (-0.5 * t + t * t / (2.0 * M) + fr[r] * t / M), &s, &c);
        d = complex<float>((float)c, (float)-s);""")(frac, N, float(M), float(OS), d)
    return d


def _folded_gpu(z, sf: int, st, rw, ref):
    """folded_spectra on the device; the FFT batch is rounded up (fsk_rows._round_up) so that few plans serve every call."""
    import cupy as cp

    from .fsk_rows import _round_up
    M = 1 << sf
    N, n = OS * M, int(st.shape[0])
    plans = cp.fft.config.get_plan_cache()
    if plans.get_size() < 256:                           # a search uses about sixty plans; CuPy keeps 16 and makes the rest anew
        plans.set_size(256)                              # (3 ms each on the GB10). Stage 1 sets the same size (measure_batch)
    seg = cp.empty((_round_up(n), N), dtype=cp.complex64)
    _k("dechirp", "raw complex64 z, raw int64 st, raw int64 rw, raw complex64 d, int64 n, int64 Nz, int64 N, int64 per", "complex64 s", """
        long long w = i / N, j = i - w * N;
        s = complex<float>(0.0f, 0.0f);
        if (w < n) {
            long long k = st[w] + j;
            if (k >= 0 && k < Nz) s = z[rw[w] * Nz + k] * d[per * w * N + j];
        }""")(cp.ascontiguousarray(z), st, rw, cp.ascontiguousarray(ref), n, int(z.shape[-1]), N, int(ref.ndim > 1), seg)
    X = fft_of(seg).fft(seg, axis=-1, overwrite_x=True)
    P = cp.empty((n, M), dtype=cp.float32)
    _k("fold", "raw complex64 X, int64 M", "float32 p", """
        long long w = i / M, k = 2 * w * M + (i - w * M);
        const complex<float> a = X[k], b = X[k + M];
        const float pa = a.real() * a.real() + a.imag() * a.imag(), pb = b.real() * b.real() + b.imag() * b.imag();
        p = pa + pb;""")(X, M, P)
    return P


_LOG10_P = r"""
/* log10_p_window in float32 (the first maximum of the window, its power and the sum of all) */
template<typename A> __device__ float css_score(A& P, long long w, long long M, long long* am, float* pk, double* tot) {
    long long k = 0;
    float m = P[w * M];
    double s = 0.0;
    for (long long j = 0; j < M; ++j) { const float v = P[w * M + j]; s += (double)v; if (v > m) { m = v; k = j; } }
    *am = k; *pk = m; *tot = s;
    const float rest = ((float)s - m) / (float)(M - 1), x = m / fmaxf(rest, 1e-30f), u = x / (float)(M - 1);
    const float lp = (float)log10((double)M) - (float)(2 * (M - 1)) * log10f(1.0f + u) + log10f(1.0f + 2.0f * x / (1.0f + u));
    return fminf(lp, 0.0f);
}
"""


def _scores_gpu(P):
    import cupy as cp
    n, M = P.shape
    am, lp = cp.empty(n, dtype=cp.int64), cp.empty(n, dtype=cp.float32)
    _k("scores", "raw float32 P, int64 M, int64 unused", "int64 am, float32 lp", "float pk; double t; long long a; lp = css_score(P, i, M, &a, &pk, &t); am = a;",
       _LOG10_P)(cp.ascontiguousarray(P), M, 0, am, lp)
    return am, lp


def scan_windows_gpu(P, var, lp_max: float, purity_min: float, floor: float, am, lp, hit) -> None:
    """window_scores and window_purity of every window at once, written into flat views: argmax, max(log10 p, floor)
    (float64) and whether the window is a hit (log10 p <= lp_max and purity >= purity_min). var: noise per window."""
    _k("scan", "raw float32 P, raw float32 var, int64 M, float32 osM, float32 lpm, float32 pmin, float64 floor", "int64 am, float64 lp, bool hit", """
        float pk; double t; long long a;
        const float l = css_score(P, i, M, &a, &pk, &t);
        const float nf = 2.0f * osM * var[i], ex = (float)t - (float)M * nf;
        const long long b = (long long)i * M;
        const float q = pk + P[b + (a + M - 1) % M] + P[b + (a + 1) % M] - 3.0f * nf;
        am = a; lp = fmax((double)l, floor);
        hit = l <= lpm && ex > 0.0f && q / ex >= pmin;""", _LOG10_P)(
        P, var, int(P.shape[-1]), np.float32(OS * P.shape[-1]), np.float32(lp_max), np.float32(purity_min), float(floor), am, lp, hit)


def runs(mask, val, min_len: int):
    """Runs of True along the last axis of `mask` (B, W) of at least min_len: (row (k,), start (k,), stop (k,), sum of
    `val` over the run in float64 (k,)), all on the device of `mask`, in row-major order."""
    xp = xp_of(mask)
    B, W = mask.shape
    m = xp.zeros((B, W + 2), dtype=xp.int8)
    m[:, 1:-1] = mask.astype(xp.int8)
    d = xp.diff(m, axis=1)                                             # (B, W + 1): +1 at a start, -1 past an end
    sr, sc = xp.nonzero(d == 1)
    er, ec = xp.nonzero(d == -1)                                       # same count, paired in row-major order
    cs = xp.zeros((B, W + 1), dtype=xp.float64)
    cs[:, 1:] = xp.cumsum(xp.where(mask, val, 0).astype(xp.float64), axis=1)
    keep = (ec - sc) >= min_len
    sr, sc, ec = sr[keep], sc[keep], ec[keep]
    return sr, sc, ec, cs[sr, ec] - cs[sr, sc]


def occupied_offset(x, fs: float, max_bw: float = 500e3, n_valid=None):
    """Per row of x (R, N): the middle of the occupied band around the centre (PSD of the row, ~1 kHz bins, smoothed over
    ~8 kHz; the contiguous region around the strongest point within +-max_bw/2 that stays above half the way from the
    floor to that point; a LoRa spectrum is flat-topped, its half-power edges are its band). 0 where the strongest point is
    less than 3 dB over the floor or the region is narrower than 30 kHz. (R,) float64 on the device."""
    x2 = _rows(x)
    xp = xp_of(x2)
    R = x2.shape[0]
    nfft = 1 << max(8, int(math.ceil(math.log2(fs / 1e3))))
    n = (x2.shape[-1] // nfft) * nfft
    if n < nfft:
        return xp.zeros(R, dtype=xp.float64)
    X = fft_of(x2).fft(x2[:, :n].reshape(R, -1, nfft), axis=-1)
    P = X.real ** 2 + X.imag ** 2
    if n_valid is not None:
        nb = xp.asarray(n_valid, dtype=xp.int64) // nfft
        P = P * (xp.arange(P.shape[1])[None, :] < nb[:, None])[:, :, None]
    P = xp.fft.fftshift(P.sum(axis=1).astype(xp.float64), axes=-1)
    f = xp.asarray(np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs)))
    k_s = max(1, int(round(8e3 / (fs / nfft))))
    cs = xp.cumsum(xp.pad(P, ((0, 0), (k_s // 2 + 1, k_s - k_s // 2)), mode="edge"), axis=1)
    Ps = (cs[:, k_s:k_s + nfft] - cs[:, :nfft]) / k_s
    floor = xp.median(Ps, axis=1)
    band = xp.abs(f) <= 0.5 * max_bw
    k = xp.argmax(xp.where(band[None, :], Ps, -1.0), axis=1)
    pk = Ps[xp.arange(R), k]
    hi = Ps >= (floor + 0.5 * (pk - floor))[:, None]
    lab = xp.cumsum(~hi, axis=1)                                     # contiguous True regions share a label
    region = hi & (lab == lab[xp.arange(R), k][:, None])
    fa = xp.min(xp.where(region, f[None, :], xp.inf), axis=1)
    fb = xp.max(xp.where(region, f[None, :], -xp.inf), axis=1)
    ok = (pk >= 2.0 * floor) & ((fb - fa) >= 30e3)
    return xp.where(ok, 0.5 * (fa + fb), 0.0)


def band_profile(x, fs: float, nfft: int):
    """Cumulative short-time power of each row: (R, T + 1, nfft) float64, frequencies fftshifted, T = N // nfft, so the
    mean PSD of [t0, t1) blocks is (C[:, t1] - C[:, t0]) / (t1 - t0)."""
    x2 = _rows(x)
    xp = xp_of(x2)
    R = x2.shape[0]
    T = x2.shape[-1] // nfft
    X = fft_of(x2).fft(x2[:, :T * nfft].reshape(R, T, nfft), axis=-1)
    P = xp.fft.fftshift((X.real ** 2 + X.imag ** 2).astype(xp.float64), axes=-1)
    C = xp.zeros((R, T + 1, nfft), dtype=xp.float64)
    C[:, 1:] = xp.cumsum(P, axis=1)
    return C
