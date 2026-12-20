"""Batched power spectra and spectral-line picking (the legacy `_welch`, `_baseline`, `_lines`, and the
occupied-bandwidth / centroid part of `modulation_features`).

    f, P = psd_welch(x, fs)                                 # legacy segment rule; dB with db=True
    base = baseline(P_db, w)                                # block-median baseline, interpolated
    freq, snr, n = find_lines(f, P_db, fmin, fmax)          # (B, max_lines), (B, max_lines), (B,)
    obw = occupied_bw(f, P_db, f_lim=1.25 * bw, noise_psd_lin=n0)
    fc = centroid(f, P_db, f_lim=1.25 * bw, noise_psd_lin=n0)

`psd_welch` is `scipy.signal.welch` (Hann, 50 % overlap, density scaling, `detrend=False` by default) on every
row: two-sided and fftshifted for complex input, one-sided for real input, exactly as the legacy `_welch` calls
it. Rows of a batch share N and so the segment length; rows of different useful length are handled with
`n_valid` (segments that run past a row's valid length are left out of its average).

`find_lines` reproduces `_lines`: SNR over the block-median baseline, peaks (scipy semantics, height and
distance 3) on the samples inside the band [fmin, fmax] (both sides for a two-sided spectrum, concatenated as the
legacy code does), then strongest first with peaks closer than `min_sep_hz` to a stronger one dropped. The band
and separation may differ per row. Results are padded to `max_lines` (frequency NaN, count per row), so no
host round trip is needed; `lines_row()` gives the legacy `[[f, snr_db], ...]` list of one row.
"""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host, xp_of
from ._util import db as _db
from ._util import fft_of, flat, is_scalar, per_row, scalar, unflat
from ._util import window as _get_window
from .peaks import find_peaks, select_greedy
from .segments import compact, segment_median


def legacy_nperseg(n: int) -> int:
    """The segment length the legacy `_welch` picks for n samples (0 below 64 samples: no spectrum)."""
    n = int(n)
    if n < 64:
        return 0
    nseg = 1 << min(18, int(math.floor(math.log2(max(n // 4, 2)))))
    nseg = max(nseg, 256) if n >= 256 else n
    return min(nseg, n)


def psd_freqs(nperseg: int, fs: float, onesided: bool, xp=np):
    """The frequency axis `psd_welch` returns (ascending; fftshifted for two-sided)."""
    if onesided:
        f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    else:
        f = np.fft.fftshift(np.fft.fftfreq(nperseg, 1.0 / fs))
    return f if xp is np else xp.asarray(f)


_POW64 = None


def _power64(X, xp):
    """|X|^2 in float64 of a complex64 spectrum (one fused pass on CuPy). The legacy `_welch` goes through
    scipy.signal.welch, whose float64 window promotes the data to complex128, so its periodogram never overflows;
    squaring complex64 in float32 does once |X| passes 1.8e19 (the y^4 spectrum of a strong int16-scaled emitter).
    psd_welch keeps the float32 power (unchanged results) and uses this only for a chunk that overflowed."""
    if xp is np:
        p = np.square(X.real, dtype=np.float64)
        p += np.square(X.imag, dtype=np.float64)
        return p
    global _POW64
    if _POW64 is None:
        import cupy as cp
        _POW64 = cp.ElementwiseKernel("T x", "float64 p", "double xr = (double)x.real(), xi = (double)x.imag(); p = xr * xr + xi * xi",
                                      "nacw_power64")
    return _POW64(X)


def psd_welch(x, fs: float, nfft: int | None = None, overlap: float = 0.5, window="hann",
              onesided: bool | None = None, detrend: bool | str = False, n_valid=None, db: bool = False,
              max_bytes: int = 1 << 29, nperseg: int | None = None, noverlap: int | None = None):
    """Welch power spectral density of every row of `(..., N)` x. Returns `(f (F,), P (..., F))`, P linear
    (V^2/Hz) or in dB with `db=True`. `nfft` (alias `nperseg`) is the segment length; None applies the legacy
    rule (`legacy_nperseg`), which returns an empty spectrum below 64 samples. Segments overlap by
    `int(nfft * overlap)` samples (or `noverlap`; the legacy 50 % is nfft // 2). `window` is a
    scipy.signal.get_window name or an array. `detrend="constant"` removes each segment's mean (scipy's default,
    used by the legacy carrier-offset estimator); the measurement code used `detrend=False`."""
    if nperseg is None:
        nperseg = nfft
    xp = xp_of(x)
    F = fft_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    cplx = bool(xp.iscomplexobj(x2))
    if onesided is None:
        onesided = not cplx
    if cplx and onesided:
        raise ValueError("a one-sided spectrum needs real input")
    if nperseg is None:
        nperseg = legacy_nperseg(N)
    nperseg = min(int(nperseg), N)
    if nperseg <= 0:
        return xp.zeros(0), unflat(xp.zeros((B, 0), dtype=xp.float32), bshape)
    if noverlap is None:
        noverlap = nperseg // 2 if overlap == 0.5 else int(nperseg * overlap)
    noverlap = int(noverlap)
    step = nperseg - noverlap
    nseg = (N - nperseg) // step + 1
    win_h = _get_window(window, nperseg, np, np.float64)
    scale = 1.0 / (fs * float(np.sum(win_h * win_h)))
    win = _get_window(window, nperseg, xp, np.float32)
    nf = nperseg // 2 + 1 if onesided else nperseg
    dt = xp.complex64 if cplx else xp.float32
    xs = x2.astype(dt, copy=False)
    if not xs.flags.c_contiguous:
        xs = xp.ascontiguousarray(xs)
    if n_valid is None:
        cnt = None
    else:
        nv = xp.minimum(per_row(n_valid, B, xp, xp.int64), N)
        cnt = xp.clip((nv - nperseg) // step + 1, 0, nseg)
    acc = xp.zeros((B, nf), dtype=xp.float64)
    item = xs.itemsize
    seg_bytes = B * nperseg * 16
    chunk = max(1, int(max_bytes // max(seg_bytes, 1)))
    for s0 in range(0, nseg, chunk):
        ns = min(chunk, nseg - s0)
        view = xp.lib.stride_tricks.as_strided(xs[:, s0 * step:], shape=(B, ns, nperseg),
                                                strides=(xs.strides[0], step * item, item))
        seg = view
        if detrend in ("constant", True):
            seg = seg - seg.mean(axis=-1, keepdims=True)
        seg = seg * win
        X = F.rfft(seg, axis=-1) if onesided else F.fft(seg, axis=-1)
        with np.errstate(over="ignore", invalid="ignore"):           # an overflow is detected and redone below
            p = X.real * X.real + X.imag * X.imag      # float32, as phase 1A (bit-identical for every finite case)
        if X.dtype in (xp.complex64,) and not bool(xp.isfinite(p).all()):
            p = _power64(X, xp)                         # overflowed: the whole chunk in float64, as scipy computes it
        if cnt is not None:
            k = xp.arange(s0, s0 + ns, dtype=xp.int64)[None, :, None]
            p = xp.where(k < cnt[:, None, None], p, 0)
        acc += p.sum(axis=1, dtype=xp.float64)
    denom = (cnt.astype(xp.float64) if cnt is not None else float(nseg))
    if cnt is not None:
        P = acc / xp.maximum(denom, 1.0)[:, None]
    else:
        P = acc / denom
    P *= scale
    if onesided:
        if nperseg % 2:
            P[:, 1:] *= 2
        else:
            P[:, 1:-1] *= 2
    else:
        P = F.fftshift(P, axes=-1)
    P = P.astype(xp.float32)
    if db:
        P = _db(P, xp).astype(xp.float32)
    return psd_freqs(nperseg, fs, onesided, xp), unflat(P, bshape)


# ------------------------------------------------------------------------------------------------ scipy's welch, batched
_SCIPY_WELCH_EXACT: list[bool] = []


def scipy_welch_twosided(x, fs: float, nperseg: int, max_bytes: int = 1 << 27):
    """`scipy.signal.welch(x, fs=fs, nperseg=nperseg, return_onesided=False)` of a 1-d complex NumPy array, bit for
    bit, with the segments transformed as batches. SciPy 1.18 computes welch through ShortTimeFFT.stft_detrend, which
    detrends and transforms one segment per Python iteration (17 us a segment: 0.3 s for 2^21 samples in 128-sample
    segments); here the same segments (the same padding, `k_offset` and hop), the same per-segment mean removal, the
    same scaled window and the same FFT run on a 2-d view, the spectrogram is laid out as SciPy lays it out (frequency
    x segment) and averaged along the same axis. The first call checks the result against scipy.signal.welch on a
    random record and every later call falls back to scipy when that check failed (another SciPy version)."""
    import scipy.signal as sps
    x = np.asarray(x)
    if not _SCIPY_WELCH_EXACT:
        rng = np.random.default_rng(0)
        z = (rng.standard_normal(5003) + 1j * rng.standard_normal(5003)).astype(np.complex64) + np.complex64(0.3)
        try:
            ok = all(np.array_equal(sps.welch(z, fs=2.0, nperseg=n, return_onesided=False)[1], _welch_twosided(z, 2.0, n, max_bytes)[1])
                     for n in (64, 128, 4096))
        except Exception:  # noqa: BLE001  (SciPy internals moved)
            ok = False
        _SCIPY_WELCH_EXACT.append(bool(ok))
    if x.ndim != 1 or not np.iscomplexobj(x) or int(nperseg) > x.shape[-1] or not _SCIPY_WELCH_EXACT[0]:
        return sps.welch(x, fs=fs, nperseg=nperseg, return_onesided=False)
    return _welch_twosided(x, fs, int(nperseg), max_bytes)


def _welch_twosided(x, fs: float, nperseg: int, max_bytes: int):
    """The body of scipy_welch_twosided (scipy.signal.csd(x, x) with its defaults: periodic Hann, noverlap nperseg // 2,
    detrend "constant", density scaling, mean over segments, the result cast to the input's complex type, real part)."""
    from scipy.signal import ShortTimeFFT, get_window
    import scipy.fft as sfft
    n = x.shape[-1]
    noverlap = nperseg // 2
    sft = ShortTimeFFT(get_window("hann_periodic", nperseg), nperseg - noverlap, fs, fft_mode="twosided", mfft=nperseg,
                       scale_to="psd", phase_shift=None)
    hop, m = sft.hop, sft.m_num
    p1, k_offset = (n - noverlap) // hop, nperseg // 2
    n1 = p1 * hop
    k0 = -sft.m_num_mid + k_offset
    k1 = k0 + n1 + m
    i0, i1 = max(k0, 0), min(k1, n)
    x1 = np.pad(x[i0:i1], [(-min(k0, 0), max(k1 - n, 0))], mode="constant", constant_values=(0, 0))
    nseg = len(range(0, n1, hop))
    wc = sft.win.conj()
    S = np.zeros((sft.f_pts, nseg), dtype=complex)
    step = max(1, int(max_bytes) // (16 * m))
    for s0 in range(0, nseg, step):
        s1 = min(nseg, s0 + step)
        seg = np.lib.stride_tricks.as_strided(x1[s0 * hop:], shape=(s1 - s0, m), strides=(hop * x1.itemsize, x1.itemsize))
        seg = seg - np.mean(seg, axis=-1, keepdims=True)
        S[:, s0:s1] = sfft.fft(seg * wc, m, axis=-1).T
    P = S.real ** 2 + S.imag ** 2
    P = P.mean(axis=-1) if P.shape[-1] > 1 else np.reshape(P, P.shape[:-1])
    return sft.f, P.astype(np.result_type(x, np.complex64)).real


# ------------------------------------------------------------------------------------------------ baseline
def _interp_blocks(med, w, M: int, xp):
    """np.interp(arange(M), (arange(nb) + 0.5) * w, med) for every row; `med` (B, nb) with NaN padding past
    each row's own nb, `w` (B,) block widths, nb per row inferred from the NaNs."""
    B, nbmax = med.shape
    valid = ~xp.isnan(med)
    nb = valid.sum(axis=1).astype(xp.int64)
    medf = xp.where(valid, med, 0).astype(xp.float64)
    wf = w.astype(xp.float64)[:, None]
    j = xp.arange(M, dtype=xp.float64)[None, :]
    u = xp.floor(j / wf - 0.5).astype(xp.int64)
    k = xp.clip(u, 0, xp.maximum(nb - 2, 0)[:, None])
    d0 = xp.take_along_axis(medf, k, axis=1)
    d1 = xp.take_along_axis(medf, xp.minimum(k + 1, nbmax - 1), axis=1)
    x0 = (k.astype(xp.float64) + 0.5) * wf
    slope = (d1 - d0) / wf
    out = slope * (j - x0) + d0
    first = medf[:, :1]
    last = xp.take_along_axis(medf, xp.maximum(nb - 1, 0)[:, None], axis=1)
    out = xp.where(j <= 0.5 * wf, first, out)
    out = xp.where(j >= (nb[:, None].astype(xp.float64) - 0.5) * wf, last, out)
    return out


def _interp(med, w, M: int, xp):
    """_interp_blocks, as one CUDA kernel on CuPy (bit-identical, see peaks_gpu)."""
    if xp is not np:
        from . import peaks_gpu
        return peaks_gpu.interp_blocks(med, w, M)
    return _interp_blocks(med, w, M, xp)


def baseline(P_db, w, n_valid=None):
    """The legacy block-median baseline of every row: medians of consecutive blocks of `w` samples (at least
    8; a trailing partial block is ignored), linearly interpolated between block centres and held constant
    beyond the first and last centre. `w` and the valid length may differ per row (positions past a row's
    valid length are then undefined)."""
    xp = xp_of(P_db)
    P2, bshape = flat(P_db)
    B, M = P2.shape
    if M == 0:
        return P_db.copy()
    if is_scalar(w) and n_valid is None:
        w = max(8, int(scalar(w)))
        nb = max(1, M // w)
        if nb * w > M:                                  # shorter than one block: one median of everything
            med = xp.median(P2, axis=1)[:, None]
            w_eff = M
        else:
            med = xp.median(P2[:, : nb * w].reshape(B, nb, w), axis=2)
            w_eff = w
        out = _interp(med, xp.full(B, w_eff, dtype=xp.int64), M, xp)
        return unflat(out.astype(P2.dtype), bshape)
    wr = xp.maximum(per_row(w, B, xp, xp.int64), 8)
    nv = xp.full(B, M, dtype=xp.int64) if n_valid is None else xp.minimum(per_row(n_valid, B, xp, xp.int64), M)
    nb = xp.maximum(nv // wr, 1)
    short = nb * wr > nv
    wr = xp.where(short, xp.maximum(nv, 1), wr)
    total = int(nb.sum())
    rows = xp.repeat(xp.arange(B, dtype=xp.int64), nb)
    first = xp.cumsum(nb) - nb
    kk = xp.arange(total, dtype=xp.int64) - first[rows]
    start = kk * wr[rows]
    end = start + wr[rows]
    med = segment_median(P2.astype(xp.float32), rows, start, end).astype(xp.float64)
    nbmax = int(nb.max())
    medp = xp.full((B, nbmax), np.nan, dtype=xp.float64)
    medp[rows, kk] = med
    out = _interp(medp, wr, M, xp)
    return unflat(out.astype(P2.dtype), bshape)


# ------------------------------------------------------------------------------------------------ lines
def find_lines(f, P_db, fmin, fmax, min_snr_db: float = 8.0, max_lines: int = 4, exclude_dc_hz=0.0,
               min_sep_hz=None, base_w: int | None = None):
    """Spectral lines of every row of `(..., F)` P_db (dB) over the axis `f` (F,): returns
    `(freq (..., max_lines), snr_db (..., max_lines), count (...))`, strongest first, NaN padded.
    `fmin`, `fmax`, `exclude_dc_hz`, `min_sep_hz` may be per-row arrays. Default separation: the legacy
    max(25 bins, 0.004 fmax)."""
    xp = xp_of(P_db)
    P2, bshape = flat(P_db)
    B, M = P2.shape
    K = int(max_lines)
    freq = xp.full((B, K), np.nan, dtype=xp.float64)
    snr_o = xp.full((B, K), np.nan, dtype=xp.float64)
    count = xp.zeros(B, dtype=xp.int64)
    if M < 32 or K <= 0:
        return unflat(freq, bshape), unflat(snr_o, bshape), unflat(count, bshape)
    f = xp.asarray(f, dtype=xp.float64)
    base = baseline(P2, max(8, M // 300) if base_w is None else base_w)
    snr = (P2.astype(xp.float64) - base.astype(xp.float64))
    af = xp.abs(f)
    df = xp.abs(f[1] - f[0])                          # stays on the device
    shared = is_scalar(fmin) and is_scalar(fmax) and is_scalar(exclude_dc_hz)
    if shared:
        sel = (af >= scalar(fmin)) & (af <= scalar(fmax)) & (af > scalar(exclude_dc_hz))
        idx = xp.nonzero(sel)[0]
        if idx.shape[0] == 0:
            return unflat(freq, bshape), unflat(snr_o, bshape), unflat(count, bshape)
        s = snr[:, idx]
        fs_ = xp.broadcast_to(f[idx][None, :], s.shape)
        nv = None
    else:
        lo = per_row(fmin, B, xp)[:, None]
        hi = per_row(fmax, B, xp)[:, None]
        ex = per_row(exclude_dc_hz, B, xp)[:, None]
        sel = (af[None, :] >= lo) & (af[None, :] <= hi) & (af[None, :] > ex)
        s, nv = compact(snr, sel)
        fs_, _ = compact(xp.broadcast_to(f[None, :], (B, M)), sel)
        if s.shape[1] == 0:
            return unflat(freq, bshape), unflat(snr_o, bshape), unflat(count, bshape)
    pk = find_peaks(s, height=min_snr_db, distance=3, n_valid=nv)
    if min_sep_hz is None:
        sep = xp.maximum(25 * df, 0.004 * per_row(fmax, B, xp))
    else:
        sep = per_row(min_sep_hz, B, xp)
    idx_k, count = select_greedy(s, pk, K, coord=fs_, sep=sep, tie="first")
    ok = idx_k >= 0
    ic = xp.maximum(idx_k, 0)
    freq = xp.where(ok, xp.take_along_axis(fs_, ic, axis=1), np.nan)
    snr_o = xp.where(ok, xp.take_along_axis(s, ic, axis=1), np.nan)
    return unflat(freq, bshape), unflat(snr_o, bshape), unflat(count, bshape)


def lines_row(freq, snr_db, count, row=None, ndigits: int = 1) -> list[list[float]]:
    """The legacy `[[f_hz, snr_db], ...]` form of one row of `find_lines` output (host copy)."""
    fr, sn, ct = to_host(freq), to_host(snr_db), to_host(count)
    if row is not None:
        fr, sn, ct = fr[row], sn[row], ct[row]
    n = int(ct)
    return [[float(fr[i]), float(round(float(sn[i]), ndigits))] for i in range(n)]


# ------------------------------------------------------------------------------------------------ shape
def _band_lin(f, P_db, f_lim, noise_psd_lin, xp):
    P2, bshape = flat(P_db)
    B, M = P2.shape
    f = xp.asarray(f, dtype=xp.float64)
    win = xp.abs(f)[None, :] <= per_row(f_lim, B, xp)[:, None] if f_lim is not None else xp.ones((B, M), dtype=bool)
    lin = 10.0 ** (P2.astype(xp.float64) / 10.0) - per_row(noise_psd_lin, B, xp)[:, None]
    lin = xp.where(win, xp.maximum(lin, 0.0), 0.0)
    return f, lin, win, bshape


def occupied_bw(f, P_db, f_lim=None, frac: float = 0.99, noise_psd_lin=0.0):
    """Occupied bandwidth (Hz) of every row: the span between the (1 - frac) / 2 and (1 + frac) / 2 points of
    the cumulative noise-subtracted power inside |f| <= f_lim (legacy `obw99_hz` for frac = 0.99). NaN when
    nothing is above the noise."""
    xp = xp_of(P_db)
    f, lin, win, bshape = _band_lin(f, P_db, f_lim, noise_psd_lin, xp)
    tot = lin.sum(axis=1)
    c = xp.cumsum(lin, axis=1) / xp.where(tot > 0, tot, 1.0)[:, None]
    qlo, qhi = (1.0 - frac) / 2.0, 1.0 - (1.0 - frac) / 2.0
    first = xp.argmax(win, axis=1)
    nwin = win.sum(axis=1)
    i_lo = first + ((c < qlo) & win).sum(axis=1)
    i_hi = first + ((c < qhi) & win).sum(axis=1)
    last = first + nwin - 1
    i_lo = xp.minimum(i_lo, last)
    i_hi = xp.minimum(i_hi, last)
    out = f[i_hi] - f[i_lo]
    return unflat(xp.where(tot > 0, out, np.nan), bshape)


def centroid(f, P_db, f_lim=None, noise_psd_lin=0.0):
    """Power-weighted mean frequency (Hz) of the noise-subtracted spectrum inside |f| <= f_lim (legacy
    `centroid_hz`). NaN when nothing is above the noise."""
    xp = xp_of(P_db)
    f, lin, win, bshape = _band_lin(f, P_db, f_lim, noise_psd_lin, xp)
    tot = lin.sum(axis=1)
    out = (lin * f[None, :]).sum(axis=1) / xp.where(tot > 0, tot, 1.0)
    return unflat(xp.where(tot > 0, out, np.nan), bshape)
