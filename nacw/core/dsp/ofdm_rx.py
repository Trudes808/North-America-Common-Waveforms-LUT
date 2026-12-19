"""Batched CP-OFDM receive engine: synchronisation, symbol extraction, channel estimation, one-tap equalisation and
pilot phase tracking for any numerology (Wi-Fi 20 / 10 / 5 MHz, LTE, NR, DVB-T, ...), on NumPy or CuPy.

    cs = cp_sync(x, nfft=128, cp=(10, 9, 9, 9, 9, 9, 9), fs=1.92e6)        # van de Beek timing + fractional CFO
    rs = repeat_sync(x, period=16, window=48, fs=20e6)                      # Schmidl-Cox plateau (Wi-Fi L-STF)
    fo, nc = lag_cfo(x, start, lag=64, length=64, fs=20e6)                  # CFO from a repeated block (L-LTF)
    ft = fine_sync(x, templates, center=c, half_width=32, shifts=range(-2, 3), nfft=128, fs=fs)
    g, ok = extract_symbols(x, start, n_sym, nfft, cp, cfo_hz=f, fs=fs, used_bins=bins, backoff=4)
    H, nv = channel_from_training(g_ltf, known)                             # whole training symbols (L-LTF)
    H, h_ls, ok = channel_from_pilots(g, bins, ref_syms, ref_cols, ref_values)   # scattered pilots (CRS, DM-RS)
    xe, nvar = equalize(g, H, noise_var=nv)                                 # ZF / MMSE + per-RE noise variance
    xe, cpe, slope = track_common_phase(xe, pilot_cols, pilot_values, weights=abs(H) ** 2)
    q = reference_quality(xe[..., cols], expected)                          # EVM, SNR, normalised correlation
    c = pilot_coherence(h_ls_per_hypothesis)                                # which pilot sequence fits

This module is the receiver. `ofdm.cp_autocorr` (stage 1) blindly MEASURES an unknown numerology; everything here
assumes the numerology is known (it is a stage-2 / stage-3 tool) and takes the known symbols and pilot values as
arguments (`nacw.core.seq` generates them), so it holds no standard's constants.

Conventions
-----------
* Signals are `(..., N)` complex rows; leading axes are a batch. Per-row parameters (start index, CFO, window
  centre) are scalars or arrays of the batch shape. float32 / complex64 for signal arrays; per-row CFOs are
  float64 (tiny arrays). Ragged results are padded (-1 / NaN / 0) and come with a mask or count.
* Sample indices are absolute positions in the row. `start` of a symbol block = the first sample of the CP of
  its first symbol. The CP pattern `cp` is an int or a sequence repeated per symbol (LTE at 1.92 MSps:
  `(10, 9, 9, 9, 9, 9, 9)`); symbol i of a block uses `cp[(first + i) % len(cp)]` (see `symbol_layout`).
* CFO sign: x[n] = s[n] exp(+j 2 pi f n / fs) has CFO +f Hz; correction multiplies by exp(-j 2 pi f n / fs) with
  n the ABSOLUTE sample index, so grids extracted from the same row with different starts share one phase
  reference (`resample.mix(x, -f, fs)` does the same on a whole row).
* Frequency grids: forward FFT without scaling (`fft_of(x).fft`), so a transmitter that used an IFFT scaled 1/N
  (scipy / IEEE Annex I) gets its frequency-domain values back. FFT order: bin k at index k mod nfft. A grid's
  columns are either the nfft FFT bins (FFT order) or the `used_bins` map (signed bins in the given order;
  channel interpolation needs that order to be ascending, e.g. -26..-1, 1..26 for 802.11a).
* Integer CFO: `shifts` are subcarrier offsets k; hypothesis k means the received signal carries an extra
  exp(+j 2 pi k n / nfft). Total CFO = fractional + k * fs / nfft (+ any residual estimate).
* Noise variance: per RE of the received grid (FFT unscaled: time-domain AWGN of variance s2 per sample gives
  nfft * s2 per RE). After equalisation `equalize` returns it on the scale of the transmitted constellation,
  which is what `qam.demap_soft(noise_var=...)` takes.

Design choices
--------------
* CP metric (van de Beek, Sandell, Borjesson, IEEE Trans. SP 45(7) 1997, eq. 6-8): gamma(n) = sum over the CP
  window of x[n+k] conj(x[n+k+nfft]), Phi(n) = half the energy of both windows, Lambda = |gamma| - rho Phi,
  CFO = -angle(gamma) fs / (2 pi nfft). With a CP pattern the windows of the pattern's symbols are summed
  coherently (gamma has the same phase on every symbol: it only depends on the CFO), and the sum is folded
  modulo the pattern period, so all symbols of the row contribute. Implementation: the lag products and the
  energy are folded first (one float32 pass over the row), then the CP-window sums of all pattern symbols are
  one cyclic cross-correlation of the folded (B, P) arrays with the 0/1 window indicator, through the FFT (no
  float64 cumulative sum over the row: float64 is slow on the target GPU).
* Schmidl-Cox (IEEE Trans. Comm. 45(12) 1997): P(d) = sum_W x[d+m+L] conj(x[d+m]), R(d) = sum_W |x[d+m+L]|^2,
  M = |P|^2 / R^2; CFO = angle(P) fs / (2 pi L) averaged over the detected plateau. Moving sums through
  `filters.moving_sum` (float64 / complex128 cumulative sums, so long rows do not lose precision).
* Integer CFO is searched in the TIME domain: every template is multiplied by the shift phasor
  exp(j 2 pi k n / nfft) and the whole bank (templates x shifts) is correlated in one batched FFT correlation
  (`correlate.xcorr_bank`). This is chosen over FFT-of-the-received-symbol correlation because timing and integer
  CFO are then found jointly, before the FFT window position is known; it costs one inverse FFT per hypothesis
  over the searched window (small when a window around a coarse estimate is searched).
* Channel interpolation across frequency is linear in the complex value between neighbouring pilots, with flat
  (nearest-pilot, default) or linear extrapolation at the band edges; across symbols linear, nearest or mean.
  Per-row pilot positions (PCI-dependent shifts) are supported through one flat sort and one searchsorted over
  row-offset keys (no per-row loop, no 2-D sort).

Sources: the algorithms above (van de Beek et al. 1997; Schmidl and Cox 1997); the textbook LS / ZF / MMSE
one-tap equaliser and pilot CPE estimate. The NumPy tests (tests/engines/test_ofdm_rx*.py) check each piece
against exact synthetic cases and run the Wi-Fi, LTE and NR receive chains end to end.

Constants: none of any standard. The only numeric constants are the defaults of tuning parameters
(threshold 0.5 for the Schmidl-Cox plateau, rho = 1, the 1.5 noise factor of the second-difference estimator,
which is derived in `pilot_noise_var`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import xp_of
from ._util import fft_of, flat, per_row, unflat
from .correlate import xcorr_bank
from .filters import moving_sum

_TWO_PI = 2.0 * math.pi


# ============================================================================================ host helpers
def _cp_pattern(cp) -> tuple:
    if np.ndim(cp) == 0:
        pat = (int(cp),)
    else:
        pat = tuple(int(v) for v in np.asarray(cp).reshape(-1))
    if not pat or min(pat) < 0:
        raise ValueError("cp must be a non-negative length or a non-empty sequence of them")
    return pat


@dataclass(frozen=True)
class Layout:
    """Sample positions of `n_sym` consecutive OFDM symbols, relative to the CP start of the first one (host)."""
    cp_len: np.ndarray        # (n_sym,) int64 CP length of every symbol
    cp_start: np.ndarray      # (n_sym,) int64 first sample of every symbol's CP
    useful_start: np.ndarray  # (n_sym,) int64 first sample of every symbol's useful part (= cp_start + cp_len)
    total: int                # samples spanned by the block


@lru_cache(maxsize=256)
def _layout(n_sym: int, nfft: int, pat: tuple, first: int) -> Layout:
    if n_sym < 1:
        raise ValueError("n_sym must be >= 1")
    i = (first + np.arange(n_sym)) % len(pat)
    cpl = np.asarray(pat, dtype=np.int64)[i]
    lens = cpl + nfft
    cs = np.zeros(n_sym, dtype=np.int64)
    cs[1:] = np.cumsum(lens)[:-1]
    us = cs + cpl
    for a in (cpl, cs, us):
        a.setflags(write=False)
    return Layout(cpl, cs, us, int(lens.sum()))


def symbol_layout(n_sym: int, nfft: int, cp, first: int = 0) -> Layout:
    """Positions of `n_sym` symbols whose CPs follow the pattern `cp` starting at pattern index `first`
    (e.g. `symbol_layout(14, 128, (10, 9, 9, 9, 9, 9, 9))` is one LTE subframe at 1.92 MSps: total 1920)."""
    return _layout(int(n_sym), int(nfft), _cp_pattern(cp), int(first))


_DEV_CACHE: dict = {}


def _on_xp(host: np.ndarray, xp, key):
    """A small host constant in namespace `xp` (device copies cached per key and device)."""
    if xp is np:
        return host
    k = (key, xp.cuda.Device().id)
    a = _DEV_CACHE.get(k)
    if a is None:
        a = xp.asarray(host)
        if len(_DEV_CACHE) > 256:
            _DEV_CACHE.pop(next(iter(_DEV_CACHE)))
        _DEV_CACHE[k] = a
    return a


@lru_cache(maxsize=64)
def _cp_window_spectra(P: int, nfft: int, pat: tuple):
    """conj(FFT) (full and one-sided) of the 0/1 indicator of the CP windows over one pattern period."""
    lay = _layout(len(pat), nfft, pat, 0)
    w = np.zeros(P, dtype=np.float64)
    for s, c in zip(lay.cp_start, lay.cp_len):
        w[int(s): int(s) + int(c)] = 1.0
    Wc = np.conj(np.fft.fft(w)).astype(np.complex64)
    Wr = np.conj(np.fft.rfft(w)).astype(np.complex64)
    for a in (Wc, Wr):
        a.setflags(write=False)
    return Wc, Wr


@lru_cache(maxsize=64)
def _backoff_phasor(nfft: int, b: int) -> np.ndarray:
    k = np.arange(nfft, dtype=np.float64)
    p = np.exp(1j * _TWO_PI * k * b / nfft).astype(np.complex64)
    p.setflags(write=False)
    return p


def _flat_k(a, k: int):
    """`(..., d1..dk)` -> `((B, d1..dk), batch_shape)`."""
    bshape = a.shape[: a.ndim - k]
    B = int(np.prod(bshape, dtype=np.int64)) if bshape else 1
    return a.reshape((B,) + a.shape[a.ndim - k:]), bshape


def _rows(a, B: int, k: int, xp, dtype):
    """An array shared by all rows (exactly k dims) or one per row (batch + k dims) as `(B, d1..dk)`."""
    a = xp.asarray(a, dtype=dtype)
    if a.ndim == k:
        return xp.broadcast_to(a[None], (B,) + a.shape)
    return a.reshape((B,) + a.shape[a.ndim - k:])


def _gather(x2, idx):
    """`x2[b, idx[b, ...]]` with out-of-range indices giving 0: `(values, in_range)`."""
    xp = xp_of(x2)
    B, N = x2.shape
    shp = idx.shape
    i2 = idx.reshape(B, -1)
    ok = (i2 >= 0) & (i2 < N)
    v = xp.take_along_axis(x2, xp.clip(i2, 0, N - 1), axis=1)
    v = xp.where(ok, v, 0).astype(x2.dtype, copy=False)
    return v.reshape(shp), ok.reshape(shp)


def _prefix(a, dtype):
    """`(B, M)` -> `(B, M + 1)` cumulative sum with a leading 0, accumulated in `dtype`."""
    xp = xp_of(a)
    c = xp.empty((a.shape[0], a.shape[1] + 1), dtype=dtype)
    c[:, 0] = 0
    xp.cumsum(a, axis=1, dtype=dtype, out=c[:, 1:])
    return c


# ============================================================================================ 1. CP timing / CFO
@dataclass
class CpSync:
    start: object      # (...,) int64 in [0, period): CP start of a symbol that begins the CP pattern (first match)
    cfo_hz: object     # (...,) float64 fractional CFO, |cfo| <= fs / (2 nfft)
    metric: object     # (...,) float32 |Gamma| / Phi at `start`: the CP correlation coefficient (1 = clean)
    period: int        # pattern period in samples (sum of nfft + cp over the pattern)
    n_periods: int     # periods folded
    lam: object = None  # (..., period) float32 Lambda(theta) when return_metric


def cp_sync(x, nfft: int, cp, fs: float, rho: float = 1.0, max_periods: int | None = None,
            return_metric: bool = False) -> CpSync:
    """Maximum-likelihood CP timing and fractional CFO (van de Beek) of every row of `(..., N)` x.

    For every candidate CP start theta of the first symbol of the CP pattern, Gamma(theta) sums gamma over the
    CP windows of all the pattern's symbols, and over every repetition of the pattern in the row (folding
    modulo the pattern period P); Phi likewise sums the energy term. Lambda = |Gamma| - rho Phi
    (rho = SNR / (SNR + 1); 1 for high SNR). Returns the argmax in [0, P) and CFO = -angle(Gamma) fs / (2 pi nfft).
    With a regular CP (scalar `cp`) P = nfft + cp and `start` is a symbol boundary. With a pattern whose lengths
    differ only slightly (LTE 10 / 9) the pattern start is weakly determined: `start` is always a symbol
    boundary, the pattern phase may be off by whole symbols at low SNR (resolve it with `fine_sync`).
    `max_periods` limits the folded span (from the row start)."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    nfft = int(nfft)
    pat = _cp_pattern(cp)
    if min(pat) < 1:
        raise ValueError("cp_sync needs a CP of at least one sample on every symbol")
    lay = symbol_layout(len(pat), nfft, pat)
    P = lay.total
    M = N - nfft                                       # number of lag products x[n] conj(x[n + nfft])
    if max_periods is not None:
        M = min(M, int(max_periods) * P + max(pat))
    if M < max(pat):
        raise ValueError("rows too short for one CP window at lag nfft")
    xs = x2.astype(xp.complex64, copy=False)
    a = xs[:, :M]
    b = xs[:, nfft: nfft + M]
    n_per = -(-M // P)
    # Fold the lag products and the energy term modulo the period FIRST (one pass over the row, float32), then
    # take the CP-window sums on the small folded (B, P) arrays, cyclically: a window that crosses the fold
    # boundary continues into the next period, which is the same sum as windowing before folding (up to the
    # partial first / last period). This avoids a float64 cumulative sum over the whole row (slow on the GPU).
    pe = xp.zeros((B, n_per * P), dtype=xp.complex64)
    pe[:, :M] = a * xp.conj(b)
    ee = xp.zeros((B, n_per * P), dtype=xp.float32)
    ee[:, :M] = 0.5 * ((a.real * a.real + a.imag * a.imag) + (b.real * b.real + b.imag * b.imag))
    Fp = pe.reshape(B, n_per, P).sum(axis=1)
    Fe = ee.reshape(B, n_per, P).sum(axis=1)
    del pe, ee
    # Gamma(theta) = sum_psi w[psi] Fp[(theta + psi) mod P], w = 1 on the CP windows of the pattern: one cyclic
    # cross-correlation per row through the FFT (all pattern symbols at once).
    F = fft_of(Fp)
    Wc, Wr = _cp_window_spectra(P, nfft, pat)
    gam = F.ifft(F.fft(Fp, axis=1) * _on_xp(Wc, xp, ("cpw", P, nfft, pat)), axis=1).astype(xp.complex64)
    phi = F.irfft(F.rfft(Fe, axis=1) * _on_xp(Wr, xp, ("cpwr", P, nfft, pat)), n=P, axis=1).astype(xp.float32)
    lam = (xp.abs(gam) - np.float32(rho) * phi).astype(xp.float32)
    th = xp.argmax(lam, axis=1)
    gh = xp.take_along_axis(gam, th[:, None], axis=1)[:, 0]
    ph = xp.take_along_axis(phi, th[:, None], axis=1)[:, 0]
    cfo = -xp.angle(gh).astype(xp.float64) * (float(fs) / (_TWO_PI * nfft))
    metric = (xp.abs(gh) / xp.where(ph > 0, ph, np.inf)).astype(xp.float32)
    U = lambda v: unflat(v, bshape)  # noqa: E731
    return CpSync(U(th.astype(xp.int64)), U(cfo), U(metric), P, int(n_per), U(lam) if return_metric else None)


# ============================================================================================ 2. Schmidl-Cox
@dataclass
class RepeatSync:
    found: object      # (...,) bool: a run of >= min_run samples with M >= threshold exists
    start: object      # (...,) int64 first d of the first such run (-1 when not found)
    end: object        # (...,) int64 one past the last d of that run (-1 when not found)
    cfo_hz: object     # (...,) float64 angle(sum of P over the run) fs / (2 pi L) (NaN when not found / no fs)
    metric: object     # (...,) float32 mean M over the run (0 when not found)
    m: object = None   # (..., N - L - W + 1) float32 the timing metric M(d) when return_metric


def repeat_sync(x, period: int, window: int, fs: float | None = None, threshold: float = 0.5,
                min_run: int | None = None, return_metric: bool = False) -> RepeatSync:
    """Schmidl-Cox detection of a preamble that repeats with `period` L samples (Wi-Fi L-STF: L = 16 at 20 MSps,
    window W = 48 or 64) in every row of `(..., N)` x. P(d) = sum_{m<W} x[d+m+L] conj(x[d+m]),
    R(d) = sum_{m<W} |x[d+m+L]|^2, M(d) = |P|^2 / R^2 (0..1, 1 on a clean repetition). The plateau is the first
    run of at least `min_run` (default L) consecutive d with M >= threshold; its start is a coarse timing
    estimate (it rises within about W samples before the true start in noise) and the CFO is
    angle(sum P over the run) fs / (2 pi L), unambiguous for |CFO| < fs / (2 L)."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    L, W = int(period), int(window)
    D = N - L - W + 1
    if D < 1:
        raise ValueError("rows shorter than period + window")
    xs = x2.astype(xp.complex64, copy=False)
    late = xs[:, L:]
    prod = late * xp.conj(xs[:, : N - L])
    pw = late.real * late.real + late.imag * late.imag
    Pd = moving_sum(prod, W).astype(xp.complex64)
    Rd = moving_sum(pw, W).astype(xp.float32)
    del prod, pw
    num = Pd.real * Pd.real + Pd.imag * Pd.imag
    den = Rd * Rd
    m = xp.where(den > 0, num / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    mask = m >= np.float32(threshold)
    r = int(min(max(int(min_run or L), 1), D))
    full = moving_sum(mask.astype(xp.float32), r) >= (r - 0.5)        # (B, D - r + 1)
    found = full.any(axis=1)
    first = xp.argmax(full, axis=1).astype(xp.int64)
    j = xp.arange(D, dtype=xp.int64)[None, :]
    after = (~mask) & (j > first[:, None])
    end = xp.where(after.any(axis=1), xp.argmax(after, axis=1), D).astype(xp.int64)
    Pc = _prefix(Pd, xp.complex128)
    Mc = _prefix(m, xp.float64)
    psum = xp.take_along_axis(Pc, end[:, None], 1)[:, 0] - xp.take_along_axis(Pc, first[:, None], 1)[:, 0]
    msum = xp.take_along_axis(Mc, end[:, None], 1)[:, 0] - xp.take_along_axis(Mc, first[:, None], 1)[:, 0]
    cnt = xp.maximum(end - first, 1)
    if fs is None:
        cfo = xp.full(B, np.nan)
    else:
        cfo = xp.where(found, xp.angle(psum).astype(xp.float64) * (float(fs) / (_TWO_PI * L)), np.nan)
    metric = xp.where(found, msum / cnt, 0).astype(xp.float32)
    U = lambda v: unflat(v, bshape)  # noqa: E731
    return RepeatSync(U(found), U(xp.where(found, first, -1)), U(xp.where(found, end, -1)), U(cfo), U(metric),
                      U(m) if return_metric else None)


def lag_cfo(x, start, lag: int, length: int, fs: float):
    """CFO from a block that repeats after `lag` samples (Wi-Fi L-LTF: lag 64), per row:
    c = sum_{n<length} x[s+n+lag] conj(x[s+n]) with s = `start` (per row), CFO = angle(c) fs / (2 pi lag),
    unambiguous for |CFO| < fs / (2 lag). Returns `(cfo_hz (...,) float64, ncorr (...,) float32)` with ncorr =
    |c| / sqrt(sum |x[s+n]|^2 sum |x[s+n+lag]|^2) (1 on a clean repetition; a verification statistic).
    Samples outside the row count as 0."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    s = per_row(start, B, xp, xp.int64)
    n = xp.arange(int(length), dtype=xp.int64)[None, :]
    a, _ = _gather(x2.astype(xp.complex64, copy=False), s[:, None] + n)
    b, _ = _gather(x2.astype(xp.complex64, copy=False), s[:, None] + n + int(lag))
    c = (b * xp.conj(a)).sum(axis=1)
    ea = (a.real * a.real + a.imag * a.imag).sum(axis=1)
    eb = (b.real * b.real + b.imag * b.imag).sum(axis=1)
    den = xp.sqrt(ea * eb)
    nc = xp.where(den > 0, xp.abs(c) / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    cfo = xp.angle(c).astype(xp.float64) * (float(fs) / (_TWO_PI * int(lag)))
    return unflat(cfo, bshape), unflat(nc, bshape)


# ============================================================================================ 3. fine timing
@dataclass
class FineSync:
    start: object      # (...,) int64 sample where the best template starts (absolute index in the row)
    template: object   # (...,) int64 index of the best template
    shift: object      # (...,) int64 best integer subcarrier shift (a value of `shifts`)
    metric: object     # (...,) float32 normalised |correlation| at the peak (1 = perfect match)
    peak: object       # (...,) complex64 sum_n x[start + n] conj(t_k[n]) of the selected hypothesis
    phase: object      # (...,) float32 angle(peak): the residual carrier phase at the template
    cfo_hz: object     # (...,) float64 residual CFO from the phase step between the template halves (NaN w/o fs)
    second: object     # (...,) float32 best normalised metric among the OTHER (template, shift) hypotheses
    per_hyp: object    # (..., T, K) float32 best normalised metric of every (template, shift) hypothesis


def shift_bank(templates, shifts=(0,), nfft: int | None = None):
    """Time-domain templates `(T, L)` (or `(L,)`) times the integer-shift phasors exp(j 2 pi k n / nfft):
    `(T * K, L)` complex64, row t * K + i = template t shifted by shifts[i] subcarriers."""
    xp = xp_of(templates)
    tm = xp.asarray(templates).astype(xp.complex64)
    if tm.ndim == 1:
        tm = tm[None]
    T, L = tm.shape
    sh = np.asarray(list(shifts) if not np.isscalar(shifts) else [shifts], dtype=np.int64).reshape(-1)
    if np.all(sh == 0) and sh.size == 1:
        return tm
    if nfft is None:
        raise ValueError("integer shifts need nfft")
    ph = np.exp(1j * _TWO_PI * sh[:, None] * np.arange(L)[None, :] / int(nfft)).astype(np.complex64)
    return (tm[:, None, :] * xp.asarray(ph)[None]).reshape(T * sh.size, L)


def fine_sync(x, templates, center=None, half_width: int | None = None, shifts=(0,), nfft: int | None = None,
              fs: float | None = None, max_bytes: int = 1 << 28) -> FineSync:
    """Fine timing, template choice and integer CFO by correlation with known time-domain symbols.

    `templates` `(T, L)` or `(L,)`: e.g. the Wi-Fi L-LTF (160 samples: GI2 + 2 long symbols, one unique peak),
    the 3 LTE PSS or NR PSS useful parts. `shifts`: integer subcarrier hypotheses (need `nfft`). With `center`
    (per row) the search covers starts center - half_width .. center + half_width; without it the whole row.
    The (template, shift, lag) with the largest normalised |correlation| wins; `metric`, `second` and `per_hyp`
    are verification statistics (match quality, margin over the other hypotheses). The complex peak and the
    two-halves CFO are computed on the original row at the chosen start. Remove the fractional CFO first: a
    residual of e cycles over the template length reduces the peak by |sinc(e)|. `max_bytes` bounds the
    correlation's spectrum buffer (passed to `xcorr_bank`); the (B, T K, window) float32 result is extra."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    xs = x2.astype(xp.complex64, copy=False)
    sh = np.asarray(list(shifts) if not np.isscalar(shifts) else [shifts], dtype=np.int64).reshape(-1)
    K = sh.size
    bank = shift_bank(xp.asarray(templates), sh, nfft)
    TK, L = bank.shape
    T = TK // K
    if center is None:
        seg = xs
        off = xp.zeros(B, dtype=xp.int64)
        if N < L:
            raise ValueError("rows shorter than the templates")
    else:
        if half_width is None:
            raise ValueError("a windowed search needs half_width")
        hw = int(half_width)
        off = per_row(center, B, xp, xp.int64) - hw
        seg, _ = _gather(xs, off[:, None] + xp.arange(2 * hw + L, dtype=xp.int64)[None, :])
    corr = xcorr_bank(seg, bank, max_bytes=int(max_bytes))             # (B, TK, Wn) normalised |c|
    Wn = corr.shape[-1]
    cf = corr.reshape(B, TK * Wn)
    best = xp.argmax(cf, axis=1)
    metric = xp.take_along_axis(cf, best[:, None], axis=1)[:, 0].astype(xp.float32)
    hyp = best // Wn
    start = off + best % Wn
    per = corr.max(axis=-1)                                            # (B, TK)
    others = xp.where(xp.arange(TK)[None, :] == hyp[:, None], -np.inf, per)
    second = others.max(axis=1).astype(xp.float32) if TK > 1 else xp.zeros(B, dtype=xp.float32)
    seg2, _ = _gather(xs, start[:, None] + xp.arange(L, dtype=xp.int64)[None, :])
    prod = seg2 * xp.conj(bank[hyp])
    peak = prod.sum(axis=1).astype(xp.complex64)
    h = L // 2
    if fs is None or h == 0:
        cfo = xp.full(B, np.nan)
    else:
        c1 = prod[:, :h].sum(axis=1)
        c2 = prod[:, h: 2 * h].sum(axis=1)
        cfo = xp.angle(c2 * xp.conj(c1)).astype(xp.float64) * (float(fs) / (_TWO_PI * h))
    shd = _on_xp(sh, xp, ("shifts", tuple(sh.tolist())))
    U = lambda v: unflat(v, bshape)  # noqa: E731
    return FineSync(U(start.astype(xp.int64)), U((hyp // K).astype(xp.int64)), U(shd[hyp % K]), U(metric), U(peak),
                    U(xp.angle(peak).astype(xp.float32)), U(cfo), U(second), U(per.reshape(B, T, K)))


# ============================================================================================ 4. symbol extraction
def extract_symbols(x, start, n_sym: int, nfft: int, cp, cfo_hz=None, fs: float | None = None, first: int = 0,
                    backoff: int = 0, used_bins=None):
    """CFO-corrected FFT grid of `n_sym` consecutive symbols of every row of `(..., N)` x.

    `start` (per row): the first sample of the CP of the first symbol; the symbols follow the CP pattern `cp`
    from pattern index `first`. Each FFT window starts `backoff` samples before the useful part (inside the CP:
    protects against an early-arriving path or a late timing estimate) and the resulting linear phase
    exp(-j 2 pi k backoff / nfft) is compensated, so the grid is that of a window aligned on the useful part.
    `cfo_hz` (per row, needs `fs`) is removed with the absolute sample index as time reference.
    Returns `(grid, valid)`: grid `(..., n_sym, nfft)` complex64 in FFT order, or `(..., n_sym, len(used_bins))`
    with the columns of the signed bins `used_bins`; valid `(..., n_sym)` bool, False (and the symbol zeroed)
    where the window runs outside the row."""
    xp = xp_of(x)
    F = fft_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    nfft = int(nfft)
    lay = symbol_layout(n_sym, nfft, cp, first)
    b = int(backoff)
    s0 = per_row(start, B, xp, xp.int64)
    rel = _on_xp(np.ascontiguousarray(lay.useful_start - b), xp, ("ofs", n_sym, nfft, _cp_pattern(cp), first, b))
    i0 = s0[:, None] + rel[None, :]                                    # (B, n_sym) first sample of each window
    valid = (i0 >= 0) & (i0 + nfft <= N)
    kk = xp.arange(nfft, dtype=xp.int64)
    seg, _ = _gather(x2.astype(xp.complex64, copy=False), i0[:, :, None] + kk[None, None, :])
    if cfo_hz is not None:
        if fs is None:
            raise ValueError("cfo_hz needs fs")
        f = per_row(cfo_hz, B, xp, xp.float64) / float(fs)            # cycles per sample
        base = f[:, None] * i0.astype(xp.float64)
        base = (base - xp.floor(base)).astype(xp.float32)
        inner = f.astype(xp.float32)[:, None] * kk.astype(xp.float32)[None, :]
        cyc = base[:, :, None] + inner[:, None, :]
        cyc -= xp.floor(cyc)
        ph = np.float32(_TWO_PI) * cyc
        seg = seg * (xp.cos(ph) - 1j * xp.sin(ph)).astype(xp.complex64)
    seg = xp.where(valid[:, :, None], seg, 0).astype(xp.complex64, copy=False)
    Y = F.fft(seg, axis=-1).astype(xp.complex64, copy=False)
    if b:
        Y *= _on_xp(_backoff_phasor(nfft, b), xp, ("bo", nfft, b))[None, None, :]
    if used_bins is not None:
        cols = np.asarray(used_bins, dtype=np.int64).reshape(-1) % nfft
        Y = xp.take(Y, _on_xp(cols, xp, ("cols", nfft, cols.tobytes())), axis=-1)
    return unflat(Y, bshape), unflat(valid, bshape)


def bins_to_cols(bins, grid_bins):
    """Column index of every signed bin in `bins` within a grid whose columns are `grid_bins` (-1 when absent).
    Host or device arrays (the namespace of `bins`); `grid_bins` must be ascending."""
    xp = xp_of(bins)
    g = xp.asarray(grid_bins, dtype=xp.int64)
    bq = xp.asarray(bins, dtype=xp.int64)
    i = xp.searchsorted(g, bq)
    ic = xp.clip(i, 0, g.shape[0] - 1)
    return xp.where(g[ic] == bq, ic, -1).astype(xp.int64)


# ============================================================================================ 5. channel estimation
def channel_from_training(train, known):
    """Least-squares channel from whole training symbols (Wi-Fi L-LTF: the 2 repetitions).
    train `(..., R, n_cols)` received grids of R repetitions of the same symbol; known `(n_cols,)` or
    `(..., n_cols)` transmitted values (0 = unused column). Returns `(H (..., n_cols) complex64 = mean_r(Y_r) / X
    (0 where X = 0), noise_var (...,) float32)`: the per-RE noise variance of the grid from the spread of the
    repetitions, sum_r |Y_r - mean|^2 / (R - 1) averaged over the used columns (NaN when R = 1). A residual CFO
    between the repetitions inflates it; correct the CFO first."""
    xp = xp_of(train)
    Y = train.astype(xp.complex64, copy=False)
    X = xp.asarray(known).astype(xp.complex64)
    R = Y.shape[-2]
    Ym = Y.mean(axis=-2)
    nz = xp.abs(X) > 0
    H = xp.where(nz, Ym / xp.where(nz, X, 1), 0).astype(xp.complex64)
    if R > 1:
        d = Y - Ym[..., None, :]
        dv = (d.real * d.real + d.imag * d.imag).sum(axis=-2) / (R - 1)
        nzb = xp.broadcast_to(nz, dv.shape)
        nv = xp.where(nzb, dv, 0).sum(axis=-1) / xp.maximum(nzb.sum(axis=-1), 1)
    else:
        nv = xp.full(Ym.shape[:-1], np.nan)
    return H, nv.astype(xp.float32)


def ls_pilots(grid, ref_syms, ref_cols, ref_values, ref_valid=None):
    """Least-squares channel at scattered reference REs.
    grid `(..., n_sym, n_cols)`; ref_syms `(S,)` host ints: the grid symbol of every reference row; ref_cols
    `(S, P)` (shared) or `(..., S, P)` (per row) column indices, -1 padded; ref_values the transmitted values,
    same shape; ref_valid optional bool mask. Returns `(h (..., S, P) complex64 = Y / X, valid (..., S, P) bool)`
    (h = 0 where not valid)."""
    xp = xp_of(grid)
    g2, bshape = _flat_k(grid, 2)
    B, n_sym, n_cols = g2.shape
    rs = np.asarray(ref_syms, dtype=np.int64).reshape(-1)
    S = rs.size
    cols = _rows(ref_cols, B, 2, xp, xp.int64)
    if cols.shape[1] != S:
        raise ValueError(f"ref_cols has {cols.shape[1]} reference rows for {S} ref_syms")
    vals = _rows(ref_values, B, 2, xp, xp.complex64)
    valid = (cols >= 0) & (cols < n_cols) & (xp.abs(vals) > 0)
    if ref_valid is not None:
        valid = valid & _rows(ref_valid, B, 2, xp, bool)
    sub = g2[:, _on_xp(rs, xp, ("rs", rs.tobytes())), :]               # (B, S, n_cols)
    Y = xp.take_along_axis(sub, xp.clip(cols, 0, n_cols - 1), axis=-1)
    h = xp.where(valid, Y / xp.where(valid, vals, 1), 0).astype(xp.complex64)
    return unflat(h, bshape), unflat(valid, bshape)


_SPAN = 1 << 22            # row stride of the packed search keys (bin coordinates must lie in +-2^20)
_OFF = 1 << 20


def interp_freq(h, ref_bins, ref_valid, target_bins, edge: str = "flat"):
    """Interpolate pilot estimates across frequency, independently on every row and reference symbol.
    h `(..., P)` complex values at integer frequency coordinates ref_bins `(..., P)` (or `(P,)`), valid mask
    ref_valid (same shape as h, or None), target_bins `(n_t,)` ints. Linear in the complex value between the two
    nearest valid pilots; beyond the outermost ones `edge="flat"` holds the nearest pilot, `edge="linear"`
    extends the line through the two outermost pilots (better for a channel with a large delay, whose phase
    turns quickly across the band). Pilots need not be sorted. Returns `(..., n_t)` complex64 (zeros for a row
    without a valid pilot)."""
    if edge not in ("flat", "linear"):
        raise ValueError("edge must be 'flat' or 'linear'")
    xp = xp_of(h)
    h2, bshape = flat(h)
    R, P = h2.shape
    fb = xp.asarray(ref_bins, dtype=xp.int64)
    fb = xp.broadcast_to(fb, h.shape).reshape(R, P)
    ok = xp.ones((R, P), dtype=bool) if ref_valid is None else xp.broadcast_to(xp.asarray(ref_valid), h.shape).reshape(R, P)
    tb = xp.asarray(target_bins, dtype=xp.int64).reshape(-1)
    nt = tb.shape[0]
    row = xp.arange(R, dtype=xp.int64)[:, None]
    key = xp.where(ok, fb + _OFF, _SPAN - 1) + row * _SPAN              # invalid pilots sort to the row's end
    order = xp.argsort(key.reshape(-1))                                 # one 1-D sort: rows stay in blocks
    ks = key.reshape(-1)[order]
    hs = h2.astype(xp.complex64, copy=False).reshape(-1)[order].reshape(R, P)
    kr = ks.reshape(R, P) - row * _SPAN                                 # sorted coordinates + _OFF per row
    nval = ok.sum(axis=1).astype(xp.int64)[:, None]
    q = (tb[None, :] + _OFF) + row * _SPAN
    j = xp.searchsorted(ks, q.reshape(-1), side="right").reshape(R, nt) - row * P - 1   # last pilot <= target
    top = xp.maximum(nval - 1, 0)
    if edge == "flat":
        lo = xp.minimum(xp.maximum(j, 0), top)
        hi = xp.minimum(xp.maximum(j + 1, 0), top)
    else:                                                               # outermost pair beyond the edges
        lo = xp.minimum(xp.maximum(j, 0), xp.maximum(nval - 2, 0))
        hi = xp.minimum(lo + 1, top)
    flo = xp.take_along_axis(kr, lo, axis=1)
    fhi = xp.take_along_axis(kr, hi, axis=1)
    hlo = xp.take_along_axis(hs, lo, axis=1)
    hhi = xp.take_along_axis(hs, hi, axis=1)
    t = tb[None, :] + _OFF
    span = (fhi - flo).astype(xp.float32)
    w = xp.where(span > 0, (t - flo).astype(xp.float32) / xp.where(span > 0, span, 1), 0).astype(xp.float32)
    out = hlo + w * (hhi - hlo)
    out = xp.where(nval > 0, out, 0).astype(xp.complex64)
    return unflat(out, bshape)


@lru_cache(maxsize=64)
def _time_weights(ref_syms: tuple, n_sym: int, mode: str) -> np.ndarray:
    rs = np.asarray(ref_syms, dtype=np.float64)
    S = rs.size
    W = np.zeros((n_sym, S), dtype=np.float32)
    t = np.arange(n_sym, dtype=np.float64)
    if mode == "mean":
        W[:] = 1.0 / S
    elif mode == "nearest":
        W[np.arange(n_sym), np.argmin(np.abs(t[:, None] - rs[None, :]), axis=1)] = 1.0
    elif mode == "linear":
        if S == 1:
            W[:, 0] = 1.0
        else:
            if np.any(np.diff(rs) <= 0):
                raise ValueError("ref_syms must be strictly ascending")
            j = np.clip(np.searchsorted(rs, t, side="right") - 1, 0, S - 2)
            a = np.clip((t - rs[j]) / (rs[j + 1] - rs[j]), 0.0, 1.0)  # flat hold before the first / after the last
            W[np.arange(n_sym), j] = 1.0 - a
            W[np.arange(n_sym), j + 1] += a
    else:
        raise ValueError("mode must be 'linear', 'nearest' or 'mean'")
    W.setflags(write=False)
    return W


def interp_time(H, ref_syms, n_sym: int, mode: str = "linear"):
    """Channel at every symbol from estimates at reference symbols: H `(..., S, n_cols)` at the grid symbols
    ref_syms `(S,)` (host ints) -> `(..., n_sym, n_cols)` complex64. mode "linear": linear between neighbouring
    reference symbols, held flat before the first and after the last; "nearest": the nearest reference symbol;
    "mean": the average of all reference symbols (a static channel; also averages noise)."""
    xp = xp_of(H)
    rs = tuple(int(v) for v in np.asarray(ref_syms).reshape(-1))
    Wt = _time_weights(rs, int(n_sym), mode)
    Wd = _on_xp(Wt.astype(np.complex64), xp, ("tw", rs, int(n_sym), mode))
    H2, bshape = _flat_k(H.astype(xp.complex64, copy=False), 2)
    out = xp.matmul(Wd[None], H2)
    return unflat(out, bshape)


def channel_from_pilots(grid, grid_bins, ref_syms, ref_cols, ref_values, ref_valid=None, time: str = "linear",
                        n_sym: int | None = None, edge: str = "flat"):
    """LS at scattered pilots + `interp_freq` onto every column (frequency coordinate `grid_bins` `(n_cols,)`,
    the signed bin of every grid column; `edge` as in interp_freq) + `interp_time` onto every symbol. Returns
    `(H (..., n_sym, n_cols), h_ls (..., S, P), valid (..., S, P))`; h_ls feeds `pilot_noise_var` and the
    verification statistics. Interpolation runs per reference symbol: a symbol whose pilots leave a wide gap
    (NR PBCH symbol 2, pilots only beside the SSS) is better left out of ref_syms and filled from its
    neighbours by `time`."""
    xp = xp_of(grid)
    h, ok = ls_pilots(grid, ref_syms, ref_cols, ref_values, ref_valid)
    gb = xp.asarray(grid_bins, dtype=xp.int64).reshape(-1)
    S, P = h.shape[-2:]
    cols = xp.asarray(ref_cols, dtype=xp.int64)
    rb = gb[xp.clip(cols, 0, gb.shape[0] - 1)]
    Hs = interp_freq(h, xp.broadcast_to(rb, h.shape), ok, gb, edge=edge)
    H = interp_time(Hs, ref_syms, grid.shape[-2] if n_sym is None else n_sym, time)
    return H, h, ok


def pilot_noise_var(h, ref_bins, valid=None, axis=-1):
    """Noise variance from LS pilot estimates along frequency: for three consecutive, equally spaced valid
    pilots d = h[i] - (h[i-1] + h[i+1]) / 2 has variance (1 + 1/4 + 1/4) s2 = 1.5 s2 when the channel is linear
    over them, so s2 = mean |d|^2 / 1.5. h `(..., P)` sorted by ref_bins `(..., P)` (or `(P,)`); `axis` = the
    axes to average over besides the pilot axis (e.g. `axis=-2` to also pool the reference symbols of a
    `(B, S, P)` input). For unit-modulus pilots the result is the per-RE noise variance of the grid; channel
    curvature between pilots biases it upwards at high SNR. Returns float32, NaN where no triple is usable."""
    xp = xp_of(h)
    fb = xp.broadcast_to(xp.asarray(ref_bins, dtype=xp.int64), h.shape)
    ok = xp.ones(h.shape, dtype=bool) if valid is None else xp.asarray(valid)
    d = h[..., 1:-1] - 0.5 * (h[..., :-2] + h[..., 2:])
    use = ok[..., 1:-1] & ok[..., :-2] & ok[..., 2:] & ((fb[..., 1:-1] - fb[..., :-2]) == (fb[..., 2:] - fb[..., 1:-1]))
    e = xp.where(use, d.real * d.real + d.imag * d.imag, 0)
    ax = (-1,) if axis in (-1, None) else tuple(sorted({-1} | ({axis} if np.isscalar(axis) else set(axis))))
    num = e.sum(axis=ax)
    cnt = use.sum(axis=ax)
    return xp.where(cnt > 0, num / (1.5 * xp.maximum(cnt, 1)), np.nan).astype(xp.float32)


# ============================================================================================ 6. equalisation
def _noise_like(noise_var, grid, xp):
    """Noise variance broadcastable to grid (..., n_sym, n_cols): scalar, per row (...), per symbol
    (..., n_sym) or per RE."""
    if np.isscalar(noise_var) or getattr(noise_var, "ndim", 1) == 0:
        return xp.float32(float(noise_var))
    nv = xp.asarray(noise_var, dtype=xp.float32)
    if nv.shape == grid.shape:
        return nv
    if nv.shape == grid.shape[:-2]:
        return nv[..., None, None]
    if nv.shape == grid.shape[:-1]:
        return nv[..., None]
    return xp.broadcast_to(nv, grid.shape)


def equalize(grid, H, noise_var=None, method: str = "zf"):
    """One-tap equalisation of grid `(..., n_sym, n_cols)` with channel H `(..., n_sym, n_cols)` or
    `(..., n_cols)` (one estimate for all symbols). `noise_var`: per-RE noise variance of the received grid
    (scalar, per row, per symbol or per RE).
    "zf":   x = Y / H; nvar = noise_var / |H|^2 (exact input for `qam.demap_soft`).
    "mmse": x = conj(H) Y / (|H|^2 + noise_var) (unit-energy symbols assumed; biased towards 0 in fades);
            nvar = noise_var / (|H|^2 + noise_var), the MMSE error variance.
    Columns with H = 0 give x = 0 and nvar = inf. Returns `(x complex64, nvar float32 or None without
    noise_var)`."""
    xp = xp_of(grid)
    Y = grid.astype(xp.complex64, copy=False)
    Hc = xp.asarray(H).astype(xp.complex64, copy=False)
    if Hc.ndim == Y.ndim - 1:
        Hc = Hc[..., None, :]
    p = (Hc.real * Hc.real + Hc.imag * Hc.imag).astype(xp.float32)
    nz = p > 0
    if method == "zf":
        x = xp.where(nz, Y / xp.where(nz, Hc, 1), 0).astype(xp.complex64)
        if noise_var is None:
            return x, None
        nv = _noise_like(noise_var, Y, xp)
        nvar = xp.where(nz, nv / xp.where(nz, p, 1), np.inf).astype(xp.float32)
        return x, xp.broadcast_to(nvar, x.shape)
    if method == "mmse":
        if noise_var is None:
            raise ValueError("mmse needs noise_var")
        nv = _noise_like(noise_var, Y, xp)
        den = p + nv
        okd = den > 0
        x = xp.where(okd, xp.conj(Hc) * Y / xp.where(okd, den, 1), 0).astype(xp.complex64)
        nvar = xp.where(nz, nv / xp.where(okd, den, 1), np.inf).astype(xp.float32)
        return x, xp.broadcast_to(nvar, x.shape)
    raise ValueError("method must be 'zf' or 'mmse'")


# ============================================================================================ 7. common phase
def track_common_phase(grid, pilot_cols, pilot_values, weights=None, grid_bins=None, slope: bool = False):
    """Pilot-based common phase error (CPE) per symbol, and optionally a residual timing slope across frequency.
    grid `(..., n_sym, n_cols)` equalised; pilot_cols `(P,)` columns of the pilots; pilot_values `(n_sym, P)` or
    `(..., n_sym, P)` their expected equalised values (Wi-Fi: p_n x [1, 1, 1, -1] on bins -21, -7, 7, 21);
    weights optional, broadcastable to the grid (|H|^2 or 1 / nvar: the ML weighting).
    CPE = angle(sum_p w Y_p conj(X_p)). With `slope` (needs grid_bins, the signed bin of every column) a weighted
    least-squares line a + s k is fitted to the pilot phases left after the CPE, and the correction is
    exp(-j (CPE + a + s k)). Returns `(grid corrected complex64, phase (..., n_sym) float32 = CPE + a,
    slope (..., n_sym) float32 rad per bin (0 unless slope))`."""
    xp = xp_of(grid)
    Y = grid.astype(xp.complex64, copy=False)
    pc = xp.asarray(pilot_cols, dtype=xp.int64).reshape(-1)
    Yp = xp.take(Y, pc, axis=-1)
    Xp = xp.asarray(pilot_values).astype(xp.complex64)
    z = Yp * xp.conj(Xp)
    if weights is None:
        w = xp.ones(z.shape, dtype=xp.float32)
    else:
        wa = xp.asarray(weights, dtype=xp.float32)
        if wa.ndim == Y.ndim - 1:                                        # one weight vector for all symbols
            wa = wa[..., None, :]
        w = xp.take(xp.broadcast_to(wa, Y.shape), pc, axis=-1)
    zs = (w * z).sum(axis=-1)
    phi = xp.angle(zs).astype(xp.float32)
    if slope:
        if grid_bins is None:
            raise ValueError("slope needs grid_bins")
        kp = xp.asarray(grid_bins, dtype=xp.float32).reshape(-1)[pc]
        th = xp.angle(z * xp.exp(-1j * phi)[..., None]).astype(xp.float32)
        sw = w.sum(axis=-1)
        sk = (w * kp).sum(axis=-1)
        skk = (w * kp * kp).sum(axis=-1)
        st = (w * th).sum(axis=-1)
        skt = (w * kp * th).sum(axis=-1)
        det = sw * skk - sk * sk
        okd = xp.abs(det) > 1e-12
        s = xp.where(okd, (sw * skt - sk * st) / xp.where(okd, det, 1), 0).astype(xp.float32)
        a = xp.where(sw > 0, (st - s * sk) / xp.where(sw > 0, sw, 1), 0).astype(xp.float32)
        kc = xp.asarray(grid_bins, dtype=xp.float32).reshape(-1)
        tot = (phi + a)[..., None] + s[..., None] * kc
        phi = (phi + a).astype(xp.float32)
    else:
        s = xp.zeros(phi.shape, dtype=xp.float32)
        tot = phi[..., None]
    out = (Y * (xp.cos(tot) - 1j * xp.sin(tot))).astype(xp.complex64)
    return out, phi, s


# ============================================================================================ 8. quality
@dataclass
class RefQuality:
    evm: object        # (...,) float32 rms |y - g x| / rms |g x| (g = 1, or the fitted gain)
    snr_db: object     # (...,) float32 -20 log10(evm)
    ncorr: object      # (...,) float32 |sum y conj(x)| / sqrt(sum |y|^2 sum |x|^2)
    gain: object       # (...,) complex64 sum y conj(x) / sum |x|^2


def reference_quality(y, x, valid=None, fit_gain: bool = False) -> RefQuality:
    """Quality of received (equalised) REs y `(..., P)` against their expected values x (broadcastable), over
    the last axis (reshape first to pool several symbols): EVM, SNR estimate 1 / EVM^2 in dB, normalised
    correlation and the complex gain. `fit_gain=True` measures the EVM after dividing by the fitted gain (for
    REs that were not equalised). `valid` masks REs."""
    xp = xp_of(y)
    yy = y.astype(xp.complex64, copy=False)
    xx = xp.broadcast_to(xp.asarray(x).astype(xp.complex64), yy.shape)
    m = xp.ones(yy.shape, dtype=xp.float32) if valid is None else xp.broadcast_to(xp.asarray(valid), yy.shape).astype(xp.float32)
    ex = (m * (xx.real ** 2 + xx.imag ** 2)).sum(axis=-1)
    ey = (m * (yy.real ** 2 + yy.imag ** 2)).sum(axis=-1)
    c = (m * yy * xp.conj(xx)).sum(axis=-1)
    g = xp.where(ex > 0, c / xp.where(ex > 0, ex, 1), 0).astype(xp.complex64)
    ref = xx * g[..., None] if fit_gain else xx
    d = yy - ref
    ed = (m * (d.real ** 2 + d.imag ** 2)).sum(axis=-1)
    er = (m * (ref.real ** 2 + ref.imag ** 2)).sum(axis=-1)
    evm = xp.sqrt(xp.where(er > 0, ed / xp.where(er > 0, er, 1), np.inf)).astype(xp.float32)
    den = xp.sqrt(ex * ey)
    nc = xp.where(den > 0, xp.abs(c) / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    snr = (-20.0 * xp.log10(xp.maximum(evm, 1e-12))).astype(xp.float32)
    return RefQuality(evm, snr, nc, g)


def decision_evm(y, scheme: str, order: str = "ieee80211", valid=None):
    """Decision-directed EVM of equalised data REs y `(..., n)` for a QAM scheme of `qam` (rms distance to the
    nearest constellation point / rms of those points) over the last axis: `(...,)` float32. Blind: it is
    optimistic at low SNR (wrong decisions look close)."""
    from . import qam
    xp = xp_of(y)
    yy = y.astype(xp.complex64, copy=False)
    xh = qam.map_bits(qam.demap_hard(yy, scheme, order), scheme, order)
    m = xp.ones(yy.shape, dtype=xp.float32) if valid is None else xp.broadcast_to(xp.asarray(valid), yy.shape).astype(xp.float32)
    d = yy - xh
    ed = (m * (d.real ** 2 + d.imag ** 2)).sum(axis=-1)
    er = (m * (xh.real ** 2 + xh.imag ** 2)).sum(axis=-1)
    return xp.sqrt(xp.where(er > 0, ed / xp.where(er > 0, er, 1), np.inf)).astype(xp.float32)


def pilot_coherence(h, valid=None, axis=-1):
    """Smoothness of LS pilot estimates h `(..., P)` (ordered along frequency): |sum h[i+1] conj(h[i])| divided by
    sum (|h[i]|^2 + |h[i+1]|^2) / 2 over adjacent valid pairs -> float32 in [0, 1]. Near 1 when the assumed
    pilot values are right and the channel varies slowly between pilots; about 1 / sqrt(n_pairs) for a wrong
    sequence. `axis` adds axes to pool (e.g. -2 for the reference symbols). A cheap test of pilot / identity
    hypotheses before any equalisation (NR PBCH DM-RS i_SSB, LTE CRS v_shift / PCI): stack the hypotheses on a
    leading axis and take the argmax."""
    xp = xp_of(h)
    hh = h.astype(xp.complex64, copy=False)
    ok = xp.ones(hh.shape, dtype=bool) if valid is None else xp.broadcast_to(xp.asarray(valid), hh.shape)
    use = ok[..., 1:] & ok[..., :-1]
    c = xp.where(use, hh[..., 1:] * xp.conj(hh[..., :-1]), 0)
    p = hh.real * hh.real + hh.imag * hh.imag
    e = xp.where(use, 0.5 * (p[..., 1:] + p[..., :-1]), 0)
    ax = (-1,) if axis in (-1, None) else tuple(sorted({-1} | ({axis} if np.isscalar(axis) else set(axis))))
    num = xp.abs(c.sum(axis=ax))
    den = e.sum(axis=ax)
    return xp.where(den > 0, num / xp.where(den > 0, den, 1), 0).astype(xp.float32)


def match_sequences(y, candidates, coherent: bool = False):
    """Which of C known sequences is in y: y `(..., P)` (channel-compensated REs), candidates `(C, P)` or
    `(..., C, P)`. Score = |sum y conj(c)| / sqrt(sum |y|^2 sum |c|^2) (non-coherent; `coherent=True` uses the
    real part, for REs equalised to a known phase). Returns `(best (...,) int64, score (...,) float32,
    second (...,) float32, scores (..., C) float32)` - e.g. the LTE / NR SSS (N_ID1) after equalising with the
    PSS as channel reference."""
    xp = xp_of(y)
    yy = y.astype(xp.complex64, copy=False)
    cc = xp.asarray(candidates).astype(xp.complex64)
    if cc.ndim == 2:
        c = xp.matmul(yy, xp.conj(cc).T)                               # (..., C)
    else:                                                              # per-row banks: multiply-sum (stacked
        c = (xp.conj(cc) * yy[..., None, :]).sum(axis=-1)              # complex matmul is slow on NumPy)
    ey = (yy.real ** 2 + yy.imag ** 2).sum(axis=-1)
    ec = (cc.real ** 2 + cc.imag ** 2).sum(axis=-1)
    den = xp.sqrt(ey[..., None] * ec)
    num = c.real if coherent else xp.abs(c)
    sc = xp.where(den > 0, num / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    best = xp.argmax(sc, axis=-1).astype(xp.int64)
    top = xp.take_along_axis(sc, best[..., None], axis=-1)[..., 0]
    if sc.shape[-1] > 1:
        rest = xp.where(xp.arange(sc.shape[-1]) == best[..., None], -np.inf, sc)
        second = rest.max(axis=-1).astype(xp.float32)
    else:
        second = xp.zeros(top.shape, dtype=xp.float32)
    return best, top, second, sc


__all__ = ["Layout", "symbol_layout", "CpSync", "cp_sync", "RepeatSync", "repeat_sync", "lag_cfo", "FineSync",
           "shift_bank", "fine_sync", "extract_symbols", "bins_to_cols", "channel_from_training", "ls_pilots",
           "interp_freq", "interp_time", "channel_from_pilots", "pilot_noise_var", "equalize",
           "track_common_phase", "RefQuality", "reference_quality", "decision_evm", "pilot_coherence",
           "match_sequences"]
