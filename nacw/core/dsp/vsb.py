"""ATSC 1.0 8-VSB front end: pilot, carrier, VSB matched filter, symbol timing, segment sync, field sync, echoes.

    fe = vsb_front_end(x, fs)                     # (..., N) complex baseband, the 6 MHz channel roughly centred
    fe.pilot_offset_hz, fe.seg_start, fe.field_start, fe.field_parity, fe.echo_delay_us, ...
    pl = pilot_search(x, fs)                      # the pilot alone (a cheap stage-2 measurement)

Stages (every row of the batch at once, NumPy or CuPy; data stays on the device)
---------------------------------------------------------------------------------
1. Pilot (`pilot_search`). Nominal position: channel centre `f_center` - 3 MHz + PILOT_FROM_EDGE_HZ. A Hann-
   windowed FFT of the whole row; the strongest bin within +-`search_hz` of the nominal position, refined by a
   Gaussian (log-parabolic) fit. Then a phase track: the row mixed down by that frequency and averaged over
   `n_blocks` equal blocks (box filters with their first null at n_blocks / T, far narrower than the data), the block
   phases unwrapped and fitted by a weighted line: frequency (slope) and phase at sample 0 (intercept); the rms
   residual is `pilot_phase_rms` (phase noise / tracking quality). `pilot_snr_db` is the pilot power over the data
   density measured 0.5 .. 1.5 MHz above the pilot (median of the FFT bins, Hann noise bandwidth), in a 30 kHz
   bandwidth (the catalog quotes ~11-12 dB in 30 kHz, marked unverified: it is measured here, not assumed).
2. Carrier: the row is de-rotated by the tracked pilot frequency and phase, so the pilot sits at DC with phase 0.
3. Complex-to-VSB matched filter (`vsb_matched_filter`). The matched filter of the VSB pulse
   g(t) = p(t) exp(j 2 pi (fsym/4) t), p the root-raised cosine for a symbol rate of fsym / 2 with ROLLOFF,
   applied in the frequency domain together with the resampling to fs2 ~ 2 fsym: one FFT of the zero-padded row,
   G(f) = P(f - fsym/4) on the bins of the band, one inverse FFT at fs2 = fs n_out / n_in (both lengths 7-smooth;
   fs2 is within 3e-4 of 2 fsym, which the tracker absorbs). Derivation: the transmitter sends
   x(t) = sum_k a_k g(t - kT) (real 8-level a_k plus the pilot DC, T = 1 / fsym), whose spectrum P(f - fsym/4) runs
   from -alpha fsym / 4 (the vestige below the pilot) to fsym / 2 (1 + alpha / 2). The matched filter of g is g
   itself (p real and even); filtering with g equals: shift down by fsym/4, filter with p, shift back up. The
   cascade g * g = r(t) exp(j pi t / (2T)), r the raised cosine for symbol period 2T, so at t = mT it is
   r(mT) j^m: r(mT) = 0 for even m != 0 and j^m is imaginary for odd m, hence the REAL part at the symbol instants
   is r(0) a_k, free of ISI (the imaginary part carries the quadrature ISI, +-0.64 j at +-1 symbol). `vsb_taps`
   gives the same filter as FIR taps (2 samples per symbol) for synthesis and for the echo reference.
4. Segment sync and symbol timing (`segment_sync`). c[n] = y[n] - y[n+2] - y[n+4] + y[n+6] (the +5 -5 -5 +5
   pattern at 2 samples per symbol on Re y). Its positive part is a peak train of period 832 fs2 / fsym samples,
   tracked with the DSSS machinery (`dsss.fold_phase`, `dsss.track_train`: fold modulo the fractional period,
   full-segment windows summed over `chunk_segments` segments, unwrapping, consensus, line fit, re-centred second
   pass): the segment start (first full segment), the segment period, hence the symbol clock offset
   `clock_ppm` (tested: 0.03 ppm over 30 ms at -35 ppm; ~3 ppm rms over 2.3 ms). Comb statistics, cross-validated
   so that a selected noise maximum does not score: the sync phase is chosen on the even segments and scored on the
   odd ones and vice versa; `comb_coherence` = sum c / sum |c| at the scored positions (~1 for ATSC, ~0 for
   noise) and `comb_z` = the coherent sum in standard deviations of the same sum at 63 other offsets, the two
   halves combined (N(0, 1) for noise; ~9 for 2.3 ms of ATSC at 25 dB SNR, growing as sqrt(segments)).
5. Symbol-rate stream: the complex filter output interpolated (cubic) at the tracked symbol instants from the
   first full segment on: `symbols` (..., S * 832) complex64, Re = the 8-level symbols (with the pilot DC).
6. Field sync (`field_sync`): per segment the normalised correlation of Re at symbols 4 .. 514 with the PN511
   (two-level, binary 1 -> +, 0 -> -); the best segment above `field_threshold` is the field-sync segment. Parity:
   sign of the middle PN63 (symbols 578 .. 640) against the first and third (515 .. 577, 641 .. 703): 1 when it
   is inverted (`seq.atsc.field_sync_segment(field=1)`). Echo profile: the complex symbol stream correlated with
   the PN511 over +-`echo_window_us` around the detected PN511. The complex symbol-rate VSB stream has a one-sided
   spectrum (0 .. fsym/2), so a plain correlation has lobes of 2 / (pi |l|) at odd lags (-3.9 dB at +-1, -13.5 dB
   at +-3); a Hann taper across that half band (a 49-tap kernel along the lag axis) brings them below -30 dB for a
   main lobe of +-4 symbols (0.37 us). |C| is phase-blind (the quadrature part does not correlate with the PN at
   zero lag), so an echo of any phase shows. Lag 0 is the timing reference (the main path); its own deterministic
   sidelobes over the known part of the field-sync segment (sync, PN511, PN63s of the detected parity, through the
   symbol-rate cascade (g * g)(2m)) are computed once on the host and subtracted, scaled by the measured lag-0
   value, which removes the PN's aperiodic sidelobes (a -20 dB bias source) from the echo search. Echoes: up to
   `n_echo` peaks of the residual that stand `echo_min_snr_db` above a cell-averaging CFAR floor (+-64 lags around
   each, excluding +-3 and the main lobe) and above `echo_floor_db`: `echo_delay_us` (+ = after the main path),
   `echo_rel_db`, `echo_phase` (rad, against the main path), NaN padded; `pn511_psr_db` = main peak over the rms
   of the residual. With one field sync the floor is set by the random data around the PN511 (about -27 dB rms in
   the tests), so echoes down to about -15 dB are found; more fields would need coherent averaging (not done).
7. Unequalised levels: the gain from the segment syncs (+-5), the pilot DC on the +-7 scale (`pilot_level`,
   measured, not assumed) and `mer_db` of the data symbols sliced to +-1, +-3, +-5, +-7 (no equaliser: multipath
   lowers it).

Constants and sources (catalog record `atsc_tv`, docs/catalog/01_broadcast.yaml)
---------------------------------------------------------------------------------
* SYMBOL_RATE = 4.5 MHz x 684 / 286 = 10 762 237.76 sym/s (lut.symbol_rate_hz, symbol_rate_note; GNU Radio
  atsc_consts.h per the catalog sources).
* SEGMENT_SYMBOLS 832 = 4 segment-sync symbols + 828 data symbols; FIELD_SEGMENTS 313 (the first is the field sync);
  SEGMENT_SYNC +5 -5 -5 +5 (verify.sync "Data segment sync", "as_symbols").
* Field-sync layout: 4 sync, PN511 at symbols 4 .. 514 (catalog "symbols 5-515", 1-based), three PN63 at
  515 .. 703 (the middle inverted in every second field), VSB mode 704 .. 727, 92 reserved, 12 precode
  (verify.known_structure). PN511 / PN63 bits come from `nacw.core.seq.atsc` (lazy import) or the caller.
* ROLLOFF 0.1152 at fsym / 2 (lut.rolloff, rolloff_note, verify.matched_filter); CHANNEL_HZ 6 MHz (channel
  raster; the receiver works for any fs above the 6 MHz channel width, tested 6.4 .. 30.72 MSps);
  PILOT_FROM_EDGE_HZ = (6 MHz - fsym / 2) / 2 = 309 440.56 Hz (lut.spectral_marks: "exactly (6 MHz - fsym/2)/2").
  The tests check these against the catalog YAML and `nacw.core.seq.atsc`.
* Not used: the pilot amplitude (+1.25 on the +-7 scale, unverified in the catalog) -- the receiver measures it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import xp_of
from ._util import device_const, fft_len, fft_of, flat, per_row, unflat
from .dsss import _corr_valid, _host, _interp_cubic, _line_fit, _parabola

SYMBOL_RATE = 4.5e6 * 684 / 286                  # catalog atsc_tv: 4.5 MHz x 684 / 286
SEGMENT_SYMBOLS = 832
FIELD_SEGMENTS = 313
SEGMENT_SYNC = (5.0, -5.0, -5.0, 5.0)
ROLLOFF = 0.1152
CHANNEL_HZ = 6.0e6
PILOT_FROM_EDGE_HZ = (CHANNEL_HZ - SYMBOL_RATE / 2) / 2
PN511_START, PN511_LEN = 4, 511
PN63_STARTS, PN63_LEN = (515, 578, 641), 63
SPS = 2                                          # samples per symbol of the matched-filter output
_SEG2 = SEGMENT_SYMBOLS * SPS


def pilot_nominal_hz(f_center=0.0):
    """Nominal pilot frequency in the baseband: channel centre - 3 MHz + PILOT_FROM_EDGE_HZ."""
    return f_center - CHANNEL_HZ / 2 + PILOT_FROM_EDGE_HZ


# ============================================================================================ pilot
@dataclass
class Pilot:
    """Per row: freq_hz (baseband frequency of the pilot), offset_hz (from the nominal position), phase (rad at
    sample 0), snr_db (pilot over the data density in 30 kHz), phase_rms (rad, block phase track residual),
    coarse_hz (the FFT estimate before the phase track). float64 / float32 arrays of the batch shape."""

    freq_hz: object
    offset_hz: object
    phase: object
    snr_db: object
    phase_rms: object
    coarse_hz: object


@lru_cache(maxsize=8)
def _hann(N: int):
    """np.hanning(N + 2)[1:-1] in float32 (read-only) and its sum and sum of squares (the pilot search's window)."""
    w = np.hanning(N + 2)[1:-1].astype(np.float32)
    w.setflags(write=False)
    return w, float(w.sum()), float((w.astype(np.float64) ** 2).sum())


def pilot_search(x, fs: float, f_center=0.0, search_hz: float = 100e3, n_blocks: int = 16,
                 snr_bw_hz: float = 30e3) -> Pilot:
    """Find and track the ATSC pilot in every row of `(..., N)` complex baseband x at fs (see stage 1 of the
    module docstring). `f_center` (Hz, scalar or per row) is the channel centre in the baseband."""
    xp = xp_of(x)
    F = fft_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    fc = per_row(f_center, B, xp)
    f_nom = fc - CHANNEL_HZ / 2 + PILOT_FROM_EDGE_HZ
    nfft = fft_len(N)                                                        # the same grid on both backends
    w, sw, sw2 = _hann(int(N))                                                # symmetric, no zero end points
    if xp is not np:
        w = device_const(("vsb_hann", int(N)), lambda: _hann(int(N))[0])        # uploaded once per length
    wx = x2.astype(xp.complex64, copy=False) * w[None, :]
    X = F.fft(wx, n=nfft, axis=-1)
    del wx
    P = (X.real * X.real + X.imag * X.imag).astype(xp.float32)
    del X
    df = fs / nfft
    k = xp.arange(nfft, dtype=xp.float64)
    fk = xp.where(k < (nfft + 1) // 2, k, k - nfft) * df                      # bin frequencies (FFT order)
    K = int(math.ceil(search_hz / df))
    sb = (xp.rint(f_nom / df).astype(xp.int64)[:, None] + xp.arange(-K, K + 1, dtype=xp.int64)[None, :]) % nfft
    i = xp.take_along_axis(sb, xp.argmax(xp.take_along_axis(P, sb, axis=1), axis=1)[:, None], axis=1)[:, 0]
    rows = xp.arange(B)
    lp = lambda j: xp.log(xp.maximum(P[rows, j % nfft], 1e-30))  # noqa: E731
    l0, lm, lpp = lp(i), lp(i - 1), lp(i + 1)
    d = _parabola(lm, l0, lpp, xp).astype(xp.float64)
    f_coarse = fk[i] + d * df
    peak = xp.exp(l0 - 0.25 * (lm - lpp) * d)                                  # interpolated peak power
    # data density 0.5 .. 1.5 MHz above the pilot: median bin power -> mean (exponential: median = mean ln 2)
    nband = max(1, int(round(1.0e6 / df)))
    b0 = xp.ceil((f_coarse + 0.5e6) / df).astype(xp.int64)
    bidx = (b0[:, None] + xp.arange(nband, dtype=xp.int64)[None, :]) % nfft
    med = xp.sort(xp.take_along_axis(P, bidx, axis=1), axis=1)[:, nband // 2]
    dens = med.astype(xp.float64) / math.log(2.0) / (fs * sw2)                 # power per Hz
    amp2 = peak.astype(xp.float64) / (sw * sw)                                 # tone power
    snr_db = (10 * xp.log10(xp.maximum(amp2, 1e-30) / xp.maximum(dens * snr_bw_hz, 1e-30))).astype(xp.float32)
    del P
    # phase track: mix down by the coarse estimate, block means, unwrap, weighted line
    from .resample import mix
    nbk = max(2, int(n_blocks))
    Lb = N // nbk
    y = mix(x2[:, : nbk * Lb], -f_coarse, fs)
    z = y.reshape(B, nbk, Lb).mean(axis=2)                                   # (B, nbk) complex
    ph = xp.angle(z).astype(xp.float64)
    dph = xp.diff(ph, axis=1)
    dph = dph - 2 * np.pi * xp.floor(dph / (2 * np.pi) + 0.5)
    U = xp.concatenate([ph[:, :1], ph[:, :1] + xp.cumsum(dph, axis=1)], axis=1)
    tc = (xp.arange(nbk, dtype=xp.float64) * Lb + (Lb - 1) / 2.0)             # block centres (samples)
    wt = xp.abs(z).astype(xp.float64) ** 2
    a0, a1, tbar, _ = _line_fit(U, wt, tc)
    freq = f_coarse + a1 * fs / (2 * np.pi)
    phase0 = a0 - a1 * tbar
    phase0 = phase0 - 2 * np.pi * xp.floor(phase0 / (2 * np.pi) + 0.5)
    res = U - (a0[:, None] + a1[:, None] * (tc[None, :] - tbar[:, None]))
    prms = xp.sqrt((wt * res * res).sum(axis=1) / xp.maximum(wt.sum(axis=1), 1e-30)).astype(xp.float32)
    Uf = lambda a: unflat(a, bshape)  # noqa: E731
    return Pilot(freq_hz=Uf(freq), offset_hz=Uf(freq - f_nom), phase=Uf(phase0), snr_db=Uf(snr_db),
                 phase_rms=Uf(prms), coarse_hz=Uf(f_coarse))


# ============================================================================================ matched filter
def vsb_taps(rolloff: float = ROLLOFF, span: int = 20, xp=np):
    """The complex VSB filter at 2 samples per symbol: RRC for fsym / 2 (4 samples per symbol of fsym / 2,
    `span` of those symbols each side) shifted up by fsym / 4 about its centre tap. complex64 (8 span + 1,)."""
    from .filters import rrc_taps
    p = rrc_taps(float(rolloff), 4, int(span)).astype(np.float64)
    n = np.arange(p.size) - (p.size - 1) / 2.0
    h = (p * np.exp(1j * np.pi * n / 4.0)).astype(np.complex64)
    return h if xp is np else xp.asarray(h)


_RATE_TOL = 3e-4            # |fs2 / (2 fsym) - 1| allowed so both FFT lengths can be 7-smooth


@lru_cache(maxsize=64)
def _mf_plan(N: int, fs: float, rolloff: float):
    """Frequency-domain matched filter + resampler for rows of N samples at fs: (n_in, n_out, n_keep, in_bins,
    out_bins, G). n_in >= N + 512 and n_out ~ n_in 2 fsym / fs, both 7-smooth (fast FFTs; exact pairs do not
    exist), so fs2 = fs n_out / n_in is within _RATE_TOL of 2 fsym; the segment-sync tracker works with the exact
    fractional period, so the small rate error costs nothing. Input bin j stands for the
    alias of j fs / n_in that falls in [f_lo, f_lo + fs), f_lo just below the vestige, so any fs above the 6 MHz
    channel width works; the bins where G != 0 are copied to output bin round(f / df) mod n_out."""
    r = SPS * SYMBOL_RATE / fs
    lo = N + 512
    best = None
    nins = sorted(_smooth_range(lo, int(lo * 1.3) + 64))
    nouts = np.array(sorted(_smooth_range(int(lo * r * 0.99), int(lo * 1.3 * r * 1.01) + 64)), dtype=np.int64)
    for nin in nins:                     # smallest padded length whose partner is 7-smooth within _RATE_TOL
        t = nin * r
        k = int(np.searchsorted(nouts, t))
        for c in (k - 1, k):
            if 0 <= c < nouts.size and abs(nouts[c] / t - 1.0) <= _RATE_TOL:
                best = (nin, int(nouts[c]))
                break
        if best is not None:
            break
    if best is None:
        import scipy.fft as sf
        nin = sf.next_fast_len(lo)
        best = (nin, int(round(nin * r)))
    nin, nout = best
    df = fs / nin
    fN = SYMBOL_RATE / 4.0                                   # Nyquist frequency of the fsym/2 RRC
    f_lo = -fN * rolloff - 4 * df                            # just below the vestige (-alpha fsym / 4)
    j = np.arange(nin)
    u = np.mod(j - math.floor(f_lo / df), nin) + math.floor(f_lo / df)          # signed alias index
    f = u * df
    fp = np.abs(f - fN)                                      # RRC centred at +fsym/4
    G = np.zeros(nin)
    G[fp <= fN * (1 - rolloff)] = 1.0
    tr = (fp > fN * (1 - rolloff)) & (fp <= fN * (1 + rolloff))
    G[tr] = np.sqrt(0.5 * (1 + np.cos(np.pi * (fp[tr] - fN * (1 - rolloff)) / (2 * rolloff * fN))))
    keep = (G > 0) & (np.abs(u) < nout // 2)
    in_bins = j[keep].astype(np.int64)
    out_bins = np.mod(u[keep], nout).astype(np.int64)
    g = (G[keep] * nout / nin).astype(np.complex64)
    n_keep = int(math.floor(N * nout / nin))
    for a_ in (in_bins, out_bins, g):
        a_.setflags(write=False)
    return nin, nout, n_keep, in_bins, out_bins, g


def _smooth_range(lo: int, hi: int):
    out = []
    p2 = 1
    while p2 <= hi:
        p3 = p2
        while p3 <= hi:
            p5 = p3
            while p5 <= hi:
                p7 = p5
                while p7 <= hi:
                    if p7 >= lo:
                        out.append(p7)
                    p7 *= 7
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return out


def vsb_matched_filter(x, fs: float, rolloff: float = ROLLOFF, span=None):
    """Rows of `(..., N)` complex baseband with the pilot at DC (phase 0) -> (complex matched-filter output at
    fs2 ~ 2 fsym (..., N2) complex64, fs2). Re of the output at the symbol instants is the 8-level symbol stream
    (see the module docstring for the derivation). Done in the frequency domain in one FFT pair: the zero-padded
    row's spectrum times the exact VSB response G(f) = RRC_{fsym/2, rolloff}(f - fsym/4) (no truncation), placed on
    the bins of an inverse FFT at fs2 = fs n_out / n_in (linear, not circular, convolution: the padding exceeds the
    response's significant length). `span` is accepted for compatibility and ignored."""
    xp = xp_of(x)
    F = fft_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    nin, nout, n_keep, ib, ob, g = _mf_plan(int(N), float(fs), float(rolloff))
    X = F.fft(x2.astype(xp.complex64, copy=False), n=nin, axis=-1)
    Y = xp.zeros((B, nout), dtype=xp.complex64)
    if xp is np:
        Y[:, ob] = X[:, ib] * g[None, :]
    else:                                     # the plan's tables uploaded once per (N, fs, rolloff), not per call
        pk = ("vsb_mf", int(N), float(fs), float(rolloff))
        obd = device_const(pk + ("ob",), lambda: ob)
        ibd = device_const(pk + ("ib",), lambda: ib)
        gd = device_const(pk + ("g",), lambda: g)
        Y[:, obd] = X[:, ibd] * gd[None, :]
    del X
    y = F.ifft(Y, axis=-1)[:, :n_keep]
    return unflat(xp.ascontiguousarray(y.astype(xp.complex64, copy=False)), bshape), fs * nout / nin


# ============================================================================================ segment sync
def _sync_corr(yr):
    """c[n] = y[n] - y[n+2] - y[n+4] + y[n+6] (the segment-sync pattern at 2 samples per symbol)."""
    n = yr.shape[-1] - 6
    return yr[..., :n] - yr[..., 2: 2 + n] - yr[..., 4: 4 + n] + yr[..., 6: 6 + n]


@dataclass
class SegmentSync:
    """Per row: start (float64, sample of y at fs2 where the first full segment's sync starts), period (float64
    samples per segment at fs2), clock_ppm (symbol clock vs SYMBOL_RATE, using fs2), comb_z, comb_coherence
    (float32), n_segments (int: segments covered by the capture, the nominal count)."""

    start: object
    period: object
    clock_ppm: object
    comb_z: object
    comb_coherence: object
    n_segments: int


def segment_sync(y, fs2: float, chunk_segments: int = 8, block_min_pmr: float = 3.0,
                 max_ppm: float = 200.0) -> SegmentSync:
    """Segment-sync detection and symbol timing on the matched-filter output y (complex or real, (..., N2) at
    fs2 ~ 2 fsym): the sync correlation's positive part folded modulo the (fractional) segment period, tracked
    in blocks of `chunk_segments` segments with `dsss.track_train` (full-segment windows, unwrapping, line fit,
    re-centred second pass), comb statistics at the tracked positions (stage 4 of the module docstring)."""
    from .dsss import fold_phase, track_train
    xp = xp_of(y)
    y2, bshape = flat(y)
    yr = (y2.real if xp.iscomplexobj(y2) else y2).astype(xp.float32)
    yr = yr - yr.mean(axis=1, keepdims=True)
    B, N2 = yr.shape
    c = _sync_corr(yr)                                                        # (B, N2 - 6)
    W = c.shape[1]
    P = SEGMENT_SYMBOLS * fs2 / SYMBOL_RATE                                   # nominal samples per segment
    if W < P + 8:
        raise ValueError("capture shorter than one data segment")
    pc = xp.maximum(c, 0)
    phase, _, _ = fold_phase(pc, P, fold_res=1, mainlobe=4.0)
    tau, period = track_train(pc, phase, P, block=chunk_segments, track="linear", block_min_pmr=block_min_pmr,
                              max_ppm=max_ppm, h2=12)
    ok = (tau >= 0) & (tau <= W - 1)
    comb_z, coh = _comb_stats(c, pc, P, period, xp)
    lo = xp.argmax(ok, axis=1)
    start = xp.take_along_axis(tau, lo[:, None], axis=1)[:, 0]
    ppm = ((fs2 * SEGMENT_SYMBOLS / period) / SYMBOL_RATE - 1.0) * 1e6
    Uf = lambda a: unflat(a, bshape)  # noqa: E731
    return SegmentSync(start=Uf(start), period=Uf(period), clock_ppm=Uf(ppm), comb_z=Uf(comb_z),
                       comb_coherence=Uf(coh), n_segments=int(W // P))


def _comb_stats(c, pc, P: float, period, xp):
    """Cross-validated comb statistics of the sync correlation c (B, W): the phase is chosen on the even segments
    (fold of pc) and scored on the odd ones, and vice versa, so a selected noise maximum does not score. Per half:
    z = (sum over the scored segments of c at the chosen positions - mean of the same sum at 63 other offsets) /
    their std; coherence = that sum / the sum of |c|. Returns (z0 + z1) / sqrt(2) (N(0, 1) for noise) and the mean
    coherence (~0 for noise, -> 1 for ATSC)."""
    from .dsss import fold_phase
    B, W = c.shape
    if xp is np:
        n = np.arange(W, dtype=np.float64)
        half = (np.floor(n / P).astype(np.int64) % 2)
    else:                                     # the same values computed on the device (it was a (W,) host upload)
        half = (xp.floor(xp.arange(W, dtype=xp.float64) / P).astype(xp.int64) % 2)
    M = int(math.ceil(W / P)) + 2
    m = xp.arange(M, dtype=xp.float64)
    offs = (np.arange(64) + 0.5) * (P / 64.0)
    offs = xp.asarray(offs[np.abs(_wrap_np(offs, P)) > 8.0])
    zs, cs = [], []
    for h in (0, 1):
        ph, _, _ = fold_phase(xp.where(half[None, :] == h, pc, 0), P, fold_res=1, mainlobe=4.0)
        t = ph[:, None] + (m[None, :] - 1.0) * period[:, None]                # (B, M)
        sel = (t >= 0) & (t <= W - 1) & ((xp.floor(t / P).astype(xp.int64) % 2) != h)
        on = xp.where(sel, _interp_cubic(c, xp.where(sel, t, 0.0)), 0)
        on_sum = on.sum(axis=1)
        mag = xp.abs(on).sum(axis=1)
        pos = t[:, :, None] + offs[None, None, :]
        okp = sel[:, :, None] & (pos <= W - 1)
        cof = _interp_cubic(c, xp.where(okp, pos, 0.0).reshape(B, -1)).reshape(pos.shape)
        Z = xp.where(okp, cof, 0).sum(axis=1)                                 # (B, n_offsets)
        zs.append((on_sum - Z.mean(axis=1)) / xp.maximum(Z.std(axis=1), 1e-30))
        cs.append(on_sum / xp.maximum(mag, 1e-30))
    return ((zs[0] + zs[1]) / math.sqrt(2.0)).astype(xp.float32), (0.5 * (cs[0] + cs[1])).astype(xp.float32)


def _wrap_np(d, P):
    return d - P * np.floor(d / P + 0.5)


def symbol_stream(y, start, period, n_segments: int | None = None):
    """The complex matched-filter output y (..., N2) interpolated (cubic) at the symbol instants
    start + m period / 832 for m < n_segments * 832 (default: the whole segments every row holds).
    Returns ((..., n_segments * 832) complex64, n_segments); instants past the end are 0."""
    xp = xp_of(y)
    y2, bshape = flat(y)
    B, N2 = y2.shape
    st = per_row(start, B, xp)
    pe = per_row(period, B, xp)
    if n_segments is None:                       # whole segments after a start < one period (nominal period, +0.1 %)
        Pn = _SEG2 * 1.001 * (1 + _RATE_TOL)
        n_segments = max(0, int((N2 - 4 - Pn) // Pn))
    m = xp.arange(n_segments * SEGMENT_SYMBOLS, dtype=xp.float64)
    pos = st[:, None] + m[None, :] * (pe / SEGMENT_SYMBOLS)[:, None]
    ys = _interp_cubic(y2.astype(xp.complex64, copy=False), pos)
    ys = xp.where(pos <= N2 - 1, ys, 0).astype(xp.complex64)
    return unflat(ys, bshape), n_segments


# ============================================================================================ field sync
_TAPER_HALF = 24          # taper kernel half-length (symbols)
_TAPER_SEP = 4            # main-lobe half-width of the tapered profile (symbols): first null at +-4
_CFAR_WIN = 64            # echo CFAR window half-length (symbols)


@lru_cache(maxsize=1)
def _halfband_taper_host() -> np.ndarray:
    """Lag-axis kernel w_j = integral_0^0.5 sin^2(2 pi f) exp(j 2 pi f j) df, j = -24 .. 24: a Hann window across
    the band the symbol-rate VSB signal occupies (0 .. fsym/2 with the pilot at DC), normalised to w_0 = 1. The
    complex symbol-rate VSB stream has a one-sided spectrum, so its correlations carry lobes of 2 / (pi |l|) at odd
    lags l (-3.9 dB at +-1, -13.5 dB at +-3); the taper brings them below -30 dB for a main lobe of +-4 symbols."""
    f = (np.arange(20000) + 0.5) / 20000 * 0.5
    j = np.arange(-_TAPER_HALF, _TAPER_HALF + 1)
    w = (np.sin(2 * np.pi * f)[None, :] ** 2 * np.exp(2j * np.pi * f[None, :] * j[:, None])).mean(axis=1) * 0.5
    w = (w / w[_TAPER_HALF]).astype(np.complex64)
    w.setflags(write=False)
    return w


def _halfband_taper(xp):
    w = _halfband_taper_host()
    return w if xp is np else xp.asarray(w)


@lru_cache(maxsize=8)
def _known_profile_host(t511_b: bytes, t63_b: bytes, L: int, rolloff: float, span: int) -> np.ndarray:
    """(2, 4L + 1) complex64: the tapered PN511 correlation profile (lags -2L .. 2L) produced by one path alone
    over the known part of a field-sync segment (sync, PN511, three PN63 with the middle one of polarity
    + / - for parity 0 / 1; everything else zero), through the symbol-rate VSB cascade rho(m) = (g * g)(2m)
    (complex: its imaginary part is the quadrature ISI), normalised to 1 at lag 0. Subtracting it, scaled by
    the measured lag-0 value, removes the main path's own correlation sidelobes before the echo search."""
    t511 = np.frombuffer(t511_b, dtype=np.float32)
    t63 = np.frombuffer(t63_b, dtype=np.float32)
    g = vsb_taps(rolloff, span).astype(np.complex128)
    gg = np.convolve(g, g)
    c = (gg.size - 1) // 2
    M = min(60, c // 2)
    rho = gg[c + 2 * np.arange(-M, M + 1)] / gg[c]
    w = _halfband_taper_host().astype(np.complex128)
    out = np.zeros((2, 4 * L + 1), dtype=np.complex64)
    for par in (0, 1):
        lv = np.zeros(SEGMENT_SYMBOLS)
        lv[:4] = SEGMENT_SYNC
        lv[PN511_START: PN511_START + PN511_LEN] = 5.0 * t511
        for i, s0 in enumerate(PN63_STARTS):
            lv[s0: s0 + PN63_LEN] = 5.0 * t63 * (-1.0 if (i == 1 and par) else 1.0)
        pad = 2 * L + M + PN511_LEN
        seq = np.concatenate([np.zeros(pad), lv, np.zeros(pad)])
        ref = np.convolve(seq, rho, mode="same")
        p0 = pad + PN511_START - 2 * L
        C = np.array([np.dot(ref[p0 + l: p0 + l + PN511_LEN], t511) for l in range(4 * L + 1)]) / PN511_LEN
        C = np.convolve(C, w, mode="same")
        out[par] = (C / C[2 * L]).astype(np.complex64)
    out.setflags(write=False)
    return out


def field_templates(xp=np):
    """(+-1 PN511 (511,) float32, +-1 PN63 (63,) float32) from `nacw.core.seq.atsc` (binary 1 -> +1)."""
    from nacw.core.seq import atsc
    pn511 = 2.0 * np.asarray(_host(atsc.pn511()), dtype=np.float32) - 1.0
    pn63 = 2.0 * np.asarray(_host(atsc.pn63()), dtype=np.float32) - 1.0
    return (pn511, pn63) if xp is np else (xp.asarray(pn511), xp.asarray(pn63))


@dataclass
class FieldSync:
    """Per row: found (bool), segment (int64 index in the symbol stream's segments, -1 if none), corr (float32
    normalised PN511 correlation of the best segment), parity (int8 0 / 1, -1 if none: 1 = middle PN63 inverted),
    pn63_corr (..., 3) float32 normalised correlations of the three PN63, pn511_psr_db (float32), echo_delay_us /
    echo_rel_db / echo_phase (..., n_echo) float (NaN padded), echo_profile (..., 2 L + 1) float32 |C| / main
    path over lags -L .. L symbols (before CLEAN), main_lag (int64: lag of the strongest |C|; 0 when the timing
    reference, i.e. the path the segment sync locked to, is also the strongest)."""

    found: object
    segment: object
    corr: object
    parity: object
    pn63_corr: object
    pn511_psr_db: object
    echo_delay_us: object
    echo_rel_db: object
    echo_phase: object
    echo_profile: object
    main_lag: object
    segment_corr: object = field(repr=False, default=None)


def _norm_corr(seg, tmpl, xp):
    """sum(seg * tmpl) / sqrt(sum seg^2 * sum tmpl^2) along the last axis."""
    num = (seg * tmpl).sum(axis=-1)
    den = xp.sqrt((seg * seg).sum(axis=-1) * float((tmpl * tmpl).sum()))
    return (num / xp.maximum(den, 1e-30)).astype(xp.float32)


def field_sync(ys, n_segments: int, templates=None, field_threshold: float = 0.3, echo_window_us: float = 40.0,
               n_echo: int = 3, echo_min_snr_db: float = 12.0, echo_floor_db: float = -30.0,
               symbol_rate: float = SYMBOL_RATE, rolloff: float = ROLLOFF, span: int = 20) -> FieldSync:
    """Field-sync detection on a segment-aligned symbol stream ys (..., n_segments * 832) complex (from
    `symbol_stream`): PN511 per segment, PN63 parity, PN511 echo profile (stage 6 of the module docstring).
    `templates` = (+-1 PN511, +-1 PN63), default `field_templates()`."""
    from .filters import fir_filter
    xp = xp_of(ys)
    y2, bshape = flat(ys)
    B = y2.shape[0]
    S = int(n_segments)
    if S < 1:
        raise ValueError("no whole segment")
    t511, t63 = field_templates(xp) if templates is None else (xp.asarray(templates[0], dtype=xp.float32),
                                                                 xp.asarray(templates[1], dtype=xp.float32))
    yr = y2.real.astype(xp.float32)
    yr = yr - yr.mean(axis=1, keepdims=True)
    seg = yr[:, : S * SEGMENT_SYMBOLS].reshape(B, S, SEGMENT_SYMBOLS)
    c511 = _norm_corr(seg[:, :, PN511_START: PN511_START + PN511_LEN], t511[None, None, :], xp)     # (B, S)
    best = xp.argmax(c511, axis=1)
    rows = xp.arange(B)
    cbest = c511[rows, best]
    found = cbest >= field_threshold
    fseg = seg[rows, best]                                                    # (B, 832)
    q = xp.stack([_norm_corr(fseg[:, s0: s0 + PN63_LEN], t63[None, :], xp) for s0 in PN63_STARTS], axis=1)
    inv = q[:, 1] * (q[:, 0] + q[:, 2]) < 0
    parity = xp.where(found, inv.astype(xp.int8), -1).astype(xp.int8)
    # echo profile around the detected PN511
    L = int(round(echo_window_us * 1e-6 * symbol_rate))
    nwin = 2 * L + PN511_LEN
    p0 = best.astype(xp.int64) * SEGMENT_SYMBOLS + PN511_START - L
    idx = p0[:, None] + xp.arange(nwin, dtype=xp.int64)[None, :]
    inr = (idx >= 0) & (idx < S * SEGMENT_SYMBOLS)
    win = xp.where(inr, xp.take_along_axis(y2, xp.clip(idx, 0, y2.shape[1] - 1), axis=1), 0).astype(xp.complex64)
    win = win - xp.where(inr, win, 0).sum(axis=1, keepdims=True) / xp.maximum(inr.sum(axis=1, keepdims=True), 1)
    win = xp.where(inr, win, 0)
    C = _corr_valid(win, t511.astype(xp.complex64), float(PN511_LEN), 1 << 28)   # (B, 2L + 1)
    C = fir_filter(C, _halfband_taper(xp)).astype(xp.complex64)              # Hann across the VSB half band
    A = xp.abs(C).astype(xp.float32)
    Cm = C[:, L]                                                              # the main path (timing reference)
    amain = xp.maximum(xp.abs(Cm), 1e-30)
    prof = (A / amain[:, None]).astype(xp.float32)
    kp = _known_profile_host(np.ascontiguousarray(_host(t511), dtype=np.float32).tobytes(),
                             np.ascontiguousarray(_host(t63), dtype=np.float32).tobytes(), L,
                             float(rolloff), int(span))
    kp = kp if xp is np else xp.asarray(kp)
    Rw = xp.where((parity == 1)[:, None], kp[1][None, :], kp[0][None, :])     # (B, 4L + 1), lag 0 at 2L
    lags = xp.arange(2 * L + 1, dtype=xp.int64)

    def shifted(lag):     # the one-path profile of a path at (B,) lag index, on the lags 0 .. 2L
        return xp.take_along_axis(Rw, xp.clip(lags[None, :] - lag[:, None] + 2 * L, 0, 4 * L), axis=1)

    # CLEAN: remove the main path (lag 0 = index L, the timing reference), then the strongest residual path,
    # n_echo times, each with its own deterministic sidelobes over the known field-sync content
    Cr = C - Cm[:, None] * shifted(xp.full((B,), L, dtype=xp.int64))
    excl = xp.broadcast_to(xp.abs(lags - L)[None, :] < _TAPER_SEP, (B, 2 * L + 1)).copy()
    k = max(1, int(n_echo))
    pidx = xp.zeros((B, k), dtype=xp.int64)
    pv = xp.zeros((B, k), dtype=xp.complex64)
    pfr = xp.zeros((B, k), dtype=xp.float64)
    pam = xp.zeros((B, k), dtype=xp.float64)
    for j in range(k):
        Ar = xp.abs(Cr)
        i = xp.argmax(xp.where(excl, 0, Ar), axis=1)
        v = Cr[rows, i]
        am, a0, ap = Ar[rows, xp.clip(i - 1, 0, 2 * L)], Ar[rows, i], Ar[rows, xp.clip(i + 1, 0, 2 * L)]
        d = _parabola(am, a0, ap, xp)
        pidx[:, j] = i
        pv[:, j] = v
        pfr[:, j] = d
        pam[:, j] = a0 - 0.25 * (am - ap) * d                                  # parabola vertex: sub-lag amplitude
        Cr = Cr - v[:, None] * shifted(i)
        excl |= xp.abs(lags[None, :] - i[:, None]) < _TAPER_SEP
    # cell-averaging CFAR on the final residual: local mean of |Cr|^2 over +-_CFAR_WIN lags outside the paths
    P2 = xp.where(excl, 0, xp.abs(Cr) ** 2).astype(xp.float64)
    m = (~excl).astype(xp.float64)
    z1 = xp.zeros((B, 1))
    cs = xp.concatenate([z1, xp.cumsum(P2, axis=1)], axis=1)
    cm = xp.concatenate([z1, xp.cumsum(m, axis=1)], axis=1)
    n = 2 * L + 1
    lo = xp.clip(pidx - _CFAR_WIN, 0, n)
    hi = xp.clip(pidx + _CFAR_WIN + 1, 0, n)
    tk = lambda a, ix: xp.take_along_axis(a, ix, axis=1)  # noqa: E731
    local = (tk(cs, hi) - tk(cs, lo)) / xp.maximum(tk(cm, hi) - tk(cm, lo), 1.0)
    pval = xp.maximum(pam, xp.abs(pv))
    cfar_ok = pval * pval >= local * 10 ** (echo_min_snr_db / 10.0)
    off = ~excl
    rms = xp.sqrt(xp.where(off, P2, 0).sum(axis=1) / xp.maximum(off.sum(axis=1), 1))
    psr = 20 * xp.log10(amain / xp.maximum(rms, 1e-30))
    rel_all = 20 * xp.log10(xp.maximum(pval, 1e-30) / amain[:, None])
    ok = cfar_ok & (rel_all >= echo_floor_db) & found[:, None]
    # accepted paths to the front, in CLEAN order (decreasing amplitude)
    order = xp.argsort((~ok).astype(xp.int64) * k + xp.arange(k)[None, :], axis=1)
    ok, pidx, pv, rel_all, pfr = (xp.take_along_axis(a, order, axis=1) for a in (ok, pidx, pv, rel_all, pfr))
    lag = (pidx - L).astype(xp.float64) + pfr
    delay = xp.where(ok, lag / symbol_rate * 1e6, np.nan)
    rel = xp.where(ok, rel_all, np.nan)
    eph = xp.where(ok, xp.angle(pv * xp.conj(Cm)[:, None]), np.nan)
    psr = xp.where(found, psr, np.nan).astype(xp.float32)
    main = xp.argmax(A, axis=1)
    Uf = lambda a: unflat(a, bshape)  # noqa: E731
    return FieldSync(found=Uf(found), segment=Uf(xp.where(found, best, -1).astype(xp.int64)), corr=Uf(cbest),
                     parity=Uf(parity), pn63_corr=Uf(q), pn511_psr_db=Uf(psr), echo_delay_us=Uf(delay),
                     echo_rel_db=Uf(rel.astype(xp.float32)), echo_phase=Uf(eph.astype(xp.float32)),
                     echo_profile=Uf(prof), main_lag=Uf((main - L).astype(xp.int64)), segment_corr=Uf(c511))


# ============================================================================================ levels
def levels(ys, n_segments: int, field_segment=None):
    """Unequalised level statistics of a segment-aligned symbol stream: (gain (...) float32 = the +-5 sync level
    / 5, pilot_level (...) float32 = the DC of the data symbols on the +-7 scale, mer_db (...) float32 of the data
    symbols sliced to +-1, +-3, +-5, +-7). `field_segment` (per row, -1 for none) is left out."""
    xp = xp_of(ys)
    y2, bshape = flat(ys)
    B = y2.shape[0]
    S = int(n_segments)
    seg = y2.real[:, : S * SEGMENT_SYMBOLS].reshape(B, S, SEGMENT_SYMBOLS).astype(xp.float32)
    use = xp.ones((B, S), dtype=bool)
    if field_segment is not None:
        fsg = per_row(field_segment, B, xp, np.int64)
        use &= xp.arange(S)[None, :] != fsg[:, None]
    sync = xp.asarray(np.array(SEGMENT_SYNC, dtype=np.float32))
    g_seg = (seg[:, :, :4] * sync[None, None, :]).sum(axis=2) / float((sync * sync).sum())      # (B, S), DC-free
    nuse = xp.maximum(use.sum(axis=1), 1).astype(xp.float32)
    gain = (xp.where(use, g_seg, 0).sum(axis=1) / nuse).astype(xp.float32)
    data = seg[:, :, 4:]
    usef = use[:, :, None].astype(xp.float32)
    dc = ((data * usef).sum(axis=(1, 2)) / (nuse * (SEGMENT_SYMBOLS - 4))).astype(xp.float32)
    g = xp.where(xp.abs(gain) > 1e-30, gain, 1.0).astype(xp.float32)
    v = (data - dc[:, None, None]) / g[:, None, None]
    ref = xp.clip(2 * xp.floor(v * 0.5) + 1, -7, 7)
    err = (((v - ref) ** 2) * usef).sum(axis=(1, 2))
    pw = ((ref * ref) * usef).sum(axis=(1, 2))
    mer = (10 * xp.log10(xp.maximum(pw, 1e-30) / xp.maximum(err, 1e-30))).astype(xp.float32)
    Uf = lambda a: unflat(a, bshape)  # noqa: E731
    return Uf(gain), Uf((dc / g).astype(xp.float32)), Uf(mer)


# ============================================================================================ front end
@dataclass
class VsbFrontEnd:
    """Everything `vsb_front_end` measured, per row (leading axes = the input's batch axes).

    pilot          Pilot (freq_hz, offset_hz, phase, snr_db, phase_rms, coarse_hz)
    pilot_offset_hz, carrier_phase   shortcuts into `pilot`
    seg_start      (...) float64  sample of x (at fs) where the first full segment's sync starts
    timing_phase   (...) float64  fractional symbol phase of seg_start against x's sample grid (0 .. 1 symbols)
    clock_ppm, comb_z, comb_coherence   from `segment_sync`
    field_found, field_segment, field_parity, pn511_corr, pn63_corr, pn511_psr_db, echo_*   from `field_sync`
    field_start    (...) float64  sample of x where the field-sync segment starts (NaN if none)
    gain, pilot_level, mer_db     from `levels` (unequalised)
    symbols        (..., S * 832) complex64 segment-aligned symbol stream (Re = 8-level symbols), n_segments S
    fs2            the matched filter's sample rate (~2 fsym)
    """

    pilot: Pilot
    pilot_offset_hz: object
    carrier_phase: object
    seg_start: object
    timing_phase: object
    clock_ppm: object
    comb_z: object
    comb_coherence: object
    field_found: object
    field_segment: object
    field_parity: object
    field_start: object
    pn511_corr: object
    pn63_corr: object
    pn511_psr_db: object
    echo_delay_us: object
    echo_rel_db: object
    echo_phase: object
    echo_profile: object
    gain: object
    pilot_level: object
    mer_db: object
    symbols: object = field(repr=False, default=None)
    n_segments: int = 0
    fs2: float = 0.0
    segsync: SegmentSync = field(repr=False, default=None)
    fieldsync: FieldSync = field(repr=False, default=None)


def vsb_front_end(x, fs: float, f_center=0.0, *, search_hz: float = 100e3, rolloff: float = ROLLOFF,
                  span: int = 20, templates=None, field_threshold: float = 0.3, echo_window_us: float = 40.0,
                  n_echo: int = 3, echo_min_snr_db: float = 12.0, chunk_segments: int = 8,
                  pilot_blocks: int = 16) -> VsbFrontEnd:
    """The 8-VSB front end on every row of `(..., N)` complex baseband x at fs, the 6 MHz channel centred at
    `f_center` (Hz, roughly): pilot -> carrier -> VSB matched filter at 2 fsym -> segment sync and symbol clock ->
    symbol stream -> field sync, parity and echoes -> unequalised levels. The capture must hold a field-sync
    segment (one per 24.2 ms) for the field results; the segment timing needs >= 5 segments (0.4 ms; tested), the
    cross-validated comb_z becomes informative from ~1 ms (z ~ 9 at 2.3 ms), the clock estimate from ~2 ms."""
    from .resample import mix
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    pl = pilot_search(x2, fs, f_center=f_center, search_hz=search_hz, n_blocks=pilot_blocks)
    xd = mix(x2, -pl.freq_hz, fs, phase0=-pl.phase)
    y, fs2 = vsb_matched_filter(xd, fs, rolloff=rolloff, span=span)
    del xd
    ss = segment_sync(y, fs2, chunk_segments=chunk_segments)
    ys, S = symbol_stream(y, ss.start, ss.period)
    if S < 1:
        raise ValueError("capture too short for one whole segment after the first segment start")
    fsync = field_sync(ys, S, templates=templates, field_threshold=field_threshold,
                       echo_window_us=echo_window_us, n_echo=n_echo, echo_min_snr_db=echo_min_snr_db,
                       rolloff=rolloff, span=span)
    gain, plev, mer = levels(ys, S, field_segment=fsync.segment)
    ratio = fs / fs2                                                           # x samples per y sample
    seg_start = ss.start * ratio
    fstart_y = ss.start + fsync.segment.astype(xp.float64) * ss.period
    field_start = xp.where(fsync.found, fstart_y * ratio, np.nan)
    tph = xp.mod(seg_start * SYMBOL_RATE / fs, 1.0)
    Uf = lambda a: unflat(a, bshape)  # noqa: E731
    return VsbFrontEnd(
        pilot=Pilot(*(Uf(getattr(pl, f)) for f in ("freq_hz", "offset_hz", "phase", "snr_db", "phase_rms",
                                                    "coarse_hz"))),
        pilot_offset_hz=Uf(pl.offset_hz), carrier_phase=Uf(pl.phase), seg_start=Uf(seg_start),
        timing_phase=Uf(tph), clock_ppm=Uf(ss.clock_ppm), comb_z=Uf(ss.comb_z), comb_coherence=Uf(ss.comb_coherence),
        field_found=Uf(fsync.found), field_segment=Uf(fsync.segment), field_parity=Uf(fsync.parity),
        field_start=Uf(field_start), pn511_corr=Uf(fsync.corr), pn63_corr=Uf(fsync.pn63_corr),
        pn511_psr_db=Uf(fsync.pn511_psr_db), echo_delay_us=Uf(fsync.echo_delay_us), echo_rel_db=Uf(fsync.echo_rel_db),
        echo_phase=Uf(fsync.echo_phase), echo_profile=Uf(fsync.echo_profile), gain=Uf(gain), pilot_level=Uf(plev),
        mer_db=Uf(mer), symbols=Uf(ys), n_segments=S, fs2=float(fs2), segsync=ss, fieldsync=fsync)


__all__ = ["SYMBOL_RATE", "SEGMENT_SYMBOLS", "FIELD_SEGMENTS", "SEGMENT_SYNC", "ROLLOFF", "CHANNEL_HZ",
           "PILOT_FROM_EDGE_HZ", "PN511_START", "PN63_STARTS", "pilot_nominal_hz", "Pilot", "pilot_search",
           "vsb_taps", "vsb_matched_filter", "SegmentSync", "segment_sync", "symbol_stream", "field_templates",
           "FieldSync", "field_sync", "levels", "VsbFrontEnd", "vsb_front_end"]
