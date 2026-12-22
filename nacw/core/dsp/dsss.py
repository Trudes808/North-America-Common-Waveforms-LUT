"""Direct-sequence despreading with peak-train tracking, and the IEEE 802.11b 1 / 2 Mbit/s (Barker-11) receiver.

    t  = code_template(code, chip_rate, fs)                # host template of one code period at fs
    tr = despread(x, t)                                     # (..., N) complex -> DsssTrack (despread symbols)
    tr = despread_code(x, code, chip_rate, fs)              # the two in one call
    rx = rx_80211b(x, fs)                                   # 802.11b DSSS PPDU: SFD, PLCP header, 1 / 2 Mbit/s payload

Generic primitive (`code_template` + `despread`)
-------------------------------------------------
A direct-sequence signal is a train of code periods: every period of P = n_chips * fs / chip_rate samples (any
real value: 11 Mchip/s at 20 / 22 / 25 / 44 MSps, 2 Mchip/s, 1.023 Mchip/s ...) carries one data symbol times the
code. `despread` takes every row of `(..., N)` x through:

1. Correlation with the template of one code period, through one FFT per row (`fft_of`), valid mode:
   c[n] = sum_k x[n + k] conj(t[k]) / sum_k |t[k]|^2, so a code period of amplitude A s at offset n gives c[n] = A s
   (despread symbols are on the scale of the input chips).
2. Fold: |c|^2 averaged modulo P (an integer P is a reshape; a fractional P goes into `fold_res` bins per sample by
   exact phase, one bincount). The peak bin, refined by a parabola, is the phase of the peak train; its
   peak-to-average is the lock metric `pmr`, and (peak - floor) / floor, with the floor taken more than `mainlobe`
   samples from the peak, is the despreading SNR estimate `snr_db` (Es/N0 of the despread symbols, averaged over
   the whole row, so a burst that fills half the row reads ~3 dB low; it saturates at the code's own sidelobe
   level, about 20 dB for Barker-11).
3. Tracking (`track_train`): around every predicted peak t_m = phase + (m - 1) P a window of +-floor(P/2)
   samples of |c|^2 (linearly interpolated at the exact fractional positions) is summed over blocks of `block`
   periods (one fused kernel on the GPU; only windows wholly inside the row); each block's peak (parabola) gives its
   timing offset. Offsets are unwrapped modulo P across the blocks that hold a peak (block peak-to-average >=
   `block_min_pmr` and at least half a block of whole windows), blocks farther
   from the weighted median than the largest physical drift (`max_ppm`) are dropped, and the rest are fitted by a
   weighted line (`track="linear"`: a constant chip-clock error, the slope gives `chip_rate_ppm`) or interpolated
   block to block (`track="block"`: follows clock wander). A second pass re-centres the windows on that track
   (the parabola's bias toward the sample grid vanishes at offset 0). A chip-clock error of tens of ppm over a long
   burst therefore does not lose lock (tested: 80 ppm over 12 ms, 0.05 sample rms).
4. Despread symbols: c (complex) interpolated (4-point cubic, Keys a = -1/2) at every tracked peak. Peaks whose
   position falls outside the correlation are dropped; the rest are packed to the front of the row
   (`symbols` (..., M) complex64 zero padded, `count`); `times` are the code epochs (start of chip 0) in samples
   of x, NaN padded.

Time convention: template sample k is the average of the chip waveform over [a + k, a + k + 1) samples after the
code epoch, a = support_lo * fs / chip_rate (0 for rectangular chips), i.e. it stands for the instant a + k + 0.5.
A code whose epoch is at sample n0 of x (x[n] = w(n - n0)) peaks at c[n0 + lead], lead = a + 0.5, and `despread`
reports times = peak - lead. The box average makes the template tolerant of where the chip edges fall between
samples (non-integer samples per chip) and of the receiver's anti-alias filter.

Chip pulses: "rect" (support 0..1 chip), "half_sine" (sin(pi t / 2), support 0..2 chips: O-QPSK, with
`oqpsk_code(chips)` putting the odd chips on Q), or a callable p(t) of time in chips with `support=(lo, hi)`.
A carrier offset df costs sinc(df * P / fs) of correlation; pass `f_offset` (Hz, per row) to remove a known one.

802.11b (`rx_80211b`)
--------------------
Barker-11 at 11 Mchip/s, one symbol per microsecond -> `despread_code` -> differential detection
(`qam.diff_detect`) -> a coarse rotation removed (angle of sum z^2 / |z| over the row, / 2: unambiguous for a
carrier offset below 250 kHz; DQPSK symbols do not bias it) -> DBPSK decisions (`qam.dpsk_hard`, table
80211b_dbpsk) -> self-synchronising descrambler (x^7 + x^4 + 1, `seq.wifi.descramble_selfsync`) -> SFD search
(`correlate.hard_pattern_search`, long 0xF3A0 and short 0x05CF from `wifi.dsss_plcp.sfd_bits`, at most
`sfd_max_err` errors, and the `sync_check` bits before it must be descrambled ones (long SYNC) or zeros (short
SYNC) within `sync_max_err`; the earliest such hit wins) -> the rotation refined on those SYNC + SFD symbols
(data-aided DBPSK) before any DQPSK decision -> PLCP header (long: 48 DBPSK bits; short: 24 DQPSK symbols at
2 Mbit/s, table 80211b_dqpsk, descrambled continuing from the SFD) -> `dsss_plcp.plcp_header_parse`
(CRC-16) -> payload of LENGTH microseconds = LENGTH symbols at 1 Mbit/s (DBPSK) or 2 Mbit/s (DQPSK), descrambled
continuing from the header. 5.5 / 11 Mbit/s (CCK) payloads are not demodulated here (`payload_supported` False);
`payload_time` gives the sample where their first chip starts.
Residual carrier offset: data-aided, the angle of sum_k z_k exp(-j phi_k) over the preamble, header and payload
(phi_k the decided phase change) added to the coarse rotation, divided by 2 pi T_sym (T_sym from the tracked code
period). `snr_db`: data-aided, the despread symbols de-rotated by the accumulated decided phase and offset are
constant within blocks of 16 symbols: unbiased |mean|^2 over the within-block variance, over the same span.

Constants and sources
---------------------
* Barker-11 "+1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1 (first chip first)", 11 Mchip/s, 1 us symbols: catalog record
  wifi_80211b_dsss (lut.spreading.code); taken from `nacw.core.seq.wifi.barker11()` (lazy import) and checked
  against the catalog text in the tests.
* DBPSK / DQPSK phase tables, PLCP header layout, CRC-16, SFD values: `nacw.core.dsp.qam` and
  `nacw.core.wifi.dsss_plcp` (their docstrings give the sources). Short preamble = 56 scrambled zeros + SFD 0x05CF
  at 1 Mbit/s, then the header at 2 Mbit/s DQPSK: catalog wifi_80211b_dsss (lut.modulation, verify.sync); the
  short SFD value is marked unverified there.
* Scrambler polynomial z^-7 + z^-4 + 1, self-synchronising: catalog (verify.known_structure);
  `seq.wifi.descramble_selfsync`. Its seeds are irrelevant to a self-synchronising descrambler (only the first 7
  output bits depend on them) and are not used.
* No other constant: the tracking parameters (block, thresholds) are receiver design choices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import xp_of
from ._util import conv_len, fft_of, flat, per_row, unflat

BARKER_CHIP_RATE = 11.0e6          # catalog wifi_80211b_dsss: chip_rate_hz
BARKER_SYMBOL_RATE = 1.0e6         # catalog wifi_80211b_dsss: symbol_rate_hz (11 chips per symbol)
_SNR_BLOCK = 16                    # symbols per coherent block of the data-aided SNR estimate
_PULSES = {"rect": (0.0, 1.0), "half_sine": (0.0, 2.0)}


# ============================================================================================ template
@dataclass(frozen=True)
class CodeTemplate:
    """One code period sampled at fs: `taps` (L,) complex64 host (read-only), `period` samples per code period
    (float), `lead` samples from the code epoch to the template's reference (despread reports peak - lead),
    `spc` samples per chip."""

    taps: np.ndarray
    period: float
    lead: float
    spc: float

    def mainlobe(self) -> float:
        """Half-width (samples) of the correlation main lobe excluded from the SNR floor."""
        return max(2.0, 1.5 * self.spc)


def _pulse_fn(pulse, support):
    """(p, (lo, hi), antiderivative or None) of a named pulse or a callable (support in chips)."""
    if callable(pulse):
        if support is None:
            raise ValueError("a callable pulse needs support=(lo, hi) in chips")
        return pulse, (float(support[0]), float(support[1])), None
    name = str(pulse).lower()
    if name not in _PULSES:
        raise ValueError(f"unknown pulse {pulse!r}; one of {sorted(_PULSES)} or a callable")
    lo, hi = _PULSES[name]
    if name == "rect":
        return (lambda t: ((t >= 0.0) & (t < 1.0)).astype(np.float64)), (lo, hi), (lambda t: t)
    return (lambda t: np.where((t >= 0.0) & (t < 2.0), np.sin(np.pi * np.clip(t, 0.0, 2.0) / 2.0), 0.0)), (lo, hi), \
        (lambda t: -2.0 / np.pi * np.cos(np.pi * t / 2.0))


@lru_cache(maxsize=64)
def _template_cached(code_key, chip_rate: float, fs: float, pulse, support, oversample: int):
    code = np.frombuffer(code_key[0], dtype=np.complex128)
    p, (lo, hi), anti = _pulse_fn(pulse, support)
    spc = fs / chip_rate
    n = code.size
    a = lo * spc                                       # waveform support [a, b) in samples after the epoch
    b = (n - 1 + hi) * spc
    L = max(1, int(math.ceil(b - a - 1e-9)))
    span = int(math.ceil(hi - lo)) + 1
    if anti is not None:
        # exact box average: sample k covers [a + k, a + k + 1) samples = [u0, u1) chips
        u0 = (a + np.arange(L, dtype=np.float64)) / spc
        u1 = u0 + 1.0 / spc
        k_hi = np.floor(u1 - lo).astype(np.int64)
        w = np.zeros(L, dtype=np.complex128)
        for j in range(span + int(math.ceil(1.0 / spc)) + 1):
            k = k_hi - j
            ok = (k >= 0) & (k < n)
            t0 = np.clip(u0 - k, lo, hi)
            t1 = np.clip(u1 - k, lo, hi)
            w += np.where(ok & (t1 > t0), code[np.clip(k, 0, n - 1)] * (anti(t1) - anti(t0)) * spc, 0.0)
        taps = w.astype(np.complex64)
    else:
        U = int(oversample)
        sub = a + (np.arange(L)[:, None] + (np.arange(U)[None, :] + 0.5) / U)    # (L, U) sample times
        u = sub / spc                                   # in chips
        k_hi = np.floor(u - lo).astype(np.int64)        # chips k with lo <= u - k < hi
        w = np.zeros(u.shape, dtype=np.complex128)
        for j in range(span):
            k = k_hi - j
            ok = (k >= 0) & (k < n)
            w += np.where(ok, code[np.clip(k, 0, n - 1)] * p(u - k), 0.0)
        taps = w.mean(axis=1).astype(np.complex64)
    taps.setflags(write=False)
    return CodeTemplate(taps=taps, period=n * spc, lead=a + 0.5, spc=spc)


def code_template(code, chip_rate: float, fs: float, pulse="rect", support=None, oversample: int = 64) -> CodeTemplate:
    """The template of one code period at sample rate `fs`: chips `code` ((n_chips,) real or complex, first chip
    first; 0/1 integers are NOT mapped, pass +-1) at `chip_rate`, each a `pulse` ("rect", "half_sine", or a
    callable p(t), t in chips, with `support=(lo, hi)`), box-averaged over every sample: exactly (antiderivative)
    for the named pulses, with `oversample` points per sample for a callable. Cached on the host."""
    c = np.asarray(code if not hasattr(code, "get") else code.get()).astype(np.complex128).reshape(-1)
    if c.size == 0:
        raise ValueError("empty code")
    key = (c.tobytes(),)
    sup = None if support is None else (float(support[0]), float(support[1]))
    return _template_cached(key, float(chip_rate), float(fs), pulse, sup, int(oversample))


def oqpsk_code(chips):
    """O-QPSK chips as a complex code for `code_template(..., pulse="half_sine")`: +-1 chips (0/1 are mapped
    0 -> -1, 1 -> +1), even chips on I and odd chips on Q; each half-sine spans two chip periods, so the Q chips
    are offset by one chip, as in IEEE 802.15.4 O-QPSK (chip c0 on I first)."""
    c = np.asarray(chips if not hasattr(chips, "get") else chips.get()).reshape(-1)
    if c.dtype.kind in "ub" or (c.size and set(np.unique(c).tolist()) <= {0, 1}):
        c = 2.0 * c.astype(np.float64) - 1.0
    return c.astype(np.float64) * np.where(np.arange(c.size) % 2 == 1, 1j, 1.0)


# ============================================================================================ helpers
def _on_xp(a: np.ndarray, xp):
    return a if xp is np else xp.asarray(a)


def _corr_valid(x2, taps_xp, et: float, max_bytes: int):
    """(B, N) complex -> (B, N - L + 1) complex64: sum_k x[n + k] conj(t[k]) / et (et = sum |t|^2), one FFT
    per row."""
    xp = xp_of(x2)
    F = fft_of(x2)
    B, N = x2.shape
    L = taps_xp.shape[-1]
    W = N - L + 1
    nfft = conv_len(N, F)
    T = xp.conj(F.fft(taps_xp.astype(xp.complex64), n=nfft)) / np.float32(et)
    out = xp.empty((B, W), dtype=xp.complex64)
    step = max(1, int(max_bytes // max(nfft * 8 * 3, 1)))
    for i in range(0, B, step):
        X = F.fft(x2[i: i + step].astype(xp.complex64, copy=False), n=nfft, axis=-1)
        X *= T[None, :]
        out[i: i + step] = F.ifft(X, axis=-1)[:, :W]
        del X
    return out


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _parabola(ym, y0, yp, xp):
    """Vertex offset (-0.5 .. 0.5) of a parabola through (-1, ym), (0, y0), (1, yp)."""
    den = ym - 2.0 * y0 + yp
    d = xp.where(den < 0, 0.5 * (ym - yp) / xp.where(den < 0, den, -1.0), 0.0)
    return xp.clip(d, -0.5, 0.5)


def _window_lin(a, t, H: int):
    """Rows a (B, W) real, linearly interpolated at t[b, m] + d for the integer offsets d = -H .. H:
    (B, M, 2H + 1) float32, 0 outside [0, W - 1]. The fraction is the same for every d, so it is computed once."""
    xp = xp_of(a)
    B, W = a.shape
    M = t.shape[1]
    t0 = xp.floor(t)
    f = (t - t0).astype(xp.float32)[:, :, None]
    i0 = t0.astype(xp.int64)[:, :, None] + xp.arange(-H, H + 1, dtype=xp.int64)[None, None, :]
    ok = (i0 >= 0) & ((i0 + (f > 0)) <= W - 1)
    flat_i = i0.reshape(B, -1)
    v0 = xp.take_along_axis(a, xp.clip(flat_i, 0, W - 1), axis=1).reshape(B, M, -1)
    v1 = xp.take_along_axis(a, xp.clip(flat_i + 1, 0, W - 1), axis=1).reshape(B, M, -1)
    v = v0 + f * (v1 - v0)
    return xp.where(ok, v, 0).astype(xp.float32)


@lru_cache(maxsize=1)
def _blocksum_kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw float32 p, raw float64 t, int64 W, int64 M, int64 nb, int64 D, int64 H, int64 K", "float32 out",
        """
        const long long b = i / (nb * D);
        const long long r = i - b * nb * D;
        const long long blk = r / D;
        const long long d = r - blk * D - H;
        const float* pr = &p[b * W];
        float acc = 0.0f;
        for (long long k = 0; k < K; ++k) {
            const long long m = blk * K + k;
            if (m >= M) break;
            const double tm = t[b * M + m];
            if (tm - (double)H < 0.0 || tm + (double)H + 1.0 > (double)(W - 1)) continue;   // whole windows only
            const double tt = tm + (double)d;
            const double fl = floor(tt);
            const long long i0 = (long long)fl;
            const float f = (float)(tt - fl);
            const long long i1 = (f > 0.0f) ? i0 + 1 : i0;
            if (i0 >= 0 && i1 <= W - 1) {
                const float v0 = pr[i0];
                acc += v0 + f * (pr[i1] - v0);
            }
        }
        out = acc;
        """, "nacw_dsss_block_window_sum")


def _block_window_sum(p, t, H: int, K: int):
    """sum over each block of K consecutive periods of the windows `_window_lin(p, t, H)`, counting only the
    periods whose whole window lies inside the row (a window cut by the row's edge biases the peak): (B, nb, 2H + 1)
    float32 (nb = ceil(M / K), the last block partial). One fused kernel on the GPU."""
    xp = xp_of(p)
    B, W = p.shape
    M = t.shape[1]
    nb = int(math.ceil(M / K))
    D = 2 * H + 1
    if xp is not np:
        out = xp.empty((B, nb, D), dtype=xp.float32)
        _blocksum_kernel()(xp.ascontiguousarray(p, dtype=xp.float32), xp.ascontiguousarray(t, dtype=xp.float64),
                           np.int64(W), np.int64(M), np.int64(nb), np.int64(D), np.int64(H), np.int64(K), out)
        return out
    inside = ((t - H) >= 0) & ((t + H + 1) <= W - 1)                         # whole windows only
    win = _window_lin(p, t, H) * inside[:, :, None].astype(np.float32)
    pad = nb * K - M
    if pad:
        win = xp.concatenate([win, xp.zeros((B, pad, D), dtype=win.dtype)], axis=1)
    return win.reshape(B, nb, K, D).sum(axis=2)


@lru_cache(maxsize=1)
def _cubic_kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw T a, float64 pos, int64 W, int64 M", "T out",
        """
        const long long b = i / M;
        const double fl = floor(pos);
        const long long i0 = (long long)fl;
        const float t = (float)(pos - fl);
        const float t2 = t * t, t3 = t2 * t;
        const float w0 = -0.5f * t3 + t2 - 0.5f * t;
        const float w1 = 1.5f * t3 - 2.5f * t2 + 1.0f;
        const float w2 = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
        const float w3 = 0.5f * t3 - 0.5f * t2;
        const long long base = b * W;
        const long long k0 = min(max(i0 - 1, 0LL), W - 1), k1 = min(max(i0, 0LL), W - 1);
        const long long k2 = min(max(i0 + 1, 0LL), W - 1), k3 = min(max(i0 + 2, 0LL), W - 1);
        T v = a[base + k0] * w0 + a[base + k1] * w1 + a[base + k2] * w2 + a[base + k3] * w3;
        out = (pos >= 0.0 && pos <= (double)(W - 1)) ? v : T(0);
        """, "nacw_dsss_cubic_interp")


def _interp_cubic(a, pos):
    """4-point cubic (Keys, a = -1/2) interpolation of rows a (B, W) (real or complex) at float positions
    pos (B, M); edge samples replicated, 0 outside [0, W - 1]. One fused kernel on the GPU."""
    xp = xp_of(a)
    B, W = a.shape
    if xp is not np:
        ac = xp.ascontiguousarray(a)
        out = xp.empty(pos.shape, dtype=a.dtype)
        _cubic_kernel()(ac, xp.ascontiguousarray(pos, dtype=xp.float64), np.int64(W), np.int64(pos.shape[1]), out)
        return out
    i0 = xp.floor(pos)
    t = (pos - i0).astype(xp.float32)
    i0 = i0.astype(xp.int64)
    t2, t3 = t * t, t * t * t
    w = (-0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
         -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2)
    out = None
    for j, wj in zip(range(-1, 3), w):
        v = xp.take_along_axis(a, xp.clip(i0 + j, 0, W - 1), axis=1) * wj
        out = v if out is None else out + v
    ok = (pos >= 0) & (pos <= W - 1)
    return xp.where(ok, out, 0).astype(a.dtype)


@lru_cache(maxsize=1)
def _prefix_max_kernel():
    import cupy as cp
    return cp.ElementwiseKernel(
        "raw T v, int64 n", "raw T out",
        """
        const long long base = i * n;
        T m = v[base];
        out[base] = m;
        for (long long j = 1; j < n; ++j) {
            const T x = v[base + j];
            if (x > m || x != x) m = x;          // NaN propagates, as np.maximum.accumulate
            out[base + j] = m;
        }
        """, "nacw_prefix_max_rows")


def _prefix_max(v):
    """Running maximum along the last axis: `np.maximum.accumulate` on the host; on CuPy (which has no
    maximum.accumulate) one thread per row in one launch (it was a doubling loop of 2 log2(n) launches)."""
    xp = xp_of(v)
    if xp is np:
        return np.maximum.accumulate(v, axis=-1)
    n = int(v.shape[-1])
    vc = xp.ascontiguousarray(v)
    out = xp.empty_like(vc)
    rows = vc.size // n if n else 0
    if rows:
        _prefix_max_kernel()(vc, np.int64(n), out, size=rows)
    return out


def _wrap(d, P):
    xp = xp_of(d)
    return d - P * xp.floor(d / P + 0.5)


def _block_offsets(p, t, H: int, K: int, P: float, min_pmr: float, unwrap: bool):
    """Timing offset of the |c|^2 peak around the predictions t (B, M) per block of K periods: windows of
    +-H samples summed over the block, parabolic peak. Returns (U (B, nb) offsets in samples, unwrapped modulo P
    across the valid blocks when `unwrap`, w (B, nb) weights (block peak, 0 for blocks without a peak),
    xc (nb,) block centres in period units)."""
    xp = xp_of(p)
    B, M = t.shape
    W = p.shape[1]
    nb = int(math.ceil(M / K))
    Q = _block_window_sum(p, t, H, K)                                         # (B, nb, D)
    inside = (((t - H) >= 0) & ((t + H + 1) <= W - 1)).astype(xp.int32)
    if nb * K > M:
        inside = xp.concatenate([inside, xp.zeros((B, nb * K - M), dtype=xp.int32)], axis=1)
    n_in = inside.reshape(B, nb, K).sum(axis=2)                               # whole windows per block
    j = xp.argmax(Q, axis=2)                                                  # (B, nb)
    qmax = xp.take_along_axis(Q, j[..., None], axis=2)[..., 0]
    qm = xp.take_along_axis(Q, xp.clip(j - 1, 0, 2 * H)[..., None], axis=2)[..., 0]
    qp = xp.take_along_axis(Q, xp.clip(j + 1, 0, 2 * H)[..., None], axis=2)[..., 0]
    edge = (j == 0) | (j == 2 * H)
    off = xp.where(edge, 0.0, _parabola(qm, qmax, qp, xp))
    delta = (j - H).astype(xp.float64) + off.astype(xp.float64)               # (B, nb)
    qmean = Q.mean(axis=2)
    valid = (qmax >= min_pmr * qmean) & (qmean > 0) & (n_in >= max(1, (K + 1) // 2))   # >= half a block
    bi = xp.arange(nb, dtype=xp.int64)
    if unwrap:   # consecutive valid blocks differ by far less than P / 2
        last = _prefix_max(xp.where(valid, bi[None, :], -1))                  # last valid block <= b
        prev = xp.concatenate([xp.full((B, 1), -1, dtype=xp.int64), last[:, :-1]], axis=1)
        dprev = xp.take_along_axis(delta, xp.maximum(prev, 0), axis=1)
        step = xp.where(valid & (prev >= 0), _wrap(delta - dprev, P), 0.0)
        first = xp.argmax(valid, axis=1)
        U = xp.take_along_axis(delta, first[:, None], axis=1) + xp.cumsum(step, axis=1)
    else:        # forward-fill the invalid blocks
        last = _prefix_max(xp.where(valid, bi[None, :], -1))
        first = xp.argmax(valid, axis=1)
        U = xp.take_along_axis(delta, xp.where(last >= 0, last, first[:, None]), axis=1)
    w = xp.where(valid, qmax.astype(xp.float64), 0.0)
    xc = bi.astype(xp.float64) * K + (K - 1) / 2.0
    return U, w, xc


def _neighbour_consistent(U, w, xc, lim: float, tol: float):
    """Weights with the blocks zeroed that differ from every valid neighbour (previous and next block with w > 0)
    by more than the drift allowed between them (|x_b - x_n| lim + tol); a block without valid neighbours is
    kept."""
    xp = xp_of(U)
    B, nb = U.shape
    if nb < 2:
        return w
    valid = w > 0
    bi = xp.arange(nb, dtype=xp.int64)
    last = _prefix_max(xp.where(valid, bi[None, :], -1))
    prev = xp.concatenate([xp.full((B, 1), -1, dtype=xp.int64), last[:, :-1]], axis=1)
    rv = _prefix_max(xp.where(valid[:, ::-1], bi[None, :], -1))[:, ::-1]      # reversed index of the next valid
    nxt = xp.where(rv >= 0, nb - 1 - rv, -1)
    nxt = xp.concatenate([nxt[:, 1:], xp.full((B, 1), -1, dtype=xp.int64)], axis=1)

    def agrees(n):
        un = xp.take_along_axis(U, xp.maximum(n, 0), axis=1)
        dx = xp.abs(xc[None, :] - xc[xp.maximum(n, 0)])
        return (n >= 0) & (xp.abs(U - un) <= dx * lim + tol)

    has = (prev >= 0) | (nxt >= 0)
    keep = ~valid | ~has | agrees(prev) | agrees(nxt)
    return xp.where(keep, w, 0.0)


def _weighted_median(U, w):
    """Weighted median of every row of U (B, n) with weights w (B, n) >= 0 (0 when all weights are 0)."""
    xp = xp_of(U)
    o = xp.argsort(U, axis=1)
    us = xp.take_along_axis(U, o, axis=1)
    cw = xp.cumsum(xp.take_along_axis(w, o, axis=1), axis=1)
    half = 0.5 * cw[:, -1:]
    i = xp.argmax(cw >= half, axis=1)
    return xp.where(cw[:, -1] > 0, xp.take_along_axis(us, i[:, None], axis=1)[:, 0], 0.0)


def _line_fit(U, w, xc):
    """Weighted line U ~ a0 + a1 (x - mbar) per row: (a0, a1, mbar, sum of weights); zeros without weight."""
    xp = xp_of(U)
    sw = w.sum(axis=1)
    swz = xp.where(sw > 0, sw, 1.0)
    mbar = (w * xc[None, :]).sum(axis=1) / swz
    ubar = (w * U).sum(axis=1) / swz
    dx = xc[None, :] - mbar[:, None]
    sxx = (w * dx * dx).sum(axis=1)
    a1 = xp.where(sxx > 1e-9, (w * dx * (U - ubar[:, None])).sum(axis=1) / xp.where(sxx > 1e-9, sxx, 1.0), 0.0)
    a0 = xp.where(sw > 0, ubar, 0.0)
    return a0, a1, mbar, sw


def _block_interp(U, m, K: int):
    """Per-period values from block values U (B, nb) at block centres, linear between centres, flat outside."""
    xp = xp_of(U)
    B, nb = U.shape
    if nb == 1:
        return xp.broadcast_to(U[:, :1], (B, m.size))
    uu = xp.clip((m - (K - 1) / 2.0) / K, 0.0, nb - 1.0)
    i0 = xp.clip(xp.floor(uu).astype(xp.int64), 0, nb - 2)
    fr = uu - i0
    return U[:, i0] * (1.0 - fr)[None, :] + U[:, i0 + 1] * fr[None, :]


# ============================================================================================ result
@dataclass
class DsssTrack:
    """Per row of a despread batch (leading axes = the input's batch axes).

    symbols (..., M) complex64  despread symbol (complex correlation at each tracked peak), zero padded
    count   (...)    int64      valid symbols (packed to the front)
    times   (..., M) float64    code epoch (start of chip 0) of each symbol, fractional samples of x; NaN padded
    period  (...)    float64    tracked samples per code period
    chip_rate_ppm (...) float64 chip-clock error relative to the nominal rate (+ = faster)
    pmr     (...)    float32    peak-to-average of the folded |c|^2 profile (lock metric; noise ~1.5)
    snr_db  (...)    float32    despreading SNR estimate (Es/N0 of the despread symbols, see the module docstring)
    phase   (...)    float64    fold phase of the peak train (correlation index of the first predicted peak)
    """

    symbols: object
    count: object
    times: object
    period: object
    chip_rate_ppm: object
    pmr: object
    snr_db: object
    phase: object
    nominal_period: float = 0.0
    lead: float = 0.0

    def row(self, i: int = 0) -> dict:
        """Host copy of flat row i, trimmed to its count."""
        nb = np.ndim(_host(self.count))
        g = lambda a: _host(a).reshape((-1,) + np.shape(_host(a))[nb:])[i]  # noqa: E731
        n = int(g(self.count))
        return {"symbols": g(self.symbols)[:n], "times": g(self.times)[:n], "period": float(g(self.period)),
                "chip_rate_ppm": float(g(self.chip_rate_ppm)), "pmr": float(g(self.pmr)),
                "snr_db": float(g(self.snr_db))}


# ============================================================================================ despread
_FOLD_CHUNK = 64                   # periods per thread of the device fold (B G ceil(K / 64) threads)


@lru_cache(maxsize=1)
def _fold_kernels():
    import cupy as cp
    part = cp.ElementwiseKernel(
        "raw T p, float64 P, int64 W, int64 G, int64 K, int64 C, int64 NC", "float64 s, float64 c",
        """
        const long long ch = i % NC;
        const long long t = i / NC;
        const long long g = t % G;
        const long long b = t / G;
        const long long base = b * W;
        const double Gd = (double)G;
        // this thread owns the samples [own_lo, own_hi) of periods ch C .. (ch + 1) C (the same boundary formula on
        // both sides of a chunk boundary, so every sample belongs to exactly one chunk)
        const long long own_lo = (ch == 0) ? 0 : (long long)floor((double)(ch * C) * P);
        const long long own_hi = (ch == NC - 1) ? W : min(W, (long long)floor((double)((ch + 1) * C) * P));
        double acc = 0.0, cnt = 0.0;
        long long last = own_lo - 1;
        const long long k1 = min(K, (ch + 1) * C + 1);
        for (long long k = max(0LL, ch * C - 1); k < k1; ++k) {
            // in exact arithmetic the samples of bin g in period k are x_lo <= n < x_hi, x = (k + g / G) P and
            // (k + (g + 1) / G) P; a sample farther than d from both ends is a member, one within d of an end is
            // tested with the host's own formula, bin = min(floor(mod(n / P, 1) G), G - 1), so membership is exact
            const double xlo = ((double)k + (double)g / Gd) * P;
            const double xhi = ((double)k + (double)(g + 1) / Gd) * P;
            const double d = (xhi + 1.0) * 1e-13;
            long long lo = (long long)ceil(xlo - d);
            long long hi = (long long)ceil(xhi + d) - 1;
            if (lo <= last) lo = last + 1;
            if (hi > own_hi - 1) hi = own_hi - 1;
            for (long long n = lo; n <= hi; ++n) {
                const double nd = (double)n;
                bool member = (nd >= xlo + d) && (nd < xhi - d);
                if (!member) {
                    const double q = nd / P;
                    const double fr = q - floor(q);                    // == np.mod(q, 1.0) for q >= 0, exactly
                    long long bin = (long long)floor(fr * Gd);
                    if (bin > G - 1) bin = G - 1;
                    member = (bin == g);
                }
                if (member) { acc += (double)p[base + n]; cnt += 1.0; }
            }
            if (hi > last) last = hi;
        }
        s = acc;
        c = cnt;
        """, "nacw_dsss_fold_part")
    total = cp.ElementwiseKernel(
        "raw float64 s, raw float64 c, int64 NC", "float64 st, float64 ct",
        """
        double a = 0.0, n = 0.0;
        for (long long j = 0; j < NC; ++j) { a += s[i * NC + j]; n += c[i * NC + j]; }
        st = a;
        ct = n;
        """, "nacw_dsss_fold_total")
    return part, total


def _fold_sums(p, P: float, G: int):
    """Device fold of `(B, W)` real p into G bins of the fractional period P: (sums (B, G) float64, counts (B, G)
    float64, the same in every row). The bin of sample n is the host's, min(floor(mod(n / P, 1) G), G - 1), exactly
    (counts equal the host's `np.bincount`); each bin is summed in float64, in chunks of `_FOLD_CHUNK` periods (one
    thread each, in increasing n) whose partial sums are then added in chunk order, so the result does not depend on
    thread scheduling (CuPy's weighted bincount adds by float atomics) and equals NumPy's sequential float64 sum to
    rounding. No (W,) bin table is built or uploaded."""
    xp = xp_of(p)
    B, W = p.shape
    K = int((W - 1) // P) + 2
    C = _FOLD_CHUNK
    NC = max(1, -(-K // C))
    sp = xp.empty((B, G, NC), dtype=xp.float64)
    cp_ = xp.empty((B, G, NC), dtype=xp.float64)
    part, total = _fold_kernels()
    part(xp.ascontiguousarray(p), np.float64(P), np.int64(W), np.int64(G), np.int64(K),
         np.int64(C), np.int64(NC), sp, cp_)
    s = xp.empty((B, G), dtype=xp.float64)
    c = xp.empty((B, G), dtype=xp.float64)
    total(sp, cp_, np.int64(NC), s, c)
    return s, c


def fold_phase(p, P: float, fold_res: int = 4, mainlobe: float = 2.0):
    """Phase of a peak train of period P (samples, any real value) in every row of `(B, W)` non-negative p (e.g.
    |c|^2): p averaged modulo P (an integer P is a reshape; a fractional P goes into `fold_res` bins per sample by
    exact phase, one bincount), argmax and a parabola. Returns (phase (B,) float64 in [0, P), pmr (B,) float32
    peak / mean of the folded profile, snr_db (B,) float32 (peak - floor) / floor with the floor taken more than
    `mainlobe` samples from the peak)."""
    xp = xp_of(p)
    B, W = p.shape
    Pi = int(round(P))
    if abs(P - Pi) < 1e-9 and Pi >= 1:
        S = W // Pi
        if S < 1:
            raise ValueError("rows shorter than two periods")
        prof = p[:, : S * Pi].reshape(B, S, Pi).mean(axis=1)                 # (B, G)
        G, bin_w, bin_off, cnt_ok, n_ok = Pi, 1.0, 0.0, None, float(Pi)
    elif xp is np:
        G = max(2, int(round(P * fold_res)))
        n = np.arange(W, dtype=np.float64)
        bins_h = np.minimum(np.floor(np.mod(n / P, 1.0) * G).astype(np.int64), G - 1)
        cnt_h = np.bincount(bins_h, minlength=G).astype(np.float64)
        idx = (np.arange(B, dtype=np.int64)[:, None] * G + bins_h[None, :]).reshape(-1)
        sums = np.bincount(idx, weights=p.reshape(-1), minlength=B * G).reshape(B, G)
        cnt_ok = cnt_h > 0
        prof = np.where(cnt_ok[None, :], sums / np.maximum(cnt_h, 1.0)[None, :], 0).astype(np.float32)
        bin_w, bin_off, n_ok = P / G, 0.5, float((cnt_h > 0).sum())
    else:
        # the same bins and the same float64 sums, in NumPy's order of addition, without the (W,) bin table: one
        # thread per (row, bin) (`_fold_sums`); no host work, no upload, no float atomics
        G = max(2, int(round(P * fold_res)))
        if B == 0:
            z = xp.zeros(0, dtype=xp.float32)
            return xp.zeros(0, dtype=xp.float64), z, z.copy()
        sums, cnts = _fold_sums(p, P, G)
        cnt = cnts[0]
        cnt_ok = cnt > 0
        prof = xp.where(cnt_ok[None, :], sums / xp.maximum(cnt, 1.0)[None, :], 0).astype(xp.float32)
        bin_w, bin_off, n_ok = P / G, 0.5, cnt_ok.sum().astype(xp.float32)     # a device scalar: no read-back
    g = xp.argmax(prof, axis=1)
    rows = xp.arange(B)
    pk = prof[rows, g]
    dlt = _parabola(prof[rows, (g - 1) % G], pk, prof[rows, (g + 1) % G], xp)
    phase = xp.mod((g.astype(xp.float64) + bin_off + dlt.astype(xp.float64)) * bin_w, P)       # (B,)
    pmr = (pk / xp.maximum(prof.sum(axis=1) / n_ok, 1e-30)).astype(xp.float32)
    gi = xp.arange(G, dtype=xp.float64)[None, :]
    far = xp.abs(_wrap((gi - g[:, None].astype(xp.float64)) * bin_w, P)) > mainlobe
    if cnt_ok is not None:
        far &= cnt_ok[None, :]
    floor = (xp.where(far, prof, 0).sum(axis=1) / xp.maximum(far.sum(axis=1), 1)).astype(xp.float32)
    snr_db = (10.0 * xp.log10(xp.maximum(pk - floor, 1e-30) / xp.maximum(floor, 1e-30))).astype(xp.float32)
    return phase, pmr, snr_db


def track_train(p, phase, P: float, block: int = 32, track: str = "linear", block_min_pmr: float = 2.5,
                max_ppm: float = 300.0, n_periods: int | None = None, h2: int | None = None):
    """Track the peaks of a train of nominal period P through every row of `(B, W)` non-negative p, starting from
    `phase` (B,) (e.g. `fold_phase`): blocks of `block` periods, windows of +-floor(P/2) samples, parabolic block
    peaks unwrapped modulo P and fitted (`track="linear"`) or interpolated (`"block"`), then a second pass with the
    windows re-centred (half-width `h2`, default the same). Returns (tau (B, M) float64 peak positions in p's
    samples for the periods m = 0 .. M - 1, the first predicted one period before `phase`; period (B,) float64
    tracked samples per period). M = ceil(W / P) + 2 unless given."""
    xp = xp_of(p)
    B, W = p.shape
    M0 = int(math.ceil(W / P)) + 2 if n_periods is None else int(n_periods)
    m = xp.arange(M0, dtype=xp.float64)
    t_pred = phase[:, None] + (m[None, :] - 1.0) * P                         # (B, M0)
    H = max(1, int(P // 2))
    K = max(1, int(block))
    lim = P * max_ppm * 1e-6
    a1_tot = xp.zeros(B, dtype=xp.float64)
    for it in range(2):            # pass 2 re-centres the windows: the parabola's sample-grid bias vanishes at 0
        U, w, xc = _block_offsets(p, t_pred, H if (it == 0 or h2 is None) else min(H, int(h2)), K, P,
                                  block_min_pmr, unwrap=(it == 0))
        # consensus: drop blocks that disagree with both valid neighbours, or sit farther from the weighted
        # median than the largest physical drift allows (a block locked to a code / pattern side lobe)
        w = _neighbour_consistent(U, w, xc, lim, 2.0)
        dmax = 0.5 * U.shape[1] * K * lim + 2.0
        w = xp.where(xp.abs(U - _weighted_median(U, w)[:, None]) <= dmax, w, 0.0)
        a0, a1, mbar, sw = _line_fit(U, w, xc)
        a1 = xp.clip(a1, -lim - a1_tot, lim - a1_tot)
        a1_tot = a1_tot + a1
        if track == "linear" or it == 0:
            dm = a0[:, None] + a1[:, None] * (m[None, :] - mbar[:, None])
        else:
            dm = _block_interp(xp.where(sw[:, None] > 0, U, 0.0), m, K)
        t_pred = t_pred + dm
    return t_pred, P + a1_tot


def despread(x, template: CodeTemplate, *, block: int = 32, track: str = "linear", fold_res: int = 4,
             block_min_pmr: float = 2.5, max_ppm: float = 300.0, mainlobe: float | None = None,
             max_bytes: int = 1 << 28) -> DsssTrack:
    """Despread every row of `(..., N)` complex x with the code period `template` (see the module docstring):
    FFT correlation, fold of |c|^2 modulo the (fractional) period, block-wise peak tracking (`track="linear"` or
    `"block"`, blocks of `block` periods), cubic interpolation of the complex correlation at every peak.
    Returns a DsssTrack in x's namespace."""
    if track not in ("linear", "block"):
        raise ValueError("track must be 'linear' or 'block'")
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    taps = _on_xp(template.taps, xp)
    L = taps.shape[-1]
    P = float(template.period)
    if N < L + 2:
        raise ValueError("rows shorter than one code period")
    et = float((np.abs(template.taps.astype(np.complex128)) ** 2).sum())
    c = _corr_valid(x2, taps, et, max_bytes)                                     # (B, W) complex64
    W = c.shape[1]
    p = (c.real * c.real + c.imag * c.imag).astype(xp.float32)               # |c|^2

    # ---------------------------------------------------------------- 2. fold modulo P, 3. track the peaks
    ml = template.mainlobe() if mainlobe is None else float(mainlobe)
    phase, pmr, snr_db = fold_phase(p, P, fold_res=fold_res, mainlobe=ml)
    tau, period = track_train(p, phase, P, block=block, track=track, block_min_pmr=block_min_pmr,
                              max_ppm=max_ppm)
    M0 = tau.shape[1]

    # ---------------------------------------------------------------- 4. despread symbols, packed to the front
    ok = (tau >= 0) & (tau <= W - 1)
    count = ok.sum(axis=1).astype(xp.int64)
    lo = xp.argmax(ok, axis=1)                                               # first valid (the valid set is a range)
    jj = xp.arange(M0, dtype=xp.int64)
    src = xp.clip(lo[:, None] + jj[None, :], 0, M0 - 1)
    keep = jj[None, :] < count[:, None]
    tau_c = xp.where(keep, xp.take_along_axis(tau, src, axis=1), 0.0)
    sym = _interp_cubic(c, tau_c)
    sym = xp.where(keep, sym, 0).astype(xp.complex64)
    times = xp.where(keep, tau_c - template.lead, np.nan)
    ppm = (P / period - 1.0) * 1e6
    return DsssTrack(symbols=unflat(sym, bshape), count=unflat(count, bshape), times=unflat(times, bshape),
                     period=unflat(period, bshape), chip_rate_ppm=unflat(ppm, bshape), pmr=unflat(pmr, bshape),
                     snr_db=unflat(snr_db, bshape), phase=unflat(phase, bshape), nominal_period=P,
                     lead=float(template.lead))


def despread_code(x, code, chip_rate: float, fs: float, *, pulse="rect", support=None, f_offset=None,
                  **kw) -> DsssTrack:
    """`despread(x, code_template(code, chip_rate, fs, pulse, support), **kw)`, after removing a carrier offset
    `f_offset` (Hz, scalar or per row) when given."""
    t = code_template(code, chip_rate, fs, pulse=pulse, support=support)
    if f_offset is not None:
        from .resample import mix
        xp = xp_of(x)
        x2, bshape = flat(x)
        x = unflat(mix(x2, -per_row(f_offset, x2.shape[0], xp), fs), bshape)
    return despread(x, t, **kw)


# ============================================================================================ 802.11b
def barker11(xp=np):
    """Barker-11 (+1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1, first chip first) from `nacw.core.seq.wifi`."""
    from nacw.core.seq import wifi as _w
    return _w.barker11(xp=xp)


@dataclass
class Rx80211b:
    """802.11b DSSS receiver result, one entry per row (leading axes = the input's batch axes).

    sfd_found (...) bool; preamble (...) int8: 0 none, 1 long, 2 short
    sfd_symbol (...) int64     index (in `track.symbols`) of the first SFD symbol, -1 if none
    sfd_time  (...) float64    its code epoch in samples of x (NaN if none)
    header    dict of (...) arrays from `dsss_plcp.plcp_header_parse` (signal, service, length_us, crc, rate_mbps,
              signal_valid, crc_ok); meaningful where sfd_found
    header_bits (..., 48) uint8 descrambled PLCP header bits
    payload_supported (...) bool  header CRC ok and a 1 or 2 Mbit/s SIGNAL
    payload_symbols (..., Mp) complex64 despread payload symbols (zero padded), payload_count (...) int64
    payload_bits (..., 2 Mp) uint8 descrambled payload bits in transmission order (zero padded), payload_nbits (...)
    payload_llr (..., 2 Mp) float32 or None   descrambled max-log LLRs (+ = 0; min-sum through the descrambler)
    payload_time (...) float64  code epoch of the first payload symbol (samples of x; NaN if no SFD)
    payload_complete (...) bool all LENGTH microseconds of payload were inside the capture
    cfo_hz (...) float64        residual carrier offset (coarse rotation + data-aided residual)
    dphase_rms (...) float32    rms residual differential phase (rad) after removing data and offset
    snr_db (...) float32        data-aided despread-symbol SNR over preamble, header and payload
    track      DsssTrack        the Barker despreading (chip_rate_ppm, pmr, ...)
    """

    sfd_found: object
    preamble: object
    sfd_symbol: object
    sfd_time: object
    header: dict
    header_bits: object
    payload_supported: object
    payload_symbols: object
    payload_count: object
    payload_bits: object
    payload_nbits: object
    payload_llr: object
    payload_time: object
    payload_complete: object
    cfo_hz: object
    dphase_rms: object
    snr_db: object
    track: DsssTrack = field(repr=False, default=None)


def _gather(a, start, n: int):
    """a[b, start[b] + i] for i < n (clipped indices) -> (B, n)."""
    xp = xp_of(a)
    idx = xp.clip(start[:, None] + xp.arange(n, dtype=xp.int64)[None, :], 0, a.shape[1] - 1)
    return xp.take_along_axis(a, idx, axis=1)


def _descramble_rows(prefix7, bits):
    """Self-synchronising descrambling of (B, n) scrambled bits continuing from the 7 scrambled bits before them."""
    from nacw.core.seq import wifi as _w
    xp = xp_of(bits)
    full = xp.concatenate([prefix7.astype(xp.uint8), bits.astype(xp.uint8)], axis=1)
    return _w.descramble_selfsync(full)[:, 7:].astype(xp.uint8)


def _descramble_llr(prefix_llr, llr):
    """Min-sum LLRs of d[n] = s[n] ^ s[n - 4] ^ s[n - 7] (LLR > 0 means bit 0) from the scrambled-bit LLRs."""
    xp = xp_of(llr)
    full = xp.concatenate([prefix_llr, llr], axis=1)
    n = llr.shape[1]
    a, b, c = full[:, 7:], full[:, 3: 3 + n], full[:, :n]
    sgn = xp.sign(a) * xp.sign(b) * xp.sign(c)
    mag = xp.minimum(xp.minimum(xp.abs(a), xp.abs(b)), xp.abs(c))
    return (sgn * mag).astype(xp.float32)


def _dqpsk_phase(bits2, xp):
    """Phase change (float32) of DQPSK bit pairs (..., 2n) per the 80211b_dqpsk table -> (..., n)."""
    from . import qam
    t = xp.asarray(qam.dpsk_table("80211b_dqpsk").astype(np.float32))
    b = bits2.reshape(bits2.shape[:-1] + (-1, 2)).astype(xp.int32)
    return t[b[..., 0] * 2 + b[..., 1]]


def rx_80211b(x, fs: float, *, code=None, pulse="rect", support=None, block: int = 16, track: str = "linear",
              sfd_max_err: int = 1, sync_check: int = 16, sync_max_err: int = 3, max_payload_us: int | None = None,
              soft: bool = False, f_offset=None, block_min_pmr: float = 2.5) -> Rx80211b:
    """Receive one 802.11b DSSS PPDU per row of `(..., N)` complex baseband x at `fs` (the 22 MHz channel
    centred, fs >= ~20 MSps; any fs, the chip timing is tracked at a fractional sample period). See the module
    docstring for the chain. `code` overrides the Barker-11 default (from `nacw.core.seq.wifi`), `pulse` /
    `support` the chip pulse of the template, `max_payload_us` the padded payload length (default: the longest
    payload in the batch, one host sync). `soft=True` adds descrambled payload LLRs."""
    from nacw.core.wifi import dsss_plcp
    from . import qam
    from .correlate import hard_pattern_search

    xp = xp_of(x)
    if code is None:
        code = barker11()
    from nacw.core.seq import wifi as _w
    tr = despread_code(x, code, BARKER_CHIP_RATE, fs, pulse=pulse, support=support, block=block, track=track,
                       f_offset=f_offset, block_min_pmr=block_min_pmr)
    y, bshape = flat(tr.symbols)
    B, M = y.shape
    count = tr.count.reshape(-1)
    if M < 3:
        raise ValueError("capture too short")
    nz = M - 1
    z = qam.diff_detect(y)                                                    # (B, M - 1): z[i] -> bit of symbol i + 1
    zi = xp.arange(nz, dtype=xp.int64)
    zval = zi[None, :] < (count[:, None] - 1)
    z = xp.where(zval, z, 0).astype(xp.complex64)
    mag = xp.abs(z)
    q2 = xp.where(mag > 0, z * z / xp.where(mag > 0, mag, 1), 0).sum(axis=1)
    th_a = (xp.angle(q2) / 2.0).astype(xp.float32)                            # coarse rotation (rad per symbol)
    zr = (z * xp.exp(-1j * th_a)[:, None]).astype(xp.complex64)
    s1 = qam.dpsk_hard(zr, "80211b_dbpsk")                                   # (B, nz) scrambled DBPSK bits
    d1 = _w.descramble_selfsync(s1).astype(xp.uint8)

    # ---------------------------------------------------------------- SFD search with the SYNC check
    pats = xp.stack([dsss_plcp.sfd_bits(False, xp=xp), dsss_plcp.sfd_bits(True, xp=xp)])     # (2, 16)
    hit, _ = hard_pattern_search(d1, pats, max_err=int(sfd_max_err))         # (B, 2, nz - 15)
    J = hit.shape[-1]
    sc = max(int(sync_check), 0)
    cs = xp.concatenate([xp.zeros((B, 1), dtype=xp.int32), xp.cumsum(d1.astype(xp.int32), axis=1)], axis=1)
    jj = xp.arange(J, dtype=xp.int64)
    ones_before = cs[:, :J] - xp.take(cs, xp.maximum(jj - sc, 0), axis=1)     # ones in d1[j - sc : j]
    has_room = jj[None, :] >= sc
    nv = (count - 1)[:, None]                                                 # valid z indices
    ok_long = hit[:, 0] & has_room & ((sc - ones_before) <= sync_max_err) & ((jj[None, :] + 16 + 48) <= nv)
    ok_short = hit[:, 1] & has_room & (ones_before <= sync_max_err) & ((jj[None, :] + 16 + 24) <= nv)
    fl = xp.where(ok_long.any(axis=1), xp.argmax(ok_long, axis=1), J)
    fsh = xp.where(ok_short.any(axis=1), xp.argmax(ok_short, axis=1), J)
    found = (fl < J) | (fsh < J)
    is_short = fsh < fl
    jsfd = xp.where(found, xp.minimum(fl, fsh), 0).astype(xp.int64)
    preamble = xp.where(found, xp.where(is_short, 2, 1), 0).astype(xp.int8)

    # ---------------------------------------------------------------- rotation refined on the SYNC + SFD (DBPSK)
    k_s = zi[None, :] - (jsfd - sc)[:, None]
    ref = found[:, None] & (k_s >= 0) & (k_s < sc + 16) & zval
    th_b = xp.angle(xp.where(ref, zr * xp.exp(-1j * s1.astype(xp.float32) * np.float32(np.pi)), 0).sum(axis=1))
    th_b = xp.where(found, th_b, 0).astype(xp.float32)
    zq = (zr * xp.exp(-1j * th_b)[:, None]).astype(xp.complex64)              # for the DQPSK decisions

    # ---------------------------------------------------------------- PLCP header
    hstart = jsfd + 16                                                        # z index of the first header symbol
    hb_long = _gather(d1, hstart, 48)
    sh = qam.dpsk_hard(_gather(zq, hstart, 24), "80211b_dqpsk")               # (B, 48) scrambled (short header)
    hb_short = _descramble_rows(_gather(s1, hstart - 7, 7), sh)
    hbits = xp.where(is_short[:, None], hb_short, hb_long).astype(xp.uint8)
    hdr = dsss_plcp.plcp_header_parse(hbits)
    hdr = {k: xp.where(found, v, xp.zeros_like(v)) for k, v in hdr.items()}
    pstart = hstart + xp.where(is_short, 24, 48)                              # z index of the first payload symbol
    prefix = xp.where(is_short[:, None], sh[:, 41:48], _gather(s1, pstart - 7, 7))   # 7 scrambled bits before it

    # ---------------------------------------------------------------- payload (1 / 2 Mbit/s)
    sig = hdr["signal"]
    rate2 = sig == 0x14
    supported = found & hdr["crc_ok"] & ((sig == 0x0A) | rate2)
    length = hdr["length_us"].astype(xp.int64)
    avail = xp.maximum(count - 1 - pstart, 0)
    nsym = xp.where(supported, xp.minimum(length, avail), 0)
    complete = supported & (length <= avail)
    if max_payload_us is None:
        Mp = int(_host(nsym.max())) if B else 0
    else:
        Mp = int(max_payload_us)
        nsym = xp.minimum(nsym, Mp)
    Mp = max(Mp, 1)
    zp = _gather(zq, pstart, Mp)
    b1s = qam.dpsk_hard(zp, "80211b_dbpsk")                                   # (B, Mp) scrambled
    b2s = qam.dpsk_hard(zp, "80211b_dqpsk")                                   # (B, 2 Mp) scrambled
    zpad = xp.zeros((B, Mp), dtype=xp.uint8)
    pbits = xp.where(rate2[:, None], _descramble_rows(prefix, b2s),
                     xp.concatenate([_descramble_rows(prefix, b1s), zpad], axis=1))
    nbits = xp.where(rate2, 2 * nsym, nsym)
    bit_on = xp.arange(2 * Mp)[None, :] < nbits[:, None]
    pbits = xp.where(bit_on, pbits, 0).astype(xp.uint8)
    psym = xp.where(xp.arange(Mp)[None, :] < nsym[:, None], _gather(y, pstart + 1, Mp), 0).astype(xp.complex64)
    times = tr.times.reshape(B, -1)
    period = tr.period.reshape(-1)
    sfd_sym = xp.where(found, jsfd + 1, -1)
    sfd_time = xp.where(found, xp.take_along_axis(times, xp.clip(jsfd + 1, 0, M - 1)[:, None], axis=1)[:, 0], np.nan)
    ptime = xp.where(found, sfd_time + (pstart - jsfd).astype(xp.float64) * period, np.nan)

    # ---------------------------------------------------------------- data-aided offset and SNR
    # decided phase change per z index: DBPSK everywhere, DQPSK on the short header and on 2 Mbit/s payloads
    phase = s1.astype(xp.float32) * np.float32(np.pi)
    k_h = zi[None, :] - hstart[:, None]
    in_sh = is_short[:, None] & (k_h >= 0) & (k_h < 24)
    phase = xp.where(in_sh, xp.take_along_axis(_dqpsk_phase(sh, xp), xp.clip(k_h, 0, 23), axis=1), phase)
    k_p = zi[None, :] - pstart[:, None]
    in_p2 = rate2[:, None] & (k_p >= 0) & (k_p < nsym[:, None])
    phase = xp.where(in_p2, xp.take_along_axis(_dqpsk_phase(b2s, xp), xp.clip(k_p, 0, Mp - 1), axis=1), phase)
    span = found[:, None] & (zi[None, :] >= xp.maximum(jsfd - sc, 0)[:, None]) & \
        (zi[None, :] < (pstart + nsym)[:, None]) & zval
    u = zr * xp.exp(-1j * phase).astype(xp.complex64)
    th_r = xp.angle(xp.where(span, u, 0).sum(axis=1)).astype(xp.float32)
    theta = (th_a + th_r).astype(xp.float64)                                  # rad per symbol
    cfo = xp.where(found, theta / (2 * np.pi * period / float(fs)), np.nan)
    res = xp.angle(u * xp.exp(-1j * th_r)[:, None].astype(xp.complex64))
    nspan = xp.maximum(span.sum(axis=1), 1)
    dph = xp.where(found, xp.sqrt(xp.where(span, res * res, 0).sum(axis=1) / nspan), np.nan).astype(xp.float32)
    # block-coherent SNR: y[k + 1] exp(-j (accumulated decided phase + k theta)) is constant within blocks of
    # _SNR_BLOCK symbols (the residual offset error, ~sigma / sqrt(n) rad per symbol, would ruin a burst-long sum)
    acc = xp.cumsum(xp.where(span, phase.astype(xp.float64) + theta[:, None], 0.0), axis=1)
    vs = xp.where(span, y[:, 1:] * xp.exp(-1j * acc).astype(xp.complex64), 0)
    Kb = _SNR_BLOCK
    nbk = int(math.ceil(nz / Kb))
    padn = nbk * Kb - nz
    mk = span.astype(xp.float32)
    if padn:
        vs = xp.concatenate([vs, xp.zeros((B, padn), dtype=vs.dtype)], axis=1)
        mk = xp.concatenate([mk, xp.zeros((B, padn), dtype=mk.dtype)], axis=1)
    vs = vs.reshape(B, nbk, Kb)
    mk = mk.reshape(B, nbk, Kb)
    nb_ = mk.sum(axis=2)                                                      # symbols per block
    mu = vs.sum(axis=2) / xp.maximum(nb_, 1)
    resid = (xp.abs(vs - mu[:, :, None]) ** 2 * mk).sum(axis=(1, 2))
    used = nb_ > 1
    ntot = xp.where(used, nb_, 0).sum(axis=1)
    nblk = used.sum(axis=1)
    var = resid / xp.maximum(ntot - nblk, 1)                                  # noise variance of y (N0)
    sig = (xp.where(used, nb_ * xp.abs(mu) ** 2, 0).sum(axis=1) - nblk * var) / xp.maximum(ntot, 1)
    snr = 10 * xp.log10(xp.maximum(sig, 1e-30) / xp.maximum(var, 1e-30))
    snr = xp.where(found, snr, np.nan).astype(xp.float32)
    llr = None
    if soft:
        n0 = xp.maximum(var, 1e-30).astype(xp.float32)
        big = (1.0 - 2.0 * prefix.astype(xp.float32)) * np.float32(1e30)    # the 7 prefix bits: certain
        L1 = _descramble_llr(big, qam.dpsk_soft(zp, "80211b_dbpsk", noise_var=n0))
        L2 = _descramble_llr(big, qam.dpsk_soft(zp, "80211b_dqpsk", noise_var=n0))
        llr = xp.where(rate2[:, None], L2, xp.concatenate([L1, xp.zeros((B, Mp), dtype=xp.float32)], axis=1))
        llr = xp.where(bit_on, llr, 0).astype(xp.float32)

    U = lambda a: unflat(a, bshape)  # noqa: E731
    return Rx80211b(
        sfd_found=U(found), preamble=U(preamble), sfd_symbol=U(sfd_sym), sfd_time=U(sfd_time),
        header={k: U(v) for k, v in hdr.items()}, header_bits=U(hbits), payload_supported=U(supported),
        payload_symbols=U(psym), payload_count=U(nsym), payload_bits=U(pbits), payload_nbits=U(nbits),
        payload_llr=None if llr is None else U(llr), payload_time=U(ptime), payload_complete=U(complete),
        cfo_hz=U(cfo), dphase_rms=U(dph), snr_db=U(snr), track=tr)


__all__ = ["CodeTemplate", "code_template", "oqpsk_code", "DsssTrack", "despread", "despread_code", "barker11",
           "Rx80211b", "rx_80211b", "BARKER_CHIP_RATE", "BARKER_SYMBOL_RATE"]
