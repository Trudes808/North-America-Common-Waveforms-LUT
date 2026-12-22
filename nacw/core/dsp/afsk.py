"""Non-coherent binary FSK / AFSK demodulation of a real audio-rate signal, batched on NumPy or CuPy, plus the
byte framing helpers of LSB-first, start/stop-less formats (EAS / SAME).

    r = afsk_demod(audio, fs=48e3, mark_hz=1200, space_hz=2200, baud=1200)   # Bell 202 (APRS / AX.25)
    r.soft      (..., n_bits) float32 in [-1, 1], > 0 = mark = bit 1, 0 past r.count
    r.bits      (..., n_bits) uint8 hard decisions (0 past r.count)
    r.count     (...) int64 bits per row          r.phase  (...) start of the first whole bit (samples)
    r.bit_start (..., n_bits) float64 start of every bit (samples, NaN past count)
    r.sps, r.baud (...) samples per bit and bit rate used (the tracked estimate with track=True)
    r.eye       (...) mean |soft| over the counted bits (near 1 = clean, about 0.5 for noise alone): a quality figure

    pat = byte_pattern_bits(b"\\xab" * 4 + b"ZCZC")                        # SAME preamble tail + header start
    pos, n_err = find_preamble(r.bits, pat, max_err=2, count=r.count)
    hdr, n = bytes_lsb_first(r.bits, start=pos + 32, n_bytes=40, count=r.count)

Input: a real signal (..., N) at sample rate `fs` (an FM-discriminator or AM-envelope output; complex input is
accepted and correlated at the positive tone frequencies). One burst per row: the timing estimate is one
phase (and with `track`, one bit rate) per row, so segment a recording with several bursts (the three SAME
header repetitions, separate APRS packets) first and pass each burst as a row. `mark_hz`, `space_hz` and
`baud` are scalars or per-row arrays (rows of different formats can share one call); `fs` is one scalar.

Method
------
1. Two quadrature correlators per row: m(n) = x(n) exp(-j 2 pi f n / fs) for f = mark and space (the phasor is
   built as the product of a coarse and a fine table, each computed in float64, so its phase stays exact over
   long rows), then a boxcar over one bit, W(s) = sum over [s, s + L) with L = fs / baud samples. L may be
   fractional: W(s) = C(s + L) - C(s), C the running sum with linear interpolation between samples (a boxcar
   whose last sample has weight frac(L)). Rows are zero-padded past the end, so W exists for every s < N.
   C is accumulated in complex128: SAME's mark is exactly 4 cycles per bit, so the mixed mark tone adds up
   coherently over a burst (|C| reached 5000 in a 0.9 s header) and a complex64 running sum left errors of
   about 0.4 % of the window sum in the quiet stretch after it.
2. d(s) = (|W_mark|^2 - |W_space|^2) / (|W_mark|^2 + |W_space|^2) in [-1, 1] ("balance=True" first divides
   each tone's energy by its mean over the row, which removes a fixed level difference between the tones, the
   pre-emphasis "twist" of APRS radios).
3. Timing: |d(s)| peaks where the window lines up with a bit and dips across transitions, so it is periodic with
   the bit period T. The phase is taken from the Fourier coefficient X = sum_s |d(s)| exp(-j 2 pi s / T) over the
   valid windows: start of bit 0 = (-arg(X) / 2 pi) T mod T. This handles fractional T exactly (no rounding of
   the period).
4. Tracking (`track=True`, default): the same coefficient over blocks of `block_bits` bits; a clock offset
   rotates it from block to block by 2 pi Lb (1/T' - 1/T) (Lb the block length in samples), so the weighted
   mean rotation arg(sum_j X_j conj(X_(j-1))) gives the true period T' (blocks without transitions weigh
   nothing). The estimate is kept only when the row has at least 4 blocks and the rotation is coherent
   (|sum| / sum|.| >= `min_coherence`; measured on 0.5 s rows of 18 blocks: noise alone 0.03-0.58, Bell 202 at
   Eb/N0 10 dB 0.86-0.98), limited to +-`max_drift` relative, and step 3 is then run with T'. This fixes the
   bit-slip of a fixed grid over long bursts (a 0.1 % clock offset is 2 bits over a 268-byte SAME header). It is a
   constant-rate correction, not a loop: it does not follow a clock that wanders within the burst. On short
   bursts at low SNR it adds a little timing noise (600-bit Bell 202 bursts at Eb/N0 10 dB: BER 0.47 % tracked,
   0.28 % fixed); pass track=False for short bursts from a clock known to be good.
5. Soft bits: d sampled at s_k = phase + k T' by linear interpolation; bit k counts when its whole window lies
   inside the row (s_k + L <= n_valid).

Constants used in the tests (not in this module): Bell 202 mark 1200 Hz, space 2200 Hz, 1200 baud (catalog record
aprs_ax25_1200); SAME mark 2083.3 Hz, space 1562.5 Hz, 520.83 baud, bit 1.92 ms, mark = 4 and space = 3 cycles
per bit, LSB first, no start / stop bits, preamble 0xAB x 16, then 'ZCZC' (catalog record eas_same_afsk; the
tests use the exact values baud = 1 / 1.92 ms, mark = 4 baud, space = 3 baud that the record states).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..backend import xp_of
from ..fec.gf2 import pack_bits
from ._util import flat, is_scalar, per_row, scalar, unflat
from .ragged import row_sums
from .correlate import hard_pattern_search


class AfskBits(NamedTuple):
    soft: object        # (..., n_bits) float32, > 0 = mark = 1, 0 past count
    count: object       # (...) int64
    phase: object       # (...) float64, start of the first whole bit window, samples, in [0, sps)
    bit_start: object   # (..., n_bits) float64, samples, NaN past count
    sps: object         # (...) float64 samples per bit used
    baud: object        # (...) float64 bit rate used (fs / sps)
    eye: object         # (...) float32 mean |soft| over the counted bits

    @property
    def bits(self):
        """Hard decisions (..., n_bits) uint8 (1 = mark), 0 past count."""
        xp = xp_of(self.soft)
        return (self.soft > 0).astype(xp.uint8)


# ============================================================================================ helpers
def _phasor(cyc, n: int, xp, block: int = 1024):
    """exp(-j 2 pi cyc[b] i) for i = 0..n-1: (B, n) complex64, cyc (B,) cycles per sample. Built as the product
    of a coarse table (i = q * block) and a fine table (i = r), both reduced mod 1 in float64."""
    B = cyc.shape[0]
    K = max(1, min(int(n), int(block)))
    Q = -(-int(n) // K)
    c = cyc.astype(xp.float64).reshape(B, 1)
    a = c * (xp.arange(Q, dtype=xp.float64) * K)[None, :]
    a -= xp.floor(a)
    b = c * xp.arange(K, dtype=xp.float64)[None, :]
    b -= xp.floor(b)
    ea = xp.exp(-2j * math.pi * a).astype(xp.complex64)
    eb = xp.exp(-2j * math.pi * b).astype(xp.complex64)
    return (ea[:, :, None] * eb[:, None, :]).reshape(B, Q * K)[:, :n]


def _excl_cumsum(m, xp):
    B = m.shape[0]
    return xp.concatenate([xp.zeros((B, 1), dtype=m.dtype), xp.cumsum(m, axis=1, dtype=m.dtype)], axis=1)


def _frac_window_sums(C, L, Lf, n: int, xp):
    """W(s) = C(s + L) - C(s), s = 0..n-1, C sampled at fractional positions by linear interpolation.
    L: python float (all rows) or None with Lf = (B,) float64 per row."""
    if L is not None:
        li = int(math.floor(L))
        fr = np.float32(L - li)
        lo = C[:, li: li + n]
        hi = lo + fr * (C[:, li + 1: li + 1 + n] - lo) if fr else lo
        return (hi - C[:, :n]).astype(xp.complex64)
    li = xp.floor(Lf).astype(xp.int64)
    fr = (Lf - li).astype(xp.float32)[:, None]
    idx = xp.arange(n, dtype=xp.int64)[None, :] + li[:, None]
    lo = xp.take_along_axis(C, idx, axis=1)
    hi = lo + fr * (xp.take_along_axis(C, idx + 1, axis=1) - lo)
    return (hi - C[:, :n]).astype(xp.complex64)


def _rows_params(x2, fs, mark_hz, space_hz, baud, xp):
    B = x2.shape[0]
    uniform = is_scalar(baud)
    L_scalar = float(fs) / scalar(baud) if uniform else None
    baud_r = per_row(baud, B, xp, xp.float64)
    mark_r = per_row(mark_hz, B, xp, xp.float64)
    space_r = per_row(space_hz, B, xp, xp.float64)
    Lf = float(fs) / baud_r
    L_max = L_scalar if uniform else float(Lf.max())          # one host sync (padding width) for per-row rates
    L_min = L_scalar if uniform else float(Lf.min())
    return baud_r, mark_r, space_r, Lf, L_scalar, L_max, L_min


def _whole_windows(Lf, nv, N: int, xp):
    """(B, N) bool: the one-bit window [s, s + L) lies inside the row's first nv samples."""
    s_max = xp.floor(nv.astype(xp.float64) - Lf + 1e-6).astype(xp.int64)
    return xp.arange(N, dtype=xp.int64)[None, :] <= s_max[:, None]


def _valid_lengths(n_valid, B, N, xp):
    if n_valid is None:
        return xp.full((B,), N, dtype=xp.int64)
    return xp.minimum(per_row(n_valid, B, xp, xp.int64), N)


def _rows_per_chunk(N: int, L_max: float, max_bytes: int) -> int:
    row_bytes = 8 * (N + int(math.ceil(L_max)) + 3) * 8    # complex64 rows plus a complex128 running sum
    return max(1, int(max_bytes) // max(row_bytes, 1))


# ============================================================================================ discriminator
def _discriminator_rows(x2, fs, mark_r, space_r, Lf, L_scalar, L_max, nv, balance, xp, max_bytes, width=None):
    B, N = x2.shape
    pad = int(math.ceil(L_max)) + 2
    cdt = xp.complex64
    out = xp.empty((B, N), dtype=xp.float32)
    step = _rows_per_chunk(N, L_max, max_bytes)
    for i in range(0, B, step):
        xs = x2[i: i + step]
        b = xs.shape[0]
        xs = xs.astype(cdt if xp.iscomplexobj(xs) else xp.float32, copy=False)
        keep = xp.arange(N, dtype=xp.int64)[None, :] < nv[i: i + step, None]
        xs = xp.where(keep, xs, 0)
        xpd = xp.concatenate([xs, xp.zeros((b, pad), dtype=xs.dtype)], axis=1)
        E = []
        for f in (mark_r[i: i + step], space_r[i: i + step]):
            m = xpd * _phasor(f / float(fs), N + pad, xp)
            C = _excl_cumsum(m.astype(xp.complex128), xp)        # see the precision note in the docstring
            del m
            W = _frac_window_sums(C, L_scalar, None if L_scalar is not None else Lf[i: i + step], N, xp)
            del C
            E.append((W.real * W.real + W.imag * W.imag).astype(xp.float32))
            del W
        em, es = E
        if balance:
            win_ok = _whole_windows(Lf[i: i + step], nv[i: i + step], N, xp)
            cnt = xp.maximum(win_ok.sum(axis=1), 1).astype(xp.float32)
            wd = None if width is None else width[i: i + step]
            mm = row_sums(xp.where(win_ok, em, 0), wd) / cnt
            ms = row_sums(xp.where(win_ok, es, 0), wd) / cnt
            em = em / xp.where(mm > 0, mm, 1)[:, None]
            es = es / xp.where(ms > 0, ms, 1)[:, None]
        den = em + es
        out[i: i + step] = xp.where(den > 0, (em - es) / xp.where(den > 0, den, 1), 0)
    return out


def afsk_discriminator(x, fs: float, mark_hz, space_hz, baud, n_valid=None, balance: bool = False,
                       max_bytes: int = 1 << 28):
    """The soft tone discriminator d (..., N) float32 in [-1, 1] (> 0 = mark): d[s] compares the mark and space
    energies over the one-bit window [s, s + fs / baud) (fractional length; zero padding past the row end or past
    `n_valid`). See the module docstring for the method."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    _, mark_r, space_r, Lf, L_scalar, L_max, _ = _rows_params(x2, fs, mark_hz, space_hz, baud, xp)
    nv = _valid_lengths(n_valid, B, N, xp)
    d = _discriminator_rows(x2, fs, mark_r, space_r, Lf, L_scalar, L_max, nv, balance, xp, max_bytes)
    return unflat(d, bshape)


def _group_reduce(v, grp, how: str, xp):
    """Per row, the max or min of v (B,) over the rows of its group (grp (B,) int64 ids in [0, B)): exact on both
    backends, no host read."""
    B = int(v.shape[0])
    if v.dtype.kind == "f":
        acc = xp.full(max(B, 1), -np.inf if how == "max" else np.inf, dtype=xp.float64)
    else:
        info = np.iinfo(np.int64)
        acc = xp.full(max(B, 1), info.min if how == "max" else info.max, dtype=xp.int64)
    (xp.maximum if how == "max" else xp.minimum).at(acc, grp, v.astype(acc.dtype))
    return acc[grp].astype(v.dtype)


# ============================================================================================ timing
def _fourier_phase(w, T, xp, width=None):
    """Start of bit 0 in [0, T) from the coefficient of w (B, M) at period T (B,) samples; and |X|. `width`: per-row
    width of the sum (see `afsk_demod`'s `groups`)."""
    X = row_sums(w.astype(xp.float32) * _phasor(1.0 / T, w.shape[1], xp), width)
    ph = xp.mod(-xp.angle(X) / (2 * math.pi) * T, T)
    return ph, xp.abs(X)


def _drift(w, T, block_bits: int, max_drift: float, min_coherence: float, xp, width=None, lbmin=None):
    """Relative period correction per row from the block-to-block rotation of the bit-rate coefficient. `width`,
    `lbmin`: per row, the width and the smallest block length of its group (see `afsk_demod`'s `groups`): a row's
    block count is then its group's own, width // lbmin, as `M // Lb.min()` in a call of the group alone."""
    B, M = w.shape
    p = w.astype(xp.float32) * _phasor(1.0 / T, M, xp)
    P = _excl_cumsum(p, xp)
    del p
    Lb = T * float(block_bits)                                           # (B,) block length, samples
    nb = int(M // float(Lb.min())) if M else 0                          # one host sync (block count)
    if nb < 2:
        return xp.zeros((B,), dtype=xp.float64)
    j = xp.arange(nb + 1, dtype=xp.float64)[None, :]
    if width is None:
        bnd = xp.clip(xp.rint(j * Lb[:, None]), 0, M).astype(xp.int64)
    else:
        bnd = xp.clip(xp.rint(j * Lb[:, None]), 0, width[:, None]).astype(xp.int64)
    Pb = xp.take_along_axis(P, bnd, axis=1)
    Xb = Pb[:, 1:] - Pb[:, :-1]                                          # (B, nb); blocks past the row are 0
    if width is None:
        R = row_sums(xp.ascontiguousarray(Xb[:, 1:] * xp.conj(Xb[:, :-1])))
        prod = xp.abs(Xb[:, 1:]) * xp.abs(Xb[:, :-1])
        mag = row_sums(xp.ascontiguousarray(prod))
    else:                                   # each row as in a call of its group alone: that call's block count
        nbr = xp.floor_divide(width.astype(xp.float64), lbmin).astype(xp.int64)        # (B,) the group's block count
        nprod = xp.maximum(nbr - 1, 0)
        kk = xp.arange(nb - 1, dtype=xp.int64)[None, :]
        Xb = xp.where(xp.arange(nb, dtype=xp.int64)[None, :] < nbr[:, None], Xb, 0)
        R = row_sums(xp.ascontiguousarray(Xb[:, 1:] * xp.conj(Xb[:, :-1])), nprod)
        prod = xp.where(kk < nprod[:, None], xp.abs(Xb[:, 1:]) * xp.abs(Xb[:, :-1]), 0)
        mag = row_sums(xp.ascontiguousarray(prod), nprod)
    enough = (prod > 0).sum(axis=1) >= 3                                 # at least 4 blocks with data
    if width is not None:
        enough &= nbr >= 2
    coh = xp.abs(R) / xp.maximum(mag, 1e-30)
    rel = xp.angle(R).astype(xp.float64) / (2 * math.pi * float(block_bits))   # T / T' - 1
    rel = xp.clip(rel, -max_drift, max_drift)
    return xp.where((coh >= min_coherence) & enough, rel, 0.0)


def afsk_demod(x, fs: float, mark_hz, space_hz, baud, track: bool = True, n_valid=None, n_bits: int | None = None,
               balance: bool = False, block_bits: int = 32, max_drift: float = 0.01, min_coherence: float = 0.7,
               max_bytes: int = 1 << 28, groups=None) -> AfskBits:
    """Non-coherent binary FSK demodulation with symbol-timing recovery of every row of (..., N) x (see module
    docstring). `n_valid` (per row) limits the samples used; `n_bits` fixes the output width (default: the
    largest count, one host sync). Returns `AfskBits`.

    `groups` ((B,) integers in [0, B), flat rows): rows with the same id are demodulated exactly as a call on those rows alone
    whose width is the largest n_valid among them (the way `same.search` packs one emission's bursts): sums over a row
    run over that width only and the drift's block count is that call's, so a row's result does not depend on the
    other groups in the call (on NumPy bit-equal to the call alone; on CuPy through `ragged.row_sums`, whose sums do
    not depend on padding). Columns past a group's own width and bit count are zero (NaN in bit_start)."""
    xp = xp_of(x)
    x2, bshape = flat(x)
    B, N = x2.shape
    _, mark_r, space_r, Lf, L_scalar, L_max, _ = _rows_params(x2, fs, mark_hz, space_hz, baud, xp)
    nv = _valid_lengths(n_valid, B, N, xp)
    grp = width = lbmin = None
    if groups is not None:
        grp = xp.asarray(groups, dtype=xp.int64).reshape(B)
        width = _group_reduce(nv, grp, "max", xp)                       # the width of the group's own call
        lbmin = _group_reduce(Lf * float(block_bits), grp, "min", xp)  # its smallest drift block
    d = xp.empty((B, N), dtype=xp.float32)
    T = Lf.copy()
    phase = xp.zeros((B,), dtype=xp.float64)
    step = _rows_per_chunk(N, L_max, max_bytes)
    for i in range(0, B, step):                        # row chunks bound the work space
        sl = slice(i, i + step)
        wd = None if width is None else width[sl]
        d[sl] = _discriminator_rows(x2[sl], fs, mark_r[sl], space_r[sl], Lf[sl], L_scalar, L_max, nv[sl], balance,
                                    xp, max_bytes, width=wd)
        w = xp.where(_whole_windows(Lf[sl], nv[sl], N, xp), xp.abs(d[sl]), 0).astype(xp.float32)
        if track:
            T[sl] = Lf[sl] / (1.0 + _drift(w, Lf[sl], int(block_bits), float(max_drift), float(min_coherence), xp,
                                           width=wd, lbmin=None if lbmin is None else lbmin[sl]))
        phase[sl] = _fourier_phase(w, T[sl], xp, width=wd)[0]
        del w

    room = nv.astype(xp.float64) - Lf - phase
    count = xp.where(room >= -1e-6, xp.floor((room + 1e-6) / T) + 1, 0).astype(xp.int64)
    count = xp.maximum(count, 0)
    if n_bits is None:
        n_bits = int(count.max()) if B else 0                            # host sync (output width)
    n_bits = int(n_bits)
    count = xp.minimum(count, n_bits)
    k = xp.arange(n_bits, dtype=xp.float64)[None, :]
    t = phase[:, None] + k * T[:, None]                                   # (B, n_bits)
    valid = k < count[:, None]
    i0 = xp.clip(xp.floor(t), 0, N - 1).astype(xp.int64)
    fr = (t - xp.floor(t)).astype(xp.float32)
    d0 = xp.take_along_axis(d, i0, axis=1)
    d1 = xp.take_along_axis(d, xp.minimum(i0 + 1, N - 1), axis=1)
    soft = xp.where(valid, d0 + fr * (d1 - d0), 0).astype(xp.float32)
    bit_start = xp.where(valid, t, np.nan)
    if grp is None:
        eye = (row_sums(xp.abs(soft)) / xp.maximum(count, 1)).astype(xp.float32)
    else:                                   # summed over the group's own bit count (that call's output width)
        eye = (row_sums(xp.abs(soft), _group_reduce(count, grp, "max", xp)) / xp.maximum(count, 1)).astype(xp.float32)
    sps = T
    return AfskBits(unflat(soft, bshape), unflat(count, bshape), unflat(phase, bshape), unflat(bit_start, bshape),
                    unflat(sps, bshape), unflat(float(fs) / sps, bshape), unflat(eye, bshape))


# ============================================================================================ framing helpers
def byte_pattern_bits(data: bytes, order: str = "lsb", xp=np):
    """Bytes -> their on-air bits (8 n,) uint8, each byte LSB first (`order="lsb"`, SAME, AX.25) or MSB first."""
    if order not in ("lsb", "msb"):
        raise ValueError("order must be 'lsb' or 'msb'")
    b = np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8), bitorder="little" if order == "lsb" else "big")
    return b if xp is np else xp.asarray(b)


def find_preamble(bits, pattern_bits, max_err: int = 0, count=None):
    """First position of a bit pattern in every row of (..., N) 0/1 bits with at most `max_err` bit errors,
    entirely inside the row's first `count` bits. Returns `(pos (...) int64, -1 when absent; n_err (...) int16,
    -1 when absent)`. Uses `correlate.hard_pattern_search` (one FFT correlation per batch)."""
    xp = xp_of(bits)
    pat = xp.asarray(pattern_bits).astype(xp.uint8).reshape(-1)
    b2, bshape = flat(bits)
    B, N = b2.shape
    m = pat.shape[0]
    if N < m:
        z = xp.full((B,), -1, dtype=xp.int64)
        return unflat(z, bshape), unflat(z.astype(xp.int16), bshape)
    hit, n_err = hard_pattern_search(b2, pat, max_err=int(max_err))
    if count is not None:
        cnt = per_row(count, B, xp, xp.int64)
        hit = hit & ((xp.arange(N - m + 1, dtype=xp.int64)[None, :] + m) <= cnt[:, None])
    first = xp.argmax(hit, axis=1).astype(xp.int64)
    found = hit.any(axis=1)
    pos = xp.where(found, first, -1)
    ne = xp.take_along_axis(n_err, first[:, None], axis=1)[:, 0]
    ne = xp.where(found, ne, -1).astype(xp.int16)
    return unflat(pos, bshape), unflat(ne, bshape)


def bytes_lsb_first(bits, start=0, n_bytes: int | None = None, count=None):
    """Bytes (..., n_bytes) uint8 read from every row of (..., N) 0/1 bits beginning at bit `start` (per row;
    negative = no bytes), each byte sent least-significant bit first, no start / stop bits (SAME). Returns
    `(bytes, n_complete (...) int64)`; bytes past n_complete are 0. `count` (per row) is the number of valid bits
    (default N); `n_bytes` defaults to the most any row can give (one host sync)."""
    xp = xp_of(bits)
    b2, bshape = flat(bits)
    B, N = b2.shape
    st = per_row(start, B, xp, xp.int64)
    cnt = xp.full((B,), N, dtype=xp.int64) if count is None else xp.minimum(per_row(count, B, xp, xp.int64), N)
    avail = xp.where(st >= 0, xp.maximum(cnt - st, 0) // 8, 0)
    if n_bytes is None:
        n_bytes = int(avail.max()) if B else 0
    n_bytes = int(n_bytes)
    j = xp.arange(8 * n_bytes, dtype=xp.int64)[None, :]
    idx = st[:, None] + j
    ok = (st[:, None] >= 0) & (idx < cnt[:, None])
    g = xp.take_along_axis(b2, xp.clip(idx, 0, max(N - 1, 0)), axis=1) if N else xp.zeros(idx.shape, xp.uint8)
    g = xp.where(ok, g, 0).astype(xp.uint8)
    out = pack_bits(g, order="lsb") if n_bytes else xp.zeros((B, 0), dtype=xp.uint8)
    n_ok = xp.minimum(avail, n_bytes)
    out = xp.where(xp.arange(n_bytes)[None, :] < n_ok[:, None], out, 0).astype(xp.uint8)
    return unflat(out, bshape), unflat(n_ok, bshape)


__all__ = ["AfskBits", "afsk_demod", "afsk_discriminator", "byte_pattern_bits", "find_preamble", "bytes_lsb_first"]
