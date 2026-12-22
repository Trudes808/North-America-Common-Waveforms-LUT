"""NRSC-5 FM (HD Radio hybrid / extended hybrid) OFDM receive front end, batched on NumPy or CuPy.

    fe = front_end(iq, fs)                      # one FFT pass: resample to 744187.5 Sa/s, keep the digital sidebands,
                                                # conjugate (the RF spectrum is inverted), host / sideband powers
    tm = cp_timing(fe.z)                        # OFDM symbol timing (mod 2160) and fractional CFO from the cyclic prefix
    Y = ofdm_symbols(fe.z, tm.t0, tm.cfo_hz)    # (..., n_sym, 2048) FFT grids, pulse-shape folded as the receiver must
    st = sync_scores(Y, shifts)                 # DBPSK system-control sync on the reference subcarriers, every integer
                                                # CFO shift x block alignment, both sidebands separately
    w = scd_words(Y, shift, align, flip)        # the 32-bit system control words per block and reference subcarrier
    pm, q = pm_soft_bits(Y, shift, align, words)   # channel estimate from the references, soft QPSK bits of the PM matrix

Constants (two sources each; the standard text is SY_IDD_1011s rev H, "1011s"):
  * fs = 744187.5 Sa/s, FFT 2048, cyclic prefix 112, symbol 2160 samples: 1011s 3.5 (subcarrier spacing 1488375/4096 Hz,
    cyclic prefix width 7/128, Ts = (135/128)(4096/1488375) s), nrsc5 defines.h (FFT_FM 2048, CP_FM 112).
  * Pulse shape: 1011s 13.2 h(tau) = sin ramp over alpha T, flat to T, cos ramp to T(1 + alpha); the symbol's phase
    reference is the start of its pulse; consecutive pulses do not overlap. The receiver folds the last 112 samples onto
    the first 112 with the same window (sin^2 + cos^2 = 1): nrsc5 acquire.c shape_fm and its FFT input.
  * Inverted RF spectrum: 1011s 14.2.2 up-converts with exp(-j 2 pi fc t), "negative-numbered subcarriers / lower
    sideband occupy the higher frequencies"; nrsc5 acquire.c conjugates the baseband in FM mode. Here `front_end`
    conjugates, so subcarrier k (standard numbering) sits at +k * 363.37 Hz of `z`; the standard's LOWER sideband
    (k = -546..-356) is the RF-UPPER one.
  * Reference subcarriers: 1011s 5.2 / Table 12-24, every 19th subcarrier, -546 + 19 c (column c = 0..14) and
    546 - 19 c (column 60 - c); MP1 uses c <= 10 (22 references); nrsc5 sync.c LB_START + 19 i / UB_END - 19 i.
  * System control data sequence: 1011s 11.2 Table 11-1 / Figure 11-2 (sync 0110010 in bits 31:25, Sync3 = 1 bit 22,
    RSID 21:20, Sync2 = 0 bit 17, BC 15:12, Sync1:0 = 11 bits 10:9, PSMI 6:1, even parities 23 / 18 / 11 / 0; bit 31
    is row 0), Table 11-3 (RSID per column), 11.3 (differential encoder, initial state 0 every block), Table 12-18
    (bit 0 -> -1-j, bit 1 -> 1+j); nrsc5 sync.c (the differentially encoded needle 0100011x10..) and gr-nrsc5
    l1_fm_encoder_impl.cc primary_sc_data_seq (the transmitter side) agree.
  * PM data subcarriers: 1011s Table 12-19 (MP1 partitions -545 + 19 p .. -528 + 19 p and 357 + 19 q .. 374 + 19 q),
    Table 12-1 (interleaver partitions 0..9 lower, 10..19 upper), 12.2.1.2 (column pair 2j, 2j+1 = I, Q of the
    j-th subcarrier of the partition, Table 12-15 QPSK: bit 1 -> +1); nrsc5 sync.c buffer_pm order.

Conventions: signals `(..., N)` complex; leading axes are a batch (a single emission is `(N,)`). Grids from
`ofdm_symbols` are unscaled forward FFTs. "Shift" c = an integer CFO: subcarrier k is found at FFT bin k + c.
Sideband index 0 = the standard's lower sideband (negative subcarriers, RF upper), 1 = upper (RF lower).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ._util import fft_of
from .ragged import row_sums

# ------------------------------------------------------------------------------------------ numerology (1011s 3.5)
FS = 744187.5                       # 2048 x subcarrier spacing
NFFT = 2048
NCP = 112
NSYM = NFFT + NCP                   # 2160 samples per OFDM symbol
BLKSZ = 32                          # OFDM symbols per L1 block
BLOCKS_PER_FRAME = 16
DF = FS / NFFT                      # 1488375 / 4096 = 363.3728 Hz
TS = NSYM / FS                      # 2.9025 ms
TB = BLKSZ * TS                     # 92.88 ms
PARTITION = 19                      # 18 data subcarriers + 1 reference
EDGE = 546                          # outermost subcarrier
SIDEBAND_EDGES_HZ = (356 * DF, 546 * DF)     # 129361 .. 198402 Hz, MP1 primary main
KEEP_BAND_HZ = (120e3, 210e3)       # |f| kept by front_end (the PM sidebands with room for +-10 subcarriers of CFO)
CP_SMOOTH = 3                       # symbols averaged for the common-phase (phase noise) track inside a block
HOST_BAND_HZ = 100e3                # |f| < 100 kHz: the analog host (power measurement only)

# ------------------------------------------------------------------------------------------ pulse shape (1011s 13.2)
def _shape_host() -> np.ndarray:
    i = np.arange(NSYM, dtype=np.float64)
    h = np.ones(NSYM)
    h[:NCP] = np.sin(0.5 * np.pi * i[:NCP] / NCP)
    h[NFFT:] = np.cos(0.5 * np.pi * (i[NFFT:] - NFFT) / NCP)
    return h.astype(np.float32)


SHAPE = _shape_host()


# ------------------------------------------------------------------------------------------ reference subcarriers
def ref_column_subcarrier(col: int) -> int:
    """Subcarrier number of reference column `col` of the system control matrix (1011s Table 12-24 / 12-25)."""
    if col <= 29:
        return -EDGE + PARTITION * col if col <= 14 else -267 + PARTITION * (col - 15)
    if col == 30:
        raise ValueError("there is no reference subcarrier 30")
    return EDGE - PARTITION * (60 - col) if col >= 46 else 1 + PARTITION * (col - 31)


def rsid(col: int) -> int:
    """RSID1:0 of reference column `col` (1011s Table 11-3; nrsc5 sync.c (30 - i) & 3)."""
    return (30 - col) & 3 if col <= 30 else (col - 30) & 3


def primary_columns(n_per_side: int = 11) -> tuple[int, ...]:
    """Columns of the primary references: lower 0..n-1 (outermost first), then upper 60..60-n+1 (outermost first).
    MP1: 11 per side (-546..-356, 546..356); MP2 12, MP3 13, MP11 / MP5 / MP6 15."""
    return tuple(range(n_per_side)) + tuple(60 - c for c in range(n_per_side))


MP1_COLS = primary_columns(11)
MP1_REF_SC = np.array([ref_column_subcarrier(c) for c in MP1_COLS], dtype=np.int64)       # (22,)
MP1_REF_SIDE = np.array([0] * 11 + [1] * 11, dtype=np.int64)                                # 0 = lower (std), 1 = upper
MP1_REF_RSID = np.array([rsid(c) for c in MP1_COLS], dtype=np.int64)


def pm_partition_start(p: int) -> int:
    """First data subcarrier of PM interleaver partition p (0..9 lower, 10..19 upper; 1011s Tables 12-1, 12-19)."""
    return -545 + PARTITION * p if p < 10 else 357 + PARTITION * (p - 10)


PM_DATA_SC = np.array([[pm_partition_start(p) + j for j in range(18)] for p in range(20)], dtype=np.int64)   # (20, 18)

# ------------------------------------------------------------------------------------------ system control data (1011s 11.2)
# r bits per row (row 0 = bit 31). Known for every primary reference: the sync bits; rows 10 / 11 are RSID1 / RSID0
# (per reference). Parity relations between two unknown rows: r7 = r8 (Parity3 = SCI), r12 ^ r13 = RSID1 ^ RSID0.
SYNC_ROWS = {0: 0, 1: 1, 2: 1, 3: 0, 4: 0, 5: 1, 6: 0, 9: 1, 14: 0, 21: 1, 22: 1}
ROW_RSID1, ROW_RSID0 = 10, 11
PAIR_ROWS = ((7, 8), (12, 13))
ROW_BC = (16, 17, 18, 19)
ROW_PSMI = (25, 26, 27, 28, 29, 30)
ROW_SCI, ROW_ASM1, ROW_RES1, ROW_ASM0, ROW_RES0 = 7, 12, 15, 23, 24
PARITY_GROUPS = ((7, 8), (10, 11, 12, 13), (15, 16, 17, 18, 19, 20), (23, 24, 25, 26, 27, 28, 29, 30, 31))   # even
PSMI_NAMES = {1: "MP1", 2: "MP2", 3: "MP3", 5: "MP5", 6: "MP6", 11: "MP11", 20: "MP1X", 25: "MP1XOV", 14: "MP6OV"}


def known_transitions(rsid_value: int) -> dict[int, int]:
    """Row -> known differential input bit r[row] of a primary reference with this RSID. The transition INTO row 0
    is r[0] = 0 (the encoder restarts at 0 and the previous block ends with R[31] = 0)."""
    out = dict(SYNC_ROWS)
    out[ROW_RSID1] = (rsid_value >> 1) & 1
    out[ROW_RSID0] = rsid_value & 1
    return out


@lru_cache(maxsize=8)
def _pattern_host(rsids: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Expected sign of a transition decision (+1 = no flip, r = 0; -1 = flip, r = 1; 0 = unknown) per row and
    reference, and of the product of two consecutive decisions starting at the row (pair rows). (32, R) each."""
    R = len(rsids)
    P = np.zeros((BLKSZ, R), dtype=np.float32)
    Q = np.zeros((BLKSZ, R), dtype=np.float32)
    for j, rs in enumerate(rsids):
        for row, bit in known_transitions(int(rs)).items():
            P[row, j] = 1.0 - 2.0 * bit
        Q[7, j] = 1.0                                          # r7 = r8
        Q[12, j] = 1.0 - 2.0 * ((((rs >> 1) ^ rs) & 1))        # r12 ^ r13 = RSID1 ^ RSID0
    return P, Q


def primary_scd_bits(rsid_value: int, bc: int, psmi: int = 1, sci: int = 0, asm1: int = 0, asm0: int = 1,
                     res1: int = 0, res0: int = 0) -> np.ndarray:
    """The 32 bits r (row 0 = bit 31) of a primary reference's system control data sequence (1011s Table 11-1)."""
    r = np.zeros(BLKSZ, dtype=np.uint8)
    r[0:7] = (0, 1, 1, 0, 0, 1, 0)
    r[7] = sci
    r[8] = sci
    r[9] = 1
    r[10], r[11] = (rsid_value >> 1) & 1, rsid_value & 1
    r[12] = asm1
    r[13] = r[10] ^ r[11] ^ r[12]
    r[14] = 0
    r[15] = res1
    r[16:20] = [(bc >> 3) & 1, (bc >> 2) & 1, (bc >> 1) & 1, bc & 1]
    r[20] = res1 ^ r[16] ^ r[17] ^ r[18] ^ r[19]
    r[21:23] = (1, 1)
    r[23] = asm0
    r[24] = res0
    r[25:31] = [(psmi >> (5 - i)) & 1 for i in range(6)]
    r[31] = int(np.bitwise_xor.reduce(r[23:31]))
    return r


def differential(r: np.ndarray) -> np.ndarray:
    """R[i] = R[i-1] ^ r[i], initial state 0 (1011s 11.3)."""
    return (np.cumsum(np.asarray(r, dtype=np.int64), axis=-1) & 1).astype(np.uint8)


# ------------------------------------------------------------------------------------------ front end
def _smooth7(n: int) -> bool:
    for p in (2, 3, 5, 7):
        while n % p == 0 and n > 1:
            n //= p
    return n == 1


def _next_smooth7(n: int) -> int:
    n = max(int(n), 1)
    while not _smooth7(n):
        n += 1
    return n


@lru_cache(maxsize=256)
def resample_plan(n_in: int, fs_in: float) -> tuple[int, int, float]:
    """(n_pad, n_out, fs_out): zero-pad the input to n_pad samples and Fourier-resample it to n_out = n_pad x FS / fs_in
    exactly when the ratio is a 7-smooth fraction (then both FFT lengths are 7-smooth: fast); otherwise n_pad = n_in
    and the nearest n_out (fs_out = fs_in n_out / n_in, within half a sample over the record)."""
    fr = Fraction(1488375, 2) / Fraction(fs_in).limit_denominator(1 << 20)
    p, q = fr.numerator, fr.denominator
    if abs(fs_in - FS) <= 1e-9 * FS:
        n = _next_smooth7(n_in)
        return n, n, FS
    if _smooth7(p) and _smooth7(q) and q <= max(n_in // 4, 1):
        m = _next_smooth7(-(-n_in // q))
        return q * m, p * m, FS
    n_out = max(1, int(round(n_in * FS / fs_in)))
    return n_in, n_out, fs_in * n_out / n_in


@lru_cache(maxsize=64)
def _band_index(n_pad: int, fs: float, n_out: int, fs_out: float, keep_hz: tuple) -> dict:
    """FFT-bin index sets of an n_pad-point spectrum at fs: host (|f| < 100 kHz), the two PM sideband bands (positive /
    negative frequencies of the received, unconjugated cut) and the kept band with its output bins (host int64)."""
    f = np.fft.fftfreq(n_pad, 1.0 / fs)
    lo, hi = SIDEBAND_EDGES_HZ
    af = np.abs(f)
    keep = np.flatnonzero((af >= keep_hz[0]) & (af <= keep_hz[1]) & (af < 0.5 * min(fs, fs_out)))
    return {"host": np.flatnonzero(af < HOST_BAND_HZ), "pos": np.flatnonzero((f >= lo) & (f <= hi)),
            "neg": np.flatnonzero((f <= -lo) & (f >= -hi)), "keep": keep,
            "k_out": np.round(f[keep] * n_out / fs_out).astype(np.int64) % n_out}


@dataclass
class Nrsc5Front:
    z: object                       # (B, n) complex64: conjugated, digital sidebands only, at fs (standard numbering)
    fs: float                       # rate of z (744187.5 when the plan is exact)
    fs_in: float
    n_valid: int                    # samples of z that come from input samples (the rest is zero padding)
    host_power: np.ndarray          # (B,) mean power per input sample within +-100 kHz (the analog host + noise)
    band_power: np.ndarray          # (B, 2) mean power per sample in each PM sideband band 129.4..198.4 kHz, std lower / upper
    total_power: np.ndarray         # (B,) mean power per input sample (whole cut)
    meta: dict = field(default_factory=dict)


def front_end(iq, fs: float, max_s: float | None = None, keep_hz: tuple = KEEP_BAND_HZ) -> Nrsc5Front:
    """Resample (Fourier, one FFT pair) to 744187.5 Sa/s keeping only the bins with keep_hz[0] <= |f| <= keep_hz[1],
    conjugate. `max_s` limits the input to its first seconds. Powers are measured on the input spectrum."""
    xp = xp_of(iq)
    F = fft_of(iq)
    x = iq[None, :] if iq.ndim == 1 else iq.reshape(-1, iq.shape[-1])
    B, n_in = x.shape
    if max_s is not None:
        n_in = min(n_in, int(max_s * fs))
        x = x[:, :n_in]
    n_pad, n_out, fs_out = resample_plan(int(n_in), float(fs))
    if n_pad > n_in:
        x = xp.concatenate([x, xp.zeros((B, n_pad - n_in), dtype=x.dtype)], axis=1)
    X = F.fft(x.astype(xp.complex64), axis=-1)
    ix = _band_index(n_pad, float(fs), n_out, float(fs_out), tuple(keep_hz))
    norm = float(n_pad) * float(n_in)                       # mean power per input sample: sum |X|^2 / (n_pad n_in)

    def band(key):
        return to_host((xp.abs(X[:, xp.asarray(ix[key])]) ** 2).astype(xp.float64).sum(axis=-1)) / norm
    host_p = band("host")
    bp = np.stack([band("pos"), band("neg")], axis=-1)      # z = conj(x): x's positive frequencies are subcarriers -k
    tot = to_host((xp.abs(x[:, :n_in]) ** 2).astype(xp.float64).mean(axis=-1))
    Yo = xp.zeros((B, n_out), dtype=xp.complex64)
    Yo[:, xp.asarray(ix["k_out"])] = X[:, xp.asarray(ix["keep"])] * xp.float32(n_out / n_pad)
    z = xp.conj(F.ifft(Yo, axis=-1)).astype(xp.complex64)
    n_valid = int(min(n_out, math.floor(n_in * fs_out / fs)))
    return Nrsc5Front(z, float(fs_out), float(fs), n_valid, host_p, bp, tot)


# ------------------------------------------------------------------------------------------ symbol timing
@dataclass
class CpTiming:
    t0: np.ndarray                  # (B,) first sample of a symbol pulse, 0 <= t0 < 2160 (host int64)
    cfo_hz: np.ndarray              # (B,) fractional CFO of z (host float64), |cfo| <= DF / 2
    rho: np.ndarray                 # (B,) normalised weighted CP correlation at t0 (1 = clean OFDM)
    peak_ratio: np.ndarray          # (B,) |v(t0)| / median |v| over the 2160 lags
    n_periods: int


_CP_W = (np.sin(0.5 * np.pi * np.arange(NCP) / NCP) * np.cos(0.5 * np.pi * np.arange(NCP) / NCP)).astype(np.float32)


def cp_timing(z, n_valid: int | None = None) -> CpTiming:
    """Correlate z[n] with z[n + 2048], fold modulo 2160 over the record and weight 112 lags with the pulse's
    sin x cos (as nrsc5 acquire.c): the peak is the start of the symbol pulses, its phase the fractional CFO."""
    xp = xp_of(z)
    F = fft_of(z)
    z2 = z[None, :] if z.ndim == 1 else z
    B, n = z2.shape
    if n_valid is not None:
        n = min(n, int(n_valid))
    per = (n - NFFT - NCP) // NSYM
    if per < 2:
        raise ValueError("record shorter than three OFDM symbols")
    m = per * NSYM
    a = z2[:, :m]
    b = z2[:, NFFT: NFFT + m]
    c = (a * xp.conj(b)).reshape(B, per, NSYM).sum(axis=1)                      # (B, 2160)
    e = (0.5 * (xp.abs(a) ** 2 + xp.abs(b) ** 2)).reshape(B, per, NSYM).sum(axis=1)
    w = np.zeros(NSYM, dtype=np.float32)
    w[:NCP] = _CP_W
    Wc = xp.conj(F.fft(xp.asarray(w.astype(np.complex64))))
    v = F.ifft(F.fft(c, axis=-1) * Wc[None, :], axis=-1)                         # v[t] = sum_j w[j] c[t + j]
    ev = xp.real(F.ifft(F.fft(e.astype(xp.complex64), axis=-1) * Wc[None, :], axis=-1))
    av = xp.abs(v)
    t0 = xp.argmax(av, axis=-1)
    pk = xp.take_along_axis(v, t0[:, None], axis=-1)[:, 0]
    rho = xp.abs(pk) / xp.maximum(xp.take_along_axis(ev, t0[:, None], axis=-1)[:, 0], 1e-30)
    med = xp.median(av, axis=-1)
    ang = to_host(xp.angle(pk)).astype(np.float64)
    cfo = -ang * DF / (2 * np.pi)
    return CpTiming(to_host(t0).astype(np.int64), cfo, to_host(rho).astype(np.float64),
                    to_host(xp.abs(pk) / xp.maximum(med, 1e-30)).astype(np.float64), int(per))


def ofdm_symbols(z, t0, cfo_hz, n_sym: int | None = None, s0: int = 0, n_valid: int | None = None,
                 per_row: bool = False):
    """FFT grids of the OFDM symbols starting at t0 + 2160 (s0 + s): CFO removed with the absolute sample index,
    pulse folded (first 112 samples x sin + last 112 x cos), unscaled 2048-point FFT. (B, n_sym, 2048) or
    (n_sym, 2048) for a 1-D z. Symbols must lie inside the first n_valid samples.

    By default every row gets the symbol count of the shortest row (n_sym None), so a row's grid depends on the
    other rows of the call. `per_row=True` (n_sym None) returns `(Y, n_rows)`: each row's own count n_rows (B,) host
    int64, Y of the largest count with each row's symbols past its own count zero; row b's first n_rows[b] symbols
    equal a call on that row alone. `n_valid` may then be per row."""
    xp = xp_of(z)
    F = fft_of(z)
    one = z.ndim == 1
    z2 = z[None, :] if one else z
    B, n = z2.shape
    t0h = np.broadcast_to(np.asarray(t0, dtype=np.int64).reshape(-1), (B,))
    n_rows = None
    if per_row and n_sym is None:
        nvr = np.minimum(np.broadcast_to(np.asarray(n if n_valid is None else n_valid, dtype=np.int64).reshape(-1), (B,)), n)
        n_rows = np.maximum((nvr - t0h) // NSYM - s0, 0).astype(np.int64)
        n_sym = int(n_rows.max()) if B else 0
    nv = n if n_valid is None or per_row else min(n, int(n_valid))
    if n_sym is None:
        n_sym = int(np.min((nv - t0h) // NSYM)) - s0
    n_sym = max(int(n_sym), 0)
    if n_sym == 0:
        out = xp.zeros((B, 0, NFFT), dtype=xp.complex64)
        out = out[0] if one else out
        return (out, np.zeros(B, np.int64) if n_rows is None else n_rows) if per_row else out
    starts = t0h[:, None] + (s0 + np.arange(n_sym))[None, :] * NSYM                          # (B, n_sym) host
    idx = xp.asarray(starts)[:, :, None] + xp.arange(NSYM)[None, None, :]
    if n_rows is not None:                    # symbols past a row's own count: read in range, zeroed below
        idx = xp.minimum(idx, n - 1)
    seg = xp.take_along_axis(z2, idx.reshape(B, -1), axis=-1).reshape(B, n_sym, NSYM)
    f = np.broadcast_to(np.asarray(cfo_hz, dtype=np.float64).reshape(-1), (B,))
    c0 = (f[:, None] / FS) * starts                                                          # cycles at each start (host)
    c0 -= np.floor(c0)
    lo_s = np.exp(-2j * np.pi * c0).astype(np.complex64)                                     # (B, n_sym)
    lo_i = np.exp(-2j * np.pi * (f[:, None] / FS) * np.arange(NSYM)[None, :]).astype(np.complex64)   # (B, 2160)
    seg = seg * xp.asarray(lo_s)[:, :, None] * xp.asarray(lo_i)[:, None, :]
    sh = xp.asarray(SHAPE)
    u = seg[..., :NFFT] * sh[None, None, :NFFT]
    u[..., :NCP] += seg[..., NFFT:] * sh[None, None, NFFT:]
    Y = F.fft(u, axis=-1).astype(xp.complex64)
    if n_rows is not None:
        Y = xp.where(xp.asarray(np.arange(n_sym)[None, :] < n_rows[:, None])[:, :, None], Y, 0).astype(xp.complex64)
        return (Y[0] if one else Y), n_rows
    if per_row:
        return (Y[0] if one else Y), np.full(B, n_sym, dtype=np.int64)
    return Y[0] if one else Y


def bins(subcarriers, shift: int) -> np.ndarray:
    """FFT bins of standard subcarrier numbers under an integer CFO shift (host int64)."""
    return (np.asarray(subcarriers, dtype=np.int64) + int(shift)) % NFFT


# ------------------------------------------------------------------------------------------ reference-subcarrier sync
@dataclass
class SyncScores:
    shifts: np.ndarray              # (S,) integer CFO shifts tried
    agree: np.ndarray               # (B, S, 32, 2, 3) agreements: shift x alignment x flip x set (both, lower, upper)
    n: np.ndarray                   # (32, 3) checks per alignment and set (same for every row / shift / flip); with
                                    # per-row symbol counts (sync_scores(n_sym=)) (B, 32, 3), each row's own
    theta: np.ndarray               # (B, S) residual common rotation per symbol (rad) taken from sum D^2
    n_sym: object                   # int, or (B,) host int64 per row


def sync_scores(Y, shifts, ref_sc=MP1_REF_SC, ref_side=MP1_REF_SIDE, ref_rsid=MP1_REF_RSID, n_sym=None) -> SyncScores:
    """Hard DBPSK decisions sign Re(D e^-j theta), D = Y[s, k] conj(Y[s - 1, k]) on every reference subcarrier,
    compared with the known transitions of the system control sequence at every block alignment (32), both
    polarities of theta (theta is estimated from sum D^2, which is blind to the signs) and every integer shift.
    Under circular noise the decisions are independent fair coins, so an agreement count is Binomial(n, 1/2).

    `n_sym` ((B,) host ints, from `ofdm_symbols(per_row=True)`): each row uses only its own first n_sym[b] symbols
    (theta, decisions and the check counts `n`, then (B, 32, 3)), so a row's scores equal a call on that row alone.
    On the device the sum D^2 is taken by `ragged.row_sums` in both forms (a sum that does not depend on padding)."""
    xp = xp_of(Y)
    Y3 = Y[None] if Y.ndim == 2 else Y
    B, n_max, _ = Y3.shape
    nr = None if n_sym is None else np.broadcast_to(np.asarray(n_sym, dtype=np.int64).reshape(-1), (B,))
    shifts = np.asarray(shifts, dtype=np.int64)
    S, R = len(shifts), len(ref_sc)
    kk = (ref_sc[None, :] + shifts[:, None]) % NFFT                                    # (S, R)
    Yr = Y3[:, :, xp.asarray(kk.reshape(-1))].reshape(B, n_max, S, R).transpose(0, 2, 1, 3)   # (B, S, n_sym, R)
    D = Yr[:, :, 1:, :] * xp.conj(Yr[:, :, :-1, :])                                    # transition into symbol s = 1..
    if nr is None and xp is np:
        D2 = (D * D).sum(axis=(2, 3))
    else:
        L = max(n_max - 1, 0)
        width = None if nr is None else np.repeat(np.maximum(nr - 1, 0) * R, S)
        D2 = row_sums(xp.ascontiguousarray((D * D).reshape(B * S, L * R)),
                      None if width is None else xp.asarray(width)).reshape(B, S)
    theta = 0.5 * xp.angle(D2)                                                          # (B, S)
    h = xp.sign(xp.real(D * xp.exp(-1j * theta)[:, :, None, None])).astype(xp.float32)  # (B, S, n_sym - 1, R)
    h = xp.where(h == 0, xp.float32(1), h)
    if nr is not None:                                                                  # no decision past a row's end
        dv = np.arange(max(n_max - 1, 0))[None, :] < (nr - 1)[:, None]                 # (B, n_sym - 1) host
        h = xp.where(xp.asarray(dv)[:, None, :, None], h, xp.float32(0))
    h2 = h[:, :, :-1, :] * h[:, :, 1:, :]                                               # pair starting at symbol s
    P, Q = _pattern_host(tuple(int(v) for v in ref_rsid))
    # fold over symbol index mod 32 (symbol s = 1 + d for decision d)
    def fold(a, first_sym):
        L = a.shape[2]
        q = (first_sym + np.arange(L)) % BLKSZ
        oh = np.zeros((L, BLKSZ), dtype=np.float32)
        oh[np.arange(L), q] = 1.0
        return xp.einsum("bslr,lq->bsqr", a, xp.asarray(oh)), oh.sum(axis=0)
    H1, cnt1 = fold(h, 1)
    H2, cnt2 = fold(h2, 1)
    if nr is not None:                        # per row: decisions d < n - 1 and pairs d < n - 2 counted per q
        def counts(Lr):
            q = (1 + np.arange(max(n_max, 1))) % BLKSZ
            ok = np.arange(max(n_max, 1))[None, :] < Lr[:, None]
            return np.stack([np.bincount(q[o], minlength=BLKSZ) for o in ok]).astype(np.float64)   # (B, 32)
        cnt1, cnt2 = counts(np.maximum(nr - 1, 0)), counts(np.maximum(nr - 2, 0))
    # circulant patterns: row of symbol s under alignment a is (s - a) mod 32
    rows = (np.arange(BLKSZ)[None, :] - np.arange(BLKSZ)[:, None]) % BLKSZ              # (a, q)
    Pa, Qa = P[rows], Q[rows]                                                            # (a, q, R)
    sets = [np.ones(R, bool), np.asarray(ref_side) == 0, np.asarray(ref_side) == 1]
    agree = xp.zeros((B, S, BLKSZ, 2, 3), dtype=xp.float64)
    n_chk = np.zeros((BLKSZ, 3)) if nr is None else np.zeros((B, BLKSZ, 3))
    for si, msk in enumerate(sets):
        Pm, Qm = Pa * msk[None, None, :], Qa * msk[None, None, :]
        s1 = xp.einsum("aqr,bsqr->bsa", xp.asarray(Pm), H1)
        s2 = xp.einsum("aqr,bsqr->bsa", xp.asarray(Qm), H2)
        if nr is None:
            n1 = (np.abs(Pm) * cnt1[None, :, None]).sum(axis=(1, 2))
            n2 = (np.abs(Qm) * cnt2[None, :, None]).sum(axis=(1, 2))
            n_chk[:, si] = n1 + n2
            nn1, nn2 = xp.asarray(n1)[None, None, :], xp.asarray(n2)[None, None, :]
        else:                                  # (B, 32): every row's own counts (integers: exact in any order)
            n1 = (np.abs(Pm)[None] * cnt1[:, None, :, None]).sum(axis=(2, 3))
            n2 = (np.abs(Qm)[None] * cnt2[:, None, :, None]).sum(axis=(2, 3))
            n_chk[:, :, si] = n1 + n2
            nn1, nn2 = xp.asarray(n1)[:, None, :], xp.asarray(n2)[:, None, :]
        agree[:, :, :, 0, si] = 0.5 * (nn1 + s1) + 0.5 * (nn2 + s2)
        agree[:, :, :, 1, si] = 0.5 * (nn1 - s1) + 0.5 * (nn2 + s2)
    return SyncScores(shifts, to_host(agree), n_chk, to_host(theta).astype(np.float64),
                      int(n_max) if nr is None else nr.copy())


def log10_binom_tail(n: int, k: int) -> float:
    """log10 P(X >= k), X ~ Binomial(n, 1/2) (exact sum in the log domain)."""
    n, k = int(n), int(math.ceil(k))
    if k <= 0:
        return 0.0
    if k > n:
        return -math.inf
    i = np.arange(k, n + 1, dtype=np.float64)
    from scipy.special import gammaln
    t = gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1)
    mx = float(t.max())
    return min(0.0, (mx + math.log(float(np.exp(t - mx).sum())) - n * math.log(2.0)) / math.log(10.0))


# ------------------------------------------------------------------------------------------ system control words
def ref_values(Y, shift: int, ref_sc=MP1_REF_SC):
    """Y at the reference bins: (B, n_sym, R) or (n_sym, R)."""
    xp = xp_of(Y)
    return Y[..., xp.asarray(bins(ref_sc, shift))]


def scd_transitions(Y, shift: int, theta, flip: int, ref_sc=MP1_REF_SC):
    """Hard transition bits r (1 = phase flip) into symbols 1..n_sym-1 at every reference, host uint8 (n_sym - 1, R),
    plus the soft values Re(D e^-j theta') (theta' = theta + pi flip) for majority votes."""
    xp = xp_of(Y)
    Yr = ref_values(Y, shift, ref_sc)
    if Yr.ndim == 3:
        Yr = Yr[0]
    D = Yr[1:] * xp.conj(Yr[:-1])
    th = float(theta) + (math.pi if flip else 0.0)
    soft = to_host(xp.real(D * np.complex64(np.exp(-1j * th)))).astype(np.float64)
    return (soft < 0).astype(np.uint8), soft


@dataclass
class ScdWord:
    block_start: int                # symbol index of row 0 (may be negative for a partial first block)
    rows: np.ndarray                # rows observed (transitions into these rows)
    r_major: np.ndarray             # (32,) majority r bit over the references (-1 where not observed)
    r_ref: np.ndarray               # (32, R) per-reference hard r bits (255 where not observed)
    complete: bool
    bc: int | None
    psmi: int | None
    sci: int | None
    parity_ok: np.ndarray           # (R,) all four parities and the sync rows pass on that reference
    sync_ok: np.ndarray             # (R,) sync rows all as expected


def scd_transitions_dev(Y, shift: int, theta, flip: int, ref_sc=MP1_REF_SC):
    """`scd_transitions` without the read back: the soft values Re(D e^-j theta') (n_sym - 1, R) on Y's backend, the
    same arithmetic (so the host value is bit for bit scd_transitions'); the caller moves several rows' at once."""
    xp = xp_of(Y)
    Yr = ref_values(Y, shift, ref_sc)
    if Yr.ndim == 3:
        Yr = Yr[0]
    D = Yr[1:] * xp.conj(Yr[:-1])
    th = float(theta) + (math.pi if flip else 0.0)
    return xp.real(D * np.complex64(np.exp(-1j * th)))


def scd_words(Y, shift: int, align: int, theta: float, flip: int, ref_sc=MP1_REF_SC, ref_rsid=MP1_REF_RSID,
              weights=None, soft=None) -> list[ScdWord]:
    """The system control words of every block the record touches: per-reference hard r bits and the majority over
    references (weighted by `weights`, e.g. per-sideband reliability) of every row. `soft`: the transitions' soft
    values (host float64, from scd_transitions_dev) when the caller has them already (no read back here)."""
    if soft is None:
        r_hard, soft = scd_transitions(Y, shift, theta, flip, ref_sc)
    else:
        soft = np.asarray(soft, dtype=np.float64)
        r_hard = (soft < 0).astype(np.uint8)
    L, R = r_hard.shape
    w = np.ones(R) if weights is None else np.asarray(weights, dtype=np.float64)
    out = []
    first_row0 = align - BLKSZ * int(math.ceil(align / BLKSZ))       # <= 0
    for b0 in range(first_row0, L + 1, BLKSZ):
        rows, rr, maj = [], np.full((BLKSZ, R), 255, np.uint8), np.full(BLKSZ, -1, np.int64)
        for row in range(BLKSZ):
            s = b0 + row                                          # transition into symbol s is decision s - 1
            if 1 <= s <= L:
                rows.append(row)
                rr[row] = r_hard[s - 1]
                maj[row] = int(np.sum(w * soft[s - 1]) < 0)
        if not rows:
            continue
        if b0 >= 0 and 0 not in rows:
            maj[0] = 0
        complete = len(rows) == BLKSZ or (len(rows) == BLKSZ - 1 and 0 not in rows)
        def val(rws):
            if any(maj[r] < 0 for r in rws):
                return None
            v = 0
            for r_ in rws:
                v = (v << 1) | int(maj[r_])
            return v
        sync_ok = np.ones(R, bool)
        par_ok = np.ones(R, bool)
        for j in range(R):
            kt = known_transitions(int(ref_rsid[j]))
            for row, bit in kt.items():
                if rr[row, j] != 255 and int(rr[row, j]) != bit:
                    sync_ok[j] = False
            for grp in PARITY_GROUPS:
                if all(rr[g, j] != 255 for g in grp):
                    if int(np.bitwise_xor.reduce(rr[list(grp), j])) != 0:
                        par_ok[j] = False
        out.append(ScdWord(b0, np.array(rows), maj, rr, complete, val(ROW_BC), val(ROW_PSMI),
                           None if maj[ROW_SCI] < 0 else int(maj[ROW_SCI]), par_ok & sync_ok, sync_ok))
    return out


# ------------------------------------------------------------------------------------------ channel estimate, soft bits
@dataclass
class PmBlock:
    block_start: int                # symbol index of row 0
    bc: int
    soft: np.ndarray                # (32, 720) soft bits of the PM interleaver block (+ = 1), host float32
    mer_db: np.ndarray              # (2,) data-subcarrier MER per sideband (std lower, upper)
    snr_db: np.ndarray              # (2,) reference-subcarrier SNR per sideband
    ref_power: np.ndarray           # (2,) mean |H|^2 per sideband (signal power per subcarrier bin)
    noise_var: np.ndarray           # (2,) per-bin noise variance per sideband


def ref_symbols_abs(word_r: np.ndarray, ref_rsid=MP1_REF_RSID) -> np.ndarray:
    """Absolute reference bits R (32, R) of one block from its majority r bits (RSID rows and their parity set per
    reference; rows 0 / sync forced to the standard's values)."""
    R = len(ref_rsid)
    out = np.zeros((BLKSZ, R), dtype=np.uint8)
    for j in range(R):
        r = np.where(word_r < 0, 0, word_r).astype(np.uint8).copy()
        for row, bit in known_transitions(int(ref_rsid[j])).items():
            r[row] = bit
        r[8] = r[7]
        r[13] = r[10] ^ r[11] ^ r[12]
        r[20] = int(np.bitwise_xor.reduce(r[15:20]))
        r[31] = int(np.bitwise_xor.reduce(r[23:31]))
        out[:, j] = differential(r)
    return out


def pm_soft_bits(Y, shift: int, block_start: int, R_abs: np.ndarray, bc: int, ref_sc=MP1_REF_SC) -> PmBlock:
    """One complete L1 block (symbols block_start .. +31 of Y, n_sym x 2048): data-aided channel estimate on the
    references (common phase per symbol, then the per-reference average over the block), linear interpolation
    across each partition, matched-filter soft bits of the 20 PM partitions scaled by 2 / noise variance."""
    xp = xp_of(Y)
    # an integer shift c rotates every subcarrier by 2 pi c 112 / 2048 per symbol (the symbol is 2160 samples, the FFT
    # 2048): remove it so the per-block channel average is coherent
    rot = np.exp(-2j * np.pi * int(shift) * NCP / NFFT * (block_start + np.arange(BLKSZ))).astype(np.complex64)
    Yb = Y[block_start: block_start + BLKSZ] * xp.asarray(rot)[:, None]           # (32, 2048)
    Xr =xp.asarray(((2.0 * R_abs.astype(np.float32) - 1.0) * (1 + 1j)).astype(np.complex64))   # (32, R)
    Yr = Yb[:, xp.asarray(bins(ref_sc, shift))]
    Hs = Yr * xp.conj(Xr) * 0.5                                                    # per-symbol LS estimate
    slope = xp.angle((Hs[1:] * xp.conj(Hs[:-1])).sum())                            # residual CFO: a common phase ramp
    sidx = xp.arange(BLKSZ, dtype=xp.float32)
    ramp = xp.exp(1j * slope * sidx).astype(xp.complex64)
    H0 = (Hs * xp.conj(ramp)[:, None]).mean(axis=0)
    c = (Hs * xp.conj(ramp)[:, None] * xp.conj(H0)[None, :]).sum(axis=1)          # what is left per symbol (phase noise)
    k = xp.asarray(np.ones(CP_SMOOTH, dtype=np.float32))
    cs = xp.convolve(xp.real(c), k, mode="same") + 1j * xp.convolve(xp.imag(c), k, mode="same")
    cp = ramp * xp.exp(1j * xp.angle(cs)).astype(xp.complex64)
    Hm = (Hs * xp.conj(cp)[:, None]).mean(axis=0)                                  # (R,)
    resid = Yr - (Hm[None, :] * cp[:, None]) * Xr
    side = MP1_REF_SIDE
    nv = np.zeros(2)
    rp = np.zeros(2)
    for s_ in (0, 1):
        m = xp.asarray(side == s_)
        nv[s_] = float(to_host((xp.abs(resid[:, m]) ** 2).mean())) * BLKSZ / max(BLKSZ - 1, 1)
        rp[s_] = float(to_host((xp.abs(Hm[m]) ** 2).mean()))
    # interpolate: partition p lies between two references (lower: cols p, p+1; upper: refs 356+19q, 375+19q)
    ref_by_sc = {int(k): j for j, k in enumerate(ref_sc)}
    lo_idx, hi_idx, wt = [], [], []
    for p in range(20):
        a0 = pm_partition_start(p) - 1
        a1 = a0 + PARTITION
        lo_idx.append(ref_by_sc[a0])
        hi_idx.append(ref_by_sc[a1])
        wt.append((np.arange(1, 19) / PARTITION).astype(np.float32))
    wt = xp.asarray(np.stack(wt))                                                  # (20, 18)
    Hd = Hm[xp.asarray(np.array(lo_idx))][:, None] * (1 - wt) + Hm[xp.asarray(np.array(hi_idx))][:, None] * wt   # (20, 18)
    Yd = Yb[:, xp.asarray(bins(PM_DATA_SC.reshape(-1), shift))].reshape(BLKSZ, 20, 18) * xp.conj(cp)[:, None, None]
    nvp = xp.asarray(np.where(np.arange(20) < 10, nv[0], nv[1]).astype(np.float32))
    M = Yd * xp.conj(Hd)[None] * (2.0 / xp.maximum(nvp, 1e-30))[None, :, None]
    soft = xp.stack([xp.real(M), xp.imag(M)], axis=-1).reshape(BLKSZ, 720).astype(xp.float32)
    Z = Yd / xp.where(xp.abs(Hd) > 0, Hd, 1)[None]
    dec = xp.sign(xp.real(Z)) + 1j * xp.sign(xp.imag(Z))
    err = xp.abs(Z - dec) ** 2
    mer = np.array([10 * math.log10(2.0 / max(float(to_host(err[:, :10].mean())), 1e-12)),
                    10 * math.log10(2.0 / max(float(to_host(err[:, 10:].mean())), 1e-12))])
    snr = np.array([10 * math.log10(max(rp[i] * 2.0 / max(nv[i], 1e-30), 1e-12)) for i in (0, 1)])
    return PmBlock(int(block_start), int(bc), to_host(soft), mer, snr, rp, nv)


@lru_cache(maxsize=4)
def _interp_tables(ref_sc: tuple):
    """(lo (20,), hi (20,), wt (20, 18) float32): the references bracketing each PM partition and the interpolation
    weights of its 18 data subcarriers (pm_soft_bits' table)."""
    ref_by_sc = {int(k): j for j, k in enumerate(ref_sc)}
    lo, hi = [], []
    for p in range(20):
        a0 = pm_partition_start(p) - 1
        lo.append(ref_by_sc[a0])
        hi.append(ref_by_sc[a0 + PARTITION])
    wt = np.stack([(np.arange(1, 19) / PARTITION).astype(np.float32) for _ in range(20)])
    return np.array(lo), np.array(hi), wt


def pm_soft_bits_blocks(Y, shift, starts, R_abs, ref_sc=MP1_REF_SC, rows=None):
    """pm_soft_bits of many complete L1 blocks at once (phase 8F3: the demodulator's device path; the per-block loop made
    6 scalar reads and one 92 kB copy per block). Y (n_sym, 2048), or (B, n_sym, 2048) with `rows` (nb,) the grid of
    each block, on the backend; shift an integer or (nb,) per block; starts (nb,) host block starts; R_abs (nb, 32, R)
    host reference bits. Returns (soft (nb, 32, 720) float32 on the backend, stats (nb, 8) host float64: MER lower /
    upper, reference SNR lower / upper, reference power lower / upper, noise variance lower / upper), each block
    computed with pm_soft_bits' formulas (one upload of the block tables, one transfer of the statistics)."""
    xp = xp_of(Y)
    starts = np.asarray(starts, dtype=np.int64)
    nb = int(starts.size)
    if nb == 0:
        return xp.zeros((0, BLKSZ, 720), dtype=xp.float32), np.zeros((0, 8))
    sh = np.broadcast_to(np.asarray(shift, dtype=np.int64).reshape(-1), (nb,))
    rw = np.zeros(nb, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    sidx_h = starts[:, None] + np.arange(BLKSZ)[None, :]                                      # (nb, 32) symbols
    rot = np.exp(-2j * np.pi * sh[:, None] * NCP / NFFT * sidx_h).astype(np.complex64)
    Xr_h = ((2.0 * np.asarray(R_abs).astype(np.float32) - 1.0) * (1 + 1j)).astype(np.complex64)   # (nb, 32, R)
    R = Xr_h.shape[-1]
    rb_h = (np.asarray(ref_sc, dtype=np.int64)[None, :] + sh[:, None]) % NFFT                 # (nb, R)
    db_h = (PM_DATA_SC.reshape(-1)[None, :] + sh[:, None]) % NFFT                             # (nb, 360)
    up_f = xp.asarray(np.concatenate([rot.view(np.float32).reshape(nb, -1), Xr_h.view(np.float32).reshape(nb, -1)], axis=1))
    up_i = xp.asarray(np.concatenate([sidx_h, rb_h, db_h, rw[:, None]], axis=1))
    rot_d = up_f[:, : 2 * BLKSZ].copy().view(xp.complex64)                                   # (nb, 32)
    Xr = up_f[:, 2 * BLKSZ:].copy().view(xp.complex64).reshape(nb, BLKSZ, R)
    sym, rb, dbn = up_i[:, :BLKSZ], up_i[:, BLKSZ: BLKSZ + R], up_i[:, BLKSZ + R: BLKSZ + R + 360]
    Yb = (Y[sym] if Y.ndim == 2 else Y[up_i[:, -1:], sym]) * rot_d[:, :, None]             # (nb, 32, 2048)
    bi = xp.arange(nb)[:, None, None]
    si = xp.arange(BLKSZ)[None, :, None]
    Yr = Yb[bi, si, rb[:, None, :]]                                                         # (nb, 32, R)
    Hs = Yr * xp.conj(Xr) * 0.5
    slope = xp.angle((Hs[:, 1:] * xp.conj(Hs[:, :-1])).sum(axis=(1, 2)))                   # (nb,)
    sidx = xp.arange(BLKSZ, dtype=xp.float32)
    ramp = xp.exp(1j * slope[:, None] * sidx[None, :]).astype(xp.complex64)                # (nb, 32)
    H0 = (Hs * xp.conj(ramp)[:, :, None]).mean(axis=1)
    c = (Hs * xp.conj(ramp)[:, :, None] * xp.conj(H0)[:, None, :]).sum(axis=2)             # (nb, 32)

    def box3(v):                      # convolve(., ones(3), "same") along the symbols of each block
        z = xp.zeros((nb, 1), dtype=v.dtype)
        return xp.concatenate([z, v[:, :-1]], axis=1) + v + xp.concatenate([v[:, 1:], z], axis=1)
    cs = box3(xp.real(c)) + 1j * box3(xp.imag(c))
    cp = ramp * xp.exp(1j * xp.angle(cs)).astype(xp.complex64)
    Hm = (Hs * xp.conj(cp)[:, :, None]).mean(axis=1)                                       # (nb, R)
    resid = Yr - (Hm[:, None, :] * cp[:, :, None]) * Xr
    side = xp.asarray(MP1_REF_SIDE == 0)
    r2 = xp.abs(resid) ** 2
    h2 = xp.abs(Hm) ** 2
    nv = xp.stack([r2[:, :, side].mean(axis=(1, 2)), r2[:, :, ~side].mean(axis=(1, 2))], axis=1).astype(xp.float64)
    nv = nv * BLKSZ / max(BLKSZ - 1, 1)
    rp = xp.stack([h2[:, side].mean(axis=1), h2[:, ~side].mean(axis=1)], axis=1).astype(xp.float64)
    lo, hi, wt_h = _interp_tables(tuple(int(v) for v in ref_sc))
    wt = xp.asarray(wt_h)
    Hd = Hm[:, xp.asarray(lo)][:, :, None] * (1 - wt) + Hm[:, xp.asarray(hi)][:, :, None] * wt      # (nb, 20, 18)
    Yd = Yb[bi, si, dbn[:, None, :]].reshape(nb, BLKSZ, 20, 18) * xp.conj(cp)[:, :, None, None]
    nvp = xp.where(xp.arange(20)[None, :] < 10, nv[:, :1], nv[:, 1:]).astype(xp.float32)  # (nb, 20)
    M = Yd * xp.conj(Hd)[:, None] * (2.0 / xp.maximum(nvp, 1e-30))[:, None, :, None]
    soft = xp.stack([xp.real(M), xp.imag(M)], axis=-1).reshape(nb, BLKSZ, 720).astype(xp.float32)
    Z = Yd / xp.where(xp.abs(Hd) > 0, Hd, 1)[:, None]
    dec = xp.sign(xp.real(Z)) + 1j * xp.sign(xp.imag(Z))
    err = xp.abs(Z - dec) ** 2
    e2 = xp.stack([err[:, :, :10].mean(axis=(1, 2, 3)), err[:, :, 10:].mean(axis=(1, 2, 3))], axis=1).astype(xp.float64)
    st = to_host(xp.concatenate([e2, rp, nv], axis=1))                                     # (nb, 6)
    out = np.zeros((nb, 8))
    for i in range(nb):
        out[i, 0:2] = [10 * math.log10(2.0 / max(float(st[i, j]), 1e-12)) for j in (0, 1)]
        out[i, 2:4] = [10 * math.log10(max(float(st[i, 2 + j]) * 2.0 / max(float(st[i, 4 + j]), 1e-30), 1e-12)) for j in (0, 1)]
        out[i, 4:8] = st[i, 2:6]
    return soft, out
