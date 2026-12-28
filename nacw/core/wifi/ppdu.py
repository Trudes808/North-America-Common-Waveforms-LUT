"""The shared OFDM PPDU front end of every Wi-Fi generation: find each PPDU on a 20 MHz channel, synchronise it,
decode L-SIG and the signalling field that names its format, and classify it. Batched over all the PPDUs of all
the rows handed in, on NumPy or CuPy.

    fe = front_end(iq, fs)          # iq (N,) or (E, N) complex at any rate >= 20 MSps around a 20 MHz channel
    fe.n                            # PPDUs found (host int)
    fe.fmt                          # (n,) int8 format codes (nacw.core.wifi.detect.FORMAT_NAMES)
    fe.lsig["rate_mbps"], fe.ht["crc_ok"], fe.he["crc4_ok"], fe.service_ok ...

Steps (all PPDUs of the batch at once; the only host transfers are the sizes of the ragged results):
  1. Rate: Fourier / polyphase resampling to exactly 20 MSps when the band was cut at another rate.
  2. L-STF: lag-16 autocorrelation over the whole row (Schmidl-Cox, window 48), normalised to the correlation
     coefficient M = |P|^2 / (R0 R16), smoothed over 16 samples; every run of M >= 0.45 lasting >= 40 samples is
     a candidate. Coarse CFO = angle(sum P over the run) fs / (2 pi 16) (unambiguous to +-625 kHz).
  3. L-LTF: on a window of every candidate, coarse CFO removed, normalised correlation with the 160-sample L-LTF
     (GI2 + two long symbols) over +-64 samples (`ofdm_rx.fine_sync`) for the timing; fine CFO from the lag-64
     repetition. The time-domain correlation is NOT an acceptance test: multi-antenna transmitters send the legacy
     fields with cyclic shifts (several 100 ns), which split its peak (0.58-0.70 on real 33 dB PPDUs). The tests are
     channel-blind instead: the two long symbols repeat (lag-64 correlation >= LAG64_MIN) and the channel they give
     is compact in time (>= COMPACT_MIN of its impulse-response energy within one guard interval of 16 taps).
  4. Channel from the two long symbols (52 tones; flat extension to +-27, +-28 for the 56-tone fields), noise
     variance from their difference, then L-SIG and the next five 4 us symbols: equalised, common phase from the
     pilots (+-7, +-21, polarity p_0 for L-SIG, p_n for the n-th symbol after it).
  5. L-SIG: BPSK, deinterleave, Viterbi with a free end (the six tail bits stay a check) -> RATE, LENGTH, parity.
  6. Format statistics: RL-SIG = correlation of the symbol after L-SIG with L-SIG; QBPSK metrics of symbols 1-3.
  7. Every signalling field is decoded for every PPDU (cheaper than branching): HT-SIG (QBPSK, QBPSK), VHT-SIG-A
     (BPSK, QBPSK) with their CRC-8, HE-SIG-A / U-SIG (two BPSK symbols on 52 tones, HT 20 MHz interleaver) with
     the CRC-4 (see `sig_crc4`), and for non-HT PPDUs the SERVICE field of the first two DATA symbols (after the
     descrambler the nine reserved bits are zero).
  8. Format: `detect.detect_format` on those statistics; the HT-SIG CRC settles QBPSK-then-BPSK.
  9. PPDUs: a candidate is kept when both L-LTF tests pass and its L-SIG passes (parity, RATE, reserved, tail);
     candidates inside an earlier kept PPDU (from its L-SIG duration) are dropped.

Sources: L-STF / L-LTF / pilots / scrambler (nacw.core.seq.wifi), interleavers and the SIG coding chains
(nacw.core.fec.convcode), field layouts and CRC-8 (nacw.core.wifi.sig), format rules (detect). The pilot polarity
of the symbols after L-SIG continues p_1, p_2, ... in every format (IEEE 802.11-2020 19.3.9.4.3 HT-SIG,
21.3.8.3.3 VHT-SIG-A, 27.3.11 HE); the data tones of HE-SIG-A and U-SIG are the 52 of the HT 20 MHz plan, with the
HT 20 MHz BCC interleaver (N_COL 13, N_ROW 4) per symbol, jointly encoded over two symbols (802.11ax 27.3.11.7,
802.11be 36.3.12.7). Checked on air: see tests/test_wifi_ppdu.py and the phase report.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import ofdm_rx as orx
from ..dsp import qam
from ..dsp._util import flat
from ..dsp.filters import moving_sum
from ..dsp.resample import resample_to
from ..fec import convcode as cc
from ..fec.gf2 import _on_xp
from ..fec.viterbi_batch import viterbi_batch
from ..seq import wifi as wseq
from . import detect, lsig, sig

FS = 20e6
NFFT, CP = 64, 16
STF_LAG, STF_WIN, STF_SMOOTH = 16, 48, 16
STF_THRESHOLD = 0.45            # smoothed correlation coefficient |rho|^2 of the lag-16 repetition
STF_MIN_RUN = 40                # samples (the plateau of a clean L-STF lasts ~96)
LTF_HALF_WIDTH = 64
LAG64_MIN = 0.7                 # normalised correlation of the two long symbols (white noise: P(>= 0.7) = 0.51^63)
COMPACT_MIN = 0.7               # L-LTF channel energy inside the best 16-tap cyclic window of its impulse response
COMPACT_TAPS = 16               # (one guard interval: multipath and the cyclic shifts of multi-antenna transmitters)
PRE = 80                        # samples kept before the candidate's plateau start
N_POST = 5                      # symbols decoded after L-SIG (RL-SIG / SIG fields / first DATA symbols)
BACKOFF = 4
SIG_SLOPE = False               # per-symbol phase slope from 4 pilots: too noisy for the SIG symbols at < 12 dB
SEG = PRE + 160 + LTF_HALF_WIDTH + 160 + 80 * (1 + N_POST) + 64

USED52 = np.asarray(wseq.USED_BINS)                                   # -26..26 without DC
USED56 = np.array([k for k in range(-28, 29) if k != 0], dtype=np.int64)
PILOT_BINS = np.asarray(wseq.PILOT_BINS)
DATA48 = np.asarray(wseq.DATA_BINS)
DATA52 = np.array([k for k in range(-28, 29) if k not in (0, -21, -7, 7, 21)], dtype=np.int64)
_C56 = {int(k): i for i, k in enumerate(USED56)}
COL_PILOT = np.array([_C56[int(k)] for k in PILOT_BINS])
COL_D48 = np.array([_C56[int(k)] for k in DATA48])
COL_D52 = np.array([_C56[int(k)] for k in DATA52])
for _a in (USED52, USED56, PILOT_BINS, DATA48, DATA52, COL_PILOT, COL_D48, COL_D52):
    _a.setflags(write=False)

CRC4_MSG_BITS = 42              # HE-SIG-A A1 B0-B25 + A2 B0-B15, U-SIG-1 B0-B25 + U-SIG-2 B0-B15


# ============================================================================================ CRC-4 of HE-SIG-A / U-SIG
def sig_crc4(bits42):
    """CRC-4 of HE-SIG-A and U-SIG: the four most significant bits c7..c4 of the HT-SIG CRC-8 (x^8 + x^2 + x + 1,
    preset ones, ones-complemented) computed over the 42 bits A1 B0-B25 + A2 B0-B15, sent c7 first
    (IEEE 802.11ax-2021 27.3.11.7.3 refers to 19.3.9.4.4 and keeps c7..c4; 802.11be 36.3.12.7.3 the same for U-SIG).
    (..., 42) -> (..., 4) uint8 in transmission order. The definition is checked on air (see the module docstring
    of the HE verifier): every HE PPDU of the captures whose tail is clean carries this CRC."""
    return sig.crc8_sig(bits42)[..., :4]


def sig_crc4_ok(bits52):
    """True where the 4 received CRC bits (B16-B19 of the second symbol) equal sig_crc4 of B0..B41."""
    xp = xp_of(bits52)
    calc = sig_crc4(bits52[..., :CRC4_MSG_BITS])
    return xp.all(calc == bits52[..., sig.CRC4_SLICE], axis=-1)


# ============================================================================================ helpers
def channel_compactness(H52, taps: int = COMPACT_TAPS):
    """Fraction of the energy of the 64-tap impulse response of a 52-tone channel estimate (C, 52) that falls in
    its best cyclic window of `taps` taps: about 1 for a Wi-Fi L-LTF through any indoor channel, about taps / 64
    for a signal that is not the L-LTF (its "channel" is white across the tones)."""
    xp = xp_of(H52)
    C = H52.shape[0]
    Hf = xp.zeros((C, NFFT), dtype=xp.complex64)
    Hf[:, xp.asarray(USED52 % NFFT)] = H52
    from ..dsp._util import fft_of
    h = fft_of(Hf).ifft(Hf, axis=1)
    e = (h.real ** 2 + h.imag ** 2).astype(xp.float32)
    ec = xp.concatenate([xp.zeros((C, 1), dtype=xp.float32), xp.cumsum(xp.concatenate([e, e[:, :taps]], axis=1), axis=1)],
                        axis=1)
    win = ec[:, taps: taps + NFFT] - ec[:, :NFFT]
    tot = e.sum(axis=1)
    return xp.where(tot > 0, win.max(axis=1) / xp.where(tot > 0, tot, 1), 0).astype(xp.float32)


def _gather_rows(x2, rows, starts, length: int):
    """x2 (E, N); per candidate (row, start): (C, length) complex64, zero outside the row; and the in-row mask."""
    xp = xp_of(x2)
    E, N = x2.shape
    idx = starts[:, None] + xp.arange(length, dtype=xp.int64)[None, :]
    ok = (idx >= 0) & (idx < N)
    v = x2[rows[:, None], xp.clip(idx, 0, max(N - 1, 0))]
    return xp.where(ok, v, 0).astype(xp.complex64), ok


def to_20msps(x, fs: float):
    """(x at exactly 20 MSps, scale) by Fourier resampling of every row (polyphase for very long rows)."""
    if abs(fs - FS) < 1e-6 * FS:
        return x
    N = x.shape[-1]
    n_out = int(round(N * FS / fs))
    if N > (1 << 23):
        y, _ = resample_to(x, fs, FS, method="poly")
        return y
    y, _ = resample_to(x, fs, FS, method="fft", n_out=n_out)
    return y


def _qbpsk_weighted(y, w):
    """QBPSK metric (sum w Q^2 - sum w I^2) / (sum w Q^2 + sum w I^2) with per-tone weights (the tone SNR)."""
    xp = xp_of(y)
    i2 = (w * y.real.astype(xp.float32) ** 2).sum(axis=-1)
    q2 = (w * y.imag.astype(xp.float32) ** 2).sum(axis=-1)
    den = i2 + q2
    return xp.where(den > 0, (q2 - i2) / xp.where(den > 0, den, 1), 0).astype(xp.float32)


def _pilots(n_sym: int, first: int, xp):
    return wseq.pilots(n_sym, first=first, xp=xp)


def count_rows(rows, E: int):
    """(E,) int64: how many entries of `rows` (row indices 0..E-1) fall in each row. NumPy: np.bincount. CuPy: an integer
    add.at (a scatter-add), because cupy.bincount reads the largest index back to size its output (two synchronising
    reads per call, measured with CUPTI); integer atomics give the same counts in any order."""
    xp = xp_of(rows)
    if xp is np:
        return np.bincount(rows, minlength=E)
    out = xp.zeros(E, dtype=xp.int64)
    if int(rows.shape[0]):
        xp.add.at(out, rows.astype(xp.int64), 1)                  # (cupyx.scatter_add is deprecated in CuPy 14)
    return out


# ============================================================================================ 2. L-STF candidates
def stf_candidates(x2, block: int = 1 << 20, per_row: bool = False):
    """Plateaus of the lag-16 repetition in every row of x2 (E, N) at 20 MSps that are followed by a lag-64
    repetition where the L-LTF should be. Returns (row, start, cfo_hz, plateau metric, lag-64 metric, number of
    plateaus examined) with (C,) arrays (start = first sample of the plateau); with `per_row` also the plateaus
    examined in each row ((E,) int64 on the rows' backend, phase 8F4: the C of a row's bound is that row's own). Rows
    are processed in blocks of `block` samples (overlapping by 1024) so the cumulative sums stay short.

    The lag-64 pre-test (max over the expected L-LTF positions of the correlation coefficient |rho|^2 of two
    64-sample blocks 64 apart, >= LAG64_MIN^2) is the same statistic the front end applies later at the exact
    timing; here it removes the narrowband emitters (Bluetooth, GFSK sensors) whose slowly varying phase
    repeats at lag 16 but not over 3.2 us, before any per-candidate work."""
    xp = xp_of(x2)
    E, N = x2.shape
    L, W, S = STF_LAG, STF_WIN, STF_SMOOTH
    ov = 1024
    block = int(min(block, max(N - ov, 1)))                            # a short row is one block of its own length
    nb = max(1, int(math.ceil(max(N - ov, 1) / block)))
    starts = np.arange(nb, dtype=np.int64) * block
    Lb = block + ov
    rows_b = xp.repeat(xp.arange(E, dtype=xp.int64), nb)
    st_b = xp.tile(xp.asarray(starts), E)
    if xp is not np:
        return _stf_candidates_device(x2, rows_b, st_b, Lb, block, per_row, E)
    blk, okb = _gather_rows(x2, rows_b, st_b, Lb)
    pw = (blk.real ** 2 + blk.imag ** 2).astype(xp.float32)
    P = moving_sum(blk[:, L:] * xp.conj(blk[:, :-L]), W)
    R0 = moving_sum(pw[:, :-L], W)
    R1 = moving_sum(pw[:, L:], W)
    den = R0 * R1
    m = xp.where(den > 0, (P.real ** 2 + P.imag ** 2) / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    del R0, R1, den
    ms = moving_sum(m, S).astype(xp.float32) / S                       # (Bb, D)
    # lag-64 repetition over 64 samples (the two long symbols)
    P64 = moving_sum(blk[:, 64:] * xp.conj(blk[:, :-64]), 64)
    E0 = moving_sum(pw[:, :-64], 64)
    E1 = moving_sum(pw[:, 64:], 64)
    d64 = E0 * E1
    m64 = xp.where(d64 > 0, (P64.real ** 2 + P64.imag ** 2) / xp.where(d64 > 0, d64, 1), 0).astype(xp.float32)
    del P64, E0, E1, d64
    mask = ms >= STF_THRESHOLD
    from ..dsp.segments import runs
    r = runs(mask)
    keep = (r.end - r.start >= STF_MIN_RUN) & (r.start < block)        # owned by this block (not the overlap)
    keep &= (r.start > 0) | (st_b[r.row] == 0)
    kk = xp.nonzero(keep)[0]
    n_plateaus = int(kk.shape[0])
    rr, s0, s1 = r.row[kk], r.start[kk], r.end[kk]
    plateaus_rows = count_rows(rows_b[rr], E) if per_row else None
    # L-LTF long symbols start ~ plateau start + 192 (+-64 for the plateau's own uncertainty)
    offs = xp.arange(96, 290, 2, dtype=xp.int64)
    pos = xp.clip(s0[:, None] + offs[None, :], 0, m64.shape[1] - 1)
    m64max = m64[rr[:, None], pos].max(axis=1)
    k2 = xp.nonzero(m64max >= np.float32(LAG64_MIN ** 2))[0]
    rr, s0, s1, m64max = rr[k2], s0[k2], s1[k2], m64max[k2]
    # CFO from the sum of P over the plateau (cumulative sums, complex128)
    Pc = xp.concatenate([xp.zeros((P.shape[0], 1), dtype=xp.complex128), xp.cumsum(P, axis=1)], axis=1)
    psum = Pc[rr, xp.minimum(s1, P.shape[1])] - Pc[rr, s0]
    cfo = xp.angle(psum).astype(xp.float64) * (FS / (2 * np.pi * L))
    Mc = xp.concatenate([xp.zeros((ms.shape[0], 1), dtype=xp.float64), xp.cumsum(ms, axis=1, dtype=xp.float64)], axis=1)
    mavg = ((Mc[rr, s1] - Mc[rr, s0]) / xp.maximum(s1 - s0, 1)).astype(xp.float32)
    if per_row:
        return rows_b[rr], st_b[rr] + s0, cfo, mavg, m64max, n_plateaus, plateaus_rows
    return rows_b[rr], st_b[rr] + s0, cfo, mavg, m64max, n_plateaus


def _stf_candidates_device(x2, rows_b, st_b, Lb: int, block: int, per_row: bool, E: int):
    """stf_candidates on CuPy (_stf_gpu): the same rule; the lag-64 statistic and the plateau's phase only where a plateau asks for them."""
    import cupy as xp
    from ..dsp.seg_gpu import segment_sums_of
    from ..dsp.segments import runs
    from ._stf_gpu import lag64_near, lag_statistic, plateau_sum
    L, W, S = STF_LAG, STF_WIN, STF_SMOOTH
    x2 = xp.ascontiguousarray(x2)
    D = Lb - L - W + 1
    _, ms = lag_statistic(x2, rows_b, st_b, D, L, W, S)
    r = runs(ms >= STF_THRESHOLD)
    keep = (r.end - r.start >= STF_MIN_RUN) & (r.start < block) & ((r.start > 0) | (st_b[r.row] == 0))
    kk = xp.nonzero(keep)[0]
    n_plateaus = int(kk.shape[0])
    rr, s0, s1 = r.row[kk], r.start[kk], r.end[kk]
    plateaus_rows = count_rows(rows_b[rr], E) if per_row else None
    m64max = lag64_near(x2, rows_b[rr], st_b[rr], s0, Lb - 2 * 64 + 1, range(96, 290, 2))
    k2 = xp.nonzero(m64max >= np.float32(LAG64_MIN ** 2))[0]
    rr, s0, s1, m64max = rr[k2], s0[k2], s1[k2], m64max[k2]
    cfo = xp.angle(plateau_sum(x2, rows_b[rr], st_b[rr], s0, s1, D, L, W)).astype(xp.float64) * (FS / (2 * np.pi * L))
    total, = segment_sums_of("", ("(double)m[i]",), {"m": ms}, rr * ms.shape[1] + s0, s1 - s0)
    mavg = (total / xp.maximum(s1 - s0, 1)).astype(xp.float32)
    out = (rows_b[rr], st_b[rr] + s0, cfo, mavg, m64max, n_plateaus)
    return (*out, plateaus_rows) if per_row else out


# ============================================================================================ the PPDU record
@dataclass
class Ppdus:
    """The PPDUs of a batch of rows (all arrays (n,) or (n, k) in the namespace of the input)."""

    xp: object
    x20: object                       # (E, N20) the rows at 20 MSps (stage 3 cuts the DATA symbols from them)
    n_rows: int
    n_samples: int                    # N20
    n: int                            # PPDUs kept
    n_candidates: int                 # L-STF plateaus examined (the C of the false-alarm bounds)
    n_positions: int                  # timing hypotheses of the L-LTF search (candidates x window)
    row: object = None
    stf_start: object = None          # sample of the L-STF start (= ltf_start - 160)
    ltf_start: object = None          # first sample of the L-LTF (GI2)
    cfo_hz: object = None
    ltf_corr: object = None           # normalised |correlation| with the L-LTF (timing; a measurement only)
    lag64_corr: object = None         # normalised correlation of the two long symbols
    compact: object = None            # fraction of the L-LTF channel energy within 16 taps
    snr_db: object = None             # from the long symbols: mean |H|^2 / noise variance
    H52: object = None                # (n, 52) channel on -26..26
    noise_var: object = None          # (n,) per tone
    lsig_bits: object = None          # (n, 24)
    lsig: dict = field(default_factory=dict)
    rlsig: object = None
    q: object = None                  # (n, 3) QBPSK metrics of symbols 1..3 after L-SIG
    fmt: object = None                # (n,) int8 detect codes
    ht_bits: object = None            # (n, 48) HT-SIG as decoded (meaningful where fmt is HT_MF)
    ht: dict = field(default_factory=dict)
    vht_bits: object = None
    vht: dict = field(default_factory=dict)
    he_bits: object = None            # (n, 52) HE-SIG-A / U-SIG as decoded from symbols 2-3
    he: dict = field(default_factory=dict)
    usig: dict = field(default_factory=dict)
    crc4_ok: object = None            # (n,) HE-SIG-A / U-SIG CRC-4
    service_ok: object = None         # (n,) non-HT: the 9 reserved SERVICE bits are 0 after descrambling
    service_seed: object = None       # (n,) scrambler state recovered from the first 7 SERVICE bits
    duration_us: object = None        # (n,) from L-SIG (non-HT exact; others the spoofed TXTIME bound)
    end: object = None                # (n,) last sample + 1 of the PPDU per L-SIG
    sym_eq: object = None             # (n, 1 + N_POST, 56) equalised L-SIG and following symbols (in-process)
    n_tested: int = 0                 # plateaus that passed the lag-64 pre-test and were synchronised
    n_phy: int = 0                    # of those, passing both L-LTF tests (their L-SIG was decoded)
    clock: float = 1.0                # the PHY's clock over the 20 MHz channel's (clause 17: 0.5 at 10 MHz, 0.25 at 5 MHz). Every field above is in units of the 20 MHz
                                      # clock: a time is samples / (FS clock), a frequency the field x clock, a rate the field x clock (ofdm_verify.front_ends sets it)
    # phase 8F4: the counts of every row ((E,) host int64; the scalars above are their sums), the PPDUs of each row
    # (contiguous: PPDUs are ordered by row, then time) and, on the device, every per-PPDU 1-D field on the host from the
    # front end's one final transfer (`host`, `hval`: no read per field)
    n_candidates_rows: object = None
    n_tested_rows: object = None
    n_phy_rows: object = None
    n_rows_ppdus: object = None
    _tab: dict = field(default_factory=dict, repr=False)

    def host(self, name: str):
        """A per-PPDU field on the host: the front end's packed copy on the device (one transfer for all), the array
        itself on NumPy."""
        if name in self._tab:
            return self._tab[name]
        v = getattr(self, name)
        return np.asarray(to_host(v)) if v is not None else None

    def hval(self, group: str, key: str):
        """A signalling field (group lsig / ht / vht / he / usig) on the host, as `host`."""
        k = f"{group}.{key}"
        if k in self._tab:
            return self._tab[k]
        return np.asarray(to_host(getattr(self, group)[key]))

    def count(self, code) -> int:
        """PPDUs of a format code (or a tuple of codes)."""
        if self.n == 0:
            return 0
        codes = (code,) if np.isscalar(code) else tuple(code)
        f = self.host("fmt")
        return int(np.isin(f, codes).sum())

    def split(self) -> list:
        """The front end of each row as a front end of its own (phase 8F4): row b's PPDUs (a contiguous slice), its x20
        row, its own counts; `row` 0. What front_end on that row alone returns (the computation is row-local: a row's
        candidates, synchronisation, SIG decodes and duplicate removal never see another row; see the module docstring
        of nacw.core.wifi.rows for the rounding of batched FFTs)."""
        if self.n_rows == 1:
            return [self]
        xp = self.xp
        cnt = np.asarray(self.n_rows_ppdus, dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)])
        out = []
        for b in range(self.n_rows):
            lo, hi = int(off[b]), int(off[b + 1])
            p = Ppdus(xp, self.x20[b: b + 1], 1, self.n_samples, hi - lo, int(self.n_candidates_rows[b]),
                      int(self.n_tested_rows[b]) * (2 * LTF_HALF_WIDTH + 1))
            p.clock = self.clock
            p.n_tested, p.n_phy = int(self.n_tested_rows[b]), int(self.n_phy_rows[b])
            p.n_candidates_rows = self.n_candidates_rows[b: b + 1]
            p.n_tested_rows, p.n_phy_rows = self.n_tested_rows[b: b + 1], self.n_phy_rows[b: b + 1]
            p.n_rows_ppdus = cnt[b: b + 1]
            if hi > lo:
                for f in _PER_PPDU:
                    v = getattr(self, f)
                    if v is not None:
                        setattr(p, f, v[lo:hi])
                p.row = xp.zeros(hi - lo, dtype=xp.int64)
                for g in _PER_PPDU_DICTS:
                    setattr(p, g, {k: v[lo:hi] for k, v in getattr(self, g).items()})
                p._tab = {k: v[lo:hi] for k, v in self._tab.items()}
                if "row" in p._tab:
                    p._tab["row"] = np.zeros(hi - lo, dtype=self._tab["row"].dtype)
            out.append(p)
        return out


# the per-PPDU fields of Ppdus (leading dimension n) and its per-PPDU dicts
_PER_PPDU = ("row", "stf_start", "ltf_start", "cfo_hz", "ltf_corr", "lag64_corr", "compact", "snr_db", "H52", "noise_var",
             "lsig_bits", "rlsig", "q", "fmt", "ht_bits", "vht_bits", "he_bits", "crc4_ok", "service_ok", "service_seed",
             "duration_us", "end", "sym_eq")
_PER_PPDU_DICTS = ("lsig", "ht", "vht", "he", "usig")


def _empty(xp, x20, E, N, n_cand, n_pos) -> Ppdus:
    return Ppdus(xp, x20, E, N, 0, n_cand, n_pos)


# ============================================================================================ SIG decoding
def _viterbi_free(llr_half, n_bits: int):
    bits, end_state, metric = viterbi_batch(llr_half, n_bits)
    return bits, end_state, metric


def decode_lsig(y0, nvar0):
    """y0 (C, 48) equalised L-SIG data tones (increasing frequency), nvar0 (C, 48) -> (bits (C, 24), parsed)."""
    llr = qam.demap_soft(y0, "bpsk", "ieee80211", noise_var=nvar0)
    bits, _, _ = _viterbi_free(cc.lsig_coded_llr(llr), 24)
    return bits, lsig.lsig_parse(bits)


def decode_sig2(y1, n1, y2, n2, first_qbpsk: bool):
    """HT-SIG (first_qbpsk=True: QBPSK, QBPSK) or VHT-SIG-A (BPSK, QBPSK) from two 48-tone symbols -> (C, 48)."""
    xp = xp_of(y1)
    l1 = qam.demap_qbpsk(y1, n1) if first_qbpsk else qam.demap_soft(y1, "bpsk", "ieee80211", noise_var=n1)
    l2 = qam.demap_qbpsk(y2, n2)
    bits, _, _ = _viterbi_free(cc.sig2_coded_llr(xp.concatenate([l1, l2], axis=-1)), 48)
    return bits


def decode_sig52(y2, n2, y3, n3):
    """HE-SIG-A / U-SIG from two BPSK symbols on the 52 HT data tones -> (C, 52) bits."""
    xp = xp_of(y2)
    l2 = cc.ht_deinterleave(qam.demap_soft(y2, "bpsk", "ieee80211", noise_var=n2), 1, 1)
    l3 = cc.ht_deinterleave(qam.demap_soft(y3, "bpsk", "ieee80211", noise_var=n3), 1, 1)
    bits, _, _ = _viterbi_free(xp.concatenate([l2, l3], axis=-1), 52)
    return bits


def _service_check(sym, nvar, rate_mbps, xp):
    """Non-HT SERVICE field from DATA symbols 1-2 (the L-SIG rate): (ok (C,) bool, seed (C,) int64). Decoded per
    rate group present (at most 8 small Viterbi calls)."""
    C = sym.shape[0]
    ok = xp.zeros(C, dtype=bool)
    seed = xp.full(C, -1, dtype=xp.int64)
    rates = np.unique(np.asarray(to_host(rate_mbps)))
    for r in rates:
        r = int(r)
        if r not in lsig.RATE_MODULATION:
            continue
        idx = xp.nonzero(rate_mbps == r)[0]
        if int(idx.shape[0]) == 0:
            continue
        nb, num, den = lsig.RATE_MODULATION[r]
        scheme = {1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam"}[nb]
        y = sym[idx][:, 1:3][:, :, COL_D48]                         # (k, 2, 48)
        nv = nvar[idx][:, 1:3][:, :, COL_D48]
        llr = qam.demap_soft(y, scheme, "ieee80211", noise_var=nv)   # (k, 2, 48 nb)
        llr = llr.reshape(llr.shape[0], -1)
        half = cc.wifi_coded_llr(llr, 48 * nb, nb, f"{num}/{den}")
        n_dbps = lsig.n_dbps_of(r)
        bits, _, _ = _viterbi_free(half, 2 * n_dbps)
        st = wseq.scrambler_state(bits[:, :7])
        T = _on_xp(_scr_table(), xp, ("wifi_scr_tab",))
        seq = T[st[:, None], xp.arange(9)[None, :]]
        desc = bits[:, 7:16] ^ seq
        ok[idx] = (desc.sum(axis=1) == 0) & (st != 0)
        seed[idx] = st
    return ok, seed


def _scr_table():
    from ..seq.wifi import _scrambler_table
    return _scrambler_table()


# ============================================================================================ the front end
def front_end(iq, fs: float, max_candidates: int | None = None) -> Ppdus:
    """Every PPDU of every row of `iq` ((N,) or (E, N), a 20 MHz channel centred at 0 Hz, at `fs` >= 20 MSps)."""
    xp = xp_of(iq)
    x = iq if iq.ndim > 1 else iq[None]
    x2, _ = flat(x.astype(xp.complex64, copy=False))
    x20 = to_20msps(x2, fs)
    E, N = x20.shape
    zE = xp.zeros(E, dtype=xp.int64)
    if N < SEG:
        return _finish(_empty(xp, x20, E, N, 0, 0), [zE, zE, zE, zE])
    rows, starts, cfo_c, _, _, n_plateaus, cand_rows = stf_candidates(x20, per_row=True)
    C = int(rows.shape[0])
    if max_candidates is not None and C > max_candidates:           # (a batch-wide cap: no caller sets it)
        rows, starts, cfo_c = rows[:max_candidates], starts[:max_candidates], cfo_c[:max_candidates]
        C = max_candidates
    if C == 0:
        return _finish(_empty(xp, x20, E, N, n_plateaus, 0), [cand_rows, zE, zE, zE])
    tested_rows = count_rows(rows, E)
    # 3. timing (L-LTF correlation), fine CFO, the two channel-blind L-LTF tests
    seg0 = starts - PRE
    seg, _ = _gather_rows(x20, rows, seg0, SEG)
    n_idx = xp.arange(SEG, dtype=xp.float64)[None, :]
    cyc = (-cfo_c[:, None] / FS) * n_idx
    cyc -= xp.floor(cyc)
    segc = (seg * xp.exp(2j * np.pi * cyc).astype(xp.complex64)).astype(xp.complex64)
    ft = orx.fine_sync(segc, wseq.lltf_time(xp=xp), center=xp.full(C, PRE + 160, dtype=xp.int64),
                       half_width=LTF_HALF_WIDTH)
    ltf = ft.start                                                     # seg index of the GI2 start
    fo, nc64 = orx.lag_cfo(segc, ltf + 32, 64, 64, FS)
    cfo = cfo_c + fo
    g_ltf, _ = orx.extract_symbols(seg, ltf, 2, NFFT, (32, 0), cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=USED52)
    known = wseq.lltf_freq(xp=xp)[xp.asarray(USED52 % NFFT)]
    H52, nv = orx.channel_from_training(g_ltf, known)
    nv = xp.maximum(nv, 1e-12)
    comp = channel_compactness(H52)
    phy = xp.nonzero((nc64 >= LAG64_MIN) & (comp >= COMPACT_MIN))[0]
    if int(phy.shape[0]) == 0:
        out = _empty(xp, x20, E, N, n_plateaus, C * (2 * LTF_HALF_WIDTH + 1))
        out.n_tested = C
        return _finish(out, [cand_rows, tested_rows, zE, zE])
    phy_rows = count_rows(rows[phy], E)
    seg, rows, seg0, ltf, cfo, H52, nv, comp, nc64 = (a[phy] for a in (seg, rows, seg0, ltf, cfo, H52, nv, comp, nc64))
    ltfm = ft.metric[phy]
    # 4. L-SIG and the following symbols, equalised and phase-tracked
    H56 = xp.concatenate([H52[:, :1], H52[:, :1], H52, H52[:, -1:], H52[:, -1:]], axis=1)
    g, _ = orx.extract_symbols(seg, ltf + 160, 1 + N_POST, NFFT, CP, cfo_hz=cfo, fs=FS, backoff=BACKOFF,
                               used_bins=USED56)
    xe, nvar = orx.equalize(g, H56, noise_var=nv)
    xe, _, _ = orx.track_common_phase(xe, COL_PILOT, _pilots(1 + N_POST, 0, xp), weights=xp.abs(H56) ** 2,
                                      grid_bins=USED56, slope=SIG_SLOPE)
    nvar = xp.ascontiguousarray(nvar)
    d48 = xp.asarray(COL_D48)
    # 5. L-SIG
    lbits, lp = decode_lsig(xe[:, 0][:, d48], nvar[:, 0][:, d48])
    dur = lsig.ppdu_duration_us(xp.where(lp["rate_valid"], lp["rate_mbps"], 6), lp["length"]).astype(xp.int64)
    abs_ltf = seg0 + ltf
    abs_stf = abs_ltf - 160
    end = abs_stf + dur * 20
    keep = lp["ok"]
    # duplicates: the same L-LTF found from two plateaus, or a plateau inside an earlier PPDU (HT-STF, data)
    key = rows * (N + 1) + abs_ltf
    order = xp.argsort(xp.where(keep, key, xp.iinfo(xp.int64).max), kind="stable")   # equal keys: the first plateau, on both backends
    kept_sorted = keep[order]
    k_rows, k_ltf, k_end = rows[order], abs_ltf[order], end[order]
    prev_row = xp.concatenate([xp.full(1, -1, dtype=xp.int64), k_rows[:-1]])
    prev_ltf = xp.concatenate([xp.full(1, -10 ** 12, dtype=xp.int64), k_ltf[:-1]])
    prev_end = xp.concatenate([xp.full(1, -10 ** 12, dtype=xp.int64), k_end[:-1]])
    prev_kept = xp.concatenate([xp.zeros(1, dtype=bool), kept_sorted[:-1]])
    same = prev_kept & (prev_row == k_rows) & ((k_ltf - prev_ltf < 160) | (k_ltf - 160 < prev_end - 40))
    sel = order[xp.nonzero(kept_sorted & ~same)[0]]
    n = int(sel.shape[0])
    out = Ppdus(xp, x20, E, N, n, n_plateaus, C * (2 * LTF_HALF_WIDTH + 1))
    out.n_tested = C
    out.n_phy = int(phy.shape[0])
    if n == 0:
        return _finish(out, [cand_rows, tested_rows, phy_rows, zE])
    take = lambda a: a[sel]  # noqa: E731
    xe, nvar = take(xe), take(nvar)
    lp = {k: v[sel] for k, v in lp.items()}
    y = xe[:, :, d48]                                                  # (n, 6, 48)
    nvy = nvar[:, :, d48]
    d52 = xp.asarray(COL_D52)
    # 6. statistics, weighted by the tone SNR (|H|^2): a zero-forced tone in a fade would otherwise dominate
    wt = 1.0 / xp.maximum(nvy[:, 0], 1e-12)                            # (n, 48) = |H|^2 / noise variance
    r0, r1 = y[:, 0].real, y[:, 1].real
    den = xp.sqrt((wt * r0 * r0).sum(axis=1) * (wt * r1 * r1).sum(axis=1))
    rl = xp.where(den > 0, (wt * r0 * r1).sum(axis=1) / xp.where(den > 0, den, 1), 0).astype(xp.float32)
    q = xp.stack([_qbpsk_weighted(y[:, i], wt) for i in (1, 2, 3)], axis=1)
    # 7. signalling fields (every PPDU: branch-free)
    ht_bits = decode_sig2(y[:, 1], nvy[:, 1], y[:, 2], nvy[:, 2], True)
    vht_bits = decode_sig2(y[:, 1], nvy[:, 1], y[:, 2], nvy[:, 2], False)
    he_bits = decode_sig52(xe[:, 2][:, d52], nvar[:, 2][:, d52], xe[:, 3][:, d52], nvar[:, 3][:, d52])
    ht = sig.htsig_parse(ht_bits)
    vht = sig.vhtsiga_parse(vht_bits)
    he = sig.hesiga_su_parse(he_bits)
    he_mu = sig.hesiga_mu_parse(he_bits)
    us = sig.usig_parse(he_bits)
    crc4 = sig_crc4_ok(he_bits)
    # 8. format
    b0 = xp.where(crc4 & he["tail_ok"], he["format"], -1)
    ver = xp.where(crc4 & us["tail_ok"], us["phy_version"], -1)
    fmt = detect.detect_format(lp["rate_mbps"], lp["length"], lp["parity_ok"].astype(xp.int32), rl, q[:, 0], q[:, 1],
                               q3=q[:, 2], he_siga_b0=b0, usig_version=ver)
    fmt = xp.where((fmt == detect.UNKNOWN) & (q[:, 0] > 0) & (q[:, 1] <= 0) & ht["ok"] & (lp["rate_mbps"] == 6),
                   detect.HT_MF, fmt).astype(xp.int8)
    svc_ok, seed = _service_check(xe, nvar, lp["rate_mbps"], xp)
    out.row, out.ltf_start, out.stf_start = take(rows), take(abs_ltf), take(abs_stf)
    out.cfo_hz, out.ltf_corr, out.lag64_corr, out.compact = take(cfo), take(ltfm), take(nc64), take(comp)
    H52s, nvs = take(H52), take(nv)
    out.snr_db = (10 * xp.log10(xp.maximum((xp.abs(H52s) ** 2).mean(axis=1) / nvs, 1e-6))).astype(xp.float32)
    out.H52, out.noise_var = H52s, nvs
    out.lsig_bits, out.lsig = take(lbits), lp
    out.rlsig, out.q, out.fmt = rl, q, fmt
    out.ht_bits, out.vht_bits, out.he_bits = ht_bits, vht_bits, he_bits
    out.ht, out.vht = ht, vht
    out.he = {k: v for k, v in he.items() if k != "crc_checked"}
    out.he.update({f"mu_{k}": v for k, v in he_mu.items() if k not in ("crc_checked", "crc4_bits")})
    out.usig = {k: v for k, v in us.items() if k != "crc_checked"}
    out.crc4_ok = crc4
    out.service_ok, out.service_seed = svc_ok, seed
    out.duration_us, out.end = take(dur), take(end)
    out.sym_eq = xe
    return _finish(out, [cand_rows, tested_rows, phy_rows, count_rows(out.row, E)])


def _host_fields(out: Ppdus) -> list:
    """(name, array) of every per-PPDU 1-D field a verifier, a demodulator or the measurements read on the host."""
    items = [(f, getattr(out, f)) for f in _PER_PPDU if getattr(out, f) is not None and getattr(out, f).ndim == 1]
    for g in _PER_PPDU_DICTS:
        items += [(f"{g}.{k}", v) for k, v in getattr(out, g).items() if getattr(v, "ndim", 0) == 1 and v.shape[0] == out.n]
    return items


def _finish(out: Ppdus, counts: list) -> Ppdus:
    """The per-row counts ((E,) each: plateaus examined, synchronised, passing the L-LTF tests, PPDUs kept) on the host
    and, on the device, every per-PPDU 1-D field with them: one transfer (rows.host_many), phase 8F4."""
    from .rows import host_many
    items = _host_fields(out) if out.xp is not np else []
    hs = host_many(list(counts) + [v for _, v in items])
    c = [np.asarray(h, dtype=np.int64) for h in hs[:4]]
    out.n_candidates_rows, out.n_tested_rows, out.n_phy_rows, out.n_rows_ppdus = c
    out._tab = {k: h for (k, _), h in zip(items, hs[4:])}
    return out


__all__ = ["FS", "Ppdus", "front_end", "stf_candidates", "sig_crc4", "sig_crc4_ok", "decode_lsig", "decode_sig2",
           "decode_sig52", "to_20msps", "USED52", "USED56", "DATA48", "DATA52", "COL_D48", "COL_D52", "COL_PILOT",
           "LAG64_MIN", "COMPACT_MIN", "channel_compactness"]
