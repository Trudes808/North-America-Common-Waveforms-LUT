"""NR SS/PBCH-block search on the OFDM symbol grid of a whole carrier, batched over emissions, NumPy or CuPy.

    g = nr_grid(x, fs, scs)            # (B, S, nfft) FFT of every symbol of every row, CP timing + fractional CFO
    c = pss_candidates(g, k_max=64)    # the strongest PSS hypotheses (symbol, subcarrier, N_ID2) per row
    r = refine(g, c)                   # PSS / SSS / PBCH DM-RS statistics and their exact null tails per candidate
    cells = group_cells(g, r, ...)     # candidates grouped by PCI, the search-wide false-alarm bound per cell

Why a grid. The SS/PBCH block (SSB) sits anywhere on the sync raster of a carrier up to 100 MHz wide, and the
receiver's frequency error adds whole subcarriers. Instead of correlating a time-domain PSS template at every raster
position and carrier-offset hypothesis, the carrier is cut once at nfft x SCS, its OFDM symbol timing and fractional
carrier offset are found from the cyclic prefix of all its symbols (van de Beek, `ofdm_rx.cp_sync`, folded over the
0.5 ms CP pattern: one long CP every 0.5 ms), and every symbol is Fourier transformed. Every SSB position and every
integer carrier offset is then a subcarrier index k0 of the grid, and the PSS (127 BPSK values on SSB subcarriers
56..182) is a correlation along frequency. With a 30 kHz SSB the SSB subcarriers may sit half a carrier subcarrier
off the carrier grid (k_SSB odd, in 15 kHz units, TS 38.211 7.4.3.1): a second grid shifted by 15 kHz is searched.

Statistics (all normalised, so their null distributions do not depend on the noise level):
  * pre-detection: the 127 PSS values in 4 sub-blocks, each correlated coherently, summed non-coherently and
    normalised by the energy of each block: q = sum_b |C_b|^2 / E_b (~ Gamma(4, 1) under noise). Robust to a timing
    error or a delay spread that rotates the phase across the 3.8 MHz of the PSS. Only selects candidates.
  * PSS: z_n = Y[k0 + n] d_PSS(n) (n = 0..126), h = IDFT_127(z) (the channel impulse response over one symbol); F_p =
    the largest energy fraction of h in W_TAPS = 6 cyclically consecutive taps. Under circular Gaussian noise the 127
    values of h are i.i.d., so F_p ~ Beta(W, 127 - W) for one window: p_pss = 127 P(Beta(6, 121) > F_p) (127 window
    positions).
  * SSS (symbol + 2): equalised with the phase of the PSS channel (z derotated by the delay of the PSS window,
    smoothed over 7 subcarriers, unit modulus weights w_n): c_s = |sum_n w_n Y_sss[n] d_SSS(n)|^2 / (127 sum |Y_sss|^2),
    exactly Beta(1, 126) under noise for any fixed unit-modulus weights (the SSS symbol's noise is independent of the
    PSS symbol's). Best of the 336 N_ID1: p_sss = 336 (1 - c_s)^126.
  * PBCH DM-RS (symbols + 1 and + 3, the REs on subcarriers 59..182 where the PSS channel is known: 31 per symbol
    whatever PCI mod 4): coherent within each symbol with the PSS channel phase, the two symbols' energies added (the
    gNB restarts the carrier phase of every symbol, TS 38.211 5.4, so symbols are not coherent with one another):
    F_d = (|S_1|^2 + |S_3|^2) / (31 sum |Y|^2) ~ Beta(2, 60) under noise; best of the 8 i_SSB':
    p_dmrs = 8 P(Beta(2, 60) > F_d).
  * one SSB: log10 p = log10 p_pss + log10 p_sss + log10 p_dmrs (three independent sets of REs).
The search-wide bound of a cell is `cell_bound` (union over every symbol, subcarrier position, N_ID2, grid and SCS
searched; Poisson tail over the k best SSBs of that PCI). An all-zero or constant record gives zero statistics.

Constants: SSB layout, PSS / SSS / DM-RS from nacw.core.seq.nr (checked against srsRAN in phase 3E); SSB burst
positions (TS 38.213 V19.5.0 4.1, cases A / B / C, local text) in `ssb_first_symbols`; CP formula from
nacw.core.seq.nr.numerology (TS 38.211 5.3.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import ofdm_rx as orx
from ..dsp._util import fft_of
from ..dsp.resample import fft_resample
from ..seq import nr

PSS_LEN = 127
W_TAPS = 6                      # PSS channel window (taps of 1 / (127 SCS): 1.6 us at 30 kHz, 3.1 us at 15 kHz)
N_BLOCKS = 4                    # PSS pre-detection sub-blocks
BLOCK_EDGES = (0, 32, 64, 96, 127)
SMOOTH = 7                      # subcarriers averaged in the PSS channel phase
N_ID1 = 336
N_IBAR = 8
K_SSB_PSS = 56                  # SSB subcarrier of the first PSS value
SSB_SC = 240
BACKOFF_FRACTION = 0.25         # FFT window starts this fraction of the short CP inside the CP


# ------------------------------------------------------------------------------------------ numerology, SSB cases
def cp_pattern(scs: float, nfft: int, fs: float) -> tuple[int, ...]:
    """CP lengths (samples at fs) of the symbols of one 0.5 ms period, long CP first: 7 x 2^mu symbols."""
    num = nr.numerology(scs, fs)
    if num["nfft"] != nfft:
        raise ValueError("nfft does not match scs x fs")
    n = 7 * 2 ** num["mu"]
    return (num["cp_first"],) + (num["cp_other"],) * (n - 1)


def ssb_case(scs: float, fc_hz: float) -> tuple[str, int]:
    """(case, L_max) of a US FR1 SSB (TS 38.213 4.1): 15 kHz -> case A (L_max 4 at <= 3 GHz, else 8); 30 kHz -> case
    C (unpaired: n41 2496-2690 MHz, n48 / n77 above 3 GHz; L_max 8), else case B (n5 / n66, paired, L_max 4)."""
    f = float(fc_hz)
    if scs == 15e3:
        return "A", (4 if f <= 3e9 else 8)
    if f > 3e9 or 2.496e9 <= f <= 2.690e9:
        return "C", 8
    return "B", 4


def ssb_first_symbols(case: str, l_max: int) -> np.ndarray:
    """First symbol (PSS) of every candidate SSB index, in symbols of the SSB SCS from the half-frame start
    (TS 38.213 4.1): A / C {2, 8} + 14 n, B {4, 8, 16, 20} + 28 n."""
    if case in ("A", "C"):
        n = range(l_max // 2)
        return np.array([b + 14 * k for k in n for b in (2, 8)], dtype=np.int64)
    if case == "B":
        n = range(l_max // 4)
        return np.array([b + 28 * k for k in n for b in (4, 8, 16, 20)], dtype=np.int64)
    raise ValueError(case)


def symbol_offset(l, scs: float, fs: float) -> np.ndarray:
    """Samples (at fs) from the half-frame start to the CP start of symbol l (array) of that half-frame."""
    num = nr.numerology(scs, fs)
    per = 7 * 2 ** num["mu"]
    l = np.asarray(l, dtype=np.int64)
    n_long = np.where(l > 0, (l - 1) // per + 1, 0)
    return l * (num["nfft"] + num["cp_other"]) + n_long * num["cp_extra"]


def ibar_to_index(ibar, l_max: int):
    """i_SSB' -> (SSB index LSBs, half-frame bit or -1 when not carried): L_max 4: 2 LSBs + 4 x half frame."""
    ibar = np.asarray(ibar)
    if l_max == 4:
        return ibar & 3, (ibar >> 2) & 1
    return ibar & 7, np.full(ibar.shape, -1)


# ------------------------------------------------------------------------------------------ null tails
def log10_beta_tail(a: int, b: int, x: float) -> float:
    """log10 P(Beta(a, b) > x) for integers a, b >= 1: P(Binomial(a + b - 1, x) <= a - 1)."""
    x = float(x)
    if x <= 0:
        return 0.0
    if x >= 1:
        return -400.0
    n = a + b - 1
    lx, l1 = math.log(x), math.log1p(-x)
    terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lx + (n - j) * l1 for j in range(0, a)]
    m = max(terms)
    return min(0.0, (m + math.log(sum(math.exp(t - m) for t in terms))) / math.log(10))


def log10_beta_tail_vec(a: int, b: int, x: np.ndarray) -> np.ndarray:
    """`log10_beta_tail` over a host array (the a terms of the binomial sum in log space)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    n = a + b - 1
    j = np.arange(a, dtype=np.float64)
    lc = np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(a)])
    t = lc[None, :] + j[None, :] * np.log(x)[:, None] + (n - j)[None, :] * np.log1p(-x)[:, None]
    m = t.max(axis=1)
    return np.minimum(0.0, (m + np.log(np.exp(t - m[:, None]).sum(axis=1))) / math.log(10))


def log10_beta1_tail(n_minus_1: int, c: float) -> float:
    """log10 P(Beta(1, n - 1) > c) = (n - 1) log10(1 - c)."""
    c = min(max(float(c), 0.0), 1.0 - 1e-300)
    return n_minus_1 * math.log10(1.0 - c) if c < 1 else -400.0


def log10_product_p(log10_p1: float, log10_p2: float) -> float:
    """log10 of a valid p-value for the product of two independent p-values (each P(p_i <= t) <= t):
    P(p1 p2 <= t) <= t (1 + ln(1 / t)) (the product of two uniforms), t = p1 p2."""
    lt = min(0.0, float(log10_p1) + float(log10_p2))
    if lt >= 0.0:
        return 0.0
    return min(0.0, lt + math.log10(1.0 - lt * math.log(10)))


# ------------------------------------------------------------------------------------------ grid
@dataclass
class NrGrid:
    Y: object                 # (B, S, nfft) complex64, FFT order, ascending-frequency columns after `fftshift`
    scs: float
    fs: float                 # grid sample rate = nfft x scs
    nfft: int
    cp: tuple                 # CP pattern of one 0.5 ms period
    start: object             # (B,) int64 CP start of grid symbol 0 (a long-CP symbol), samples at fs
    cfo_hz: object            # (B,) float64 carrier offset removed (fractional, + the half-subcarrier shift)
    cp_metric: object         # (B,) float32 CP correlation coefficient
    half_shift: bool          # this grid is shifted by scs / 2 (SSB half a carrier subcarrier off)
    valid: object             # (B, S) bool
    n_valid_bins: int         # subcarrier positions searched per symbol (SSB entirely inside the band)
    col_lo: int = 0           # columns [col_lo, col_hi) hold the cut band (outside: resampling zeros / filter skirts)
    col_hi: int = 0
    x: object = None          # unused (the record is not kept)
    sym_cp_start: np.ndarray = field(default=None)  # (S,) CP start of every symbol relative to `start` (host)
    n_sym_rows: np.ndarray = field(default=None)    # (B,) host ints: the symbols of each row (S = their maximum; a row's
                                                    # symbols from its own count on are not its own: valid False)
    start_host: np.ndarray = field(default=None)    # (B,) host ints: `start` on the host


def grid_rate(band_hz: float, scs: float, min_nfft: int = 256) -> tuple[float, int]:
    """(fs_grid, nfft): the smallest power-of-two FFT with nfft x scs >= band_hz (and >= min_nfft)."""
    nfft = max(min_nfft, 1 << int(math.ceil(math.log2(max(band_hz / scs, 1.0)) - 1e-9)))
    return nfft * scs, nfft


def to_grid_rate(x, fs: float, scs: float, min_nfft: int = 256, band_hz: float | None = None):
    """Fourier-resample rows to exactly nfft x scs, nfft the power of two that holds `band_hz` (default: fs; a lower
    rate keeps only the central band): the record is cut to a length whose rate ratio is exact.
    Returns (x, fs_grid, nfft, n_in) with n_in the input samples used."""
    fs_g, nfft = grid_rate(fs if band_hz is None else min(float(band_hz), fs), scs, min_nfft)
    if abs(fs_g - fs) <= 1e-9 * fs:
        return x, fs, nfft, x.shape[-1]
    fr = Fraction(fs_g / fs).limit_denominator(1 << 20)
    if abs(float(fr) - fs_g / fs) > 1e-12 * fs_g / fs:
        raise ValueError(f"no exact rational ratio from {fs} to {fs_g}")
    n_in = (x.shape[-1] // fr.denominator) * fr.denominator
    n_out = n_in * fr.numerator // fr.denominator
    return fft_resample(x[..., :n_in], n_out), fs_g, nfft, n_in


def symbols_per_row(N: int, start_host, P: int, n_pat: int) -> np.ndarray:
    """The whole CP-pattern periods of symbols each row holds from its own CP start (host ints (B,)): what nr_grid
    extracts for that row alone."""
    st = np.asarray(start_host, dtype=np.int64).reshape(-1)
    return np.maximum(((int(N) - st - 1) // int(P)) * int(n_pat), 0).astype(np.int64)


def nr_grid(x, fs: float, scs: float, half_shift: bool = False, cfo_hz=None, start=None, min_nfft: int = 256,
            resampled: bool = False, band_hz: float | None = None, start_host=None) -> NrGrid:
    """The OFDM symbol grid of every row of x (B, N): resampled to nfft x scs (unless `resampled`), CP timing and
    fractional carrier offset of the 0.5 ms CP pattern (cp_sync over the whole record) unless given, every complete
    symbol from the first long-CP symbol on, FFT (unscaled / sqrt(nfft)), columns in ascending frequency.

    Row independence (phase 8F2): each row keeps its own symbol count (symbols_per_row, from its own start; it was the
    count of the row with the latest start for every row): the grid holds the largest count, and a row's symbols past
    its own count are marked invalid (`valid` False, `n_sym_rows`), so every search over the grid treats them as
    absent. `start_host`: the starts on the host when the caller has them (no read back)."""
    xp = xp_of(x)
    if x.ndim == 1:
        x = x[None, :]
    fs_in = None if resampled else float(fs)
    if resampled:
        fs_g, nfft = fs, int(round(fs / scs))
    else:
        x, fs_g, nfft, _ = to_grid_rate(x.astype(xp.complex64), fs, scs, min_nfft, band_hz)
    x = x.astype(xp.complex64, copy=False)
    pat = cp_pattern(scs, nfft, fs_g)
    B, N = x.shape
    P = sum(pat) + nfft * len(pat)
    if start is None or cfo_hz is None:
        cs = orx.cp_sync(x, nfft, pat, fs_g)
        st, cfo, met = cs.start, cs.cfo_hz, cs.metric
        start_host = None
    else:
        st = xp.asarray(start, dtype=xp.int64).reshape(B)
        cfo = xp.asarray(cfo_hz, dtype=xp.float64).reshape(B)
        met = xp.ones(B, dtype=xp.float32)
    st = xp.asarray(st).astype(xp.int64)
    if half_shift:
        cfo = cfo + 0.5 * scs
    sth = np.asarray(to_host(st) if start_host is None else start_host, dtype=np.int64).reshape(B)
    n_rows = symbols_per_row(N, sth, P, len(pat))
    n_sym = int(n_rows.max()) if B else 0
    lay = orx.symbol_layout(max(n_sym, 1), nfft, pat)
    if n_sym == 0:
        Y = xp.zeros((B, 0, nfft), dtype=xp.complex64)
        valid = xp.zeros((B, 0), dtype=bool)
    else:
        backoff = max(1, int(BACKOFF_FRACTION * pat[1]))
        Y, valid = orx.extract_symbols(x, st, n_sym, nfft, pat, cfo_hz=cfo, fs=fs_g, backoff=backoff)
        if int(n_rows.min()) < n_sym:                     # rows with fewer symbols of their own than the grid holds
            own = xp.arange(n_sym)[None, :] < xp.asarray(n_rows)[:, None]
            valid = valid & own
        F = fft_of(Y)
        Y = (F.fftshift(Y, axes=-1) / math.sqrt(nfft)).astype(xp.complex64)
    span = nfft if band_hz is None else min(nfft, int(band_hz / scs))
    span = min(span, nfft if fs_in is None else int(min(fs_in, fs_g) / scs))
    col_lo, col_hi = (nfft - span) // 2, (nfft - span) // 2 + span
    nb = col_hi - col_lo - SSB_SC + 1
    return NrGrid(Y, float(scs), float(fs_g), nfft, pat, st, cfo, met, bool(half_shift), valid, max(nb, 0),
                  col_lo=col_lo, col_hi=col_hi, sym_cp_start=np.asarray(lay.cp_start), n_sym_rows=n_rows,
                  start_host=sth)


def timing_hypotheses(x, scs: float, fs: float, n: int = 2, with_host: bool = False):
    """Up to n OFDM timings of the rows of x (B, N) at nfft x scs: the CP-pattern timing of the strongest
    transmitter (cp_sync) and the best timing of another family (CP metric peak whose position modulo the symbol is
    more than 2 CPs from the first's): an SSB of a transmitter that is not time-aligned with the box's dominant one
    (an NR cell beside an unsynchronised LTE carrier) is found on its own grid. -> [(start (B,), cfo (B,), metric (B,))];
    each with its own fractional carrier offset (carriers on different raster points have subcarrier grids offset by
    a fraction of the SCS), from the CP lag products of its own CP windows. `with_host`: each tuple also carries the
    starts on the host (B,) (phase 8F2: on the device the second timing is found there and every start of every
    hypothesis comes back in one read)."""
    xp = xp_of(x)
    nfft = int(round(fs / scs))
    pat = cp_pattern(scs, nfft, fs)
    cs = orx.cp_sync(x, nfft, pat, fs, return_metric=n > 1)
    if n < 2:
        return [(cs.start, cs.cfo_hz, cs.metric) + ((to_host(cs.start).reshape(-1),) if with_host else ())]
    sym = nfft + pat[1]
    if xp is np:
        lam = to_host(cs.lam).reshape(x.shape[0], -1)
        P = lam.shape[1]
        st = to_host(cs.start).reshape(-1)
        pos = np.arange(P)
        starts2 = np.zeros(x.shape[0], dtype=np.int64)
        for b in range(x.shape[0]):
            dm = np.abs(((pos - st[b]) % sym + sym // 2) % sym - sym // 2)               # distance modulo the symbol
            cand = np.where(dm > 2 * pat[1], lam[b], -np.inf)
            starts2[b] = int(np.argmax(cand))
        st2 = xp.asarray(starts2)
        sth = np.stack([np.asarray(st, dtype=np.int64), starts2])
    else:                                       # the same choice on the device, one read of both timings' starts
        lam = cs.lam.reshape(x.shape[0], -1)
        P = lam.shape[1]
        st = cs.start.reshape(-1).astype(xp.int64)
        pos = xp.arange(P, dtype=xp.int64)
        dm = xp.abs(((pos[None, :] - st[:, None]) % sym + sym // 2) % sym - sym // 2)
        cand = xp.where(dm > 2 * pat[1], lam, -xp.inf)
        st2 = xp.argmax(cand, axis=1).astype(xp.int64)
        sth = to_host(xp.stack([st, st2])).astype(np.int64)
    out = [(cs.start, cs.cfo_hz, cs.metric) + ((sth[0],) if with_host else ()),
           (st2, cp_cfo(x, st2, nfft, pat, fs, start_host=sth[1]), cs.metric) + ((sth[1],) if with_host else ())]
    return out


def cp_cfo(x, start, nfft: int, pat: tuple, fs: float, start_host=None):
    """Fractional carrier offset (B,) at a given CP-pattern start (B,): -angle(sum over every CP window of
    x[n] conj(x[n + nfft])) fs / (2 pi nfft) (van de Beek's estimator at a fixed timing). Every row sums the CP
    windows of the whole periods it holds from its own start (phase 8F2: it was the count of the row with the latest
    start for every row); rows with the same count are summed together, exactly as each alone."""
    xp = xp_of(x)
    B, N = x.shape
    P = sum(pat) + nfft * len(pat)
    sth = np.asarray(to_host(start) if start_host is None else start_host, dtype=np.int64).reshape(B)
    n_rows = np.maximum((N - nfft - sth) // P, 1)
    if len(set(n_rows.tolist())) <= 1:
        return _cp_cfo_rows(x, start, nfft, pat, fs, int(n_rows[0]) if B else 1)
    out = xp.zeros(B, dtype=xp.float64)
    for n_per in sorted(set(n_rows.tolist())):
        rows = np.flatnonzero(n_rows == n_per)
        r = xp.asarray(rows)
        out[r] = _cp_cfo_rows(x[r], xp.asarray(start).reshape(B)[r], nfft, pat, fs, int(n_per))
    return out


def _cp_cfo_rows(x, start, nfft: int, pat: tuple, fs: float, n_per: int):
    """cp_cfo over n_per periods of every row of x."""
    xp = xp_of(x)
    B, N = x.shape
    P = sum(pat) + nfft * len(pat)
    lay = orx.symbol_layout(len(pat), nfft, pat)
    off = np.concatenate([lay.cp_start[i] + np.arange(pat[i]) for i in range(len(pat))])       # CP samples of one period
    rel = (np.arange(n_per)[:, None] * P + off[None, :]).reshape(-1)
    idx = xp.asarray(start).reshape(B, 1).astype(xp.int64) + xp.asarray(rel)[None, :]
    idx = xp.clip(idx, 0, N - nfft - 1)
    g = (xp.take_along_axis(x, idx, axis=1) * xp.conj(xp.take_along_axis(x, idx + nfft, axis=1))).sum(axis=1)
    return (-xp.angle(g).astype(xp.float64) * (float(fs) / (2.0 * np.pi * nfft)))


# ------------------------------------------------------------------------------------------ PSS pre-detection
@lru_cache(maxsize=8)
def _block_templates(nfft: int) -> np.ndarray:
    """(3, N_BLOCKS, nfft) complex64 conj-FFT of the PSS sub-block templates (zero padded), for circular correlation."""
    d = np.asarray(nr.pss(np.arange(3)), dtype=np.float64)                    # (3, 127)
    T = np.zeros((3, N_BLOCKS, nfft), dtype=np.float64)
    for b in range(N_BLOCKS):
        a, e = BLOCK_EDGES[b], BLOCK_EDGES[b + 1]
        T[:, b, a:e] = d[:, a:e]
    out = np.conj(np.fft.fft(T, axis=-1)).astype(np.complex64)
    out.setflags(write=False)
    return out


def _on(xp, a: np.ndarray, key):
    from ..seq._cache import on_xp
    return on_xp(a, xp, key)


_ACC_K = None


def _accumulate_kernel():
    """q += (re * re + im * im) / E in float32 with every operation rounded on its own (no fused multiply-add), so the
    result equals the separate CuPy operations bit for bit: one read of C, E and q, one write of q, no temporaries
    (pss_predetect's inner loop is memory-bound on the device)."""
    global _ACC_K
    if _ACC_K is None:
        import cupy as cp
        _ACC_K = cp.ElementwiseKernel(
            "complex64 c, float32 e", "float32 q",
            "float m = __fmul_rn(c.real(), c.real()); m = __fadd_rn(m, __fmul_rn(c.imag(), c.imag())); "
            "q = __fadd_rn(q, __fdiv_rn(m, e));", "nacw_nr_pss_acc")
    return _ACC_K


def pss_predetect(g: NrGrid):
    """q (B, S, 3, nfft) float32: sub-block PSS statistic with the first PSS value on column k0 (only k0 with the
    whole SSB inside the band, i.e. k0 - 56 in 0 .. nfft - 240, are meaningful; the others are set to 0)."""
    xp = xp_of(g.Y)
    B, S, nfft = g.Y.shape
    F = fft_of(g.Y)
    T = _on(xp, _block_templates(nfft), ("nr_pss_blocks", nfft))
    Yf = F.fft(g.Y, axis=-1)
    p = (g.Y.real ** 2 + g.Y.imag ** 2).astype(xp.float32)
    cs = xp.concatenate([xp.zeros((B, S, 1), dtype=xp.float32), xp.cumsum(p, axis=-1, dtype=xp.float32)], axis=-1)
    q = xp.zeros((B, S, 3, nfft), dtype=xp.float32)
    k = xp.arange(nfft)
    lo, hi = max(g.col_lo, 0), max(g.col_hi, 1)
    floor = 1e-3 * xp.maximum(p[:, :, lo:hi].mean(axis=-1, keepdims=True), 1e-30)   # per-RE energy floor
    for b in range(N_BLOCKS):
        a, e = BLOCK_EDGES[b], BLOCK_EDGES[b + 1]
        hi = xp.minimum(k + e, nfft)
        Eb = cs[..., hi] - cs[..., xp.minimum(k + a, nfft)]                 # (B, S, nfft) block energy (no wrap)
        Eb = xp.maximum(Eb, floor * (e - a))
        for r in range(3):
            C = F.ifft(Yf * T[r, b][None, None, :], axis=-1)
            if xp is np:
                # ((C.real ** 2 + C.imag ** 2) / Eb), the same float32 operations in the same order, without the temporaries
                m = xp.multiply(C.real, C.real)
                m += xp.multiply(C.imag, C.imag)
                m /= Eb
                q[:, :, r, :] += m
            else:                # phase 8F2: the same four float32 operations, rounded alike, in one pass over memory
                _accumulate_kernel()(C, Eb, q[:, :, r, :])
    ok = (k - K_SSB_PSS >= g.col_lo) & (k - K_SSB_PSS + SSB_SC <= g.col_hi)
    q *= ok[None, None, None, :].astype(xp.float32)
    q *= g.valid[:, :, None, None].astype(xp.float32)
    return q


@dataclass
class Candidates:
    row: object       # (C,) int64 emission row
    sym: object       # (C,) int64 grid symbol of the PSS
    k0: object        # (C,) int64 grid column of PSS value 0 (SSB subcarrier 56)
    nid2: object      # (C,) int64
    q: object         # (C,) float32 pre-detection statistic
    k: int = 0        # candidates per row in these arrays (row r's are r k .. r k + k - 1, strongest first)
    k_rows: np.ndarray = None   # (B,) host: how many of them are the row's own (its own symbols: what it gets alone)


def pss_candidates(g: NrGrid, k_max: int = 64, q: object = None) -> Candidates:
    """The k_max strongest (symbol, k0, N_ID2) of every row by the pre-detection statistic (one per symbol and
    within +-2 columns: the strongest), on the device; symbols too close to the end for an SSB are skipped."""
    xp = xp_of(g.Y)
    if q is None:
        q = pss_predetect(g)
    B, S, _, nfft = q.shape
    n_rows = getattr(g, "n_sym_rows", None)
    n_rows = np.full(B, S, dtype=np.int64) if n_rows is None else np.asarray(n_rows, dtype=np.int64)
    if S < 4:
        z = xp.zeros(0, dtype=xp.int64)
        return Candidates(z, z, z, z, xp.zeros(0, dtype=xp.float32), 0, np.zeros(B, dtype=np.int64))
    qq = q[:, : S - 3]                                                         # the SSB needs symbols s .. s + 3
    kbest = xp.argmax(qq, axis=3)                                              # (B, S', 3): per symbol and N_ID2
    vbest = xp.take_along_axis(qq, kbest[..., None], axis=3)[..., 0].reshape(B, -1)
    kbest = kbest.reshape(B, -1)
    if int(n_rows.min()) < S:
        # phase 8F2: a row with fewer symbols than the grid searches its own symbols only (alone its grid ends there):
        # the others score 0 and sort after every own entry (stable sort, higher flat index), so the row's first
        # k_rows candidates are the ones it gets alone
        own = xp.arange(S - 3)[None, :] < xp.asarray(n_rows - 3)[:, None]
        vbest = vbest * xp.repeat(own, 3, axis=1).astype(vbest.dtype)
    k = min(int(k_max), vbest.shape[1])
    k_rows = np.where(n_rows >= 4, np.minimum(int(k_max), np.maximum(n_rows - 3, 0) * 3), 0).astype(np.int64)
    order = xp.argsort(-vbest, axis=1, kind="stable")[:, :k]                   # (B, k) flat (symbol, N_ID2); ties in order
    rows = xp.repeat(xp.arange(B)[:, None], k, axis=1)
    return Candidates(rows.reshape(-1).astype(xp.int64), (order // 3).reshape(-1).astype(xp.int64),
                      xp.take_along_axis(kbest, order, axis=1).reshape(-1).astype(xp.int64),
                      (order % 3).reshape(-1).astype(xp.int64),
                      xp.take_along_axis(vbest, order, axis=1).reshape(-1).astype(xp.float32), k, k_rows)


# ------------------------------------------------------------------------------------------ refinement
@lru_cache(maxsize=1)
def _sss_bank() -> np.ndarray:
    """(3, 336, 127) float32: SSS of every N_ID1 per N_ID2."""
    T = np.asarray(nr.sss_all(), dtype=np.float32).reshape(336, 3, 127).transpose(1, 0, 2).copy()
    T.setflags(write=False)
    return T


@lru_cache(maxsize=1)
def _dmrs_tables():
    """For every PCI: the indices (0..143) of the DM-RS REs on symbols 1 / 3 inside SSB subcarriers 59..182 (31 per
    symbol whatever v = PCI mod 4: 62, symbol 1 first), their (l, k), and the 8 x 62 DM-RS values."""
    sel, ls, ks = [], [], []
    for v in range(4):
        l, k = nr.pbch_dmrs_positions(v)
        m = ((l == 1) | (l == 3)) & (k >= 59) & (k <= 182)
        sel.append(np.flatnonzero(m))
        ls.append(l[m])
        ks.append(k[m])
    lens = {len(s) for s in sel}
    assert len(lens) == 1
    pci = np.arange(1008)
    vals = np.asarray(nr.pbch_dmrs(pci[:, None], np.arange(8)[None, :]))       # (1008, 8, 144)
    idx = np.stack([sel[p % 4] for p in pci])                                 # (1008, 64)
    V = np.take_along_axis(vals, idx[:, None, :], axis=2).astype(np.complex64)  # (1008, 8, 62)
    L = np.stack([ls[p % 4] for p in pci]).astype(np.int64)
    K = np.stack([ks[p % 4] for p in pci]).astype(np.int64)
    for a in (V, L, K):
        a.setflags(write=False)
    return V, L, K


@dataclass
class Refined:
    row: np.ndarray           # host arrays, one entry per candidate
    sym: np.ndarray
    k0: np.ndarray
    nid2: np.ndarray
    q: np.ndarray
    f_pss: np.ndarray         # PSS energy fraction in the best W_TAPS window
    tap: np.ndarray           # first tap of that window (delay = tap / (127 scs), cyclic)
    nid1: np.ndarray
    c_sss: np.ndarray
    ibar: np.ndarray
    c_dmrs: np.ndarray
    log10_p_pss: np.ndarray
    log10_p_sss: np.ndarray
    log10_p_dmrs: np.ndarray
    log10_p: np.ndarray       # per-SSB, the three summed
    weights: object = None    # (C, 127) device: unit-modulus PSS channel phase weights (for stage 3)


REFINE_CHUNK = 256              # candidates per pass of the SSS / DM-RS hypothesis products (bounds device memory)
REFINED_KEYS = ("row", "sym", "k0", "nid2", "q", "f", "tap", "nid1", "cs", "ib", "cd")


def refine(g: NrGrid, c: Candidates) -> Refined:
    """PSS window fraction, SSS (336) and PBCH DM-RS (8) coherent statistics of every candidate, batched; the null
    tails on the host (a few hundred scalars). One read of every candidate's statistics (refined_host)."""
    d = refine_device(g, c)
    if d is None:
        return refined_host(None)
    return refined_host(d, packed=pack_refined(d))


def refine_device(g: NrGrid, c: Candidates):
    """The statistics of `refine` on the array's backend: {key: (C,) array for REFINED_KEYS, "w": (C, 127) PSS channel
    phase weights}, None without a candidate. Candidates are processed REFINE_CHUNK at a time (each candidate's
    arithmetic is its own: the result does not depend on the chunking)."""
    C = int(c.row.shape[0])
    if C == 0:
        return None
    if C <= REFINE_CHUNK:
        return _refine_chunk(g, c.row, c.sym, c.k0, c.nid2, c.q)
    xp = xp_of(g.Y)
    parts = [_refine_chunk(g, c.row[a:a + REFINE_CHUNK], c.sym[a:a + REFINE_CHUNK], c.k0[a:a + REFINE_CHUNK],
                           c.nid2[a:a + REFINE_CHUNK], c.q[a:a + REFINE_CHUNK]) for a in range(0, C, REFINE_CHUNK)]
    return {k: xp.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def pack_refined(d) -> object:
    """(11, C) float64 of the REFINED_KEYS rows of refine_device's result, on its backend (read back in one transfer;
    every value is an integer below 2^53 or a float32: exact in float64)."""
    xp = xp_of(d["f"])
    return xp.stack([d[k].astype(xp.float64) for k in REFINED_KEYS])


def refined_host(d, packed=None) -> Refined:
    """Refined (host arrays and the null tails) from refine_device's result; `packed`: its pack_refined, already read
    back or still on the device (one transfer)."""
    if d is None:
        e = np.zeros(0)
        ei = np.zeros(0, dtype=np.int64)
        return Refined(ei, ei, ei, ei, e, e, ei, ei, e, ei, e, e, e, e, e)
    P = to_host(packed if packed is not None else pack_refined(d))
    H = dict(zip(REFINED_KEYS, P))
    half = _dmrs_tables()[0].shape[-1] // 2                                       # 31 DM-RS REs per symbol
    lp = np.minimum(0.0, math.log10(PSS_LEN) + log10_beta_tail_vec(W_TAPS, PSS_LEN - W_TAPS, H["f"]))
    ls = np.minimum(0.0, math.log10(N_ID1) + log10_beta_tail_vec(1, PSS_LEN - 1, H["cs"]))
    ld = np.minimum(0.0, math.log10(N_IBAR) + log10_beta_tail_vec(2, 2 * half - 2, H["cd"]))
    return Refined(H["row"].astype(np.int64), H["sym"].astype(np.int64), H["k0"].astype(np.int64),
                   H["nid2"].astype(np.int64), H["q"].astype(np.float64), H["f"].astype(np.float64),
                   H["tap"].astype(np.int64), H["nid1"].astype(np.int64), H["cs"].astype(np.float64),
                   H["ib"].astype(np.int64), H["cd"].astype(np.float64), lp, ls, ld, lp + ls + ld, weights=d["w"])


def _refine_chunk(g: NrGrid, row, sym, k0, nid2, q) -> dict:
    """refine_device on one chunk of candidates."""
    xp = xp_of(g.Y)
    C = int(row.shape[0])
    n = xp.arange(PSS_LEN)
    cols = k0[:, None] + n[None, :]                                             # (C, 127)
    Yp = g.Y[row[:, None], sym[:, None], cols]
    Ys = g.Y[row[:, None], (sym + 2)[:, None], cols]
    d = _on(xp, np.asarray(nr.pss(np.arange(3)), dtype=np.float32), ("nr_pss3",))[nid2]   # (C, 127)
    z = Yp * d
    F = fft_of(z)
    h = F.ifft(z, axis=-1)
    e = (h.real ** 2 + h.imag ** 2).astype(xp.float32)
    tot = xp.maximum(e.sum(axis=-1), 1e-30)
    ce = xp.concatenate([e, e[:, : W_TAPS - 1]], axis=1)
    cs = xp.concatenate([xp.zeros((C, 1), dtype=xp.float32), xp.cumsum(ce, axis=1)], axis=1)
    win = cs[:, W_TAPS: W_TAPS + PSS_LEN] - cs[:, :PSS_LEN]
    tap = xp.argmax(win, axis=1)
    f_pss = xp.take_along_axis(win, tap[:, None], axis=1)[:, 0] / tot
    # channel phase: derotate by the window centre's delay, smooth, unit modulus, re-rotate
    tc = tap.astype(xp.float32) + 0.5 * (W_TAPS - 1)
    ramp = xp.exp(-2j * np.pi * n[None, :].astype(xp.float32) * tc[:, None] / PSS_LEN).astype(xp.complex64)
    zr = z * ramp
    k = SMOOTH // 2
    zp = xp.concatenate([zr[:, :1].repeat(k, axis=1), zr, zr[:, -1:].repeat(k, axis=1)], axis=1)
    csz = xp.concatenate([xp.zeros((C, 1), dtype=xp.complex64), xp.cumsum(zp, axis=1)], axis=1)
    hs = (csz[:, SMOOTH:] - csz[:, :-SMOOTH]) * xp.conj(ramp)
    w = xp.conj(hs) / xp.maximum(xp.abs(hs), 1e-30)                           # (C, 127) unit modulus
    w = xp.where(xp.abs(hs) > 0, w, 0).astype(xp.complex64)
    # SSS: 336 hypotheses of the candidate's N_ID2
    bank = _on(xp, _sss_bank(), ("nr_sss_bank",))[nid2]                        # (C, 336, 127)
    us = (Ys * w)[:, None, :] * bank
    num = us.sum(axis=-1)
    del us, bank
    es = xp.maximum((Ys.real ** 2 + Ys.imag ** 2).sum(axis=-1), 1e-30)
    cs_all = (num.real ** 2 + num.imag ** 2) / (PSS_LEN * es[:, None])
    nid1 = xp.argmax(cs_all, axis=1)
    c_sss = xp.take_along_axis(cs_all, nid1[:, None], axis=1)[:, 0]
    # PBCH DM-RS on symbols 1 / 3, subcarriers 56..182 of the decided PCI
    V, Ld, Kd = _dmrs_tables()
    pci = 3 * nid1 + nid2
    Vx = _on(xp, V, ("nr_dmrs64",))[pci]                                       # (C, 8, 64)
    Lx = _on(xp, Ld, ("nr_dmrs64_l",))[pci]
    Kx = _on(xp, Kd, ("nr_dmrs64_k",))[pci]
    Yd = g.Y[row[:, None], sym[:, None] + Lx, k0[:, None] - K_SSB_PSS + Kx]
    wd = xp.take_along_axis(w, Kx - K_SSB_PSS, axis=1)
    ud = (Yd * wd)[:, None, :] * xp.conj(Vx)                                  # (C, 8, 62): 31 REs of symbol 1, then 3
    half = Vx.shape[-1] // 2
    n1, n3 = ud[..., :half].sum(axis=-1), ud[..., half:].sum(axis=-1)       # each symbol coherently (the gNB resets
    ed = xp.maximum((Yd.real ** 2 + Yd.imag ** 2).sum(axis=-1), 1e-30)      # the carrier phase every symbol: TS 38.211 5.4)
    cd_all = ((n1.real ** 2 + n1.imag ** 2) + (n3.real ** 2 + n3.imag ** 2)) / (half * ed[:, None])
    ibar = xp.argmax(cd_all, axis=1)
    c_dmrs = xp.take_along_axis(cd_all, ibar[:, None], axis=1)[:, 0]
    return {"row": row, "sym": sym, "k0": k0, "nid2": nid2, "q": q, "f": f_pss, "tap": tap, "nid1": nid1, "cs": c_sss,
            "ib": ibar, "cd": c_dmrs, "w": w}


# ------------------------------------------------------------------------------------------ cells and bound
def cell_bound(log10_p_sorted: np.ndarray, log10_n_pos: float) -> tuple[float, int]:
    """Search-wide bound of a cell from its SSBs' per-SSB log10 p (ascending): P(at least k of the n_pos searched
    positions give a per-SSB p as small as the k-th best) <= (n_pos p_(k))^k / k!; the minimum over k, plus log10 of
    the number of k tried. Returns (log10 Pfa, k used)."""
    best, kb = 0.0, 0
    K = len(log10_p_sorted)
    for k in range(1, K + 1):
        lam = log10_n_pos + float(log10_p_sorted[k - 1])
        v = min(0.0, k * lam - math.lgamma(k + 1) / math.log(10))
        if v < best:
            best, kb = v, k
    return (min(0.0, best + math.log10(max(K, 1))) if kb else 0.0), kb


__all__ = ["PSS_LEN", "W_TAPS", "N_BLOCKS", "K_SSB_PSS", "SSB_SC", "cp_pattern", "ssb_case", "ssb_first_symbols",
           "symbol_offset", "ibar_to_index", "log10_beta_tail", "log10_beta1_tail", "log10_product_p", "NrGrid", "grid_rate",
           "to_grid_rate", "nr_grid", "timing_hypotheses", "cp_cfo", "pss_predetect", "Candidates", "pss_candidates", "Refined", "refine", "refine_device", "refined_host", "pack_refined", "symbols_per_row", "cell_bound"]
