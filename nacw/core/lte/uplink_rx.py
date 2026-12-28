"""Uplink receive engine shared by the LTE (SC-FDMA) and NR (CP-OFDM / DFT-s-OFDM) uplink verifiers.

A UE uplink is a set of short bursts (1 ms subframes / NR slots) inside a band, each with its own timing (timing
advance and path) and its own resource blocks. The engine finds them and tests every OFDM symbol for a reference
signal, without knowing the carrier, the cell or the grant:

    seg   = find_segments(iq, fs, band_hz)                 # active time segments (sub-band energy, 0.5 ms smoothing)
    fe    = front_end(iq, fs, band_hz, scs, seg)            # per segment: CP timing + grid offset, symbol grid (B, S, K)
    hyp   = allocation_hypotheses(fe)                       # per symbol: (k0, M) from the occupied subcarriers
    st    = rs_scores(fe, hyp, bank, comb)                  # per hypothesis and template: -ln p of the RS test
    cst   = comb_scores(fe, hyp)                            # per hypothesis: -ln p of "the other comb is empty"

Numerology (TS 36.211 5.6 Table 5.6-1, TS 38.211 5.3.1): at fs = nfft x SCS, N_CP = 144 nfft / 2048 samples and
16 kappa Tc = nfft 2^mu / 128 more on the first symbol of every 0.5 ms (LTE: 160 / 144 Ts). Everything is resampled
to such a rate (nfft a power of two >= 128) so the CPs are whole samples.

The RS test (`rs_scores`), per symbol, allocation hypothesis (k0, M) and template t (a base sequence of the family,
length L = M, or M / 2 on a comb): the received values on the L subcarriers keep only their phase, each is given an
independent Rayleigh magnitude (E R^2 = 1, from a seeded generator), and the result is multiplied by conj(t) and
transformed by an L-point IDFT. A reference signal r = e^(j alpha n) t(n) through a channel of delay spread tau gives
a channel impulse response at tap -alpha L / 2 pi: its energy falls in a window of W = max(2, ceil(2 us x B) + 1) taps
(B = L x spacing x SCS the bandwidth the RS spans). The statistic is F = the largest fraction of the energy in W
circularly consecutive taps. Under the null the phases are independent and uniform (noise, DFT-spread or OFDM data
random relative to the template), so the randomised inputs are exactly i.i.d. circular Gaussian whatever the
magnitudes were (a coloured background, a fading channel, constant-modulus data); the taps are then i.i.d., their
energy fractions Dirichlet(1, ..., 1) and a window sum Beta(W, L - W); with the union over the L window positions

    p0 = min(1, L x P(Beta(W, L - W) > F)),   P(Beta(W, L - W) > F) = P(Bin(L - 1, F) <= W - 1)

computed exactly in logarithms (`log_beta_sf`). Without the random magnitudes (phases alone) the Beta law is not a
bound: measured on 3e6 noise trials it under-states the tail 7x at L = 12 and 14x at L = 6 (p = 1e-5); the
randomisation costs about 1 dB (E R = 0.89). p0 is super-uniform under the null; independent symbols combine by
the Erlang tail of sum(-ln p0) (`log10_gamma_tail`). The verifiers count every template, allocation, symbol
position and segment they search on top of it.

The comb test (`comb_scores`) is the F test of the energy on one half of the subcarriers (every 2nd) against the
other half: R = mean |y|^2 on the other comb / mean |y|^2 on the RS comb, P(F(2L, 2L) <= R) under the null.

Batched: segments are rows; symbols, hypotheses and templates are array axes; NumPy or CuPy (`xp_of`). The
allocation edges and the small per-hypothesis score matrices move to the host (a few kB) for the pattern logic.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..memo import source_memo
from ..types import OutOfSpan
from ..dsp._util import fft_of
from ..dsp.ofdm_rx import cp_sync, extract_symbols, symbol_layout
from ..dsp.resample import resample_to

DELAY_WINDOW_S = 2.0e-6        # channel delay spread + timing error the RS window absorbs
SEG_MAX_S = 8.0e-3             # longer active runs are cut into pieces of this length (timing is re-acquired per piece)
SEG_OVERLAP_S = 0.6e-3         # overlap of the pieces (a slot and a symbol: an RS pair 0.5 ms apart is in one piece)
SEG_PAD_S = 0.15e-3            # margin before / after an active run (the CP of the first symbol)
SEG_MIN_S = 0.3e-3             # shorter runs are ignored (fewer than 4 symbols)
SEG_GAP_S = 0.3e-3             # active runs closer than this are merged
SMOOTH_S = 0.5e-3              # activity smoothing (one LTE slot)
ACT_SIGMA = 3.5                # activity threshold above the floor, in standard deviations of the smoothed noise
MAX_SEGMENTS = 24              # segments analysed per band (the strongest)
OCC_SIGMA = 4.0                # occupied-subcarrier threshold (standard deviations of the averaged noise power)
MAX_HYP_PER_SYMBOL = 16
COMB_SPREAD = 0.35             # participation ratio of the RS comb's energy (comb_scores)


# ============================================================================================ numerology
@dataclass(frozen=True)
class Numerology:
    scs: float
    nfft: int
    cp: tuple                 # CP lengths of the symbols of 0.5 ms (the first one long)

    @property
    def fs(self) -> float:
        return self.nfft * self.scs

    @property
    def n_half(self) -> int:
        return len(self.cp)

    @property
    def period(self) -> int:
        """Samples in 0.5 ms."""
        return int(sum(self.cp)) + self.n_half * self.nfft

    @property
    def sym_len(self) -> int:
        """Samples of a symbol with the normal (short) CP."""
        return self.nfft + int(self.cp[1])


def numerology(scs: float, nfft: int) -> Numerology:
    """CP pattern of 0.5 ms at fs = nfft x scs (TS 38.211 5.3.1; at 15 kHz equal to TS 36.211 Table 5.6-1)."""
    mu = int(round(math.log2(scs / 15e3)))
    if nfft < 128 or nfft & (nfft - 1):
        raise ValueError("nfft must be a power of two >= 128 (whole-sample CPs)")
    short = 144 * nfft // 2048
    long_ = short + (nfft << mu) // 128
    return Numerology(float(scs), int(nfft), (long_,) + (short,) * ((7 << mu) - 1))


def canonical_nfft(band_hz: float, scs: float, min_nfft: int = 128) -> int:
    """Smallest power-of-two FFT whose rate nfft x scs covers band_hz."""
    n = int(min_nfft)
    while n * scs < band_hz:
        n *= 2
    return n


# ============================================================================================ p-values
def log_beta_sf(F, W: int, L: int):
    """ln P(Beta(W, L - W) > F) (host arrays): the binomial form P(Bin(L - 1, F) <= W - 1), summed in logs."""
    F = np.clip(np.asarray(F, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    i = np.arange(int(W), dtype=np.float64)
    lc = math.lgamma(L) - np.array([math.lgamma(k + 1) + math.lgamma(L - k) for k in range(int(W))])
    t = lc + i * np.log(F)[..., None] + (L - 1 - i) * np.log1p(-F)[..., None]
    m = t.max(axis=-1)
    return m + np.log(np.exp(t - m[..., None]).sum(axis=-1))


def rs_lambda(F, W: int, L: int):
    """-ln p0 of the RS test: p0 = min(1, L P(Beta(W, L - W) > F)) (union over the L window positions); exact for
    circular Gaussian inputs, which `rs_scores` makes of any input with independent uniform phases (see there)."""
    lp = math.log(L) + log_beta_sf(F, W, L)
    return np.clip(-lp, 0.0, 1e4)


@lru_cache(maxsize=64)
def _rayleigh(n_rows: int, L: int, key: tuple) -> np.ndarray:
    """Independent Rayleigh magnitudes (E R^2 = 1), (n_rows, L) float32, from a generator seeded by the call's key
    (the same values on NumPy and on CuPy, run after run)."""
    import zlib
    rng = np.random.default_rng([zlib.crc32(repr(key).encode()), n_rows, L])
    return np.sqrt(rng.exponential(1.0, (n_rows, L))).astype(np.float32)


def rs_window(L: int, spacing: int, scs: float) -> int:
    """Taps of the RS window: the delay spread DELAY_WINDOW_S over the RS bandwidth L x spacing x scs."""
    return int(min(max(2, math.ceil(DELAY_WINDOW_S * L * spacing * scs) + 1), max(2, L // 3)))


def log_f_cdf(R, d: int):
    """ln P(F(d, d) <= R) (host): the regularized incomplete beta I_{R / (1 + R)}(d / 2, d / 2)."""
    from scipy import special
    R = np.clip(np.asarray(R, dtype=np.float64), 0.0, None)
    x = R / (1.0 + R)
    v = special.betainc(0.5 * d, 0.5 * d, x)
    out = np.log(np.maximum(v, 1e-300))
    # far tail: I_x(a, a) ~ x^a (1-x)^a / (a B(a, a)) for small x (betainc underflows first)
    a = 0.5 * d
    small = v < 1e-250
    if np.any(small):
        lb = 2 * math.lgamma(a) - math.lgamma(2 * a)
        out = np.where(small, a * np.log(np.maximum(x, 1e-300)) + a * np.log1p(-x) - math.log(a) - lb, out)
    return out


@lru_cache(maxsize=256)
def _gamma_quantile(p: float, n: int) -> float:
    """p-quantile of the mean of n unit exponentials (Gamma(n) / n)."""
    from scipy import stats
    return float(stats.gamma.ppf(p, n) / n)


# ============================================================================================ activity segments
@dataclass
class Segments:
    start: np.ndarray          # (n,) int64 first sample (native rate)
    stop: np.ndarray           # (n,) int64 one past the last sample
    score: np.ndarray          # (n,) float  excess energy (ranking)
    n_runs: int                # active runs found before the cap
    floor: float               # noise power per window and sub-band group (diagnostic)
    em: np.ndarray = None      # (n,) row of the batch each segment comes from (find_segments_batch)


def _moving_mean(a, w: int, axis: int = 0):
    xp = xp_of(a)
    if w <= 1:
        return a
    c = xp.cumsum(a, axis=axis, dtype=xp.float64)
    z = xp.zeros_like(xp.take(c, [0], axis=axis))
    c = xp.concatenate([z, c], axis=axis)
    n = a.shape[axis]
    hi = xp.take(c, xp.arange(w, n + 1), axis=axis)
    lo = xp.take(c, xp.arange(0, n - w + 1), axis=axis)
    return ((hi - lo) / w).astype(xp.float32)


def find_segments(iq, fs: float, band_hz: float, max_segments: int = MAX_SEGMENTS, sigma: float = ACT_SIGMA,
                  spans=None) -> Segments:
    """Time segments where some 180 kHz sub-band of the band holds energy above the noise floor (smoothed over
    SMOOTH_S). Floor: the 20th percentile over time of each sub-band, then the 25th percentile over sub-bands (bursty
    signals leave quiet time, continuous ones leave quiet sub-bands at the margins of the cut). Runs are merged,
    padded, cut into pieces of at most SEG_MAX_S, and the `max_segments` strongest are kept, in time order.

    `spans` (file mode, a track's own time): sorted, disjoint (start, stop) sample intervals of iq; activity counts only
    inside them and every segment is clipped to them (pieces shorter than SEG_MIN_S dropped), so the strongest-segment
    selection runs on that time alone (the floor is still measured on the whole cut). None: the whole cut."""
    xp = xp_of(iq)
    F = fft_of(iq)
    n_a = 1 << max(4, int(round(math.log2(max(fs / 15e3, 16)))))
    T = len(iq) // n_a
    empty = Segments(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), 0, 0.0)
    if T < 8:
        return empty
    X = F.fft(iq[: T * n_a].reshape(T, n_a).astype(xp.complex64), axis=1)
    P = (X.real ** 2 + X.imag ** 2).astype(xp.float32)
    f = np.fft.fftfreq(n_a, 1.0 / fs)
    use = np.flatnonzero(np.abs(f) <= 0.5 * min(band_hz, 0.92 * fs))
    use = use[np.argsort(f[use])]
    P = xp.take(P, xp.asarray(use), axis=1)
    g = max(1, int(round(180e3 / (fs / n_a))))
    n_g = max(1, P.shape[1] // g)
    g = min(g, P.shape[1])
    G = P[:, : n_g * g].reshape(T, n_g, g).mean(axis=2)
    w = max(1, int(round(SMOOTH_S * fs / n_a)))
    w = min(w, T)
    Gs = _moving_mean(G, w, axis=0)                                  # (T - w + 1, n_g)
    floor_g = xp.percentile(Gs, 20, axis=0)
    floor = float(xp.percentile(floor_g, 25)) / _gamma_quantile(0.2, g * w)     # the mean noise power
    if not floor > 0:
        return empty
    thr = floor * (1.0 + sigma / math.sqrt(g * w))
    ex = (Gs / floor).max(axis=1)
    act = to_host((Gs > thr).any(axis=1))
    exh = to_host(ex)
    act_w = np.zeros(T, dtype=bool)
    act_w[w // 2: w // 2 + len(act)] = act
    exw = np.zeros(T)
    exw[w // 2: w // 2 + len(exh)] = exh
    if spans is not None:                                            # activity inside the given time only
        inside = np.zeros(T, dtype=bool)
        for a, b in spans:
            inside[max(0, int(a) // n_a): min(T, -(-int(b) // n_a))] = True
        act_w &= inside
    d = np.diff(np.concatenate([[0], act_w.astype(np.int8), [0]]))
    st, sp = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = []
    gap = SEG_GAP_S * fs / n_a
    for a, b in zip(st, sp):
        if runs and a - runs[-1][1] < gap:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    out = []
    pad, smin, smax, ov = (int(round(v * fs)) for v in (SEG_PAD_S, SEG_MIN_S, SEG_MAX_S, SEG_OVERLAP_S))
    N = len(iq)
    for a, b in runs:
        s0, s1 = a * n_a, b * n_a
        if s1 - s0 < smin:
            continue
        s0, s1 = max(0, s0 - pad), min(N, s1 + pad)
        pieces = [(s0, s1)] if spans is None else [(max(s0, int(x)), min(s1, int(y))) for x, y in spans
                                                   if min(s1, int(y)) - max(s0, int(x)) >= smin]
        for s0, s1 in pieces:
            p = s0
            while True:
                e = min(s1, p + smax)
                sc = float(np.sum(np.maximum(exw[p // n_a: max(p // n_a + 1, e // n_a)] - 1.0, 0.0)))
                out.append((p, e, sc))
                if e >= s1:
                    break
                p = e - ov
    n_runs = len(out)
    if not out:
        return Segments(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), 0, floor)
    out.sort(key=lambda r: -r[2])
    out = sorted(out[: int(max_segments)], key=lambda r: r[0])
    a = np.array(out)
    return Segments(a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2], n_runs, floor,
                    np.zeros(len(a), dtype=np.int64))


_SEGMENTS: OrderedDict = OrderedDict()        # (id(iq), ...) -> (iq, Segments): the last few cuts' segments


def _segments(iq, fs: float, band_hz: float, max_segments: int, spans) -> Segments:
    """find_segments of a 1-D cut, remembered for the last few cut arrays: LTE and NR uplink (each of its numerologies)
    ask for the segments of the same cut with the same band (emission_cut hands them the same array), and the result
    does not depend on the numerology. The array is held while its entry lives, so its id names it. Segments are
    read, never edited, by the front end and the searches."""
    sp = None if spans is None else tuple((int(a), int(b)) for a, b in spans)
    key = (id(iq), tuple(iq.shape), float(fs), float(band_hz), int(max_segments), sp)
    hit = _SEGMENTS.get(key)
    if hit is not None and hit[0] is iq:
        _SEGMENTS.move_to_end(key)
        return hit[1]
    seg = find_segments(iq, fs, band_hz, max_segments, spans=spans)
    _SEGMENTS[key] = (iq, seg)
    while len(_SEGMENTS) > 4:                    # cuts are up to MAX_CUT_SAMPLES complex samples (64 MB): keep few
        _SEGMENTS.popitem(last=False)
    return seg


def find_segments_batch(iq2, fs: float, band_hz: float, max_segments: int = MAX_SEGMENTS) -> Segments:
    """find_segments of every row of a (E, N) batch, concatenated (`em` = row)."""
    parts = [find_segments(iq2[e], fs, band_hz, max_segments) for e in range(iq2.shape[0])]
    em = np.concatenate([np.full(len(p.start), e, dtype=np.int64) for e, p in enumerate(parts)]) if parts else np.zeros(0, np.int64)
    cat = lambda k: np.concatenate([getattr(p, k) for p in parts]) if parts else np.zeros(0)  # noqa: E731
    return Segments(cat("start").astype(np.int64), cat("stop").astype(np.int64), cat("score"),
                    int(sum(p.n_runs for p in parts)), float(np.median([p.floor for p in parts])) if parts else 0.0, em)


# ============================================================================================ front end
@dataclass
class UlFront:
    num: Numerology
    fs: float                  # the canonical rate actually reached (Fourier resampling)
    bins: np.ndarray           # (K,) signed subcarrier bins of the grid columns (host, ascending)
    grid: object               # (B, S, K) complex64 FFT grid of every segment (xp)
    valid: np.ndarray          # (B, S) bool: window inside the segment and energy present (host)
    sym_t: np.ndarray          # (B, S) float: capture time (s, from the band's first sample) of each symbol's useful start
    pat_idx: np.ndarray        # (S,) int: index of each symbol inside its 0.5 ms CP pattern (0 = long CP)
    seg_t0: np.ndarray         # (B,) float: segment start (s)
    seg_t1: np.ndarray         # (B,) float
    cfo_hz: np.ndarray         # (B,) float: grid offset removed (fractional CFO, |.| <= scs / 2)
    cp_metric: np.ndarray      # (B,) float: CP correlation coefficient at the chosen timing
    floor: float               # noise power per RE of the grid
    seg: Segments = None
    meta: dict = field(default_factory=dict)

    @property
    def B(self) -> int:
        return int(self.grid.shape[0])

    @property
    def S(self) -> int:
        return int(self.grid.shape[1])

    @property
    def K(self) -> int:
        return int(self.grid.shape[2])


def front_end(iq, fs: float, band_hz: float, scs: float, seg: Segments | None = None, nfft: int | None = None,
              max_segments: int = MAX_SEGMENTS, spans=None, keep_samples: bool = False) -> UlFront | None:
    """Cut the active segments, resample each to nfft x scs, find its CP timing and grid offset (cp_sync, van de
    Beek over the 0.5 ms CP pattern), and extract its symbol grid (FFT windows CP / 2 inside the CP, the grid offset
    removed, the subcarriers inside band_hz). None when no segment was found. `spans`: the segments are taken only
    inside these sample intervals of a 1-D iq (find_segments; file mode, a track's own time). `keep_samples`: the segments'
    samples stay in meta["y"] (cp_evidence_many reads the cyclic prefixes from them; the caller drops them)."""
    xp = xp_of(iq)
    band_hz = float(min(band_hz, 0.95 * fs))
    if seg is None and spans is not None:
        if iq.ndim != 1:
            raise ValueError("spans need a 1-D record")
        seg = _segments(iq, fs, band_hz, max_segments, spans)
    if seg is None:
        seg = _segments(iq, fs, band_hz, max_segments, None) if iq.ndim == 1 else find_segments_batch(iq, fs, band_hz, max_segments)
    if len(seg.start) == 0:
        return None
    rows = seg.em if seg.em is not None else np.zeros(len(seg.start), dtype=np.int64)
    nfft = nfft or canonical_nfft(band_hz, scs)
    num = numerology(scs, nfft)
    fs_c = num.fs
    lens = seg.stop - seg.start
    Ln = int(lens.max())
    Lc = int(round(Ln * fs_c / fs))
    if Lc < 3 * num.period // num.n_half:
        return None
    B = len(seg.start)
    X = xp.zeros((B, Ln), dtype=xp.complex64)
    for i, (a, b) in enumerate(zip(seg.start, seg.stop)):
        X[i, : b - a] = iq[a:b] if iq.ndim == 1 else iq[int(rows[i]), a:b]
    if abs(fs - fs_c) > 1e-9 * fs_c:
        Y, fs_act = resample_to(X, fs, fs_c, method="fft", n_out=Lc)
    else:
        Y, fs_act = X, fs
    Y = Y.astype(xp.complex64)
    # zero the padding (Fourier resampling rings into it)
    nvalid = np.minimum(np.round(lens * fs_act / fs).astype(np.int64), Y.shape[1])
    mask = xp.arange(Y.shape[1])[None, :] < xp.asarray(nvalid)[:, None]
    Y = xp.where(mask, Y, 0).astype(xp.complex64)
    cs = cp_sync(Y, nfft, num.cp, fs_act)
    start = to_host(cs.start).astype(np.int64) - num.period            # one pattern earlier: no symbol is lost
    cfo = to_host(cs.cfo_hz).astype(np.float64)
    n_per = Y.shape[1] // num.period + 2
    n_sym = num.n_half * n_per
    kmax = int(math.floor(0.5 * band_hz / scs))
    kmax = min(kmax, nfft // 2 - 1)
    bins = np.arange(-kmax, kmax + 1, dtype=np.int64)
    backoff = int(num.cp[1]) // 2
    grid, valid = extract_symbols(Y, start, n_sym, nfft, num.cp, cfo_hz=cfo, fs=fs_act, first=0, backoff=backoff,
                                  used_bins=bins)
    e = (grid.real ** 2 + grid.imag ** 2).sum(axis=-1)
    lay = symbol_layout(n_sym, nfft, num.cp, 0)
    useful = start[:, None] + lay.useful_start[None, :]
    inside = (useful - backoff >= 0) & (useful + nfft <= nvalid[:, None])
    v = to_host(valid) & inside & (to_host(e) > 0)
    # crop to the symbols some segment holds
    any_v = np.flatnonzero(v.any(axis=0))
    if len(any_v) == 0:
        return None
    s0, s1 = int(any_v[0]), int(any_v[-1]) + 1
    s0 -= s0 % num.n_half                                               # keep the pattern phase of column 0
    grid, v, useful = grid[:, s0:s1], v[:, s0:s1], useful[:, s0:s1]
    pat_idx = (np.arange(s0, s1) % num.n_half).astype(np.int64)
    seg_t0 = seg.start / fs
    sym_t = seg_t0[:, None] + useful / fs_act
    # noise floor per RE: low percentiles over symbols, then over subcarriers
    E = (grid.real ** 2 + grid.imag ** 2).astype(xp.float32).reshape(-1, grid.shape[-1])
    rows = np.flatnonzero(v.reshape(-1))
    fl_k = xp.percentile(xp.take(E, xp.asarray(rows), axis=0), 20, axis=0)
    floor = float(xp.percentile(fl_k, 25)) / -math.log(0.8)          # one RE's power is exponential: mean = p20 / 0.223
    fe = UlFront(num, fs_act, bins, grid, v, sym_t, pat_idx, seg_t0, seg.stop / fs, cfo, to_host(cs.metric).astype(float),
                 max(floor, 1e-30), seg, {"nfft": nfft, "band_hz": band_hz, "useful": useful, **({"y": Y} if keep_samples else {})})
    return fe


# ============================================================================================ allocation hypotheses
@dataclass
class Hypotheses:
    b: np.ndarray              # (H,) segment
    s: np.ndarray              # (H,) symbol
    k0: np.ndarray             # (H,) first subcarrier (column of the grid)
    M: np.ndarray              # (H,) allocation width in subcarriers
    n_per_symbol: np.ndarray   # (B, S) hypotheses of each symbol

    def __len__(self):
        return len(self.b)


def _runs(mask_h: np.ndarray, min_len: int):
    """(lo, hi) runs of True in a 1-D host mask, holes of <= 2 False closed, runs shorter than min_len dropped."""
    m = mask_h.copy()
    m[1:-1] |= m[:-2] & m[2:]
    m[1:-2] |= m[:-3] & m[3:]
    m[2:-1] |= m[:-3] & m[3:]
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    st, sp = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(st, sp) if b - a >= min_len]


def occupied(fe: UlFront, n_avg: int | None = None):
    """Occupied-subcarrier masks: per symbol (average over the n_avg symbols around it, default one 0.5 ms pattern,
    and over 3 subcarriers), and per segment (all its valid symbols). Host (B, S, K) and (B, K) bool."""
    xp = xp_of(fe.grid)
    n_avg = n_avg or fe.num.n_half
    E = (fe.grid.real ** 2 + fe.grid.imag ** 2).astype(xp.float32)
    vx = xp.asarray(fe.valid).astype(xp.float32)
    E = E * vx[:, :, None]
    h = n_avg // 2
    Ep = xp.concatenate([xp.zeros((fe.B, h, fe.K), xp.float32), E, xp.zeros((fe.B, n_avg - h - 1, fe.K), xp.float32)], axis=1)
    Vp = xp.concatenate([xp.zeros((fe.B, h), xp.float32), vx, xp.zeros((fe.B, n_avg - h - 1), xp.float32)], axis=1)
    Es = _moving_mean(Ep, n_avg, axis=1) * n_avg
    Vs = _moving_mean(Vp, n_avg, axis=1) * n_avg
    Es = Es / xp.maximum(Vs, 1)[:, :, None]
    Es3 = _moving_mean(xp.concatenate([Es[:, :, :1], Es, Es[:, :, -1:]], axis=2), 3, axis=2)
    thr = fe.floor * (1.0 + OCC_SIGMA / xp.sqrt(xp.maximum(Vs, 1) * 3.0))
    m_sym = Es3 > thr[:, :, None]
    nv = xp.maximum(vx.sum(axis=1), 1)
    Eseg = E.sum(axis=1) / nv[:, None]
    Eseg3 = _moving_mean(xp.concatenate([Eseg[:, :1], Eseg, Eseg[:, -1:]], axis=1), 3, axis=1)
    m_seg = Eseg3 > (fe.floor * (1.0 + OCC_SIGMA / xp.sqrt(nv * 3.0)))[:, None]
    return to_host(m_sym), to_host(m_seg)


def allocation_hypotheses(fe: UlFront, allowed_M, jitter_small: int = 2, small_M: int = 24, min_run: int = 6,
                          max_per_symbol: int = MAX_HYP_PER_SYMBOL) -> Hypotheses:
    """(k0, M) hypotheses of every valid symbol: for every run of occupied subcarriers (the symbol's 0.5 ms
    neighbourhood, and the whole segment) and every allowed width M within 8 subcarriers of the run width (or the
    largest allowed width below it), the allocation aligned on the run's low edge, on its high edge and centred;
    widths <= small_M (table sequences, no tolerance to a shift) also +-jitter_small subcarriers."""
    allowed = np.asarray(sorted(int(m) for m in allowed_M))
    m_sym, m_seg = occupied(fe)
    K = fe.K
    seg_runs = [_runs(m_seg[b], min_run) for b in range(fe.B)]
    bb, ss, kk, mm = [], [], [], []
    nps = np.zeros((fe.B, fe.S), dtype=np.int64)
    cache: dict = {}
    for b in range(fe.B):
        for s in np.flatnonzero(fe.valid[b]):
            runs = _runs(m_sym[b, s], min_run)
            key = (tuple(runs), tuple(seg_runs[b]))
            if key not in cache:
                hy = []
                for lo, hi in list(dict.fromkeys(runs + seg_runs[b])):
                    w = hi - lo
                    ms = allowed[(allowed >= w - 8) & (allowed <= w + 8)]
                    if len(ms) == 0:
                        below = allowed[allowed <= w + 8]
                        ms = below[-1:] if len(below) else ms
                    for M in ms:
                        M = int(M)
                        if M > K:
                            continue
                        starts = {lo, hi - M, (lo + hi - M) // 2}
                        if M <= small_M:
                            starts = {k + d for k in starts for d in range(-jitter_small, jitter_small + 1)}
                        for k0 in sorted(starts):
                            k0 = min(max(int(k0), 0), K - M)
                            hy.append((k0, M))
                hy = list(dict.fromkeys(hy))[:max_per_symbol]
                cache[key] = hy
            for k0, M in cache[key]:
                bb.append(b)
                ss.append(int(s))
                kk.append(k0)
                mm.append(M)
            nps[b, s] = len(cache[key])
    a = lambda v: np.asarray(v, dtype=np.int64)  # noqa: E731
    return Hypotheses(a(bb), a(ss), a(kk), a(mm), nps)


# ============================================================================================ RS tests
@dataclass
class RsScores:
    lam: np.ndarray            # (H, T) -ln p0 per hypothesis and template (host)
    tap: np.ndarray            # (H, T) first tap of the best window
    frac: np.ndarray           # (H, T) energy fraction in the best window
    twin: np.ndarray           # (H, T) energy fraction in the window half the taps away (= frac for a comb-2 input)
    L: np.ndarray              # (H,) RS length
    W: np.ndarray              # (H,) window
    T: int                     # label columns (templates of a width a hypothesis does not have keep lam 0)
    n_templates: np.ndarray    # (H,) templates of each hypothesis' width


def _gather_cols(grid, b, s, cols):
    """grid[b[h], s[h], cols[h, :]] -> (H, L)."""
    xp = xp_of(grid)
    B, S, K = grid.shape
    flat = grid.reshape(B * S, K)
    rows = xp.asarray(b * S + s)
    return xp.take_along_axis(flat[rows], xp.asarray(cols), axis=1)


def rs_scores(fe: UlFront, hyp: Hypotheses, bank, n_labels: int, spacing: int = 1, offset: int = 0,
              max_elems: int = 1 << 23) -> RsScores:
    """The RS test of every hypothesis against every template of its width. `bank(M)` -> (templates (T_M, L) host
    complex, labels (T_M,) column of each template in a common label space of n_labels) for values on subcarriers
    k0 + offset + spacing n, n < L. Columns a width does not have keep lam 0. Host score matrices."""
    xp = xp_of(fe.grid)
    if xp is not np:                     # phase 8F2: on the device one search is the one-job case of rs_scores_many
        return rs_scores_many([(fe, hyp)], bank, n_labels, spacing, offset, max_elems)[0]
    F = fft_of(fe.grid)
    H = len(hyp)
    Ts = {int(M): bank(int(M)) for M in np.unique(hyp.M)} if H else {}
    lam = np.zeros((H, n_labels))
    tap = np.zeros((H, n_labels), dtype=np.int64)
    frac = np.zeros((H, n_labels))
    twin = np.zeros((H, n_labels))
    Lh = np.zeros(H, dtype=np.int64)
    Wh = np.zeros(H, dtype=np.int64)
    nT = np.zeros(H, dtype=np.int64)
    for M, (tpl_h, lab) in Ts.items():
        idx = np.flatnonzero(hyp.M == M)
        T, L = tpl_h.shape
        lab = np.asarray(lab, dtype=np.int64)
        W = rs_window(L, spacing, fe.num.scs)
        tpl = xp.asarray(np.conj(tpl_h).astype(np.complex64))
        cols = hyp.k0[idx, None] + offset + spacing * np.arange(L)[None, :]
        ok = cols.max(axis=1) < fe.K
        Lh[idx], Wh[idx], nT[idx] = L, W, T
        step = max(1, max_elems // (T * L))
        for c0 in range(0, len(idx), step):
            ii = idx[c0: c0 + step]
            Y = _gather_cols(fe.grid, hyp.b[ii], hyp.s[ii], np.minimum(cols[c0: c0 + step], fe.K - 1))
            Yn = Y / (xp.abs(Y) + np.float32(1e-20))
            Yn = Yn * xp.asarray(_rayleigh(len(ii), L, ("rs", int(M), spacing, offset, int(c0))))
            Z = F.ifft(Yn[:, None, :] * tpl[None, :, :], axis=-1)
            P = (Z.real ** 2 + Z.imag ** 2).astype(xp.float32)
            tot = P.sum(axis=-1, keepdims=True)
            P = P / xp.maximum(tot, np.float32(1e-30))
            Pc = xp.concatenate([P, P[..., : W - 1]], axis=-1) if W > 1 else P
            C = xp.cumsum(Pc, axis=-1, dtype=xp.float32)
            C = xp.concatenate([xp.zeros(C.shape[:-1] + (1,), xp.float32), C], axis=-1)
            S_ = C[..., W: W + L] - C[..., 0: L]
            best = xp.argmax(S_, axis=-1)
            Fv = xp.take_along_axis(S_, best[..., None], axis=-1)[..., 0]
            Tv = xp.take_along_axis(S_, ((best + L // 2) % L)[..., None], axis=-1)[..., 0]
            Fh, bh = to_host(Fv).astype(np.float64), to_host(best).astype(np.int64)
            okc = ok[c0: c0 + step]
            Fh[~okc] = 0.0
            lh = rs_lambda(Fh, W, L)
            lh[~okc] = 0.0
            frac[np.ix_(ii, lab)] = Fh
            twin[np.ix_(ii, lab)] = to_host(Tv).astype(np.float64)
            tap[np.ix_(ii, lab)] = bh
            lam[np.ix_(ii, lab)] = lh
    return RsScores(lam, tap, frac, twin, Lh, Wh, n_labels, nT)


def comb_scores(fe: UlFront, hyp: Hypotheses):
    """-ln p of "one comb carries the energy, the other is empty" for every hypothesis and both combs: (H, 2) host
    (column c: the RS on subcarriers k0 + c + 2n, the other comb k0 + 1 - c + 2n), and the energy ratio (H, 2). The
    RS comb must carry its energy spread over its subcarriers (participation ratio (sum e)^2 / (L sum e^2) >=
    COMB_SPREAD: about 1 for a flat RS, 0.5 for Rayleigh fading or noise, n / L for n tones): a narrowband signal or a
    tone sitting on one comb is not a comb reference signal (a condition: it only removes detections)."""
    xp = xp_of(fe.grid)
    if xp is not np:                     # phase 8F2: on the device one search is the one-job case of comb_scores_many
        return comb_scores_many([(fe, hyp)])[0]
    H = len(hyp)
    lam = np.zeros((H, 2))
    ratio = np.ones((H, 2))
    for M in np.unique(hyp.M):
        idx = np.flatnonzero(hyp.M == M)
        L = int(M) // 2
        if L < 3:
            continue
        cols = hyp.k0[idx, None] + np.arange(2 * L)[None, :]
        Y = _gather_cols(fe.grid, hyp.b[idx], hyp.s[idx], np.minimum(cols, fe.K - 1))
        P = (Y.real ** 2 + Y.imag ** 2).astype(xp.float32)
        e0 = to_host(P[:, 0::2].sum(axis=1)).astype(np.float64)
        e1 = to_host(P[:, 1::2].sum(axis=1)).astype(np.float64)
        q0 = to_host((P[:, 0::2] ** 2).sum(axis=1)).astype(np.float64)
        q1 = to_host((P[:, 1::2] ** 2).sum(axis=1)).astype(np.float64)
        for c, (rs, other, q) in enumerate(((e0, e1, q0), (e1, e0, q1))):
            R = other / np.maximum(rs, 1e-30)
            ratio[idx, c] = R
            spread = rs * rs / np.maximum(L * q, 1e-30) >= COMB_SPREAD
            lam[idx, c] = np.where(spread, np.clip(-log_f_cdf(R, 2 * L), 0.0, 1e4), 0.0)
    return lam, ratio


# ============================================================================================ many front ends at once (phase 8F2)
def _rayleigh_table(n: int, L: int, M: int, spacing: int, offset: int, step: int) -> np.ndarray:
    """The Rayleigh magnitudes rs_scores gives n hypotheses of width M of ONE search (chunks of `step` from c0 = 0, each
    chunk its own seeded draw): (n, L) float32, row i the magnitudes of that search's i-th hypothesis of this width."""
    if n <= step:
        return _rayleigh(n, L, ("rs", int(M), spacing, offset, 0))
    return np.concatenate([_rayleigh(min(step, n - c0), L, ("rs", int(M), spacing, offset, int(c0))) for c0 in range(0, n, step)])


def _rs_lambda_xp(F, W: int, L: int):
    """rs_lambda on the device (the same float64 formula: log of the binomial sum in log space; rounding of the device's
    log / exp only)."""
    xp = xp_of(F)
    F = xp.clip(F, 1e-300, 1.0 - 1e-16)
    i = np.arange(int(W), dtype=np.float64)
    lc = xp.asarray(math.lgamma(L) - np.array([math.lgamma(k + 1) + math.lgamma(L - k) for k in range(int(W))]))
    t = lc + xp.asarray(i) * xp.log(F)[..., None] + xp.asarray(L - 1 - i) * xp.log1p(-F)[..., None]
    m = t.max(axis=-1)
    lp = math.log(L) + m + xp.log(xp.exp(t - m[..., None]).sum(axis=-1))
    return xp.clip(-lp, 0.0, 1e4)


def rs_scores_many(jobs: list, bank, n_labels: int, spacing: int = 1, offset: int = 0, max_elems: int = 1 << 23) -> list:
    """rs_scores of many searches at once: jobs [(fe, hyp)] (each front end and its hypotheses, one search each), the
    same bank / labels / comb for all. For every width, the hypotheses of every search are gathered from their own
    grids, given the Rayleigh magnitudes they get alone (_rayleigh_table: keyed by the search's own chunks), and tested
    in one pass (in pieces of max_elems; each hypothesis' arithmetic is its own, so the pieces do not matter); the best
    windows of every hypothesis of a width come back in ONE read. Each job's RsScores equals rs_scores(fe, hyp, ...)
    alone (to rounding: the device's FFT of a batch)."""
    if not jobs:
        return []
    xp = xp_of(jobs[0][0].grid)
    F = fft_of(jobs[0][0].grid)
    outs = []
    for fe, hyp in jobs:
        H = len(hyp)
        outs.append({"lam": np.zeros((H, n_labels)), "tap": np.zeros((H, n_labels), dtype=np.int64), "frac": np.zeros((H, n_labels)),
                     "twin": np.zeros((H, n_labels)), "L": np.zeros(H, dtype=np.int64), "W": np.zeros(H, dtype=np.int64),
                     "nT": np.zeros(H, dtype=np.int64)})
    widths = sorted({int(M) for _, hyp in jobs if len(hyp) for M in np.unique(hyp.M)})
    for M in widths:
        tpl_h, lab = bank(int(M))
        T, L = tpl_h.shape
        lab = np.asarray(lab, dtype=np.int64)
        tpl = xp.asarray(np.conj(tpl_h).astype(np.complex64))
        step = max(1, max_elems // (T * L))
        Ys, Rs, parts = [], [], []                                        # per job: (job, idx, ok)
        for j, (fe, hyp) in enumerate(jobs):
            if not len(hyp):
                continue
            idx = np.flatnonzero(hyp.M == M)
            if not len(idx):
                continue
            W = rs_window(L, spacing, fe.num.scs)
            cols = hyp.k0[idx, None] + offset + spacing * np.arange(L)[None, :]
            ok = cols.max(axis=1) < fe.K
            Ys.append(_gather_cols(fe.grid, hyp.b[idx], hyp.s[idx], np.minimum(cols, fe.K - 1)))
            Rs.append(_rayleigh_table(len(idx), L, M, spacing, offset, step))
            parts.append((j, idx, ok, W))
            o = outs[j]
            o["L"][idx], o["W"][idx], o["nT"][idx] = L, W, T
        if not parts:
            continue
        Wset = {p[3] for p in parts}
        Y = xp.concatenate(Ys, axis=0) if len(Ys) > 1 else Ys[0]
        Rm = xp.asarray(np.concatenate(Rs, axis=0) if len(Rs) > 1 else Rs[0])
        n_all = int(Y.shape[0])
        packs = []
        for W in sorted(Wset):                                            # one window per scs (rs_window): usually one
            rows = np.concatenate([np.arange(sum(len(p[1]) for p in parts[:k]), sum(len(p[1]) for p in parts[:k + 1]))
                                   for k, p in enumerate(parts) if p[3] == W])
            for c0 in range(0, len(rows), step):
                rr = xp.asarray(rows[c0: c0 + step])
                Yc = Y[rr]
                Yn = Yc / (xp.abs(Yc) + np.float32(1e-20))
                Yn = Yn * Rm[rr]
                Z = F.ifft(Yn[:, None, :] * tpl[None, :, :], axis=-1)
                P = (Z.real ** 2 + Z.imag ** 2).astype(xp.float32)
                tot = P.sum(axis=-1, keepdims=True)
                P = P / xp.maximum(tot, np.float32(1e-30))
                Pc = xp.concatenate([P, P[..., : W - 1]], axis=-1) if W > 1 else P
                C = xp.cumsum(Pc, axis=-1, dtype=xp.float32)
                C = xp.concatenate([xp.zeros(C.shape[:-1] + (1,), xp.float32), C], axis=-1)
                S_ = C[..., W: W + L] - C[..., 0: L]
                best = xp.argmax(S_, axis=-1)
                Fv = xp.take_along_axis(S_, best[..., None], axis=-1)[..., 0]
                Tv = xp.take_along_axis(S_, ((best + L // 2) % L)[..., None], axis=-1)[..., 0]
                # on the device the p-value of every (hypothesis, template) is computed there too (rs_lambda's
                # formula in float64; NumPy: rs_lambda itself on the host); frac / twin travel as the float32 they are
                okr = xp.asarray(np.concatenate([p[2] for p in parts])[rows[c0: c0 + step]])
                Fz = xp.where(okr[:, None], Fv, np.float32(0.0))
                lam_d = None if xp is np else xp.where(okr[:, None], _rs_lambda_xp(Fz.astype(xp.float64), W, L), 0.0)
                packs.append((rows[c0: c0 + step], Fz, best.astype(xp.int32), Tv.astype(xp.float32), lam_d))
        cat = (lambda k: xp.concatenate([p[k] for p in packs], axis=0)) if len(packs) > 1 else (lambda k: packs[0][k])
        if xp is np:
            Fh_all, B_all, T_all, L_all = cat(1), cat(2), cat(3), None
        else:                                                             # the one read of this width: raw bytes of
            parts_d = [xp.ascontiguousarray(cat(4)), xp.ascontiguousarray(cat(1)),   # lambda (f8), frac, twin (f4), tap (i4)
                       xp.ascontiguousarray(cat(3)), xp.ascontiguousarray(cat(2))]
            raw = to_host(xp.concatenate([a.reshape(-1).view(xp.uint8) for a in parts_d]))
            n8, n4 = parts_d[0].size * 8, parts_d[1].size * 4
            L_all = raw[:n8].view(np.float64).reshape(-1, T)
            Fh_all = raw[n8: n8 + n4].view(np.float32).reshape(-1, T)
            T_all = raw[n8 + n4: n8 + 2 * n4].view(np.float32).reshape(-1, T)
            B_all = raw[n8 + 2 * n4:].view(np.int32).reshape(-1, T)
        order = np.concatenate([p[0] for p in packs])
        Fall, Ball, Tall = (np.empty((n_all, T)), np.empty((n_all, T), dtype=np.int64), np.empty((n_all, T)))
        Fall[order], Ball[order], Tall[order] = (np.asarray(Fh_all, dtype=np.float64), np.asarray(B_all).astype(np.int64),
                                                 np.asarray(T_all, dtype=np.float64))
        if L_all is not None:
            Lall = np.empty((n_all, T))
            Lall[order] = L_all
        a = 0
        for j, idx, ok, W in parts:
            sl = slice(a, a + len(idx))
            a += len(idx)
            Fh, bh = Fall[sl].copy(), Ball[sl]                             # (n, T) each
            Fh[~ok] = 0.0
            if L_all is None:
                lh = rs_lambda(Fh, W, L)
                lh[~ok] = 0.0
            else:
                lh = Lall[sl]
            o = outs[j]
            o["frac"][np.ix_(idx, lab)] = Fh
            o["twin"][np.ix_(idx, lab)] = Tall[sl]
            o["tap"][np.ix_(idx, lab)] = bh
            o["lam"][np.ix_(idx, lab)] = lh
    return [RsScores(o["lam"], o["tap"], o["frac"], o["twin"], o["L"], o["W"], n_labels, o["nT"]) for o in outs]


def comb_scores_many(jobs: list) -> list:
    """comb_scores of many searches at once (jobs [(fe, hyp)]): per width, the comb energies of every hypothesis of every
    search in one pass and one read; each job's (lam, ratio) equals comb_scores(fe, hyp) alone."""
    if not jobs:
        return []
    xp = xp_of(jobs[0][0].grid)
    outs = [(np.zeros((len(hyp), 2)), np.ones((len(hyp), 2))) for _, hyp in jobs]
    widths = sorted({int(M) for _, hyp in jobs if len(hyp) for M in np.unique(hyp.M)})
    for M in widths:
        L = int(M) // 2
        if L < 3:
            continue
        parts, sums = [], []
        for j, (fe, hyp) in enumerate(jobs):
            if not len(hyp):
                continue
            idx = np.flatnonzero(hyp.M == M)
            if not len(idx):
                continue
            cols = hyp.k0[idx, None] + np.arange(2 * L)[None, :]
            Y = _gather_cols(fe.grid, hyp.b[idx], hyp.s[idx], np.minimum(cols, fe.K - 1))
            P = (Y.real ** 2 + Y.imag ** 2).astype(xp.float32)
            sums.append(xp.stack([P[:, 0::2].sum(axis=1), P[:, 1::2].sum(axis=1), (P[:, 0::2] ** 2).sum(axis=1),
                                  (P[:, 1::2] ** 2).sum(axis=1)]).astype(xp.float64))
            parts.append((j, idx))
        if not parts:
            continue
        Hh = to_host(xp.concatenate(sums, axis=1)) if len(sums) > 1 else to_host(sums[0])     # the one read
        a = 0
        for j, idx in parts:
            e0, e1, q0, q1 = (Hh[k, a: a + len(idx)] for k in range(4))
            a += len(idx)
            lam, ratio = outs[j]
            for c, (rs, other, q) in enumerate(((e0, e1, q0), (e1, e0, q1))):
                R = other / np.maximum(rs, 1e-30)
                ratio[idx, c] = R
                spread = rs * rs / np.maximum(L * q, 1e-30) >= COMB_SPREAD
                lam[idx, c] = np.where(spread, np.clip(-log_f_cdf(R, 2 * L), 0.0, 1e4), 0.0)
    return outs


def best_per_symbol(fe: UlFront, hyp: Hypotheses, lam: np.ndarray):
    """max over the hypotheses of each symbol: (B, S, T) best -ln p and (B, S, T) index of the hypothesis."""
    T = lam.shape[1]
    if len(hyp) == 0:
        return np.zeros((fe.B, fe.S, T)), np.full((fe.B, fe.S, T), -1, dtype=np.int64)
    flat, farg = keyed_max(hyp.b * fe.S + hyp.s, lam, fe.B * fe.S)
    return flat.reshape(fe.B, fe.S, T), farg.reshape(fe.B, fe.S, T)


def keyed_max(key: np.ndarray, val: np.ndarray, n_keys: int):
    """Per key k and column t: the largest val[i, t] over the rows i with key[i] = k when it is above 0 (else 0), and
    the FIRST such row (else -1); val (n,) or (n, T) float64 (host). Exactly what the loop "a row replaces the kept one
    when strictly larger, starting from 0 / -1" gives, in array operations (phase 8F2: that loop over every hypothesis
    was Python; max and first index are exact, so the result is the loop's bit for bit)."""
    v = np.asarray(val, dtype=np.float64)
    one = v.ndim == 1
    v2 = v[:, None] if one else v
    key = np.asarray(key, dtype=np.int64)
    best = np.zeros((int(n_keys), v2.shape[1]))
    np.fmax.at(best, key, v2)                                     # NaN never replaces (the loop: NaN > x is False)
    hit = (v2 == best[key]) & (v2 > 0)
    big = np.iinfo(np.int64).max
    first = np.full(best.shape, big, dtype=np.int64)
    np.minimum.at(first, key, np.where(hit, np.arange(len(key), dtype=np.int64)[:, None], big))
    arg = np.where(first == big, -1, first)
    return (best[:, 0], arg[:, 0]) if one else (best, arg)


@lru_cache(maxsize=8)
def allowed_widths(max_rb: int) -> tuple:
    """Subcarrier widths 12 n with n = 2^a 3^b 5^c <= max_rb (DFT-spread allocations: TS 36.213 8.1.1 / TS 38.214
    6.1.2.2, the transform-precoder sizes of TS 36.211 5.3.3 / TS 38.211 6.3.1.4)."""
    out = []
    for n in range(1, max_rb + 1):
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            out.append(12 * n)
    return tuple(out)


# ============================================================================================ against signals that are not noise (phase 17V)
# The p-values above are those of noise (or of any signal with random phases on its subcarriers). A clock, a comb of
# lines, a chirp or an FM carrier is neither. Two things every uplink burst has by the standard and those do not are
# tested on the matches that would otherwise verify, each with a bound of its own under the alternative it excludes:
#   * the cyclic prefix (cp_evidence_many: TS 36.211 5.6): the last N_CP samples of every symbol are sent before it. A
#     signal that does not repeat itself 1 / SCS later has phases there that have nothing to do with each other;
#   * the data between the reference symbols (contrast_many: TS 38.211 6.4.1.1.3): only the DM-RS symbols of a PUSCH
#     leave every second subcarrier empty, the symbols between them fill them all. A comb of lines is there all the time.
def log10_coherence_tail(e, c_abs: float) -> float:
    """log10 of a bound on P(|sum_i a_i exp(j phi_i)| >= c_abs) for independent uniform phases phi_i and any |a_i| <= e_i.
    E I0(k |S|) = prod I0(k |a_i|) (the phases average out one after the other), so by Markov the probability is at most
    prod I0(k e_i) / I0(k c_abs) for every k > 0; the smallest over a grid of k is taken."""
    from scipy import special
    e = np.asarray(e, dtype=np.float64)
    e = e[e > 0]
    if not len(e) or c_abs <= 0:
        return 0.0
    m = float(e.max())
    e, c = e / m, min(float(c_abs) / m, float(e.sum() / m))
    k = np.geomspace(0.05, 200.0, 160)
    ln_i0 = lambda x: np.log(special.ive(0, x)) + x  # noqa: E731
    return min(0.0, float((ln_i0(k[:, None] * e[None, :]).sum(axis=1) - ln_i0(k * c)).min()) / math.log(10))


def log10_ratio_tail(t: float, n1: float, n2: float, two: bool = False) -> float:
    """log10 of the Chernoff bound on P(ln(m1 / m2) >= t) where m1, m2 are the means of n1 and n2 independent exponentials
    of one and the same mean (whatever it is); `two`: m1 and m2 each the ratio of two such means (numbers n1 : n1 and n2 :
    n2) with one and the same true ratio. min over s of E exp(s ln(m1 / m2)) exp(-s t), 0 < s < n2 (two: < min(n1, n2))."""
    from scipy import special
    if not t > 0 or min(n1, n2) <= 0:
        return 0.0
    g = special.gammaln
    s = np.linspace(0.0, min(n1, n2) if two else n2, 400, endpoint=False)[1:]
    v = g(n1 + s) + g(n2 - s) - g(n1) - g(n2) - s * t
    v = v + (g(n1 - s) + g(n2 + s) - g(n1) - g(n2) if two else s * math.log(n2 / n1))
    return min(0.0, float(v.min()) / math.log(10))


def cp_evidence_many(jobs: list) -> list:
    """The cyclic prefix of given symbols, inside given subcarriers: jobs [(fe, b, s0, n_sym, k0, M, group)], b / s0 / k0
    / M / group arrays of one entry per item (n_sym symbols from s0 in segment b, the subcarriers k0 .. k0 + M - 1); the
    items of one group (0, 1, ..) are one match: the two slots of a subframe, each with its own allocation. With a the N_CP
    samples before a symbol's useful part and d the last N_CP samples of it, both restricted to the band, the symbol's
    product is c = sum conj(a) d (the grid offset removed) and its energy e = (|a|^2 + |d|^2) / 2 >= |c|. Per job
    (log10 p, coherence |sum c| / sum e) per group: p from log10_coherence_tail over the |c| as they are, the symbols'
    phases independent and uniform for a signal that has no cyclic prefix. Every job's sums are made on the device, one read for all."""
    out = [(np.zeros(0), np.zeros(0))] * len(jobs)
    packs, xp = [], None
    for j, (fe, b, s0, n_sym, k0, M, _) in enumerate(jobs):
        R = len(b)
        if not R:
            continue
        if "y" not in fe.meta:                             # a front end made without its samples: nothing can be said
            out[j] = (np.zeros(R), np.zeros(R))
            continue
        y = fe.meta["y"]
        xp = xp_of(y)
        N, c, S = fe.num.nfft, int(fe.num.cp[1]), fe.S
        ss = np.asarray(s0)[:, None] + np.arange(int(n_sym))[None, :]                          # (R, n)
        bb = np.broadcast_to(np.asarray(b)[:, None], ss.shape)
        ok = (ss >= 0) & (ss < S)
        ok &= fe.valid[bb, np.clip(ss, 0, S - 1)]
        u = fe.meta["useful"][bb, np.clip(ss, 0, S - 1)]
        ok &= (u - c >= 0) & (u + N <= int(y.shape[1]))
        u = np.where(ok, u, c)
        at = xp.asarray(bb * int(y.shape[1]) + u)[:, :, None] + xp.arange(-c, 0)[None, None, :]
        flat = y.reshape(-1)
        a, d = flat[at], flat[at + N]                                                          # (R, n, c)
        # the projection on the subcarriers k0 .. k0 + M - 1 as a (c, c) matrix per item: sum_k exp(2 pi j k (n - m) / N)
        lag = np.arange(c)[:, None] - np.arange(c)[None, :]
        off = np.array([fe.cfo_hz[int(i)] for i in b]) / fe.num.scs
        mid = fe.bins[np.asarray(k0)] + off + 0.5 * (np.asarray(M) - 1)
        den = np.sin(np.pi * lag / N)
        with np.errstate(divide="ignore", invalid="ignore"):
            dk = np.where(lag == 0, np.asarray(M, dtype=float)[:, None, None], np.sin(np.pi * np.asarray(M)[:, None, None] * lag / N) / den)
        P = xp.asarray((dk * np.exp(2j * np.pi * mid[:, None, None] * lag / N)).astype(np.complex64))        # (R, c, c)
        Pd, Pa = xp.matmul(d, xp.swapaxes(P, 1, 2)), xp.matmul(a, xp.swapaxes(P, 1, 2))
        cc = (xp.conj(a) * Pd).sum(axis=2) * xp.asarray(np.exp(-2j * np.pi * off).astype(np.complex64))[:, None]
        ea, ed = (xp.conj(a) * Pa).sum(axis=2).real, (xp.conj(d) * Pd).sum(axis=2).real
        w = xp.asarray(ok)
        packs.append((j, R, xp.stack([cc.real * w, cc.imag * w, 0.5 * (ea + ed) * w]).astype(xp.float32).reshape(-1)))
    if not packs:
        return out
    raw = to_host(xp.concatenate([p[2] for p in packs]) if len(packs) > 1 else packs[0][2]).astype(np.float64)          # the one read
    i = 0
    for j, R, h in packs:
        cr, ci, e = raw[i: i + len(h)].reshape(3, R, -1)
        i += len(h)
        g, c = np.asarray(jobs[j][6]), cr + 1j * ci
        lp, rho = np.zeros(int(g.max()) + 1), np.zeros(int(g.max()) + 1)
        for k in range(len(lp)):
            ck, tot = c[g == k].reshape(-1), abs(c[g == k].sum())
            lp[k], rho[k] = log10_coherence_tail(np.abs(ck), tot), tot / max(e[g == k].sum(), 1e-30)
        out[j] = (lp, rho)
    return out


CONTRAST_GATE_LOG10 = -4.0     # the ratio of the two combs changes between data and reference symbols at this level
SLOT_REACH = (4, 12)           # symbols before the first DM-RS / from it on that a 14-symbol slot with l0 <= 3 cannot hold


def contrast_many(jobs: list) -> list:
    """Is the comb only in the reference symbols? jobs [(fe, items)], items [(b, s0, pattern, k0, M, comb)]: a match of a
    comb pattern (offsets `pattern` from symbol s0) on the subcarriers k0 .. k0 + M - 1, the reference signal on k0 + comb
    + 2 n. The comb the reference leaves empty holds noise there and data in the symbols between; lines that are always
    there have one level in both. Per item (log10 p, R1, R2): p = P(the mean level of the empty comb in the symbols
    between, over that in the reference symbols, >= the measured) for one true level (log10_ratio_tail), or, twice the
    smaller, over that in the reference symbols and the symbols the slot cannot reach (before SLOT_REACH[0], from
    SLOT_REACH[1] on, at most a slot's length: empty around a burst). R = level of the empty comb / level of the reference's
    comb, in the symbols between (R1) and in the reference symbols (R2). 0.0 when the ratio itself did not change (one true
    ratio, any gain per symbol: p > CONTRAST_GATE_LOG10), or when fewer than half of the symbols between were measured.
    A fourth value is how large the comb test itself comes out on this signal where no reference is: per symbol between, the larger -ln p of
    the two combs less ln 2 is exponential with mean 1 for independent carriers (two complementary p); a keyed signal's carriers are lines or
    the sidebands of a few bits, and its figures are several times that, in the pattern's symbols as well. The mean over those symbols, one
    standard deviation of such a mean taken off, at least 1."""
    out = [[] for _ in jobs]
    packs, xp = [], None
    for j, (fe, items) in enumerate(jobs):
        if not items:
            continue
        xp = xp_of(fe.grid)
        lo, hi = -SLOT_REACH[0] - 10, SLOT_REACH[1] + 11
        o = np.arange(lo, hi)
        mx = max(int(it[4]) for it in items)
        M = np.array([it[4] for it in items])
        bb = np.array([it[0] for it in items])[:, None]
        ss = np.array([it[1] for it in items])[:, None] + o[None, :]
        k = np.array([it[3] for it in items])[:, None] + np.arange(mx)[None, :]
        inside = np.arange(mx)[None, :] < M[:, None]
        comb = (np.arange(mx)[None, :] % 2) == np.array([it[5] for it in items])[:, None]
        role = np.full((len(items), len(o)), 0, dtype=np.int8)              # 1 reference, 2 between, 3 out of reach
        role[:, (o <= -SLOT_REACH[0]) | (o >= SLOT_REACH[1])] = 3
        for i, it in enumerate(items):
            role[i, -lo: -lo + it[2][-1] + 1] = 2
            role[i, -lo + np.asarray(it[2])] = 1
        sc = np.clip(ss, 0, fe.S - 1)
        role[(ss != sc) | ~fe.valid[bb, sc]] = 0
        flat = fe.grid.reshape(fe.B * fe.S, fe.K)
        Y = flat[xp.asarray(bb * fe.S + sc)[:, :, None], xp.asarray(np.minimum(k, fe.K - 1))[:, None, :]]
        P = (Y.real ** 2 + Y.imag ** 2).astype(xp.float32)
        rs = (P * xp.asarray((inside & comb).astype(np.float32))[:, None, :]).sum(axis=2)
        ot = (P * xp.asarray((inside & ~comb).astype(np.float32))[:, None, :]).sum(axis=2)
        w = [xp.asarray((role == r).astype(np.float32)) for r in (1, 2, 3)]
        packs.append((j, role, xp.stack([(rs * w[0]).sum(axis=1), (rs * w[1]).sum(axis=1), (ot * w[0]).sum(axis=1),
                                         (ot * w[1]).sum(axis=1), (ot * w[2]).sum(axis=1)]).reshape(-1),
                      xp.stack([rs, ot]).reshape(-1)))
    if not packs:
        return out
    raw = to_host(xp.concatenate([v for p in packs for v in p[2:]])).astype(np.float64)          # the one read
    i = 0
    for j, role, h, each in packs:
        rs_d, rs_b, o_d, o_b, o_f = np.maximum(raw[i: i + len(h)].reshape(5, -1), 1e-30)
        i += len(h)
        on, off = np.maximum(raw[i: i + len(each)].reshape(2, *role.shape), 1e-30)
        i += len(each)
        for r, it in enumerate(jobs[j][1]):
            nd, nb, nf = (int((role[r] == x).sum()) for x in (1, 2, 3))
            L = int(it[4]) // 2
            if nd < len(it[2]) or 2 * nb < it[2][-1] + 1 - len(it[2]):
                out[j].append((0.0, 0.0, 0.0, 1.0))
                continue
            R1, R2 = float(o_b[r] / rs_b[r]), float(o_d[r] / rs_d[r])
            lp = 0.0
            if log10_ratio_tail(math.log(R1 / R2), nb * L, nd * L, two=True) <= CONTRAST_GATE_LOG10:
                m = float(o_b[r]) / (nb * L)
                lp = min(log10_ratio_tail(math.log(m * nd * L / float(o_d[r])), nb * L, nd * L),
                         log10_ratio_tail(math.log(m * (nd + nf) * L / float(o_d[r] + o_f[r])), nb * L, (nd + nf) * L) if nf else 0.0)
                lp = min(0.0, lp + math.log10(2.0))
            q = off[r][role[r] == 2] / on[r][role[r] == 2]
            lam = np.maximum(-log_f_cdf(q, 2 * L), -log_f_cdf(1.0 / q, 2 * L)) - math.log(2.0)
            out[j].append((lp, R1, R2, max(1.0, float(lam.mean()) - 1.0 / math.sqrt(nb))))
    return out


# ============================================================================================ combination of symbols
def log10_gamma_tail(k: int, x: float) -> float:
    """log10 P(sum of k unit exponentials > x) (the Erlang tail; the same as stage2_verify.base.log10_gamma_tail)."""
    k = int(k)
    if x <= 0:
        return 0.0
    terms = [i * math.log(x) - math.lgamma(i + 1) for i in range(k)]
    mx = max(terms)
    lse = mx + math.log(sum(math.exp(t - mx) for t in terms))
    return min(0.0, (-x + lse) / math.log(10))


def log10_comb(n: int, k: int) -> float:
    n, k = int(n), int(k)
    if k < 0 or k > n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def disjoint_greedy(items, t_of, min_sep: float):
    """Greedy selection, strongest first, of items whose symbol times (t_of(item) -> iterable of times) are all at
    least min_sep from the times already taken (overlapping segments hold the same symbols twice)."""
    taken: list = []
    out = []
    for it in items:
        ts = list(t_of(it))
        if all(abs(t - u) >= min_sep for t in ts for u in taken):
            out.append(it)
            taken += ts
    return out


# ============================================================================================ D1: one slot de-spread
QAM_SCHEMES = (("qpsk", 0.7071), ("16qam", 0.3162), ("64qam", 0.1543), ("256qam", 0.0767))   # half min distance


def refine_allocation(fe: UlFront, b: int, symbols, k0: int, M: int, reach: int = 3) -> int:
    """The allocation start within +-reach subcarriers that holds the most energy of the given symbols (the data
    symbols fill exactly the allocated subcarriers)."""
    xp = xp_of(fe.grid)
    ss = [int(s) for s in symbols if 0 <= int(s) < fe.S and fe.valid[b, int(s)]]
    if not ss:
        return k0
    E = to_host((xp.abs(fe.grid[b][xp.asarray(np.array(ss))]) ** 2).sum(axis=0)).astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(E)])
    best, arg = -1.0, k0
    for k in range(max(0, k0 - reach), min(fe.K - M, k0 + reach) + 1):
        e = c[k + M] - c[k]
        if e > best:
            best, arg = e, k
    return arg


def cyclic_shift_of(fe: UlFront, b: int, s_rs: int, k0: int, rs_values, spacing: int = 1, offset: int = 0) -> int:
    """n_cs (0..11) of a reference symbol: the IDFT peak of y conj(rbar), tap -n_cs L / 12 (the delay rounded away)."""
    L = len(rs_values)
    cols = k0 + offset + spacing * np.arange(L)
    y = to_host(fe.grid[b, s_rs, np.minimum(cols, fe.K - 1)]).astype(np.complex128)
    z = np.abs(np.fft.ifft(y * np.conj(np.asarray(rs_values)))) ** 2
    return int(round(-int(np.argmax(z)) * 12.0 / (L * spacing))) % 12


def slot_symbols(fe: UlFront, b: int, s_rs: int, s_data, k0: int, M: int, rs_values, spacing: int = 1, offset: int = 0,
                 n_cs: int = 0, dft_spread: bool = True, keep_taps: int | None = None):
    """Equalised data of one slot from its reference symbol: the channel is the RS symbol times conj(rs_values) on its
    subcarriers (k0 + offset + spacing n), the cyclic shift n_cs / 12 removed, smoothed by keeping the first
    keep_taps channel taps (and the last ones: a slightly early window), interpolated across the comb; the data
    symbols s_data are equalised (ZF) and, for DFT-spread uplinks, IDFT-de-spread (TS 36.211 5.3.3 / 38.211 6.3.1.4
    inverted). Returns (n_data, M) complex host values at unit mean power, or None."""
    xp = xp_of(fe.grid)
    L = len(rs_values)
    cols = k0 + offset + spacing * np.arange(L)
    if cols.max() >= fe.K or k0 + M > fe.K:
        return None
    y = to_host(fe.grid[b, s_rs, cols]).astype(np.complex128)
    h = y * np.conj(np.asarray(rs_values)) * np.exp(-2j * np.pi * n_cs * np.arange(L) * spacing / 12.0)
    z = np.fft.ifft(h)
    keep_taps = keep_taps or max(4, L // 24)
    keep = np.zeros(L, dtype=bool)
    keep[:keep_taps] = True
    keep[-keep_taps:] = True
    hs = np.fft.fft(np.where(keep, z, 0))
    kk = np.arange(M)
    if spacing > 1:
        pos = offset + spacing * np.arange(L)
        hs = np.interp(kk, pos, hs.real) + 1j * np.interp(kk, pos, hs.imag)
    s_data = [int(s) for s in s_data if 0 <= int(s) < fe.S and fe.valid[b, int(s)]]
    if not s_data:
        return None
    Y = to_host(fe.grid[b][xp.asarray(np.array(s_data))][:, k0: k0 + M]).astype(np.complex128)
    X = Y / np.where(np.abs(hs) > 1e-12, hs, 1e-12)[None, :]
    d = np.fft.ifft(X, axis=1) * math.sqrt(M) if dft_spread else X
    # every symbol carries its own phase: the transmitter's phase reference is the symbol start at ITS carrier centre
    # (TS 36.211 5.6 / 38.211 5.3.1), unknown here, so symbol l is rotated by 2 pi f_c u_l / fs (plus the half-subcarrier
    # shift for LTE); remove it blindly by the fourth-power phase (square QAM has E d^4 < 0), modulo 90 degrees
    rot = np.angle(-np.sum(d ** 4, axis=1)) / 4.0
    d = d * np.exp(-1j * rot)[:, None]
    p = np.mean(np.abs(d) ** 2)
    return d / math.sqrt(p) if p > 0 else None


@lru_cache(maxsize=64)
def _evm_fingerprint(snr_db_rounded: float) -> dict:
    """Expected decision EVMs (against every order) of each QAM order with Gaussian noise at this SNR (Monte Carlo,
    fixed seed, 4096 symbols)."""
    from ..dsp import qam
    from ..dsp.ofdm_rx import decision_evm
    rng = np.random.default_rng(12345)
    sig = 10 ** (-snr_db_rounded / 20.0)
    out = {}
    for name, _ in QAM_SCHEMES:
        m = qam.SCHEMES[name]
        x = qam.map_bits(rng.integers(0, 2, 4096 * m).astype(np.uint8), name, order="3gpp")
        y = x + sig * (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64) / math.sqrt(2)
        y = y / np.sqrt(np.mean(np.abs(y) ** 2))
        out[name] = np.array([float(decision_evm(y, n2, order="3gpp")) for n2, _ in QAM_SCHEMES])
    return out


def modulation_of(d, snr_db: float | None = None) -> dict:
    """The data constellation of equalised, unit-power symbols (QPSK .. 256QAM, TS 36.211 7.1 / 38.211 5.1 maps). With
    an SNR estimate: the order whose expected decision EVMs (against all four orders, `_evm_fingerprint`) are nearest
    to the measured ones, named only when it is clearly nearer than the next (ratio 0.6); without one: the lowest
    order whose decision EVM is below half its own half minimum distance."""
    from ..dsp.ofdm_rx import decision_evm
    if d is None or d.size < 12:
        return {"modulation": "unknown"}
    y = np.asarray(d, dtype=np.complex64).reshape(-1)
    ev = np.array([float(decision_evm(y, name, order="3gpp")) for name, _ in QAM_SCHEMES])
    out = {"evm": {name: round(float(v), 3) for (name, _), v in zip(QAM_SCHEMES, ev)}}
    if snr_db is None:
        out["modulation"] = next((name for (name, half), v in zip(QAM_SCHEMES, ev) if v < 0.5 * half), "unknown")
        return out
    # the effective SNR of the equalised symbols is below the energy SNR (channel-estimate error): fit it, <= energy SNR
    top = int(np.clip(round(snr_db) + 1, 1, 40))
    best = {}
    for s_db in range(0, top + 1):
        fp = _evm_fingerprint(float(s_db))
        for n, _ in QAM_SCHEMES:
            dd = float(np.sqrt(np.mean((fp[n] - ev) ** 2)))
            if n not in best or dd < best[n][0]:
                best[n] = (dd, s_db)
    dist = sorted((v[0], n) for n, v in best.items())
    out["modulation"] = dist[0][1] if dist[0][0] < 0.6 * dist[1][0] else "unknown"
    out["snr_db"] = round(float(snr_db), 1)
    out["effective_snr_db"] = best[dist[0][1]][1]
    return out


def allocation_snr_db(fe: UlFront, b: int, symbols, k0: int, M: int) -> float:
    """Per-RE SNR of an allocation: mean energy on its subcarriers over the given symbols against the noise floor."""
    xp = xp_of(fe.grid)
    ss = [int(s) for s in symbols if 0 <= int(s) < fe.S and fe.valid[b, int(s)]]
    if not ss:
        return 0.0
    e = float(to_host((xp.abs(fe.grid[b][xp.asarray(np.array(ss))][:, k0: k0 + M]) ** 2).mean()))
    return 10 * math.log10(max(e / fe.floor - 1.0, 1e-3))


# ============================================================================================ emission helpers
MAX_CUT_SAMPLES = 8e6             # samples of the cut's rate analysed for activity (whole 1 s up to ~7 MHz boxes)
LTE_GRID_OFFSETS_HZ = (2500.0, 7500.0, 12500.0)      # (100 kHz raster + 7.5 kHz) mod 15 kHz
NR_GRID_OFFSETS_HZ = (0.0, 5000.0, 10000.0)          # 100 kHz raster, no half-subcarrier shift


def cut_bandwidth(box_bw: float) -> float:
    """Band to cut around a detector box: the box plus max(25 %, 360 kHz) on each side."""
    bw = max(float(box_bw), 180e3)
    return min(bw + 2.0 * max(0.25 * bw, 360e3), 100e6)


def cut(em, oversample: float = 1.25):
    """(iq, fs, t0, band_hz) of the analysed band of an emission, cached in em.cache (the demodulator reuses it)."""
    band = cut_bandwidth(em.bw)
    dur = em.source.duration if em.t1 is None else em.t1 - em.t0
    dur = min(dur, MAX_CUT_SAMPLES / (oversample * band))
    key = ("ul_cut", float(em.fc), band, float(oversample), em.t0, round(dur, 6))
    if key not in em.cache:
        # the same cut for every uplink waveform of a track (LTE, NR): kept on the recording, so both get one array
        memo = source_memo(em.source, "ul_cut", 2)
        hit = memo.get(key)
        if hit is None:
            try:
                iq, fs, t0 = em.extract(em.fc, band, oversample, t0=em.t0, t1=em.t0 + dur)
            except OutOfSpan:                              # a snippet cut tight around the box: no margin to add
                band = max(float(em.bw), 180e3)
                iq, fs, t0 = em.extract(em.fc, band, oversample, t0=em.t0, t1=em.t0 + dur)
            hit = (iq, fs, t0, band)
            memo.put(key, hit)
        em.cache[key] = hit
    return em.cache[key]


def cut_spans(em, t_start: float, n: int, fs: float):
    """File mode: the track's own time `em.meta["spans"]` ((t0, t1) s in the SOURCE, set by the pipeline when it labels
    a track from its own evidence) as sample intervals of a cut of n samples at fs starting at t_start: clipped to the
    cut, merged, sorted. None without spans (the whole cut is searched, as in the live loop and the tests); [] when no
    span falls inside the cut."""
    sp = (getattr(em, "meta", None) or {}).get("spans")
    if sp is None:
        return None
    out: list = []
    for a, b in sorted((float(a), float(b)) for a, b in sp):
        i0 = max(0, int(math.floor((a - t_start) * fs)))
        i1 = min(int(n), int(math.ceil((b - t_start) * fs)))
        if i1 <= i0:
            continue
        if out and i0 <= out[-1][1]:
            out[-1][1] = max(out[-1][1], i1)
        else:
            out.append([i0, i1])
    return [(a, b) for a, b in out]


def dl_cells(em, cand=None, rat: str = "lte") -> list[dict]:
    """The paired downlink cells handed over by the cascade (convention: cand.hints["dl_cells"] or
    em.meta["dl_cells"], dicts with rat, pci, fc_hz, frame_start_s, scs_hz, duplex; optional cfo_hz)."""
    cells = []
    for src in ((cand.hints if cand is not None else {}), getattr(em, "meta", {}) or {}):
        for c in src.get("dl_cells", []) or []:
            if str(c.get("rat", "lte")).lower() == rat and c.get("pci") is not None:
                cells.append(c)
    return cells


def lo_ppm(cells: list[dict]):
    """Receiver LO error (ppm) from a paired downlink cell's measured carrier offset, when it carries one."""
    v = [float(c["cfo_hz"]) / float(c["fc_hz"]) * 1e6 for c in cells if c.get("cfo_hz") is not None and c.get("fc_hz")]
    return float(np.median(v)) if v else None


def grid_offset(fc_hz: float, cfo_hz: float, scs: float = 15e3, ppm=None) -> dict:
    """Absolute subcarrier-grid offset (fc + measured grid offset) mod the SCS, LO error removed when known; the nearest
    LTE (raster + 7.5 kHz) and NR (raster) values."""
    f = (fc_hz + cfo_hz - (0.0 if ppm is None else ppm * 1e-6 * fc_hz)) % scs
    dist = lambda ref: min(min(abs(f - r), scs - abs(f - r)) for r in ref)  # noqa: E731
    d_lte, d_nr = dist(LTE_GRID_OFFSETS_HZ), dist(NR_GRID_OFFSETS_HZ)
    return {"grid_offset_hz": round(f, 1), "grid_lte_like_hz": round(d_lte, 1), "grid_nr_like_hz": round(d_nr, 1),
            "grid_class": ("LTE (half-subcarrier shift)" if d_lte < d_nr else "NR (no shift)") if scs == 15e3 else "",
            "lo_calibrated": ppm is not None}
