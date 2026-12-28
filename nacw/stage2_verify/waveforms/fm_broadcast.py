"""FM broadcast, signature: the 19 kHz stereo pilot line in the FM-demodulated multiplex and RDS block synchronisation.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, reference implementation bluetooth_le.py):

  front_end(iq, fs)   110 kHz channel filter, frequency discriminator, mean removed (the carrier offset), the
                      multiplex (MPX) resampled to about 228 kHz: the rate `resample_to` ACHIEVED is kept and used
                      everywhere after (the legacy decoder overwrote it with 228e3), NumPy or CuPy
  search(fe)          (a) the pilot: Hann periodogram of the whole MPX, the strongest bin within 19 kHz +- 6 Hz
                      against the mean of the 16-22 kHz guard band (median / ln 2), its frequency, level and
                      phase; the 38 kHz (L-R) and 57 kHz (RDS) suppressed carriers measured by squaring their
                      bands, as offsets from 2 x and 3 x the measured pilot;
                      (b) RDS: the 57 kHz subcarrier brought to baseband (locked to 3 x the pilot when there is
                      one, else by the squared-spectrum line), phase-tracked, biphase-integrated at 1187.5 bit/s
                      at the best of 32 clock offsets (an eye metric on magnitudes only), differentially decoded;
                      the 10-bit syndrome of every 26-bit window compared with the five offset words; chains of
                      >= 3 valid blocks 26 bits apart in the cyclic order A B C|C' D A (IEC 62106 Annex C)
  VERIFIER            FmBroadcastVerifier: verified when pilot and / or RDS chains are too strong for chance

Events (phase 5F): the pilot is a statement about the whole analysed MPX, one window event (the 200 kHz channel) that
carries the pilot term; every disjoint RDS block chain is one event placed in time from its bit position at
1187.5 bit/s (the bit clock the search chose) on the same channel, carrying log10 s(m) 2^-10m. bound_events adds the
pilot term when the window event is in the set and the RDS term over the chains in it, with N of the whole search.

False alarm (log10_pfa = pilot term + RDS term, independent spectral regions of the MPX under noise):
  * pilot: a periodogram bin of Gaussian noise is exponential (chi-square, 2 degrees of freedom), so
    P(max of n bins > r x mean) <= n e^-r, n = the bins searched (zero-padded bins counted as independent:
    conservative), floored at 1e-12 (PILOT_LOG10_FLOOR). Measured (0.6 s records): on 1000 noise seeds P(max ratio > 8) = 0.005
    and P(> 10) = 0.001 against the bound's 0.0094 and 0.0013 (28 bins searched); the strongest term was -1.06 on 50
    noise records of the negative set and -1.53 on the other eleven waveforms' frames at 20 dB on the FM channel
    (3 records each); the RDS term stayed 0 on all of them (no chain of 3 blocks).
  * a line of another origin (phase 17V; periodic noise, a clock, a chirp under the discriminator): noise is not the
    alternative there, so the pilot is held against what 47 CFR 73 fixes about it, whatever its strength over the noise:
    the only line of the stereo guard band (16-22 kHz holds nothing but the pilot, 73.322(a): a second line as strong
    excludes it), at 19 kHz +- 2 Hz, injecting 8 to 10 % of 75 kHz, on a carrier at the centre of a 200 kHz channel
    (73.201, 73.1545: +- 2 kHz) that is on the air all the time (its power steady from millisecond to millisecond). line_log10_p: the
    chance that one line meets the three numbers when its place in the guard band, the logarithm of its level (over
    LEVEL_DECADES) and its carrier's place in the channel are anybody's: 10^-4.4 for a station in the noise, 10^-5.6 for a
    clean one, which has to meet them more closely. A condition, not a term of log10_pfa: a pilot that fails it is no
    evidence at all, and the bound of one that meets it stays the statement about noise it always was, because the pipeline
    multiplies it by the channels searched, which says how often noise was asked and nothing about lines. So 10^-12 in the
    evidence of a station known by its pilot alone means "not noise", and 10^-4.4 to 10^-5.6 "not another line".
    That figure is for one line. Whatever repeats every 0.1 to 0.5 ms has a line in the guard band every time and met the numbers in about 1 of 600 pieces (2026-12-28), so the multiplex above the
    subcarriers must not repeat itself (`returns`), the pilot's harmonics and the two strongest lines there left out: an idle 67 or 92 kHz subcarrier is a station's own. A comb of one or two
    lines above 62 kHz is therefore not told from a station; one of three is from 20 dB up with lines of 10 % injection each, not at 10 dB nor with lines of 2 %.
  * RDS: a 26-bit window of random bits has its syndrome equal to one given offset word with p = 2^-10; a chain of
    m blocks in a valid cyclic order has p = s(m) 2^-10m, s(m) = the number of valid offset sequences of length m
    (5 starts, two choices after B). For the disjoint chains found, P <= prod_i (N s(m_i) 2^-10 m_i), N = windows
    searched x 2 clock (half-bit) hypotheses. The clock offset is chosen on |soft| only, which is independent of
    the bit signs under noise, so it does not enter N beyond the half-bit choice.
Sources: 47 CFR 73.322 (pilot 19 kHz +- 2 Hz, 8-10 % injection, 38 kHz DSB-SC), IEC 62106 / NRSC-4-A 1.1-1.6 and
Annexes A-C (57 kHz = 3 x pilot, 1187.5 bit/s, differential + biphase coding, g(x) = 0x5B9, offset words
A 0FC, B 198, C 168, C' 350, D 1B4, block synchronisation); the division syndromes x^10 d(x) mod g(x) of these
offset words are 383, 14, 303, 748, 663, the constants of gr-rds lib/constants.h (checked in tests/test_wf_fm_broadcast.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp._util import fft_of
from ...core.dsp.elsewhere import self_likeness
from ...core.dsp.filters import fir_filter, lowpass_taps
from ...core.dsp.fm import inst_freq
from ...core.dsp.fsk import lowpass
from ...core.dsp.resample import decimate_fir, mix, resample_to
from ...core.dsp.segments import row_percentiles
from ...core.events import span_event
from ...core.extent import STANDARD, STRETCH, Extent
from ...core.fec.gf2 import bits_to_uint, poly_remainder_batch
from ..base import LOG10_2, VERIFY_MAX_LOG10_PFA, Verifier, log10_exp_tail

WAVEFORM_ID = "fm_broadcast"

RDS_GEN = 0x5B9                                                 # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
RDS_OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
RDS_SEQ = {"A": ("B",), "B": ("C", "C'"), "C": ("D",), "C'": ("D",), "D": ("A",)}
RDS_BIT_RATE = 1187.5                                           # 57 kHz / 48
OFFSET_NAMES = ("A", "B", "C", "C'", "D")
_SUCC = {i: tuple(OFFSET_NAMES.index(s) for s in RDS_SEQ[n]) for i, n in enumerate(OFFSET_NAMES)}

PILOT_HZ = 19e3
PILOT_SEARCH_HZ = 6.0               # 73.322: 19 kHz +- 2 Hz; the rest absorbs a receiver clock error up to ~200 ppm
PILOT_FLOOR_BAND = ((16.0e3, 18.6e3), (19.4e3, 22.0e3))       # the stereo guard band around the pilot
PILOT_LOG10_FLOOR = -12.0
PILOT_TOL_HZ = 2.0                  # 73.322(a)(3)
CLEAN_RATIO_S = 1500.0              # pilot over the guard band's noise, per second of the window, from which a station is clean
#   (weak, clean): a weak station's demodulated level is lowered, and its mean frequency moved, by the discriminator's noise
LEVEL_PCT = ((1.0, 12.0), (6.0, 12.0))         # injection, per cent of 75 kHz (8 to 10 by the rule)
CARRIER_TOL_HZ = (15e3, 5e3)                   # mean of the discriminator about the channel's centre (programme, neighbours)
LEVEL_DECADES = 4.0                 # a line of any level: 0.01 to 100 %
ABOVE_HZ = (62e3, 108e3)            # of the multiplex: above RDS, inside the channel filter
LINES_OUT = 2                       # subsidiary carriers a station may leave without programme (67 and 92 kHz)
NOTCH_HZ = 500.0
RETURNS_MAX = 0.5
STEADY = 0.05                       # weakest / strongest millisecond of the window (power in the channel): FM has a constant envelope and
STEADY_BLOCK_S = 1e-3               # a station never stops; 0.21 at least on the recordings' stations, 10^-3 on Bluetooth LE bursts
MPX_FS = 228e3                      # nominal multiplex rate (4 x 57 kHz)
RDS_DECIM = 6                       # 57 kHz baseband decimated to ~38 kHz (32 samples per bit)
RDS_CLOCK_OFFSETS = 32              # bit-clock offsets tried (1/32 bit apart), chosen on |soft| only
RDS_CLOCK_HYP = 2                   # counted in the bound: the half-bit ambiguity of the biphase symbol
MIN_CHAIN = 3                       # blocks in a chain before it counts (catalog: >= 3)
MIN_FS = 300e3                      # the band must hold the 57 kHz subcarrier on both sides of the carrier
CHANNEL_HZ = 200e3                  # an event's band: the 200 kHz FM channel


@dataclass
class FmFront:
    mpx: object                     # FM-demodulated multiplex (Hz of deviation), mean removed, at fs_mpx (backend)
    fs_mpx: float                   # the rate resample_to achieved (exactly fs_in * up / down)
    fs_in: float
    f_off: float                    # carrier offset (mean of the discriminator), Hz
    peak_dev_hz: float              # 99.9th percentile of |discriminator - mean|
    steady: float = 1.0             # power of the weakest over the strongest millisecond of the window


@dataclass
class FmRows:
    """The front end of several band cuts of one length (rows of a batched call, phase 8F3): the multiplex (B, M) and
    the per-row carrier offset and peak deviation (host). `row(b)` is row b as the single-cut FmFront."""
    mpx: object                     # (B, M) float32 at fs_mpx (backend)
    fs_mpx: float
    fs_in: float
    f_off: np.ndarray               # (B,) host float64
    peak_dev_hz: np.ndarray         # (B,) host float64
    steady: np.ndarray = None       # (B,) host float64

    def row(self, b: int) -> FmFront:
        return FmFront(self.mpx[b], self.fs_mpx, self.fs_in, float(self.f_off[b]), float(self.peak_dev_hz[b]),
                       1.0 if self.steady is None else float(self.steady[b]))

    @classmethod
    def of(cls, fe: FmFront) -> "FmRows":
        return cls(fe.mpx[None, :], fe.fs_mpx, fe.fs_in, np.array([fe.f_off]), np.array([fe.peak_dev_hz]), np.array([fe.steady]))


def front_end(iq, fs: float) -> FmFront:
    """Channel filter (110 kHz), discriminator, mean removed, MPX resampled to ~228 kHz (achieved rate kept)."""
    return front_end_rows(iq[None, :] if iq.ndim == 1 else iq, fs).row(0)


def front_end_rows(X, fs: float) -> FmRows:
    """front_end of every row of (B, N) band cuts of one length, in one pass: each row's arithmetic is that of the row
    alone (row-wise filters and reductions); the carrier offsets and peak deviations come back in one transfer."""
    xp = xp_of(X)
    y = lowpass(X, fs, 110e3)
    f = inst_freq(y, fs, same_length=True)
    off = f.mean(axis=1, dtype=xp.float64)                                   # (B,)
    mpx = (f - off.astype(xp.float32)[:, None]).astype(xp.float32)
    if mpx.shape[-1] >= 16:
        pk = row_percentiles(xp.abs(mpx[:, ::4]), (99.9,))[0].astype(xp.float64)
        nb = max(1, min(int(STEADY_BLOCK_S * fs), int(y.shape[1])))
        yb = y[:, : int(y.shape[1]) // nb * nb].reshape(int(y.shape[0]), -1, nb)
        pw = (yb.real ** 2 + yb.imag ** 2).mean(axis=2)
        h = to_host(xp.stack([off, pk, (pw.min(axis=1) / xp.maximum(pw.max(axis=1), np.float32(1e-30))).astype(xp.float64)]))
        f_off, pkh, steady = h
    else:
        f_off, pkh, steady = to_host(off), np.zeros(int(X.shape[0])), np.zeros(int(X.shape[0]))
    m, fs_m = resample_to(mpx, fs, MPX_FS, method="poly")
    return FmRows(m.astype(xp.float32), float(fs_m), float(fs), np.asarray(f_off, dtype=np.float64),
                  np.asarray(pkh, dtype=np.float64), np.asarray(steady, dtype=np.float64))


# ------------------------------------------------------------------------------------------ helpers
def _parabolic(y_m1: float, y0: float, y_p1: float) -> float:
    d = y_m1 - 2 * y0 + y_p1
    return 0.0 if d == 0 else 0.5 * (y_m1 - y_p1) / d


def _line(x, fs: float, f_lo: float, f_hi: float, floor_bands, pad: int = 2):
    """Strongest periodogram bin of x (Hann window, zero-padded) in [f_lo, f_hi] against the mean noise bin of
    floor_bands (median / ln 2). Returns dict(freq, ratio, n_bins, amp, phase) on the host, or None."""
    return _line_rows(x[None, :], fs, f_lo, f_hi, floor_bands, pad)[0]


def _line_rows(x, fs: float, f_lo: float, f_hi: float, floor_bands, pad: int = 2) -> list:
    """_line of every row of x (B, n), one transfer for all rows (phase 8F3; each row's arithmetic is the row alone's)."""
    xp = xp_of(x)
    B, n = int(x.shape[0]), int(x.shape[-1])
    if n < 64:
        return [None] * B
    nfft = 1 << int(math.ceil(math.log2(n * pad)))
    w = xp.asarray(np.hanning(n).astype(np.float32))
    cplx = xp.iscomplexobj(x)
    X = xp.fft.fft(x * w, nfft, axis=-1) if cplx else xp.fft.rfft(x * w, nfft, axis=-1)
    df = fs / nfft
    k_lo, k_hi = int(math.ceil(f_lo / df)), int(math.floor(f_hi / df))
    if cplx:
        k = np.arange(k_lo, k_hi + 1) % nfft
    else:
        k = np.arange(max(k_lo, 1), min(k_hi, nfft // 2 - 1) + 1)
    if len(k) == 0:
        return [None] * B
    P = (xp.abs(X) ** 2).astype(xp.float64)
    rows = xp.arange(B)
    kk = xp.asarray(k)[xp.argmax(P[:, xp.asarray(k)], axis=1)]                           # (B,) first maximum
    fl = []
    for a, b in floor_bands:
        ka, kb = int(math.ceil(a / df)), int(math.floor(b / df))
        fl.append(np.arange(ka, kb + 1) % nfft)
    fidx = np.concatenate(fl)
    Pf = P[:, xp.asarray(fidx)]
    med, top = xp.median(Pf, axis=1), Pf.max(axis=1)                                      # the floor, the strongest other line
    nb3 = P.shape[1] if not cplx else nfft
    p3 = P[rows[:, None], (kk[:, None] + xp.asarray([-1, 0, 1])[None, :]) % nb3]          # (B, 3)
    xk = X[rows, kk]
    h = to_host(xp.concatenate([kk.astype(xp.float64)[:, None], med[:, None], p3,
                                xk.real.astype(xp.float64)[:, None], xk.imag.astype(xp.float64)[:, None], top[:, None]], axis=1))
    out = []
    nbins = len(k)
    for r in range(B):
        kr = int(h[r, 0])
        floor = float(h[r, 1]) / math.log(2.0)
        pm1, p0, pp1 = (float(v) for v in h[r, 2:5])
        dk = _parabolic(math.log(pm1 + 1e-30), math.log(p0 + 1e-30), math.log(pp1 + 1e-30))
        fk = kr if kr < nfft // 2 or not cplx else kr - nfft
        xr = complex(float(h[r, 5]), float(h[r, 6]))
        amp = 4.0 * abs(xr) / n                           # Hann coherent gain 0.5: a cosine of amplitude A peaks at A n / 4
        out.append({"freq": (fk + dk) * df, "ratio": p0 / max(floor, 1e-30), "n_bins": nbins, "amp": amp,
                    "phase": math.atan2(xr.imag, xr.real), "df": df, "other": float(h[r, 7]) / max(floor, 1e-30)})
    return out


def _cumsum0(x):
    xp = xp_of(x)
    return xp.concatenate([xp.zeros(x.shape[:-1] + (1,), dtype=xp.float64), xp.cumsum(x, axis=-1, dtype=xp.float64)], axis=-1)


def _interp_cum(c, t):
    """The cumulative sum c (..., N + 1) at fractional sample positions t (any shape broadcasting to c's batch)."""
    xp = xp_of(c)
    n = c.shape[-1] - 1
    i = xp.clip(xp.floor(t).astype(xp.int64), 0, n - 1)
    fr = xp.clip(t - i, 0.0, 1.0)
    return c[..., i] + fr * (c[..., i + 1] - c[..., i])


def chain_count(m: int) -> int:
    """s(m): the number of offset-word sequences of length m in a valid cyclic order (any start)."""
    ways = [1] * 5
    for _ in range(m - 1):
        nxt = [0] * 5
        for i in range(5):
            for j in _SUCC[i]:
                nxt[j] += ways[i]
        ways = nxt
    return int(sum(ways))


def log10_chain_p(m: int) -> float:
    """log10 P(a given 26-bit-aligned position of random bits starts a valid chain of m blocks)."""
    return math.log10(chain_count(m)) - 10 * m * LOG10_2


def _syndrome_names(bits):
    """Offset-word index (0..4 for A B C C' D, -1 none) of the syndrome of every 26-bit window (backend -> host)."""
    return _syndrome_names_rows(bits[None, :])[0]


def _syndrome_names_rows(bits):
    """_syndrome_names of every row of (B, n) bits: (B, n - 25) on the backend (no read back; integer arithmetic)."""
    xp = xp_of(bits)
    B, n = int(bits.shape[0]), int(bits.shape[-1])
    if n < 26:
        return xp.zeros((B, 0), dtype=xp.int8)
    idx = xp.arange(n - 25)[:, None] + xp.arange(26)[None, :]
    syn = bits_to_uint(poly_remainder_batch(bits[:, idx].reshape(-1, 26), RDS_GEN, 10)).astype(xp.int64)
    lut = np.full(1024, -1, dtype=np.int8)
    for i, nme in enumerate(OFFSET_NAMES):
        lut[RDS_OFFSETS[nme]] = i
    return xp.asarray(lut)[syn].reshape(B, n - 25)


def find_chains(names: np.ndarray) -> list[tuple[int, list[int]]]:
    """Maximal chains of valid offset words 26 bits apart in cyclic order, (start bit, offset indexes), host."""
    n = len(names)
    out = []
    for i in range(n):
        a = int(names[i])
        if a < 0:
            continue
        if i >= 26 and int(names[i - 26]) >= 0 and a in _SUCC[int(names[i - 26])]:
            continue                                  # continues a chain that started earlier
        seq = [a]
        j = i
        while j + 26 < n and int(names[j + 26]) in _SUCC[seq[-1]]:
            j += 26
            seq.append(int(names[j]))
        out.append((i, seq))
    return out


def disjoint_chains(chains, min_len: int = MIN_CHAIN):
    """The chains of >= min_len blocks, longest first, that share no bit with a longer one (host)."""
    keep, taken = [], []
    for s, seq in sorted([c for c in chains if len(c[1]) >= min_len], key=lambda c: (-len(c[1]), c[0])):
        e = s + 26 * len(seq)
        if any(s < b and a < e for a, b in taken):
            continue
        keep.append((s, seq))
        taken.append((s, e))
    return sorted(keep)


# ------------------------------------------------------------------------------------------ search
def _rds_bits(fe: FmFront, pilot: dict | None):
    """57 kHz subcarrier -> baseband (pilot-locked when there is a pilot), phase tracked, biphase-integrated at the
    best clock offset, differentially decoded. Returns (bits backend uint8, info dict) or (None, info)."""
    bits, infos = _rds_bits_rows(FmRows.of(fe), [pilot])
    return (None if bits is None else bits[0]), infos[0]


def _rds_bits_rows(fr: FmRows, pilots: list):
    """_rds_bits of every row (phase 8F3: rows of one length in one pass, the pilot and no-pilot branches by row, the
    clock offsets and eye of every row in one transfer). Returns (bits (B, nb - 1) backend uint8, [info per row]) or
    (None, [{} per row])."""
    m, fs = fr.mpx, fr.fs_mpx
    xp = xp_of(m)
    B, n = int(m.shape[0]), int(m.shape[-1])
    fs_d = fs / RDS_DECIM
    tb = fs_d / RDS_BIT_RATE                           # samples per bit at the decimated rate (not an integer in general)
    if n < RDS_DECIM * tb * 60:                     # fewer than 60 bits: no chain of 3 blocks can be framed
        return None, [{} for _ in range(B)]
    h = lowpass_taps(301, 3.0e3, fs, xp=xp)
    r = decimate_fir(mix(m, -57e3, fs), RDS_DECIM, h)
    lock = [b for b in range(B) if pilots[b] is not None]
    if lock:                                        # locked to 3 x the pilot's phase (rows with a pilot)
        hp = lowpass_taps(801, 300.0, fs, xp=xp)
        sel = xp.asarray(lock)
        p = decimate_fir(mix(m[sel], -PILOT_HZ, fs), RDS_DECIM, hp)
        ph = xp.angle(p)
        z = r.copy() if len(lock) < B else r
        z[sel] = r[sel] * xp.exp(-3j * ph).astype(xp.complex64)
    else:
        z = r
    # residual carrier: the BPSK line of z^2 within +- 100 Hz (2 x 50 Hz), removed when the pilot did not lock it
    lns = _line_rows(z * z, fs_d, -100.0, 100.0, ((-400.0, -150.0), (150.0, 400.0)), pad=2)
    f_res = np.zeros(B)
    free = [b for b in range(B) if lns[b] is not None and pilots[b] is None]
    if free:
        f_res[free] = [0.5 * lns[b]["freq"] for b in free]
        sel = xp.asarray(free)
        z = z.copy() if z is r else z
        z[sel] = mix(z[sel], -f_res[free], fs_d)
    infos = []
    for b in range(B):
        infos.append({"rds_57k_offset_hz": round(float(f_res[b]) + (3 * (pilots[b]["freq"] - PILOT_HZ) if pilots[b] else 0.0), 2),
                      "rds_line_ratio": lns[b]["ratio"] if lns[b] else 0.0})
    # phase tracking: half the unwrapped angle of z^2 averaged over 40 ms
    w = max(int(round(0.04 * fs_d)), 1)
    z2 = fir_filter(z * z, xp.ones(w, dtype=xp.float32) / w, mode="same")
    theta = 0.5 * xp.unwrap(xp.angle(z2), axis=-1)
    bb = xp.real(z * xp.exp(-1j * theta)).astype(xp.float32)
    # biphase: half-bit integrals at 32 clock offsets over one bit; v = first half - second half
    nb = int((bb.shape[-1] - tb) // tb) - 1
    c = _cumsum0(bb)
    offs = xp.arange(RDS_CLOCK_OFFSETS, dtype=xp.float64) * (tb / RDS_CLOCK_OFFSETS)
    edges = offs[:, None] + xp.arange(2 * nb + 1, dtype=xp.float64)[None, :] * (tb / 2)
    hs = _interp_cum(c, edges)                        # (B, 32, 2 nb + 1)
    half = hs[..., 1:] - hs[..., :-1]                 # (B, 32, 2 nb)
    v = (half[..., 0::2] - half[..., 1::2]).astype(xp.float32)
    a = xp.abs(v)
    p20, p80 = row_percentiles(a.reshape(B * RDS_CLOCK_OFFSETS, nb), (20, 80))
    eye = (p20 / (p80 + 1e-9)).reshape(B, RDS_CLOCK_OFFSETS)
    k = xp.argmax(eye, axis=1)
    rows = xp.arange(B)
    hk = to_host(xp.stack([k.astype(xp.float64), eye[rows, k].astype(xp.float64), offs[k]], axis=1))
    for b in range(B):
        infos[b]["rds_eye"] = round(float(hk[b, 1]), 3)
        infos[b]["rds_clock_offset"] = float(hk[b, 2])
        infos[b]["rds_bit_period"] = tb
    raw = (v[rows, k] > 0).astype(xp.uint8)           # (B, nb)
    return raw[:, 1:] ^ raw[:, :-1], infos


def returns(m, fs: float, pilot_hz):
    """(B,) host: how much the multiplex above RDS is like itself 0.1 to 0.3 s on (a sixth to half of a shorter window), its few isolated lines taken out first. A station has noise there and a
    subsidiary signal or two, and gives a few per cent. A subsidiary carrier without programme is one line, and one line is like itself at any distance: the harmonics of the pilot `pilot_hz` (B,)
    and then the LINES_OUT strongest lines go, each with NOTCH_HZ on both sides (hum on it). The discriminator of whatever repeats within that time is a comb from one end to the other; the
    likeness is normalised by what is left, so the lines that stay carry it."""
    xp, F, (B, n) = xp_of(m), fft_of(m), m.shape
    f = np.fft.rfftfreq(n, 1.0 / fs)
    w = xp.asarray(np.hanning(n + 2)[1:-1].astype(np.float32))                          # a line stays inside its notch
    X = F.rfft(m * w, axis=1)
    f0 = np.asarray(pilot_hz, dtype=np.float64)[:, None]
    keep = xp.asarray((f > ABOVE_HZ[0]) & (f < ABOVE_HZ[1]) & np.all([np.abs(f - k * f0) > NOTCH_HZ for k in (4, 5)], axis=0))
    P, fd = X.real ** 2 + X.imag ** 2, xp.asarray(f)
    for _ in range(LINES_OUT):
        top = xp.argmax(P * keep, axis=1)
        keep = keep & (xp.abs(fd[None, :] - fd[top][:, None]) > NOTCH_HZ)
    e = n // 8                                                                          # the taper is undone where it is not small
    x = F.irfft(X * keep, n, axis=1)[:, e: n - e] / w[e: n - e]
    n -= 2 * e
    return self_likeness(x, int(min(0.1 * fs, n / 6)), int(min(0.3 * fs, n / 2)))


def search(fe: FmFront) -> dict:
    """Pilot line, harmonic suppressed carriers and RDS block chains. Returns a host dict (plus `_rds_bits`)."""
    return search_rows(FmRows.of(fe))[0]


def search_rows(fr: FmRows) -> list[dict]:
    """search() of every row of a batched front end (phase 8F3): array work for all rows at once, a few transfers per
    call; each row's dict is that of the row alone."""
    m, fs = fr.mpx, fr.fs_mpx
    xp = xp_of(m)
    B = int(m.shape[0])
    outs = [{"pilot": None, "chains": [], "n_windows": 0, "_rds_bits": np.zeros(0, dtype=np.uint8), "rds": {}} for _ in range(B)]
    if fr.fs_in < MIN_FS or m.shape[-1] < int(0.1 * fs):
        return outs
    pls = _line_rows(m, fs, PILOT_HZ - PILOT_SEARCH_HZ, PILOT_HZ + PILOT_SEARCH_HZ, PILOT_FLOOR_BAND)
    for out, pl in zip(outs, pls):
        if pl is not None:
            pl["log10_pfa"] = max(math.log10(pl["n_bins"]) + log10_exp_tail(pl["ratio"]), PILOT_LOG10_FLOOR)
            out["pilot_line"] = pl
            if pl["log10_pfa"] <= VERIFY_MAX_LOG10_PFA and abs(pl["freq"] - PILOT_HZ) <= PILOT_SEARCH_HZ:
                out["pilot"] = pl
    lock = [b for b in range(B) if outs[b]["pilot"] is not None]
    if lock:
        for b, v in zip(lock, returns(m[xp.asarray(lock)], fs, [outs[b]["pilot"]["freq"] for b in lock])):
            outs[b]["pilot"]["returns"] = float(v)
        # L-R: the 38 kHz DSB-SC band (23-53 kHz) at 2 x pilot, squared: a line at twice its carrier error
        h = lowpass_taps(201, 14.0e3, fs, xp=xp)
        d38 = decimate_fir(mix(m[xp.asarray(lock)], -2 * np.array([outs[b]["pilot"]["freq"] for b in lock]), fs), 4, h)
        for b, l38 in zip(lock, _line_rows(d38 * d38, fs / 4, -40.0, 40.0, ((-400.0, -100.0), (100.0, 400.0)))):
            if l38 is not None and l38["ratio"] > 30:
                outs[b]["lmr_38k_offset_hz"] = round(0.5 * l38["freq"], 2)
    bits, infos = _rds_bits_rows(fr, [o["pilot"] for o in outs])
    for out, info in zip(outs, infos):
        out["rds"] = info
    if bits is None:
        return outs
    names = _syndrome_names_rows(bits)
    hb = to_host(xp.concatenate([names.astype(xp.int8), bits.astype(xp.int8)], axis=1))
    nw = int(names.shape[1])
    for b, out in enumerate(outs):
        nm = hb[b, :nw].astype(np.int8)
        out["chains"] = [(s_, seq) for s_, seq in disjoint_chains(find_chains(nm))]
        out["n_windows"] = int(nw)
        out["_rds_bits"] = hb[b, nw:].astype(np.uint8)
        out["_names"] = nm
    return outs


def line_log10_p(pl: dict, f_off: float, steady: float, seconds: float) -> tuple[float, str]:
    """(log10 of the chance that a line of another origin is taken for this pilot, why it is no pilot): see the module
    docstring. pl: the line (_line), f_off: the carrier against the channel's centre, steady: the power's evenness, seconds:
    the window. 0.0 with the reason when it does not meet a number of 47 CFR 73."""
    clean = int(pl["ratio"] >= CLEAN_RATIO_S * seconds)
    tol = PILOT_TOL_HZ + (0.1 if clean else 0.3) / max(seconds, 1e-3)          # and what the window resolves
    lo, hi = LEVEL_PCT[clean]
    pct, car = 100.0 * pl["amp"] / 75e3, CARRIER_TOL_HZ[clean]
    why = (f"another line of the guard band is {pl['other'] / pl['ratio']:.2g} times as strong" if pl["other"] >= pl["ratio"] else
           f"{pl['freq'] - PILOT_HZ:+.1f} Hz off" if abs(pl["freq"] - PILOT_HZ) > tol else
           f"injection {pct:.2g} %" if not lo <= pct <= hi else
           f"the whole multiplex repeats itself ({100 * pl.get('returns', 0.0):.0f} %)" if pl.get("returns", 0.0) > RETURNS_MAX else
           f"the carrier is {f_off / 1e3:+.0f} kHz off the channel" if abs(f_off) > car else
           "the signal is not there all the time" if steady < STEADY else "")
    if why:
        return 0.0, why
    guard = sum(b - a for a, b in PILOT_FLOOR_BAND)
    return math.log10(2 * tol / guard) + math.log10(math.log10(hi / lo) / LEVEL_DECADES) + math.log10(2 * car / CHANNEL_HZ), ""


def rds_term(log10_ps, n_windows: int) -> float:
    """The RDS term over chains whose own terms are log10_ps (log10 s(m) 2^-10m each): prod_i N s(m_i) 2^-10 m_i,
    N = windows x clock hypotheses of the whole search (each term capped at 1); 0 for no chain."""
    ps = list(log10_ps)
    if not ps:
        return 0.0
    ln = math.log10(max(n_windows, 1) * RDS_CLOCK_HYP)
    return float(sum(min(0.0, ln + p) for p in ps))


def rds_log10_pfa(chains, n_windows: int) -> float:
    """prod_i N s(m_i) 2^-10 m_i over the disjoint chains, N = windows x clock hypotheses (each term capped at 1)."""
    return rds_term([log10_chain_p(len(seq)) for _, seq in chains], n_windows)


def rds_bit_time(info: dict, fs_mpx: float, bit: float) -> float:
    """Seconds from the cut's start at which bit `bit` of the decoded RDS stream begins. The biphase symbol j spans
    [offset + j T, offset + (j + 1) T) samples at the decimated rate fs_mpx / RDS_DECIM (T = rds_bit_period, offset =
    rds_clock_offset of the search's info); decoded bit i comes from symbols i and i + 1 and is placed on i + 1. Every
    filter on the way is zero-phase ('same' convolutions, decimation keeping sample 0). Without the clock (a hand-made
    handoff), the nominal rate from the stream's first bit."""
    if not fs_mpx or info.get("rds_clock_offset") is None or not info.get("rds_bit_period"):
        return (float(bit) + 1.0) / RDS_BIT_RATE
    fs_d = float(fs_mpx) / RDS_DECIM
    return (float(info["rds_clock_offset"]) + (float(bit) + 1.0) * float(info["rds_bit_period"])) / fs_d


def chain_events(chains, info: dict, fs_mpx: float, fc: float) -> list:
    """One Event per disjoint RDS block chain (phase 5F): its 26 m bits placed in time (rds_bit_time), the 200 kHz
    station channel, log10_p = log10 s(m) 2^-10m (log10_chain_p); FmBroadcastVerifier.bound_events applies the N of
    the whole search."""
    out = []
    for s, seq in chains:
        m = len(seq)
        out.append(span_event(rds_bit_time(info, fs_mpx, s), rds_bit_time(info, fs_mpx, s + 26 * m), fc, CHANNEL_HZ,
                              "RDS chain", log10_p=log10_chain_p(m), stats={"blocks": m, "start_bit": int(s)}))
    return out


class FmBroadcastVerifier(Verifier):
    """19 kHz stereo pilot line and / or RDS block synchronisation on a 200 kHz-raster FM channel."""

    waveform_id = WAVEFORM_ID
    name = "FM broadcast (stereo pilot / RDS)"
    bandwidth_hz = 240e3
    oversample = 1.6
    centre_rule = "raster:200e3:87.9e6"
    min_snr_db = 0.0
    min_duration_s = 0.1
    signature = ("19 kHz +- 6 Hz pilot line in the FM-demodulated multiplex (exponential bin tail x bins searched) with its "
                 "level and the 38 / 57 kHz suppressed carriers as its harmonics; RDS block sync: >= 3 offset-word "
                 "syndromes A B C|C' D 26 bits apart in cyclic order at 1187.5 bit/s")
    false_alarm = ("pilot: n_bins x e^-ratio (periodogram bin of noise is exponential), floored at 1e-12, a statement about noise; and "
                   "the condition that no line of another origin explains it: the only line of the 16-22 kHz guard band, at 19 kHz "
                   "+- 2 Hz, with a pilot's injection, on a steady carrier at the centre of a 200 kHz channel (met by chance by one "
                   "line in 10^4.4, in 10^5.6 for a clean station: the ceiling of a pilot alone); measured on 1000 "
                   "noise seeds P(ratio > 8) = 0.005 vs bound 0.0094; strongest term -1.06 on 50 noise records, -1.53 on the "
                   "other eleven waveforms at 20 dB; RDS: prod over disjoint chains of N s(m) 2^-10m, N = 26-bit windows x 2 "
                   "clock hypotheses (no chain of 3 on any negative record); the two terms add (independent bands)")
    sources = ("47 CFR 73.322, 73.201, 73.1545, 73.1570", "IEC 62106 / NRSC-4-A (RDS / RBDS) 1.1-1.6, Annexes A-C", "gr-rds lib/constants.h")

    evidence_form = "events"            # a window event for the pilot (its term) + one event per RDS block chain
    extent = Extent(STANDARD, 180e3, "emission designator 180KF3E: 2 x (75 + 15) kHz (47 CFR 2.202); recorded stations: 84 to 178 kHz",
                    STRETCH, "a station is on all the time")
    occupied_hz = CHANNEL_HZ

    def bound_events(self, events, search):
        """Pilot term + RDS term of a set of this verifier's events: the window event's log10_p (the pilot line over the
        whole analysed MPX) when it is in the set, plus rds_term over the chain events in it with the 26-bit windows of
        the whole search (search["n_windows"]). None when the set holds neither."""
        win = [e for e in events if e.window and e.log10_p is not None]
        chains = [e for e in events if not e.window]
        if not win and not chains:
            return None
        l_pilot = float(win[0].log10_p) if win else 0.0
        return l_pilot + rds_term([e.log10_p for e in chains], int(search.get("n_windows", 0)))

    def centres(self, em, cand=None):      # a pilot outside the band is an in-ear monitor's (iem_ifb_fm_stereo)
        return [f for f in super().centres(em, cand) if 87.7e6 <= f <= 108.1e6]

    # phase 8F3: the batched contract, native. The rows of a call are grouped by length; each group is one front end and
    # one search (front_end_rows / search_rows: every row's arithmetic its own, a few transfers per call); verify_iq is
    # the one-row case. The RDS chain search and the bound stay on the host (a few hundred names per row).
    rows_native = True
    row_bytes_factor = 8.0            # pool peak of one call / its rows' bytes: 6.4 at 1 and 4 rows of 1 s (phase 8F3)

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            fr = front_end_rows(stack_rows(X, ids, n), fs)
            for b, (i, r) in enumerate(zip(ids, search_rows(fr))):
                out[i] = self._result(fr.row(b), r, n, fs, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        return self._result(fe, search(fe), int(iq.shape[-1]), fs, fc)

    def _result(self, fe: FmFront, r: dict, n: int, fs: float, fc: float):
        """The VerifyResult of one row (its front end fe, its search dict r, n samples at fs)."""
        pl = r["pilot"]
        chains = r["chains"]
        l_line, why = line_log10_p(pl, fe.f_off, fe.steady, n / fs) if pl else (0.0, "")
        l_pilot = pl["log10_pfa"] if pl and not why else 0.0           # noise; a line of another origin is excluded by `why`
        l_rds = rds_log10_pfa(chains, r["n_windows"])
        events = [self.window_event(fc, 0.0, n / fs, log10_p=l_pilot)] if pl and not why else []
        events += chain_events(chains, r["rds"], fe.fs_mpx, fc)
        size = {"n_windows": int(r["n_windows"]), "n": int(r["n_windows"]) * RDS_CLOCK_HYP}
        pfa = self.bound_events(events, size)
        n_blocks = sum(len(seq) for _, seq in chains)
        line = r.get("pilot_line")
        meas = {"carrier_offset_hz": round(fe.f_off), "peak_deviation_hz": round(fe.peak_dev_hz), "mpx_rate_hz": fe.fs_mpx,
                "pilot": bool(pl), "pilot_offset_hz": (round(pl["freq"] - PILOT_HZ, 2) if pl else None),
                "pilot_snr_db": (round(10 * math.log10(max(line["ratio"], 1e-12)), 1) if line else None),
                "pilot_injection_pct": (round(100 * pl["amp"] / 75e3, 1) if pl else None),
                "lmr_38k_offset_hz": r.get("lmr_38k_offset_hz"), "rds_57k_offset_hz": r["rds"].get("rds_57k_offset_hz") if chains else None,
                "rds_blocks": n_blocks, "rds_chains": [len(seq) for _, seq in chains][:12], "rds_windows": r["n_windows"],
                "rds_bit_rate": RDS_BIT_RATE, "rds_eye": r["rds"].get("rds_eye"),
                "pilot_refused": why or None, "steady": round(fe.steady, 3),
                "log10_pfa_pilot": round(l_pilot, 2), "log10_pfa_line": round(l_line, 2), "log10_pfa_rds": round(l_rds, 2)}
        parts = []
        if pl:
            parts.append(f"pilot {pl['freq']:.1f} Hz at {meas['pilot_snr_db']} dB over the guard band, injection "
                         f"{meas['pilot_injection_pct']} %" + (f" (not a station's pilot: {why})" if why else ""))
        if chains:
            parts.append(f"RDS {n_blocks} blocks in {len(chains)} chains (longest {max(len(s) for _, s in chains)})")
        ev = ("; ".join(parts) + f", log10 Pfa {pfa or 0.0:.1f}") if parts else "no 19 kHz pilot line and no RDS block chain"
        handoff = {"pilot": bool(pl), "pilot_hz": (pl["freq"] if pl else None), "pilot_phase": (pl["phase"] if pl else None),
                   "mpx_fs_hz": fe.fs_mpx, "rds_clock_offset": r["rds"].get("rds_clock_offset"),
                   "rds_bit_period": r["rds"].get("rds_bit_period"),
                   "chains": [[int(s), [OFFSET_NAMES[i] for i in seq]] for s, seq in chains],
                   "n_alignments": int(r["n_windows"]) * RDS_CLOCK_HYP,
                   "_front_end": fe, "_rds_bits": r["_rds_bits"]}
        return self.result(pfa, score=-(l_pilot + l_rds), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=size)


VERIFIER = FmBroadcastVerifier()
