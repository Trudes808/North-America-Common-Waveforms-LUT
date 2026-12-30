"""The civil C/A code family of L1: the codes, their acquisition under the noise, and the navigation bits of a code found.

IS-GPS-200N 3.3.2.3 (C/A-code generation), Table 3-Ia (G2 delays of PRN 1 to 32), 3.3.2.4 (20 code periods a data bit), 20.3.5.2 with Table 20-XIV (parity of a
word); L1 C/A PRN code assignments, January 2026 (G2 delays of the SBAS codes, PRN 120 to 158).

    x = to_rate(iq, fs)                 whole milliseconds at RATE (2.048 MHz: 2048 samples a code period) and the rate they really have
    a = acquire(x, prns, coherent_ms)   the statistic of every code x Doppler bin x code phase, its tail and the cells searched
    z = prompts(iq, fs, prn, ...)       one complex number a code period of a code that was found (carrier and code followed in pieces of a second)
    bits_of(z), words_together(...)     bit edges, bits, and the parity of the words they make

Acquisition. A code period is 1 ms, so its spectrum is lines 1 kHz apart. The transform of T ms of signal has bins 1/T apart: every T-th of them, from bin d on, is the spectrum of
the signal folded to one code period at a Doppler of d/T. One inverse transform of 2048 points of (these lines x the conjugate spectrum of a code) is the correlation at all 2048
code phases, T ms coherent, whatever T is. Doppler bins half-way between two are the difference of the two over sqrt 2. Blocks of T ms are added up as powers.

What keeps other signals out. Each bin of a block is divided by the median of the 128 around it and limited to CLIP times that, so a carrier, a comb or a
neighbour's skirt weighs no more than the noise beside it. Each correlation is divided by its own energy (the mean over code phases is then 1, exactly, for any
input), and a cell of a block exceeds r with probability e^-r. Over M blocks these add up to a gamma variable of M degrees when the blocks are independent, as noise is; an interferer that
repeats (a clock, a comb, periodic noise) gives the same chance value in every block. How much the blocks have in common is measured: the sum's variance over all codes and code
phases of a Doppler bin, in units of one block's own, is the sum of the squared eigenvalues of the blocks' correlation: M for independent blocks and M^2 for equal ones. Of all correlations with that variance
the one that is the same between any two blocks (`common`) has the largest eigenvalue, 1 + (M - 1) common, and so the longest tail; that tail is taken, in closed form (log10_tail).

NumPy or CuPy, whichever owns the array."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import on_gpu, to_host, xp_of
from ._util import fft_of
from .resample import mix, resample_to

L1_HZ = 1575.42e6
CHIP_HZ, CHIPS, PER_MS = 1.023e6, 1023, 2048
RATE = PER_MS * 1e3
GPS_DELAY = dict(zip(range(1, 33), (5, 6, 7, 8, 17, 18, 139, 140, 141, 251, 252, 254, 255, 256, 257, 258, 469, 470, 471, 472, 473, 474, 509, 512, 513, 514, 515, 516, 859, 860, 861, 862)))
SBAS_DELAY = dict(zip(range(120, 159), (145, 175, 52, 21, 237, 235, 886, 657, 634, 762, 355, 1012, 176, 603, 130, 359, 595, 68, 386, 797, 456, 499, 883, 307, 127, 211, 121, 118, 163,
                                        628, 853, 484, 289, 811, 202, 1021, 463, 568, 904)))
DELAY = {**GPS_DELAY, **SBAS_DELAY}
GROUP, CLIP = 128, 2.5                    # bins the level is taken over, and the limit in units of it
BIT_MS, WORD_BITS, PARITY_BITS = 20, 30, 6
PREAMBLE = (1, 0, 0, 0, 1, 0, 1, 1)       # 20.3.3.1
PARITY = ((0, (1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23)), (1, (2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24)), (0, (1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22)),
          (1, (2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23)), (1, (1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24)),
          (0, (3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24)))                                    # Table 20-XIV: (0: D29*, 1: D30*; the data bits)


# ------------------------------------------------------------------------------------------------ the codes
def _register(taps: tuple[int, ...]) -> np.ndarray:
    r, out = [1] * 10, []
    for _ in range(CHIPS):
        out.append(r[9])
        r = [sum(r[t - 1] for t in taps) & 1] + r[:9]
    return np.array(out, dtype=np.int8)


@lru_cache(maxsize=None)
def chips(prn: int) -> np.ndarray:
    """The 1023 chips (0 / 1) of a code: G1 xor G2 delayed (3.3.2.3)."""
    return _register((3, 10)) ^ np.roll(_register((2, 3, 6, 8, 9, 10)), DELAY[prn])


@lru_cache(maxsize=8)
def _spectra_host(prns: tuple[int, ...]) -> np.ndarray:
    """(P, 2048) spectrum lines k = 0 .. 1023, -1024 .. -1 kHz of each code with rectangular chips, chip 0 as +1, unit energy."""
    k = np.fft.fftfreq(PER_MS, 1 / PER_MS)
    c = np.fft.fft(1.0 - 2.0 * np.array([chips(p) for p in prns]), axis=1)[:, k.astype(int) % CHIPS]
    c = c * np.sinc(k / CHIPS) * np.exp(-1j * np.pi * k / CHIPS)
    c[:, PER_MS // 2] = 0
    return (c / np.sqrt((np.abs(c) ** 2).sum(axis=1, keepdims=True))).astype(np.complex64)


def spectra(prns: tuple[int, ...], xp):
    if xp is np:
        return _spectra_host(prns)
    from ._util import device_const
    return device_const(("ca_code", prns), lambda: _spectra_host(prns))


@dataclass(frozen=True)
class Family:
    """What acquire, power_share and prompts need to know of a code family (other navigation signals bring their own: gnss_codes)."""

    spectra: object                   # (ids, xp) -> (len(ids), per) spectrum lines of each code, unit energy
    per: int = PER_MS                 # samples a code period
    ms: int = 1                       # code period
    carrier: float = L1_HZ            # the carrier the code's Doppler goes with
    alone: bool = False               # few codes at once: the spread over the code phases is taken without the strongest cell, which would be a good part of it

    @property
    def rate(self) -> float:
        return self.per / self.ms * 1e3


CA = Family(spectra)


# ------------------------------------------------------------------------------------------------ acquisition
def to_rate(iq, fs: float, ms: int, start: int = 0):
    """`ms` milliseconds of iq from sample `start` on at about RATE: (samples, the rate they really have)."""
    n = int(round(ms * 1e-3 * fs))
    y, r = resample_to(iq[start: start + n], fs, RATE, n_out=ms * PER_MS)
    return y, r


@dataclass
class Acquired:
    """One search: per code its strongest cell (host arrays of length P)."""

    prns: tuple
    coherent_ms: int
    blocks: int
    cells: int
    log10_p: np.ndarray               # tail of that cell alone
    ratio: np.ndarray                 # mean power of the cell per block, in units of the mean over code phases, less 1: the SNR of one block
    doppler_hz: np.ndarray
    phase: np.ndarray                 # the code period's start after the first sample, in samples of RATE (0 .. 2048)
    common: np.ndarray                # correlation between any two blocks in its Doppler bin (0: noise, 1: every block the same)


def _ln_q(k: float, x):
    """ln of the upper tail of a gamma variable of k whole degrees at x."""
    from scipy.special import gammaincc, gammaln
    p = gammaincc(k, x)
    far = (k - 1) * np.log(np.maximum(x, 1e-9)) - x - gammaln(k) - np.log(np.maximum(1 - (k - 1) / np.maximum(x, k), 1e-3))      # the leading term and a bound of the rest
    return np.where(p > 1e-290, np.log(np.maximum(p, 1e-300)), np.minimum(far, 0.0))


def log10_tail(M: int, common, s) -> np.ndarray:
    """log10 P(S > s), S the sum of M unit-mean powers of circular Gaussian values any two of which have the correlation `common`: one exponential of mean 1 + (M - 1) common beside
    M - 1 of mean 1 - common. Exact (the convolution of an exponential and a gamma variable), elementwise."""
    from scipy.special import gammainc
    c, s = np.broadcast_arrays(np.clip(np.asarray(common, float), 0.0, 1.0 - 1e-9), np.asarray(s, float))
    if M == 1:
        return -s / math.log(10)
    big, small = 1 + (M - 1) * c, 1 - c
    even = c < 1e-6
    b = np.where(even, 2.0, big)                                      # (a stand-in where the form below is not used)
    one = -s / b + (M - 1) * np.log(b / (b - np.where(even, 1.0, small))) + np.log(np.maximum(gammainc(M - 1, s * (1 / np.where(even, 1.0, small) - 1 / b)), 1e-300))
    ln = np.where(even, _ln_q(M, s), np.logaddexp(_ln_q(M - 1, s / np.where(even, 1.0, small)), one))
    return np.minimum(ln / math.log(10), 0.0)


def _power(z):
    return z.real ** 2 + z.imag ** 2


def _levelled(X, xp):
    """Bins of each block over the median of their group, limited."""
    a = xp.abs(X)
    g = a.reshape(*a.shape[:-1], -1, GROUP)
    m = xp.median(g, axis=-1, keepdims=True)
    m = xp.maximum(m, 1e-6 * xp.mean(m, axis=-2, keepdims=True) + 1e-30)
    w = (1.0 / m) * xp.minimum(1.0, CLIP * m / xp.maximum(g, 1e-30))
    return X * w.reshape(a.shape).astype(xp.float32)


def acquire(x, rate: float, prns: tuple[int, ...], coherent_ms: int, span_hz: float, fam: Family = CA) -> Acquired:
    """Every code x Doppler (bins 1/(2T) apart within +-span_hz) x code phase over x, whole blocks of coherent_ms at `rate` (to_rate)."""
    xp, F = xp_of(x), fft_of(x)
    per, T, s_ = fam.per, coherent_ms // fam.ms, coherent_ms * 1e-3            # samples a code period, code periods and seconds a block
    L = T * per
    M = len(x) // L
    X = _levelled(F.fft(x[: M * L].reshape(M, L), axis=-1), xp)
    D = int(round(span_hz * s_))
    d = np.arange(-D, D + 2)                                         # one more, for the last half bin
    k = np.fft.fftfreq(per, 1 / per).astype(np.int64)
    idx = xp.asarray((k[None, :] * T + d[:, None]) % L)
    C = fam.spectra(prns, xp)
    C2 = xp.abs(C) ** 2
    slip = (d / s_) / fam.carrier + (fam.rate / rate - 1.0)            # how much faster than its nominal rate the code runs
    P, nd = len(prns), len(d) - 1
    S, squares = xp.zeros((P, 2 * nd, per), dtype=xp.float32), xp.zeros(2 * nd, dtype=xp.float64)
    step = nd if on_gpu(x) else 4                                    # (the host: one pass of the transforms stays in its cache)
    kx, Cc = xp.asarray(k, dtype=xp.float32), xp.conj(C)[:, None, :]
    for a in range(0, nd, step):
        b = min(a + step, nd)
        buf, sq = xp.empty((P, b - a + 1, per), dtype=xp.complex64), xp.empty((P, b - a, per), dtype=xp.float32)
        for m in range(M):
            turn = xp.asarray(slip[a: b + 1] * m * T, dtype=xp.float32)
            z = X[m][idx[a: b + 1]] * xp.exp(-2j * np.pi * turn[:, None] * kx[None, :]).astype(xp.complex64)
            half = z[:-1] - z[1:]
            e0, e1 = _power(z[:-1]) @ C2.T, _power(half) @ C2.T                                     # (d, P)
            xp.multiply(z[None, :, :], Cc, out=buf)
            c = F.ifft(buf, axis=-1, overwrite_x=True)                                              # (P, d + 1, code phase)
            for at, y, e in ((2 * a, c[:, :-1], e0), (2 * a + 1, c[:, :-1] - c[:, 1:], e1)):
                g = (per ** 2 / xp.maximum(e.T, 1e-30)).astype(xp.float32)[:, :, None]
                xp.multiply(y.real, y.real, out=sq)
                sq += y.imag * y.imag
                sq *= g
                S[:, at: 2 * b: 2] += sq
                squares[at: 2 * b: 2] += xp.einsum("pdt,pdt->d", sq, sq) / (P * per)
    if fam.alone:
        at = (S.argmax(axis=2)[:, :, None] + xp.arange(-4, 5)) % per
        rest = S.copy()
        xp.put_along_axis(rest, at, xp.float32(M), axis=2)
        var = to_host(rest.var(axis=2, dtype=xp.float64).mean(axis=0))
    else:
        var = to_host(S.var(axis=2, dtype=xp.float64).mean(axis=0))                                    # (the mean is M in every row, exactly)
    one = np.clip(to_host(squares) / M - 1.0, 1e-9, 1.0)              # the variance of one block: 1 for random phases, less for what is even over the code phases (a pulse, a leaking line)
    common = np.sqrt(np.clip((var / one - M) / max(M * (M - 1), 1), 0.0, 1.0))
    j, top = to_host(S.argmax(axis=2)), to_host(S.max(axis=2)).astype(float)
    lp = log10_tail(M, common[None, :], top)
    b = lp.argmin(axis=1)
    i = np.arange(P)
    f = (b / 2.0 - D) / s_
    ph = j[i, b].astype(float)
    near = to_host(S[xp.asarray(i)[:, None], xp.asarray(b)[:, None], xp.asarray((j[i, b][:, None] + np.array([-1, 0, 1])) % per)]).astype(float)
    y = np.sqrt(np.maximum(near - M, 0.0))
    ph += np.clip(0.5 * (y[:, 2] - y[:, 0]) / np.maximum(2 * y[:, 1] - y[:, 0] - y[:, 2], 1e-9), -0.5, 0.5)                # (the peak is a triangle)
    return Acquired(prns, coherent_ms, M, P * 2 * nd * per, lp[i, b], top[i, b] / M - 1.0, f, np.mod(ph, per), common[b])


def power_share(x, rate: float, prn: int, doppler_hz: float, phase: float, fam: Family = CA) -> float:
    """The part of the band's power that one code holds (the samples as they are, 1 ms coherent, the chance share of 1 / 2048 taken off)."""
    xp, F = xp_of(x), fft_of(x)
    ms = min(len(x) // fam.per, 100)                                  # code periods
    k = xp.asarray(np.fft.fftfreq(fam.per, 1 / fam.per), dtype=xp.float32)
    X = F.fft(mix(x[: ms * fam.per], -doppler_hz, rate).reshape(ms, fam.per), axis=-1)
    at = phase / fam.per - (doppler_hz / fam.carrier + (fam.rate / rate - 1.0)) * np.arange(ms)                  # in code periods
    Y = X * xp.conj(fam.spectra((prn,), xp)[0]) * xp.exp(2j * np.pi * xp.asarray(at, dtype=xp.float32)[:, None] * k[None, :]).astype(xp.complex64)
    got = float((xp.abs(Y.sum(axis=1)) ** 2).sum()) / max(float(_power(X).sum()), 1e-30)
    return max(got - 1.0 / fam.per, 0.0)


# ------------------------------------------------------------------------------------------------ following a code that was found
def prompts(iq, fs: float, prn: int, doppler_hz: float, phase: float, seconds: float, reach_hz: float = 120.0, fam: Family = CA, cut=to_rate):
    """(z, doppler, C/N0): one complex number a code period with the carrier taken out, from the first whole code period on, whose start is z's time base:
    returns (host complex array z, time of z[0]'s period start in s, Doppler of every piece in Hz). Pieces of a second: the squared prompts show twice the carrier left over
    (the data go), early and late correlations the drift of the code beside what the carrier says."""
    xp, F = xp_of(iq), fft_of(iq)
    C = fam.spectra((prn,), xp)[0]
    k = xp.asarray(np.fft.fftfreq(PER_MS, 1 / PER_MS), dtype=xp.float32)
    total = int(min(seconds, len(iq) / fs) * 1e3)
    tau, f, turn, out, dop = phase / RATE, float(doppler_hz), 0.0, [], []      # tau: start of a code period after the start of the piece, s
    t0 = tau
    taps = np.array([-0.5, 0.0, 0.5]) / CHIP_HZ
    done, first = 0, True
    while total - done >= 200:
        ms = 1000 if total - done >= 1500 else total - done
        a = int(round(done * 1e-3 * fs))
        lag = a / fs - done * 1e-3                                              # the piece really starts here
        y, r = cut(iq, fs, ms, a)
        for again in range(2 if first else 1):
            slip = f / fam.carrier + (RATE / r - 1.0)
            Y = F.fft(mix(y, -f, r).reshape(ms, PER_MS), axis=-1) * xp.conj(C)
            at = (tau - lag) - slip * (np.arange(ms) + 0.5) * 1e-3              # where a code period starts, middle of each ms
            Y = Y * xp.exp(2j * np.pi * 1e3 * (xp.asarray(at, dtype=xp.float64)[:, None] * k[None, :])).astype(xp.complex64)
            z = to_host(Y @ xp.exp(2j * np.pi * 1e3 * k[:, None] * xp.asarray(taps, dtype=xp.float32)[None, :]).astype(xp.complex64))
            n = 1 << int(math.ceil(math.log2(8 * ms)))
            q = np.abs(np.fft.fft(z[:, 1] ** 2, n)) ** 2
            w = np.fft.fftfreq(n, 1e-3)
            q[np.abs(w) > 2 * (reach_hz if first else 12.0)] = 0
            df = 0.5 * w[int(q.argmax())]
            if first and not again:
                f += df
                df = 0.0
        t = (np.arange(ms) + 0.5) * 1e-3
        p = z[:, 1] * np.exp(-2j * np.pi * (df * t + turn))
        turn = (turn + (f + df) * ms * 1e-3) % 1.0
        e, _, l = np.mean(np.abs(z) ** 2, axis=0)
        err = 0.5 * (math.sqrt(l) - math.sqrt(e)) / max(math.sqrt(l) + math.sqrt(e), 1e-12) / CHIP_HZ
        tau += np.clip(err, -0.25 / CHIP_HZ, 0.25 / CHIP_HZ) - (f + df) / fam.carrier * ms * 1e-3
        f += df
        out.append(p)
        dop.append(f)
        done += ms
        first = False
    return (np.concatenate(out) if out else np.zeros(0, complex)), t0, np.array(dop)


def bits_of(z: np.ndarray, bit_ms: int = BIT_MS) -> tuple[np.ndarray, int, float, float]:
    """(bits 0 / 1, the code period the first bit starts at, margin of the bit edges over the runner-up not beside it, C/N0 in dB-Hz) of the prompts of one code. The polarity is open."""
    n = len(z) // bit_ms - 1
    if n < 8:
        return np.zeros(0, np.int8), 0, 0.0, 0.0
    c = np.concatenate([[0], np.cumsum(z)])
    e = np.array([np.sum(np.abs(c[o + bit_ms: o + bit_ms * n + 1: bit_ms] - c[o: o + bit_ms * (n - 1) + 1: bit_ms]) ** 2) for o in range(bit_ms)])
    o = int(e.argmax())
    far = [e[i] for i in range(bit_ms) if min((i - o) % bit_ms, (o - i) % bit_ms) > 1]
    n = (len(z) - o) // bit_ms
    B = z[o: o + n * bit_ms].reshape(n, bit_ms)
    b = B.sum(axis=1)
    u = np.convolve(b ** 2 / np.maximum(np.abs(b), 1e-12), np.ones(7), mode="same")
    th = 0.5 * np.unwrap(np.angle(u))
    s = (b * np.exp(-1j * th))
    # C/N0 from inside the bits: the power of their sum against the sum of the powers. An oscillator's slow wander does not enter; the first and last ms may hold a piece of the next bit
    I = B[:, 1:-1]
    k, whole, parts = I.shape[1], float(np.mean(np.abs(I.sum(axis=1)) ** 2)), float(np.mean((np.abs(I) ** 2).sum(axis=1)))
    noise = max((parts - whole / k) / (k - 1), 1e-30)
    cn0 = 10 * math.log10(max((whole - k * noise) / k ** 2 / noise / 1e-3, 1e-3))
    return (s.real < 0).astype(np.int8), o, float(e[o] / max(max(far), 1e-30)), cn0


def word_checks(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For a word that begins at bit i + 2 of b (its two bits before it are the check's D29* and D30*): (the six parity bits agree, the word says something), each i.
    Turning every bit over changes nothing in the equations: the open polarity costs no try. A word of zeros, of ones or of alternating bits passes the check, or half of it, by itself,
    a dead bit stream as well: such words say nothing and are never counted."""
    n = len(b) - WORD_BITS - 1
    if n <= 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    w = np.lib.stride_tricks.sliding_window_view(np.asarray(b, np.int8), WORD_BITS + 2)
    d = w[:, 2: 26] ^ w[:, 1:2]
    ok = np.ones(n, bool)
    for i, (star, of) in enumerate(PARITY):
        ok &= (w[:, star] ^ np.bitwise_xor.reduce(d[:, np.array(of) - 1], axis=1)) == w[:, 26 + i]
    r = w[:, 2:]
    turns = (r[:, 1:] ^ r[:, :-1]).sum(axis=1)
    live = (turns >= 3) & (turns <= WORD_BITS - 4) & (d.min(axis=1) != d.max(axis=1))
    return ok, live


def words_together(streams: list[tuple[np.ndarray, int]]) -> dict:
    """The parity of all satellites' words judged together. streams: (bits, ms after a common start at which bit 0 begins), strongest satellite first.
    The satellites send their words at the same instants (their subframes start together, 3.3.4 and 20.3.2), and the ways to the receiver differ by less than one bit: once
    one of the 30 places a word may begin at is chosen, each satellite has two left. For every place, and for the first j satellites, K of the N words pass; by chance with probability
    C(N, K) 2^-6K. What is stated is the best over 30 x 2^j x J tries (30 x J for one satellite alone), all paid for. A repeated word counts once (neither in K nor in N again), whichever
    satellite sends it: the first two words of a subframe can be the same from all of them."""
    best = {"bits": 0.0, "passed": 0, "words": 0, "per": [], "satellites": 0}
    per_s = []
    for b, at in streams:
        ok, live = word_checks(b)
        rows = []
        for a in range(WORD_BITS):
            seen, kk, nn, where, words = set(), 0, 0, [], {}
            for i in range(a, len(ok), WORD_BITS):
                w = np.asarray(b[i + 2: i + 26]) ^ b[i + 1]
                key = w.tobytes()
                if not live[i] or key in seen:
                    continue
                seen.add(key)
                nn += 1
                kk += bool(ok[i])
                where.append((i + 2, bool(ok[i])))
                words[key] = bool(ok[i])
            rows.append((kk, nn, where, (at + BIT_MS * (a + 2)) % (BIT_MS * WORD_BITS), words))
        per_s.append(rows)
    J = len(per_s)
    for place in range(WORD_BITS):
        K = N = 0
        per, known = [], {}                                          # known: the words counted so far, and whether they passed
        for j, rows in enumerate(per_s, 1):
            two = [r for r in rows if (r[3] - BIT_MS * place) % (BIT_MS * WORD_BITS) < 2 * BIT_MS]
            new = [[ok for w, ok in r[4].items() if w not in known] for r in two]
            i = max(range(len(two)), key=lambda i: (sum(new[i]), -len(new[i])), default=None)
            r, n = (two[i], new[i]) if two else ((0, 0, [], 0, {}), [])
            known.update(r[4])
            K, N = K + sum(n), N + len(n)
            per.append((r[0], r[1], r[2]))
            if not K:
                continue
            ways = (math.lgamma(N + 1) - math.lgamma(K + 1) - math.lgamma(N - K + 1)) / math.log(2)
            bits = PARITY_BITS * K - ways - math.log2(WORD_BITS) - (j if j > 1 else 0) - math.log2(J)      # (alone, a satellite has the 30 places and no more)
            if bits > best["bits"]:
                best = {"bits": bits, "passed": K, "words": N, "per": list(per), "satellites": j}
    return best


def preambles(b: np.ndarray, where: list) -> int:
    """How many of the words that passed are the first of a subframe: preamble, up to polarity (20.3.3.1)."""
    p = np.array(PREAMBLE, np.int8)
    return sum(ok and bool(np.ptp(b[i: i + 8] ^ p) == 0) for i, ok in where)
