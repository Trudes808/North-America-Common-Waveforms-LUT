"""Wide-band FM of the 200 kHz class, read by the supersonic lines under its programme (wireless microphones, in-ear monitors).

    a = wbfm_rows(X, fs)                                   one front end for every row of X (B, N)
    l = supersonic_line(a, lo, hi, ...)                    the strongest line of a piece of the demodulated band

What is kept of the discriminator output is its spectrum above PROGRAMME_HZ and three statistics of the deviation (mean, variance, 99th percentile). The
programme itself, 0 to 15 kHz, is never filtered out, returned or stored: its bins of the spectrum are dropped where they are computed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from ..types import Event
from .fm import inst_freq
from .fsk import lowpass
from .resample import mix
from .segments import row_percentiles

PROGRAMME_HZ = 15.5e3          # nothing below this is kept
TOP_HZ = 60e3
CUT_HZ = 105e3                 # half the channel and the transmitter's tolerance left after the recentring
SHIFT_MAX_HZ = 80e3
BLOCK_S = 1e-3
NFFT_WIDTH = 1024
OTHER_MAX = 0.25
KURT_MAX = 1.45
STEADY_MIN = 0.01
P99_MAX_HZ, P99_KURT = 80e3, 1.15       # ... asked from about 10 dB in the filter on: below it the discriminator's noise reaches further than any programme
TOP_LEVEL_HZ = 100e3            # the strongest tone the channel filter lets through
LOG10_FLOOR = -12.0


@dataclass
class WbfmRows:
    """One entry a row; host arrays but for the spectrum."""
    S: object                  # (B, K) complex spectrum of the discriminator (Hz), Hann, bins k0 ... of nfft (backend)
    k0: int
    df: float
    n: int                     # samples transformed
    fs: float
    carrier: np.ndarray        # Hz from the row's centre
    var: np.ndarray            # variance of the deviation, Hz^2
    p99: np.ndarray            # 99th percentile of |deviation|, Hz
    kurt: np.ndarray           # <p^2> / <p>^2 of the power in the channel, median of the blocks of 1 ms: 1 for FM alone, 2 for noise
    steady: np.ndarray         # weakest over strongest block
    band: np.ndarray           # (B, 2) Hz from the row's centre: 99 % of the power above the floor

    @property
    def seconds(self) -> float:
        return self.n / self.fs

    def cnr_db(self, b: int) -> float:
        """Carrier over noise in the 2 CUT_HZ filter, from the evenness of the power: k = (s^2 + 4 s + 2) / (s + 1)^2."""
        k = min(max(float(self.kurt[b]), 1.0005), 1.9995)
        q = math.sqrt(2.0 - k)               # k = 2 - (s / (s + 1))^2
        return 10.0 * math.log10(q / (1.0 - q))


@dataclass
class Line:
    freq: float
    ratio: float               # peak bin over the mean noise bin beside it
    amp: float                 # peak deviation of the tone, Hz
    other: float               # the strongest other line of the band compared, as a share of this one's power
    n_bins: int                # bins searched
    m_floor: float             # independent bins the floor rests on, for the tail below
    density: float             # one-sided noise density beside the line, Hz^2 / Hz

    def log10_p(self) -> float:
        """log10 P(the strongest of n_bins noise bins stands this high): an exponential over a mean estimated from m bins has the tail (1 + r / m)^-m."""
        return min(0.0, math.log10(max(self.n_bins, 1)) - self.m_floor * math.log10(1.0 + self.ratio / self.m_floor))

    def accuracy_hz(self, seconds: float) -> float:
        """How far the reading may be off: three standard deviations of a line's frequency in white noise under a Hann window, and a hundredth of a bin for the interpolation."""
        return (3.0 * 0.45 / math.sqrt(max(self.ratio, 1e-9)) + 0.01) / seconds

    def level_share(self, lo: float, hi: float) -> float:
        """The chance that a line of any level (its logarithm even from the weakest that this look would have shown, log10_p = -4, to TOP_LEVEL_HZ) lies within lo to hi, Hz of deviation."""
        weakest = self.m_floor * ((max(self.n_bins, 1) * 1e4) ** (1.0 / self.m_floor) - 1.0)
        a0 = min(self.amp * math.sqrt(weakest / max(self.ratio, 1e-9)), 0.1 * TOP_LEVEL_HZ)
        return min(1.0, max(math.log10(hi / max(lo, a0)) if hi > max(lo, a0) else 0.0, 0.0) / math.log10(TOP_LEVEL_HZ / a0))


def _band(y, fs: float) -> tuple:
    """99 % of the averaged spectrum's power above its floor (B, 2), host."""
    xp = xp_of(y)
    B, n = int(y.shape[0]), min(NFFT_WIDTH, int(y.shape[1]))
    m = int(y.shape[1]) // n
    P = xp.abs(xp.fft.fft(y[:, : m * n].reshape(B, m, n) * xp.asarray(np.hanning(n).astype(np.float32)), axis=-1)) ** 2
    P = np.fft.fftshift(to_host(P.mean(axis=1)), axes=-1).astype(np.float64)
    f = (np.arange(n) - n // 2) * fs / n
    out = np.zeros((B, 2))
    for b in range(B):
        p = np.maximum(P[b] - 2.0 * np.percentile(P[b], 20), 0.0)
        c = np.cumsum(p)
        if c[-1] > 0:
            out[b] = f[np.searchsorted(c, 0.005 * c[-1])], f[min(np.searchsorted(c, 0.995 * c[-1]), n - 1)]
    return out


def wbfm_rows(X, fs: float) -> WbfmRows:
    xp = xp_of(X)
    X = X.astype(xp.complex64)
    first = inst_freq(lowpass(X, fs, min(CUT_HZ + 45e3, 0.5 * fs)), fs).mean(axis=1, dtype=xp.float64)
    first = np.clip(to_host(first).astype(np.float64), -SHIFT_MAX_HZ, SHIFT_MAX_HZ)
    raw = mix(X, -first, fs)
    y = lowpass(raw, fs, CUT_HZ)
    e = 48 if CUT_HZ < 0.48 * fs else 0
    y = y[:, e: int(y.shape[1]) - e] if int(y.shape[1]) > 4 * e else y
    f = inst_freq(y, fs)
    mean = f.mean(axis=1, dtype=xp.float64)
    f = (f - mean.astype(xp.float32)[:, None]).astype(xp.float32)
    B, n = int(f.shape[0]), int(f.shape[1])
    var = (f.astype(xp.float64) ** 2).mean(axis=1)
    p99 = row_percentiles(xp.abs(f[:, :: max(1, n // 100_000)]), (99.0,))[0].astype(xp.float64)
    nb = max(8, min(int(BLOCK_S * fs), n))
    p = xp.abs(y[:, : int(y.shape[1]) // nb * nb].reshape(B, -1, nb)) ** 2
    pm = p.mean(axis=2)
    k = xp.median((p ** 2).mean(axis=2) / xp.maximum(pm ** 2, np.float32(1e-30)), axis=1)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    df = fs / nfft
    k0, k1 = int(math.ceil(PROGRAMME_HZ / df)), min(int(TOP_HZ / df), nfft // 2 - 1)
    S = xp.fft.rfft(f * xp.asarray(np.hanning(n).astype(np.float32)), nfft, axis=1)[:, k0: k1 + 1]
    h = to_host(xp.stack([mean, var, p99, k.astype(xp.float64), (pm.min(axis=1) / xp.maximum(pm.max(axis=1), np.float32(1e-30))).astype(xp.float64)]))
    return WbfmRows(S, k0, df, n, float(fs), h[0] + first, h[1], h[2], h[3], h[4], _band(y, fs) + first[:, None])


def supersonic_line(a: WbfmRows, lo: float, hi: float, floor_hz: float, beside: tuple[float, float], near_hz: float = 60.0) -> list:
    """The strongest bin of [lo, hi] in every row, against the median of the bins within floor_hz of it, and what else stands out of `beside`.
    Bins within near_hz (and the window's main lobe) of the line are the line's. None for a row whose band the rate or the length does not hold."""
    xp = xp_of(a.S)
    B, K = int(a.S.shape[0]), int(a.S.shape[1])
    i0, i1 = int(math.ceil(lo / a.df)) - a.k0, int(math.floor(hi / a.df)) - a.k0
    j0, j1 = int(math.ceil(beside[0] / a.df)) - a.k0, int(math.floor(beside[1] / a.df)) - a.k0
    guard = int(math.ceil(max(near_hz, 4.0 / a.seconds) / a.df))
    reach = int(floor_hz / a.df)
    if i0 < 1 or i1 <= i0 or i1 + 1 >= K or j1 >= K or j0 < 0 or reach < guard + 16:
        return [None] * B
    P = a.S.real.astype(xp.float64) ** 2 + a.S.imag.astype(xp.float64) ** 2
    kk = i0 + xp.argmax(P[:, i0: i1 + 1], axis=1)
    rows = xp.arange(B)
    off = np.concatenate([np.arange(-reach, -guard), np.arange(guard + 1, reach + 1)])
    ix = kk[:, None] + xp.asarray(off)
    med = xp.median(P[rows[:, None], xp.where((ix < 0) | (ix >= K), 2 * kk[:, None] - ix, ix) % K], axis=1) / math.log(2.0)
    jj = xp.arange(j0, j1 + 1)
    other = xp.where(xp.abs(jj[None, :] - kk[:, None]) > guard, P[:, j0: j1 + 1], 0.0).max(axis=1)
    p3 = P[rows[:, None], kk[:, None] + xp.asarray([-1, 0, 1])]
    h = to_host(xp.concatenate([kk[:, None].astype(xp.float64), med[:, None], other[:, None], p3], axis=1))
    m = 0.48 * len(off) * a.df * a.seconds / 1.5          # the median's worth in independent bins of a Hann window (its variance is 2.1 times the mean's)
    out = []
    for k, floor, oth, pm, p0, pp in h:
        if not p0 > 0:
            out.append(None)
            continue
        l0, l1, l2 = (math.log(v + 1e-300) for v in (pm, p0, pp))
        d = l0 - 2 * l1 + l2
        dk = min(max(0.5 * (l0 - l2) / d, -0.5), 0.5) if d < 0 else 0.0
        out.append(Line((k + a.k0 + dk) * a.df, p0 / max(floor, 1e-12 * p0), 4.0 * math.sqrt(p0) / a.n, oth / p0, i1 - i0 + 1, max(m, 1.0), 2.0 * floor / (0.375 * a.n * a.fs)))
    return out


def programme_rms(a: WbfmRows, b: int, line: Line) -> tuple[float, float]:
    """(rms deviation left beside the tone and the noise, rms of the noise), Hz: the noise of a discriminator rises with the square of the frequency, so its density beside the line gives all of it."""
    noise = line.density / line.freq ** 2 * CUT_HZ ** 3 / 3.0
    return math.sqrt(max(float(a.var[b]) - 0.5 * line.amp ** 2 - noise, 0.0)), math.sqrt(noise)


def locked_subcarrier(a: WbfmRows, lines: list, lo_hz: float = 1e3, hi_hz: float = 13e3) -> list:
    """The double-sideband signal on twice the line, its suppressed carrier locked to the line as in the stereo multiplex (47 CFR 73.322(a)(1): the second harmonic, crossing zero upwards
    with the pilot): per row (log10 P, mean cosine, pairs of bins), None where there is no line.

    A pilot sin(p) and m(t) sin(2 p) put into the bins at +k and -k of the subcarrier a pair whose phases add up to 4 q + pi, q the phase of the pilot's own bin, whatever m is. Each pair is one
    look at that sum, the cosine of its distance from what the pilot says. With contents of the two sides that know nothing of each other and of the line, every sum is anybody's, the pairs are
    independent (bins 3 / T apart under a Hann window), and P(sum of K cosines >= C) <= exp(-C^2 / K) (Hoeffding's lemma for a uniform phase, whose cosine has the generating function
    I0(s) <= exp(s^2 / 4)). Only phases are read. A programme distorted by the receiver puts m(t) cos(2 p) there, half a turn away: the cosines are negative then.
    What it does not exclude is another double-sideband signal exactly about twice the line, with a phase of its own: its pairs agree with one another, and with the line every other time."""
    xp = xp_of(a.S)
    live = [b for b, l in enumerate(lines) if l is not None]
    out: list = [None] * len(lines)
    step = max(1, int(math.ceil(3.0 / (a.seconds * a.df))))
    k = np.arange(int(lo_hz / a.df), int(hi_hz / a.df), step)
    c = np.array([int(round(2 * lines[b].freq / a.df)) for b in live])
    if not live or not len(k) or c.min() - k[-1] < a.k0 or c.max() + k[-1] - a.k0 >= int(a.S.shape[1]):
        return out
    p = np.array([int(round(lines[b].freq / a.df)) for b in live])
    mid = 0.5 * (a.n - 1) * 2.0 * np.pi * a.df / a.fs                          # turns a bin's phase to the middle of the window, where the window's own is zero
    S, rows = a.S[xp.asarray(live)], xp.arange(len(live))
    q = xp.angle(S[rows, xp.asarray(p - a.k0)]) + xp.asarray(np.mod(mid * p, 2 * np.pi))
    kk, cc = xp.asarray(k)[None, :], xp.asarray(c - a.k0)[:, None]
    both = xp.angle(S[rows[:, None], cc + kk]).astype(xp.float64) + xp.angle(S[rows[:, None], cc - kk]) + xp.asarray(np.mod(2.0 * mid * c, 2 * np.pi))[:, None]
    s = to_host(xp.cos(both - 4.0 * q[:, None] - np.pi).sum(axis=1))
    for b, x in zip(live, s):
        out[b] = (-(max(float(x), 0.0) ** 2) / len(k) / math.log(10), float(x) / len(k), len(k))
    return out


def carrier_fails(a: WbfmRows, b: int) -> list:
    """What speaks against a frequency-modulated carrier that is on all the time."""
    f = []
    if a.kurt[b] > KURT_MAX:
        f.append(f"envelope not constant ({a.kurt[b]:.2f})")
    if a.steady[b] < STEADY_MIN:
        f.append("not on all the time")
    if a.p99[b] > P99_MAX_HZ and a.kurt[b] <= P99_KURT:
        f.append(f"deviation {a.p99[b] / 1e3:.0f} kHz")
    return f


def window_result(ver, limit: float, a: WbfmRows, b: int, line: Line, fc: float, m: dict, what: str, dev: float):
    """The VerifyResult of one row from its measurements: `log10_p_noise`, `log10_p_line` (noise, a line of another origin: the bound is the worse of the two) and `fails` (what excludes the
    waveform whatever the numbers). One window event over the band measured. ver: the verifier; limit: the bound it verifies at."""
    size = {"n": line.n_bins}
    fails, noise, other = m.pop("fails"), m["log10_p_noise"], m["log10_p_line"]
    m.update(log10_p_noise=round(noise, 2), log10_p_line=round(other, 2))
    lo, hi = (float(x) for x in a.band[b])
    meas = {"carrier_offset_hz": round(float(a.carrier[b])), "occupied_hz": round(hi - lo), "deviation_p99_hz": round(float(a.p99[b])), "envelope": round(float(a.kurt[b]), 2),
            "cnr_db": round(a.cnr_db(b), 1), "line_db": round(10 * math.log10(max(line.ratio, 1e-12)), 1), "bins": line.n_bins, **m}
    text = f"{what} {meas['line_db']:.0f} dB over the noise, deviation {dev / 1e3:.1f} kHz, carrier {a.carrier[b] / 1e3:+.1f} kHz, {(hi - lo) / 1e3:.0f} kHz wide"
    if noise > limit:
        return ver.result(None, evidence=f"no line above the noise ({text})", measurements=meas, events=[], search=size)
    if fails:
        return ver.result(None, evidence="refused: " + "; ".join(fails) + f" ({text})", measurements=meas, events=[], search=size)
    ev = [Event(0.0, (a.n + 1) / a.fs, fc + lo, fc + hi, kind="window", window=True, log10_p=max(noise, other))]
    pfa = ver.bound_events(ev, size)
    text += f"; log10 P: noise {noise:.1f}, a line of another origin {other:.1f}"
    text += ": reported, not verified" if pfa is None else "; no check exists" if pfa <= limit else ": not enough to verify"
    if pfa is None:                                       # the waveform claims no bound (it stops at candidate): what was measured counts for the look-up's guess
        meas["supports"] = {"name": "supersonic tone", "weight": 1.0, "evidence": what}
    return ver.result(pfa, score=-max(noise, other), evidence=text, measurements=meas, handoff={"carrier_offset_hz": meas["carrier_offset_hz"]}, events=ev, search=size)


__all__ = ["CUT_HZ", "Line", "LOG10_FLOOR", "OTHER_MAX", "PROGRAMME_HZ", "WbfmRows", "carrier_fails", "programme_rms", "supersonic_line", "locked_subcarrier", "wbfm_rows", "window_result"]
