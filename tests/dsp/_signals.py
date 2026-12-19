"""Deterministic test inputs for the DSP primitives (NumPy only, no package imports).

`make_refs.py` feeds these to the LEGACY single-track functions and freezes their outputs in
`tests/data/dsp_ref_*.npz`; the tests regenerate the same inputs from the same seeds and compare the batched
primitives with the frozen outputs. Every generator takes a seed and returns complex64 / float32 arrays.
`fingerprint()` is stored next to each reference so a change in NumPy's random streams shows up as a clear
error instead of a numerical mismatch.
"""
from __future__ import annotations

import numpy as np


def fingerprint(x: np.ndarray) -> np.ndarray:
    """A few numbers that identify an input: length, sum, energy and the first samples."""
    x = np.asarray(x)
    z = x.astype(np.complex128).ravel()
    head = np.zeros(4, dtype=np.complex128)
    head[: min(4, len(z))] = z[:4]
    return np.concatenate([[len(z), z.sum().real, z.sum().imag, float(np.vdot(z, z).real)], head.real, head.imag])


def cnoise(rng: np.random.Generator, n: int, power: float = 1.0) -> np.ndarray:
    """Circular complex Gaussian noise with E|x|^2 = power."""
    s = np.sqrt(power / 2.0)
    return (s * rng.standard_normal(n) + 1j * s * rng.standard_normal(n)).astype(np.complex64)


def tone(n: int, f: float, fs: float, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return (amp * np.exp(1j * (2 * np.pi * f / fs * k + phase))).astype(np.complex64)


def rrc(beta: float, sps: int, span: int = 10) -> np.ndarray:
    """Root-raised-cosine taps (unit energy)."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1, dtype=np.float64) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 + beta * (4 / np.pi - 1)
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h * h))


# ----------------------------------------------------------------------------------------- spectra and tones
def tones_in_noise(seed: int, n: int = 65536, fs: float = 1e6) -> tuple[np.ndarray, float]:
    """Noise (power 1) plus three tones of different strength and one weak one."""
    rng = np.random.default_rng(seed)
    x = cnoise(rng, n)
    for f, a in ((-200e3, 3.0), (50e3, 1.0), (123.4e3, 0.3), (310e3, 0.12)):
        x += tone(n, f, fs, a, phase=float(rng.uniform(0, 2 * np.pi)))
    return x, fs


def psk_signal(seed: int, n: int = 65536, fs: float = 1e6, sps: int = 8, order: int = 2, beta: float = 0.35,
               snr_db: float = 20.0, f_off: float = 0.0) -> tuple[np.ndarray, float]:
    """RRC-shaped BPSK / QPSK in noise: a line at the symbol rate in |y|^2, at 2 f_off in y^2 (BPSK)."""
    rng = np.random.default_rng(seed)
    n_sym = n // sps + 20
    sym = np.exp(2j * np.pi * rng.integers(0, order, n_sym) / order + (1j * np.pi / 4 if order == 4 else 0))
    up = np.zeros(n_sym * sps, dtype=np.complex128)
    up[::sps] = sym
    y = np.convolve(up, rrc(beta, sps), mode="same")[:n]
    y /= np.sqrt(np.mean(np.abs(y) ** 2))
    y = y * np.exp(2j * np.pi * f_off / fs * np.arange(n))
    return (y + cnoise(rng, n, 10 ** (-snr_db / 10))).astype(np.complex64), fs


def fsk_burst_train(seed: int, n: int = 131072, fs: float = 48e3 * 8, rs: float = 9600.0, dev: float = 4800.0,
                    snr_db: float = 18.0, f_off: float = 1.5e3, n_bursts: int = 6) -> tuple[np.ndarray, float, np.ndarray]:
    """Phase-continuous 2-FSK bursts separated by noise-only gaps. Returns (y, fs, on mask of the truth)."""
    rng = np.random.default_rng(seed)
    sps = int(round(fs / rs))
    y = cnoise(rng, n, 10 ** (-snr_db / 10)).astype(np.complex128)
    on = np.zeros(n, dtype=bool)
    slot = n // n_bursts
    for k in range(n_bursts):
        s0 = k * slot + int(rng.integers(slot // 10, slot // 4))
        nb = int(rng.integers(60, 160))
        bits = rng.integers(0, 2, nb)
        f = np.repeat(np.where(bits > 0, dev, -dev), sps) + f_off
        ph = 2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)
        m = min(len(ph), n - s0)
        y[s0: s0 + m] += np.exp(1j * ph[:m])
        on[s0: s0 + m] = True
    return y.astype(np.complex64), fs, on


def ofdm_signal(seed: int, n: int = 1 << 17, fs: float = 1.92e6, nfft: int = 128, cp: int = 9, n_used: int = 72,
                snr_db: float = 15.0, gap_every: int = 0) -> tuple[np.ndarray, float]:
    """CP-OFDM with QPSK on `n_used` subcarriers around DC (DC nulled). `gap_every` > 0 blanks every
    `gap_every`-th symbol (a crude TDD pattern)."""
    rng = np.random.default_rng(seed)
    sym_len = nfft + cp
    n_sym = n // sym_len + 2
    out = []
    used = np.r_[np.arange(1, n_used // 2 + 1), np.arange(nfft - n_used // 2, nfft)]
    for k in range(n_sym):
        X = np.zeros(nfft, dtype=np.complex128)
        X[used] = np.exp(1j * (np.pi / 2 * rng.integers(0, 4, len(used)) + np.pi / 4))
        s = np.fft.ifft(X) * np.sqrt(nfft / len(used))
        s = np.concatenate([s[-cp:], s])
        if gap_every and k % gap_every == gap_every - 1:
            s = s * 0
        out.append(s)
    y = np.concatenate(out)[:n]
    return (y + cnoise(rng, n, 10 ** (-snr_db / 10))).astype(np.complex64), fs


def fm_with_pilot(seed: int, n: int = 1 << 17, fs: float = 240e3, dev: float = 60e3, pilot_hz: float = 19e3,
                  snr_db: float = 25.0) -> tuple[np.ndarray, float]:
    """FM carrying band-limited noise 'audio' plus a 19 kHz pilot: the discriminator output has a line at 19 kHz."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    A = np.fft.rfft(a)
    fr = np.fft.rfftfreq(n, 1 / fs)
    A[fr > 12e3] = 0
    a = np.fft.irfft(A, n)
    a = 0.8 * a / np.max(np.abs(a))
    m = a + 0.1 * np.sin(2 * np.pi * pilot_hz / fs * np.arange(n))
    ph = 2 * np.pi * dev / fs * np.cumsum(m)
    y = np.exp(1j * ph)
    return (y + cnoise(rng, n, 10 ** (-snr_db / 10))).astype(np.complex64), fs


def am_tone_signal(seed: int, n: int = 1 << 16, fs: float = 48e3, tones=(1000.0, 2500.0), depth: float = 0.4,
                   snr_db: float = 25.0) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    env = 1.0 + depth * sum(np.cos(2 * np.pi * f * t) for f in tones) / len(tones)
    y = env * np.exp(1j * (2 * np.pi * 700.0 * t + 0.3))
    return (y + cnoise(rng, n, 10 ** (-snr_db / 10))).astype(np.complex64), fs


# ----------------------------------------------------------------------------------------- burst power series
BURST_FS = 20e6
BURST_N = 1 << 18          # 13.1 ms at 20 MSps


def _rect_pulses(n: int, starts: np.ndarray, widths: np.ndarray, amps: np.ndarray) -> np.ndarray:
    env = np.zeros(n, dtype=np.float64)
    for s, w, a in zip(starts, widths, amps):
        s, w = int(s), int(w)
        if s >= n:
            continue
        env[s: min(s + w, n)] = a
    return env


def burst_rows(seed: int) -> tuple[np.ndarray, list[str], float]:
    """Power series |y|^2 (float32) of several emissions in unit-power noise at BURST_FS, one per row:

        noise        nothing but noise                              (no bursts)
        continuous   a carrier on for the whole record              (one burst, edge to edge)
        pulses       0.5 us pulses at a jittered 13 us PRI          (many short bursts)
        packets      packets 0.3-1 ms with 3 us dips inside them    (merging of short gaps)
        mixed        packets of very different strength, a weak one below the peak margin, a burst
                     touching each end of the record
        fading       a continuous emission with deep slow fades     (hysteresis, fragments)
        pairs        pulse pairs 12 us apart (DME-like) every 300 us, 3.5 us wide
    """
    rng = np.random.default_rng(seed)
    n, fs = BURST_N, BURST_FS
    rows, names = [], []

    def finish(env_amp, name):
        y = cnoise(rng, n).astype(np.complex128)
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, n) * 0.05)      # slight phase wander (irrelevant for |y|^2 shape)
        y += env_amp * ph
        rows.append((np.abs(y) ** 2).astype(np.float32))
        names.append(name)

    finish(np.zeros(n), "noise")
    finish(np.full(n, 10 ** (20 / 20)), "continuous")
    pri = int(13e-6 * fs)
    st = np.arange(200, n - 20, pri) + rng.integers(-15, 16, len(np.arange(200, n - 20, pri)))
    finish(_rect_pulses(n, st, np.full(len(st), int(0.5e-6 * fs)), np.full(len(st), 10 ** (25 / 20))), "pulses")
    # packets with internal dips
    env = np.zeros(n)
    t = 3000
    while t < n - 30000:
        L = int(rng.integers(int(0.3e-3 * fs), int(1.0e-3 * fs)))
        a = 10 ** (rng.uniform(15, 28) / 20)
        env[t: t + L] = a
        for _ in range(int(rng.integers(1, 4))):            # 3 us dips
            d = t + int(rng.integers(200, max(L - 200, 201)))
            env[d: d + int(3e-6 * fs)] = 0.0
        t += L + int(rng.integers(int(50e-6 * fs), int(500e-6 * fs)))
    finish(env, "packets")
    # mixed strengths, edge-touching bursts, one weak burst
    env = np.zeros(n)
    env[: int(80e-6 * fs)] = 10 ** (18 / 20)                             # touches the start
    env[n - int(60e-6 * fs):] = 10 ** (22 / 20)                          # touches the end
    pos = int(0.4e-3 * fs)
    for snr in (30, 12, 5, 24, 16, 9, 35, 20):
        L = int(rng.integers(int(40e-6 * fs), int(600e-6 * fs)))
        env[pos: pos + L] = 10 ** (snr / 20)
        pos += L + int(rng.integers(int(30e-6 * fs), int(900e-6 * fs)))
    finish(env, "mixed")
    # fading continuous emission (Rayleigh-like slow envelope)
    k = np.arange(n) / fs
    fade = np.abs(np.convolve(rng.standard_normal(n // 512 + 8) + 1j * rng.standard_normal(n // 512 + 8), np.ones(6) / 6, mode="same"))
    fade = np.interp(k, np.arange(len(fade)) * 512 / fs, fade)
    finish(10 ** (14 / 20) * fade / np.sqrt(np.mean(fade ** 2)), "fading")
    # DME-like pulse pairs
    st = np.arange(500, n - 400, int(300e-6 * fs))
    st = np.sort(np.concatenate([st, st + int(12e-6 * fs)]))
    finish(_rect_pulses(n, st, np.full(len(st), int(3.5e-6 * fs)), np.full(len(st), 10 ** (22 / 20))), "pairs")
    return np.stack(rows), names, fs


# the four burst scales of measure_descriptors.measure_track (fine on the wide band, coarse/packet/frame on the
# tight band) as keyword sets for detect_bursts; fs-dependent smoothing is resolved for BURST_FS
def burst_param_sets(fs: float = BURST_FS) -> dict[str, dict]:
    return {
        "fine": dict(smooth_s=0.1e-6, merge_gap_s=0.2e-6, min_len_s=0.2e-6, min_margin_db=8.0, min_len_samples=2, peak_margin_db=11.0),
        "coarse": dict(smooth_s=max(4e-6, 3.0 / fs), merge_gap_s=6e-6, min_len_s=2e-6, min_margin_db=6.0, min_len_samples=4, peak_margin_db=7.0),
        "packet": dict(smooth_s=max(8e-6, 3.0 / fs), merge_gap_s=100e-6, min_len_s=20e-6, min_margin_db=6.0, min_len_samples=4, peak_margin_db=7.0),
        "frame": dict(smooth_s=max(8e-6, 3.0 / fs), merge_gap_s=2e-3, min_len_s=0.5e-3, min_margin_db=6.0, min_len_samples=4, peak_margin_db=7.0),
        "nopeak": dict(smooth_s=2e-6, merge_gap_s=10e-6, min_len_s=1e-6, min_margin_db=6.0, min_len_samples=1, peak_margin_db=0.0),
    }


# ----------------------------------------------------------------------------------------- bits and soft symbols
def soft_symbol_stream(seed: int, n_sym: int = 2000, pattern: np.ndarray | None = None, at=(100, 900, 1500),
                       noise: float = 0.6) -> np.ndarray:
    """4-level soft symbols (+-1, +-3, scaled by an arbitrary gain) with `pattern` inserted at positions `at`."""
    rng = np.random.default_rng(seed)
    s = rng.choice(np.array([-3.0, -1.0, 1.0, 3.0]), n_sym)
    if pattern is not None:
        for p in at:
            s[p: p + len(pattern)] = pattern
    return (1.7 * s + noise * rng.standard_normal(n_sym)).astype(np.float64)


def random_bits(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, n).astype(np.uint8)


# ----------------------------------------------------------------------------------------- channelizer capture
CAP_RATE = 20e6
CAP_FC = 100e6
CAP_N = 3_000_000           # three chunks of 2^20 after guards


def capture_iq(seed: int, n: int = CAP_N, rate: float = CAP_RATE) -> np.ndarray:
    """A wideband capture: noise, three tones, a bursty narrowband FSK emitter, a PSK carrier near the band edge."""
    rng = np.random.default_rng(seed)
    x = cnoise(rng, n, 1.0).astype(np.complex64)
    k = np.arange(n, dtype=np.float64)
    for f, a in ((1.234e6, 8.0), (-3.3e6, 3.0), (6.01e6, 5.0)):
        x += (a * np.exp(2j * np.pi * f / rate * k)).astype(np.complex64)
    # bursty 2-FSK at +2.5 MHz, 50 kbps, bursts of 2 ms every 7 ms
    sps = int(rate / 50e3)
    for s0 in range(30_000, n - 50_000, 140_000):
        bits = rng.integers(0, 2, 40000 // sps + 1)
        f = np.repeat(np.where(bits > 0, 25e3, -25e3), sps)[:40000] + 2.5e6
        ph = 2 * np.pi * np.cumsum(f) / rate
        x[s0: s0 + 40000] += (4.0 * np.exp(1j * ph)).astype(np.complex64)
    # a QPSK carrier close to the upper band edge (its extraction wraps around the capture's spectrum)
    sym = np.exp(1j * (np.pi / 2 * rng.integers(0, 4, n // 40 + 2) + np.pi / 4))
    pul = np.repeat(sym, 40)[:n]
    x += (2.0 * pul * np.exp(2j * np.pi * 9.6e6 / rate * k)).astype(np.complex64)
    return x.astype(np.complex64)


def write_capture(x: np.ndarray, path, dtype: str) -> None:
    """ci16_le (scaled to use the 16-bit range, rounded) or cf32_le."""
    if dtype == "ci16_le":
        scale = 0.25 * 32767 / max(float(np.max(np.abs(x.real))), float(np.max(np.abs(x.imag))), 1e-9)
        iq = np.empty(2 * len(x), dtype="<i2")
        iq[0::2] = np.clip(np.round(x.real * scale), -32768, 32767)
        iq[1::2] = np.clip(np.round(x.imag * scale), -32768, 32767)
        iq.tofile(path)
    elif dtype == "cf32_le":
        x.astype("<c8").tofile(path)
    else:
        raise ValueError(dtype)


# (f_center offset from CAP_FC, bw, oversample, t0, t1) requests served to the legacy extract and the channelizer
CHANNEL_REQUESTS = [
    (1.234e6, 200e3, 2.5, 0.0, None),        # tone, q = 32
    (2.5e6, 120e3, 2.5, 0.0, None),          # bursty FSK, q = 32
    (2.5e6, 120e3, 1.15, 0.0, None),         # same band, tight oversample (q = 64)
    (0.0, 8e6, 2.5, 0.0, None),              # wide: q = 1
    (-3.3e6, 1e3, 2.5, 0.0, None),           # very narrow: q capped at CHUNK // 32
    (9.6e6, 1.0e6, 2.5, 0.0, None),          # at the band edge: wraps around
    (2.5e6, 120e3, 2.5, 0.0601, 0.1203),     # time window across a chunk boundary
    (-5.0e6, 2.0e6, 2.5, 0.01, 0.02),        # window inside the first chunk
]
