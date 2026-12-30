"""Test transmitters: what every `nacw/synth/waveforms/<id>.py` exposes as its module-level `SYNTH`.

    case = SYNTH.case(rng, snr_db=15.0)        # valid frames, random carrier and timing offsets, noise at the SNR
    case.iq, case.fs, case.fc_hz               # complex baseband centred on the waveform's nominal channel
    SYNTH.check(case.truth, demod_result)      # the identity fields were recovered

`frames(rng)` (per waveform) returns the clean, unit-amplitude baseband at `fs` and the truth dict; `case` adds
a random carrier offset (|f| <= max_f_off_hz), a random start delay (<= max_t_off_s, with a fractional-sample
part) and complex Gaussian noise whose power over `bw_hz` sits `snr_db` below the mean power of the clean signal's
on-samples (the SNR convention of the original decoder tests: the SNR of a burst while it is on). `emission(case)` wraps a case as a stage input
(SnippetSource + Emission box of `bw_hz`). `confirm_expected` says whether this phase's demodulator can reach
CONFIRMED on these frames, and the two `*_min_snr_db` the lowest test SNR (of 10 / 15 / 20 / 30 dB) at which
the round-trip test requires verification / confirmation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...core.capture import SnippetSource
from ...core.types import DemodResult, Emission


@dataclass
class Case:
    iq: np.ndarray
    fs: float
    fc_hz: float
    bw_hz: float
    truth: dict = field(default_factory=dict)
    snr_db: float = 0.0


def on_power(x: np.ndarray) -> float:
    """Mean power of the non-zero samples of a CLEAN signal (the bursts, not the gaps)."""
    on = np.abs(x) > 0
    return float(np.mean(np.abs(x[on]) ** 2)) if on.any() else 1.0


def add_noise(x: np.ndarray, fs: float, bw: float, snr_db: float, rng, p_on: float | None = None) -> np.ndarray:
    """Noise so that the signal's mean on-sample power over `bw` is snr_db above the noise in `bw`. Pass `p_on`
    (`on_power` of the clean frames) whenever x went through a fractional delay or a filter: their ringing makes every
    sample non-zero, and the on-power taken from x itself would then be the whole-record mean (a bursty signal would
    get 1 / duty cycle of extra SNR)."""
    p = on_power(x) if p_on is None else float(p_on)
    n0 = p / 10 ** (snr_db / 10) * fs / bw
    nz = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))).astype(np.complex64) / math.sqrt(2)
    return (x + nz * math.sqrt(n0)).astype(np.complex64)


def noise_only(n: int, rng) -> np.ndarray:
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)).astype(np.complex64)


def place(buf: np.ndarray, x: np.ndarray, fs: float, t0: float) -> None:
    n0 = int(t0 * fs)
    n = min(len(x), len(buf) - n0)
    if n > 0:
        buf[n0: n0 + n] += x[:n]


def frac_delay(x: np.ndarray, d_samples: float) -> np.ndarray:
    """Delay by a fraction of a sample (FFT phase ramp, circular: callers leave zero padding at the end)."""
    if abs(d_samples) < 1e-9:
        return x
    n = len(x)
    f = np.fft.fftfreq(n)
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * d_samples)).astype(np.complex64)


class Synth:
    waveform_id: str = ""
    fs: float = 1e6                 # sample rate of a case
    fc_hz: float = 0.0              # RF centre of the case (the waveform's nominal channel)
    bw_hz: float = 1e6              # SNR reference bandwidth (and the Emission box width)
    max_f_off_hz: float = 0.0       # random carrier offset range
    max_t_off_s: float = 1e-3       # random start delay range
    duration_s: float = 0.2         # typical case length (the noise-only negative cases use it)
    confirm_expected: bool = True
    verify_min_snr_db: float = 10.0
    confirm_min_snr_db: float = 15.0
    channels_hz: tuple = ()         # the channels a synthetic capture puts it on (scenes.r_transmitter); empty: anywhere the record allows

    def frames(self, rng) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def case(self, rng, snr_db: float, f_off_hz: float | None = None, t_off_s: float | None = None) -> Case:
        x, truth = self.frames(rng)
        x = np.asarray(x, dtype=np.complex64)
        p_on = on_power(x)                          # before the delay: its ringing would fill the gaps
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        t = np.arange(len(x)) / self.fs
        x = (x * np.exp(2j * np.pi * f_off * t)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        return Case(add_noise(x, self.fs, self.bw_hz, snr_db, rng, p_on), self.fs, self.fc_hz, self.bw_hz, truth, snr_db)

    def check(self, truth: dict, d: DemodResult) -> bool:
        """The identity fields of `truth` were recovered (and nothing foreign)."""
        raise NotImplementedError


def emission(case: Case, bw_hz: float | None = None, snr_db: float | None = None) -> Emission:
    """A case as a stage input: the whole array as an in-memory source centred on case.fc_hz, the box of bw_hz."""
    bw = case.bw_hz if bw_hz is None else bw_hz
    src = SnippetSource(case.iq, case.fs, case.fc_hz)
    return Emission(source=src, f_lo=case.fc_hz - 0.5 * bw, f_hi=case.fc_hz + 0.5 * bw, snr_db=snr_db)


def resample_complex(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling with a small rational ratio (negative-set helper)."""
    from fractions import Fraction

    from scipy import signal as sps
    if abs(fs_in - fs_out) < 1e-6 * fs_out:
        return x.astype(np.complex64)
    fr = Fraction(fs_out / fs_in).limit_denominator(256)
    return sps.resample_poly(x, fr.numerator, fr.denominator).astype(np.complex64)


def speech_like(rng, fs: float, dur: float) -> np.ndarray:
    """Band-limited synthetic speech, unit 99.9th percentile: voiced syllables of 120-300 ms (a harmonic source on a gliding pitch of 95-140 or 170-220 Hz, three
    random formants, a syllabic envelope), unvoiced bursts, pauses between words; 250-3200 Hz (weather radio, air-band voice)."""
    from scipy import signal as sps
    n = int(dur * fs)
    out = np.zeros(n)
    f0b = rng.uniform(95, 140) if rng.random() < 0.7 else rng.uniform(170, 220)
    pos = float(rng.uniform(0, 0.1))
    while pos < dur:
        if rng.random() < 0.2:
            pos += rng.uniform(0.06, 0.25)                              # pause between words
            continue
        L = rng.uniform(0.12, 0.3)
        a, b = int(pos * fs), min(int((pos + L) * fs), n)
        if b - a < 16:
            break
        tt = np.arange(b - a) / fs
        # prosody: each syllable has its own pitch target (accent, declination) and a glide across it; the
        # period jitters from cycle to cycle by about 1 % (a random walk of the instantaneous pitch)
        start = f0b * rng.uniform(0.8, 1.25)
        glide = rng.uniform(-0.25, 0.2)
        jit = np.cumsum(rng.standard_normal(b - a)) * (0.01 / np.sqrt(fs * 0.01))
        f0 = start * (1 + glide * tt / L) * (1 + jit)
        ph = 2 * np.pi * np.cumsum(f0) / fs
        forms = [(rng.uniform(300, 800), rng.uniform(80, 160)), (rng.uniform(900, 2200), rng.uniform(100, 200)),
                 (rng.uniform(2300, 3000), rng.uniform(150, 250))]
        sig = np.zeros(b - a)
        for k in range(1, int(3400 / f0b) + 1):
            fk = k * f0b
            g = 0.03 + sum(np.exp(-((fk - F) / B) ** 2) * w for (F, B), w in zip(forms, (1.0, 0.6, 0.3)))
            sig += g / k ** 0.5 * np.sin(k * ph + rng.uniform(0, 2 * np.pi))
        env = np.sin(np.pi * tt / L) ** 0.8
        seg = env * sig * rng.uniform(0.4, 1.0)
        if rng.random() < 0.35:                                         # an unvoiced consonant at the onset
            m = min(int(rng.uniform(0.03, 0.07) * fs), b - a)
            nz = rng.standard_normal(m)
            seg[:m] += 0.4 * np.std(sig) * sps.lfilter(*sps.butter(2, [2000, 3400], "bandpass", fs=fs), nz)
        out[a:b] += seg
        pos += L
    h = sps.firwin(257, [250, 3200], pass_zero=False, fs=fs)
    out = np.convolve(out, h, mode="same")
    pk = np.percentile(np.abs(out), 99.9)
    return out / max(pk, 1e-12)


def _table() -> list[int]:
    out = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        out.append(c)
    return out


CRC_TABLE = _table()


def check_sequence(data: bytes) -> bytes:
    """The check of HDLC frames (AX.25, AIS) and of the D-STAR header, by table: CRC-16 0x1021 reflected, from ones, complemented, low octet first."""
    r = 0xFFFF
    for v in data:
        r = (r >> 8) ^ CRC_TABLE[(r ^ v) & 0xFF]
    r ^= 0xFFFF
    return bytes([r & 0xFF, r >> 8])


def gmsk(bits: list[int], fs: float, baud: float, bt: float, h: float = 0.5, ramp_bits: int = 0) -> np.ndarray:
    """Bits (1: the higher frequency) as GMSK, the first and last held over a ramp."""
    pad = max(ramp_bits, 2)
    a = np.array([bits[0]] * pad + list(bits) + [bits[-1]] * pad) * 2.0 - 1.0
    n = int(len(a) / baud * fs)
    f = a[np.minimum((np.arange(n) / fs * baud).astype(int), len(a) - 1)]
    s = np.sqrt(np.log(2)) / (2 * np.pi * bt) * fs / baud
    t = np.arange(-int(4 * s) - 1, int(4 * s) + 2)
    g = np.exp(-0.5 * (t / s) ** 2)
    x = np.exp(2j * np.pi * np.cumsum(np.convolve(f, g / g.sum(), mode="same")) * h * baud / 2 / fs)
    r = pad / baud * fs
    k = np.arange(n)
    env = np.clip(k / r, 0, 1) * np.clip((n - 1 - k) / r, 0, 1)
    return (x * env).astype(np.complex64)


# Morse of the navigation aids' identification
MORSE_CODE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --..".split()))


def keying(word: str, unit: float, fs: float, dur: float, every: float, start: float) -> np.ndarray:
    """On (1) and off (0) of `word` in Morse, sent every `every` s from `start` (which may be negative), edges of 5 ms."""
    out = np.zeros(int(dur * fs))
    t0 = start
    while t0 < dur:
        t = t0
        for c in word:
            for s in MORSE_CODE[c]:
                d = unit * (3 if s == "-" else 1)
                a, b = int(round(t * fs)), int(round((t + d) * fs))
                out[max(a, 0): max(b, 0)] = 1.0
                t += d + unit
            t += 2 * unit
        t0 += every
    n = max(1, int(5e-3 * fs))
    return np.convolve(out, np.ones(n) / n, mode="same")


def letters(rng, n: int) -> str:
    return "".join(chr(65 + int(k)) for k in rng.integers(0, 26, n))


def voice_band(rng, fs: float, dur: float, depth: float) -> np.ndarray:
    """A voice-band test signal of 300 to 3000 Hz and peak depth `depth`: the synthetic speech above, or as often noise that falls 6 dB an octave from 500 Hz in syllables of 120 to 300 ms with pauses."""
    from scipy import signal as sps
    n = int(dur * fs)
    if rng.random() < 0.5:
        s = speech_like(rng, fs, dur)
    else:
        env, t = np.zeros(n), 0.0
        while t < dur:
            d = rng.uniform(0.12, 0.3)
            k = np.arange(int(t * fs), min(int((t + d) * fs), n))
            env[k] = rng.uniform(0.4, 1.0) * np.sin(np.pi * np.clip((k / fs - t) / d, 0, 1)) ** 0.8
            t += d + (rng.uniform(0.06, 0.25) if rng.random() < 0.3 else 0.0)
        s = env * sps.lfilter(*sps.butter(1, 500, fs=fs), rng.standard_normal(n))
    s = np.convolve(s, sps.firwin(401, [300, 3000], pass_zero=False, fs=fs), mode="same")
    return depth * np.clip(s / max(float(np.percentile(np.abs(s), 99.9)), 1e-12), -1, 1)


# ------ AX.25 (aprs_ax25_1200, packet_9600_g3ruh)
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"


def address(call: str, ssid: int, last: bool, used: bool = False) -> bytes:
    return bytes([ord(c) << 1 for c in call.ljust(6)]) + bytes([0x60 | (0x80 if used else 0) | (ssid << 1) | int(last)])


def line_bits(frame: bytes, flags_before: int, flags_after: int) -> list[int]:
    """Flags, stuffed frame and check, flags; NRZI coded (0: change)."""
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    out, ones = flag * flags_before, 0
    for v in frame + check_sequence(frame):
        for j in range(8):
            x = (v >> j) & 1
            out.append(x)
            ones = ones + 1 if x else 0
            if ones == 5:
                out.append(0)
                ones = 0
    out += flag * flags_after
    level, line = 1, []
    for x in out:
        level = level if x else 1 - level
        line.append(level)
    return line
