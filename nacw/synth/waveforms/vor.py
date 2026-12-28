"""Reference transmitter of a VOR (VHF omnidirectional range), written from its description, not from the receiver.

14 CFR 171.7 (Annex 10 Vol I 3.3), ITU-R SM.1009-1 and an FAA report (DTIC ADA087311): one carrier (+- 0.002 %) amplitude-modulated 30 % by 30 Hz, 30 % by a 9960 Hz subcarrier that a second
30 Hz swings by 480 Hz (index 16), and by 1020 Hz keyed in Morse; speech on some. The phase between the two 30 Hz is arbitrary here. A Doppler station's subcarrier is
also amplitude-modulated by the motion of its antennas. Letters are drawn at random.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth, speech_like

CODE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --..".split()))


def keying(word: str, unit: float, fs: float, dur: float, every: float, start: float) -> np.ndarray:
    """On (1) and off (0) of `word` in Morse, sent every `every` s from `start` (which may be negative), edges of 5 ms."""
    out = np.zeros(int(dur * fs))
    t0 = start
    while t0 < dur:
        t = t0
        for c in word:
            for s in CODE[c]:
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


def vor(rng, fs: float, dur: float, word: str = "", unit: float = 0.12, every: float = 10.0, start: float = 0.5, voice: float = 0.0, doppler: bool = False, depths=(0.3, 0.3, 0.08),
        ratio: float = 16.0, f_sub: float = 9960.0) -> np.ndarray:
    """The clean baseband, unit carrier."""
    t = np.arange(int(dur * fs)) / fs
    a, b, c, d = rng.uniform(0, 2 * np.pi, 4)
    sub = np.cos(2 * np.pi * f_sub * t + ratio * np.sin(2 * np.pi * 30.0 * t + a) + b)
    if doppler:
        sub = sub * (1 + 0.2 * np.cos(2 * np.pi * 60.0 * t + d))
    m = depths[0] * np.cos(2 * np.pi * 30.0 * t + c) + depths[1] * sub
    if word:
        m = m + depths[2] * keying(word, unit, fs, dur, every, start) * np.sin(2 * np.pi * 1020.0 * t)
    if voice:
        s = np.convolve(speech_like(rng, fs, dur), sps.firwin(401, [300, 3000], pass_zero=False, fs=fs), mode="same")
        m = m + voice * s / max(float(np.percentile(np.abs(s), 99.9)), 1e-12)
    return ((1 + m) * np.exp(1j * rng.uniform(0, 2 * np.pi))).astype(np.complex64)


class VorSynth(Synth):
    """0.6 s of one station."""

    waveform_id = "vor"
    fs = 80e3
    fc_hz = 113.5e6
    bw_hz = 20.9e3
    duration_s = 0.6
    max_f_off_hz = 2300.0             # 0.002 % of 115 MHz
    max_t_off_s = 2e-3
    confirm_expected = False          # no check: VERIFIED is the ceiling
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        dv = bool(rng.random() < 0.5)
        x = vor(rng, self.fs, self.duration_s, letters(rng, 3), start=float(rng.uniform(-3.0, 0.3)), doppler=dv)
        return x, {"doppler": dv}

    def check(self, truth, d):
        return bool(d.fields.get("subcarrier_hz") and abs(d.fields["subcarrier_hz"] - 9960) < 30)


SYNTH = VorSynth()
