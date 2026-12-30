"""Reference transmitter of analogue land-mobile voice (11K0F3E and 16K0F3E): speech-like audio with 6 dB per octave of pre-emphasis and a limiter on an FM carrier, over a CTCSS
tone, a DCS word or nothing. Written from the catalogue records lmr_analog_nbfm, ctcss and dcs_cdcss; the DCS words are
written out, not computed by the receiver's division. A push-to-talk transmission inside the window in half of the cases, else the carrier is on all the time.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth, speech_like

TONES = (67.0, 71.9, 77.0, 88.5, 100.0, 107.2, 114.8, 123.0, 131.8, 141.3, 151.4, 162.2, 179.9, 192.8, 203.5, 218.1, 233.6, 250.3)
# DCS words, bit 23 ... bit 1: 134 as ETSI TS 103 236 table 2 prints it, two more of the same code
WORDS = {"134": "01011101101100001011100", "023": "11101100011100000010011", "754": "01000001111100111101100"}


def dcs_signal(word: str, fs: float, n: int, t0: float) -> np.ndarray:
    bits = np.array([1.0 if c == "1" else -1.0 for c in reversed(word)])
    x = bits[np.floor((np.arange(n) / fs + t0) * 134.4).astype(int) % 23]
    return sps.filtfilt(*sps.butter(2, 250.0, fs=fs), x)


def nbfm_voice(rng, fs: float, dur: float, dev: float, tone_hz: float | None = None, dcs: str | None = None, sub_dev: float = 500.0, inverted: bool = False) -> np.ndarray:
    a = speech_like(rng, fs, dur)
    a = np.diff(a, prepend=0.0) * fs / (2 * np.pi * 1000.0)                       # pre-emphasis about 1 kHz
    a = np.convolve(a, sps.firwin(401, [300, 3000], pass_zero=False, fs=fs), mode="same")
    a = np.clip(a / max(float(np.percentile(np.abs(a), 98)), 1e-9), -1, 1)
    f = (dev - (sub_dev if tone_hz or dcs else 0.0)) * a
    t = np.arange(len(a)) / fs
    if tone_hz:
        f = f + sub_dev * np.sin(2 * np.pi * tone_hz * t + rng.uniform(0, 2 * np.pi))
    if dcs:
        f = f + (-1 if inverted else 1) * sub_dev * dcs_signal(WORDS[dcs], fs, len(a), float(rng.uniform(0, 1)))
    return np.exp(1j * (2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi))).astype(np.complex64)


def squelch_only(rng, fs: float, dur: float, kind: str, sub_dev: float = 500.0, tone_hz: float | None = None, word: str | None = None, inverted: bool = False, ppm: float = 0.0,
                 turn_off: bool = False, lead_s: float = 0.0, voice_dev: float = 0.0) -> np.ndarray:
    """A keyed carrier with its squelch signalling ("ctcss", "dcs" or "none") and, where voice_dev is given, soft speech over it: a repeater between two speakers, a key pressed and nothing
    said. `ppm`: the encoder's clock error. `turn_off`: DCS ends with 0.18 s of a 134.4 Hz square wave. `lead_s`: noiseless silence before and after."""
    n = int(dur * fs)
    t = np.arange(n) / fs * (1 + 1e-6 * ppm)
    f = np.zeros(n)
    if kind == "ctcss":
        f = np.sin(2 * np.pi * (tone_hz or 100.0) * t + rng.uniform(0, 2 * np.pi))
    elif kind == "dcs":
        bits = np.array([1.0 if c == "1" else -1.0 for c in reversed(word or WORDS["134"])]) * (-1 if inverted else 1)
        f = bits[np.floor((t + rng.uniform(0, 1)) * 134.4).astype(int) % 23]
        if turn_off:
            k = n - int(0.18 * fs)
            f[k:] = np.where(np.mod(t[k:] * 268.8, 2) < 1, 1.0, -1.0)
        f = sps.filtfilt(*sps.butter(2, 250.0, fs=fs), f)
    f = sub_dev * f
    if voice_dev:
        a = np.convolve(np.diff(speech_like(rng, fs, dur), prepend=0.0) * fs / (2 * np.pi * 1000.0), sps.firwin(401, [300, 3000], pass_zero=False, fs=fs), mode="same")[:n]
        f = f + voice_dev * np.clip(a / max(float(np.percentile(np.abs(a), 98)), 1e-9), -1, 1)
    x = np.exp(1j * (2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi))).astype(np.complex64)
    pad = np.zeros(int(lead_s * fs), dtype=np.complex64)
    return np.concatenate([pad, x, pad])


class LmrAnalogNbfmSynth(Synth):
    """1.2 s of one land-mobile channel at 50 kHz."""

    waveform_id = "lmr_analog_nbfm"
    overlaps = ("noaa_weather_radio",)      # a weather station is FM voice on a channel of its own: only the channel tells them apart
    fs = 50e3
    fc_hz = 155.0e6
    bw_hz = 12.5e3
    duration_s = 1.2
    max_f_off_hz = 1000.0
    max_t_off_s = 2e-3
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        wide, kind = rng.random() < 0.5, ("ctcss", "dcs", "none")[int(rng.integers(3))]
        tone = float(rng.choice(TONES)) if kind == "ctcss" else None
        word = str(rng.choice(sorted(WORDS))) if kind == "dcs" else None
        inv = bool(rng.random() < 0.5)
        x = nbfm_voice(rng, self.fs, self.duration_s, 5000.0 if wide else 2500.0, tone, word, float(rng.uniform(500, 800) if wide else rng.uniform(300, 500)), inv)
        keyed = None
        if rng.random() < 0.5:
            keyed = (float(rng.uniform(0.02, 0.2 * min(self.duration_s, 1.0))), self.duration_s - float(rng.uniform(0.02, 0.2 * min(self.duration_s, 1.0))))
            t = np.arange(len(x)) / self.fs
            x = np.where((t >= keyed[0]) & (t < keyed[1]), x, 0).astype(np.complex64)
        return x, {"ctcss_hz": tone, "dcs_code": (word + "NI"[inv]) if word else None, "keyed": keyed}

    def check(self, truth, d):
        f = d.fields
        return bool(f.get("transmissions", 0) >= 1 and f.get("ctcss_hz") == truth["ctcss_hz"] and f.get("dcs") == (truth["dcs_code"] is not None))


SYNTH = LmrAnalogNbfmSynth()
