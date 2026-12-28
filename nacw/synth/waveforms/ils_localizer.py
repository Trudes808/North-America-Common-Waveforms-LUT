"""Reference transmitter of an ILS localizer, written from Annex 10 Vol I 3.1.3, not from the receiver.

A carrier (+- 0.005 %, 3.1.3.2.1) amplitude-modulated by 90 and 150 Hz tones whose waves pass zero together (3.1.3.5.3.3), 20 % each on the course line (3.1.3.5.1), one deeper than the other beside it, 30 to
60 % together (3.1.3.5.3.6.1), within 2.5 % of their frequencies (3.1.3.5.3 a); 1020 Hz keyed in Morse, 5 to 15 % (3.1.3.9.2). One localizer in three has two carriers 5 to 14 kHz apart about the channel, the clearance
signal weaker here. One in three carries a voice-band signal of 50 % peak depth, the most 3.1.3.8.3.2 allows, and its identification a ninth of that (a). Letters are drawn at random after the I that marks a localizer (3.1.3.9.3).
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, keying, letters, voice_band


def localizer(rng, fs: float, dur: float, d90: float, d150: float, word: str = "", unit: float = 0.12, every: float = 9.0, start: float = 0.5, scale: float = 1.0, ident: float = 0.08,
              apart_hz: float = 0.0, second_db: float = -8.0, voice: float = 0.0) -> np.ndarray:
    """The clean baseband: one carrier of unit level at 0 Hz, or two `apart_hz` apart about it."""
    t = np.arange(int(dur * fs)) / fs
    p = rng.uniform(0, 1 / 30.0)
    tone = lambda a, b: a * np.sin(2 * np.pi * 90.0 * scale * (t + p)) + b * np.sin(2 * np.pi * 150.0 * scale * (t + p))      # noqa: E731
    key = ident * keying(word, unit, fs, dur, every, start) * np.sin(2 * np.pi * 1020.0 * t) if word else 0.0
    turn, second = np.exp(1j * rng.uniform(0, 2 * np.pi)), np.exp(1j * rng.uniform(0, 2 * np.pi)) if apart_hz else 1.0
    if voice:                              # (drawn last: the same localizer with and without)
        key = key + voice_band(rng, fs, dur, voice)
    x = (1 + tone(d90, d150) + key) * turn
    if apart_hz:
        y = 10 ** (second_db / 20) * (1 + tone(0.12, 0.28) + key) * second
        x = x * np.exp(1j * np.pi * apart_hz * t) + y * np.exp(-1j * np.pi * apart_hz * t)
    return x.astype(np.complex64)


class IlsLocalizerSynth(Synth):
    """0.8 s of one localizer."""

    waveform_id = "ils_localizer"
    fs = 50e3
    fc_hz = 110.3e6
    bw_hz = 8e3                       # the SNR's reference band and the box (8K00A9W)
    duration_s = 0.8
    max_f_off_hz = 1500.0
    max_t_off_s = 2e-3
    confirm_expected = False
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        total, ddm = float(rng.uniform(0.35, 0.5)), float(rng.uniform(-0.155, 0.155))
        apart = float(rng.uniform(5e3, 12e3)) if rng.random() < 1 / 3 else 0.0
        voice = 0.5 if rng.random() < 1 / 3 else 0.0
        x = localizer(rng, self.fs, self.duration_s, 0.5 * (total + ddm), 0.5 * (total - ddm), "I" + letters(rng, 3), start=float(rng.uniform(-4.0, 0.3)), scale=float(rng.uniform(0.98, 1.02)), apart_hz=apart, voice=voice, ident=voice / 9 or 0.08)
        return x, {"two_frequency": bool(apart), "depth_sum": total}

    def check(self, truth, d):
        return bool(abs(d.fields.get("depth_sum", 0.0) - truth["depth_sum"]) < 0.08)


SYNTH = IlsLocalizerSynth()
