"""Reference transmitter of an analogue wireless microphone: companded speech and the maker's supersonic tone on an FM carrier that is on all the time.

Written from public data, not from the receiver. Tones and their deviation: a crystal at 32.768 kHz (Shure U1, U2, UC service manuals; TOA WS-5225), Lectrosonics' 256 tones
from 25 to 32 kHz at 3 to 5 kHz (LT, SMWB data) and 29.997 kHz at 2 kHz (IFBR1a data), 32.768 kHz at 6 kHz (tuning procedure of FCC ID BEK9E3UH16). Peak deviation of the
programme: 20 to 75 kHz (47 CFR 74.861(e)(3): at most 75). The speech is synthetic.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth, speech_like

RANGE = "256 tones"            # known by its range only: never drawn by default, the receiver reports it and does not verify it
# system -> (tone or range of tones, Hz; the tone's deviation, Hz; peak deviation of the programme, Hz)
SYSTEMS = {"crystal": ((32768.0,), (3000.0, 6000.0), (24e3, 45e3)), "low deviation": ((32768.0,), (5500.0, 6500.0), (22e3, 28e3)),
           "cue": ((29997.0,), (1800.0, 2200.0), (16e3, 20e3)), RANGE: (tuple(25e3 + 7e3 * k / 255 for k in range(256)), (3000.0, 5000.0), (45e3, 70e3))}


def programme(rng, fs: float, dur: float) -> np.ndarray:
    """Speech with sibilants up to 14 kHz, its level halved in dB (a 2:1 compressor), unit peak."""
    a = speech_like(rng, fs, dur)
    hiss = np.convolve(rng.standard_normal(len(a)), sps.firwin(301, [4e3, 14e3], pass_zero=False, fs=fs), mode="same")
    a = a + 0.15 * hiss / max(float(np.std(hiss)), 1e-9) * (np.sin(2 * np.pi * rng.uniform(2, 5) * np.arange(len(a)) / fs + rng.uniform(0, 6)) > 0.6)
    env = np.sqrt(np.maximum(sps.filtfilt(*sps.butter(1, 25.0, fs=fs), a ** 2), 1e-6))
    a = a / np.sqrt(env)
    a = np.convolve(a, sps.firwin(401, 15e3, fs=fs), mode="same")
    return np.clip(a / max(float(np.percentile(np.abs(a), 99.5)), 1e-9), -1, 1)


def fm(f: np.ndarray, fs: float, rng) -> np.ndarray:
    return np.exp(1j * (2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi))).astype(np.complex64)


def microphone(rng, fs: float, dur: float, tone_hz: float | None, tone_dev: float, dev: float, speaking: bool = True) -> np.ndarray:
    n = int(dur * fs)
    f = dev * programme(rng, fs, dur)[:n] if speaking else 20.0 * rng.standard_normal(n)
    if tone_hz:
        f = f + tone_dev * np.sin(2 * np.pi * tone_hz * np.arange(n) / fs + rng.uniform(0, 2 * np.pi))
    return fm(f, fs, rng)


class WirelessMicSynth(Synth):
    """1 s of one microphone at 600 kHz: `systems` drawn from."""

    waveform_id = "wireless_mic_uhf"
    fs = 600e3
    fc_hz = 522.125e6
    bw_hz = 200e3
    duration_s = 1.0
    systems = tuple(n for n in sorted(SYSTEMS) if n != RANGE)
    max_f_off_hz = 26e3              # 0.005 % of the carrier (47 CFR 74.861(e)(4))
    max_t_off_s = 0.0                # the carrier is on all the time
    confirm_expected = False
    verify_min_snr_db = 99.0         # a tone is reported, not verified (stage 2, TONE_VERIFIES)
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        name = self.systems[int(rng.integers(len(self.systems)))]
        tones, level, dev = SYSTEMS[name]
        tone, speaking = float(tones[int(rng.integers(len(tones)))]), bool(name == RANGE or rng.random() < 0.8)
        return microphone(rng, self.fs, self.duration_s, tone, float(rng.uniform(*level)), float(rng.uniform(*dev)), speaking), {"system": name, "tone_hz": tone, "speaking": speaking}

    def check(self, truth, d):
        return bool(d.fields.get("tone_hz") is not None and abs(d.fields["tone_hz"] - truth["tone_hz"]) < 6.0)


SYNTH = WirelessMicSynth()
