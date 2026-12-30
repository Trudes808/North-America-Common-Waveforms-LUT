"""Reference transmitter of a VOR (VHF omnidirectional range), written from its description, not from the receiver.

14 CFR 171.7 (Annex 10 Vol I 3.3), ITU-R SM.1009-1 and an FAA report (DTIC ADA087311): one carrier (+- 0.002 %) amplitude-modulated 30 % by 30 Hz, 30 % by a 9960 Hz subcarrier that a second
30 Hz swings by 480 Hz (index 16), and by 1020 Hz keyed in Morse; one in three carries a voice-band signal 30 % deep
(the catalogue's figure for stations with voice). The phase between the two 30 Hz is arbitrary here. A Doppler station's subcarrier is
also amplitude-modulated by the motion of its antennas. Letters are drawn at random.
"""
from __future__ import annotations

import numpy as np

from ._base import Synth, keying, letters, voice_band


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
    turn = np.exp(1j * rng.uniform(0, 2 * np.pi))
    if voice:                              # (drawn last: the same station with and without)
        m = m + voice_band(rng, fs, dur, voice)
    return ((1 + m) * turn).astype(np.complex64)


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
        x = vor(rng, self.fs, self.duration_s, letters(rng, 3), start=float(rng.uniform(-3.0, 0.3)), doppler=dv, voice=0.3 if rng.random() < 1 / 3 else 0.0)
        return x, {"doppler": dv}

    def check(self, truth, d):
        return bool(d.fields.get("subcarrier_hz") and abs(d.fields["subcarrier_hz"] - 9960) < 30)


SYNTH = VorSynth()
