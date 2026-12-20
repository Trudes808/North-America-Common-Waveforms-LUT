"""Reference transmitter of NOAA Weather Radio: a continuous NBFM carrier with speech-like audio or the 1050 Hz WAT.

Written from NWSI 10-1712 A.1 and the catalog record (noaa_weather_radio), not from the receiver:
  * audio: synthetic speech: voiced syllables of 120-300 ms (a harmonic source on a slowly gliding pitch of
    95-140 Hz or 170-220 Hz, shaped by three random formants, with a syllabic envelope), short unvoiced noise bursts,
    pauses between words; band-limited to 250-3200 Hz (the voice band of the record);
  * 6 dB / octave pre-emphasis above 212 Hz (750 us, NWSI A.1: "6 dB per octave increasing slope from 200 Hz");
  * peak deviation (99.9th percentile) 3.5-5 kHz (NWSI A.1.4: voice 20-90 %, peaks to +-5 kHz);
  * in about one case in four the 1050 Hz Warning Alarm Tone (NWSI A.1.3: 1050 Hz +- 0.3 %, +-4.0..5.0 kHz), over the
    whole case or followed by the silent carrier that comes after it;
  * no SAME bursts (the stage-2 / stage-3 tests add them where they need them), so the demodulator cannot confirm
    these cases (`confirm_expected = False`): VERIFIED is the ceiling of NWR without SAME.
The carrier offset is random (+-1.5 kHz: a receiver error of +-9 ppm at 162 MHz); the carrier is continuous, so the
start delay is kept tiny (the case starts on the air).
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import Synth

CHANNELS_HZ = (162.400e6, 162.425e6, 162.450e6, 162.475e6, 162.500e6, 162.525e6, 162.550e6)
WAT_HZ = 1050.0
PRE_EMPH_S = 750e-6


def speech_like(rng, fs: float, dur: float) -> np.ndarray:
    """Band-limited synthetic speech (module docstring), unit 99.9th percentile, before pre-emphasis."""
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


def pre_emphasis(x: np.ndarray, fs: float, tau: float = PRE_EMPH_S) -> np.ndarray:
    """y = x + tau dx/dt (6 dB / octave above 1 / (2 pi tau) = 212 Hz)."""
    return x + tau * fs * np.diff(x, prepend=x[0])


def nwr_audio(rng, fs: float, dur: float, kind: str) -> tuple[np.ndarray, dict]:
    """Deviation in Hz of one case: 'voice', 'wat' (the tone over the whole case) or 'wat_end' (tone, then the
    silent carrier)."""
    n = int(dur * fs)
    if kind == "voice":
        a = pre_emphasis(speech_like(rng, fs, dur), fs)
        a /= max(np.percentile(np.abs(a), 99.9), 1e-12)
        dev = rng.uniform(3500, 5000)
        return dev * a, {"wat": False, "deviation_hz": dev}
    dev = rng.uniform(4000, 5000)
    t = np.arange(n) / fs
    f = WAT_HZ * (1 + rng.uniform(-0.002, 0.002))
    a = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    if kind == "wat_end":
        cut = int(rng.uniform(0.5, 0.8) * n)
        ramp = np.clip((cut + int(0.01 * fs) - np.arange(n)) / int(0.01 * fs), 0, 1)
        a = a * ramp
    return dev * a, {"wat": True, "wat_hz": f, "deviation_hz": dev}


class NoaaWeatherRadioSynth(Synth):
    """0.8 s of an NWR carrier at 162.475 MHz (the cases run on one channel; the verifier accepts all seven):
    speech-like NBFM, or the 1050 Hz WAT; 50 kHz complex baseband."""

    waveform_id = "noaa_weather_radio"
    fs = 50e3
    fc_hz = 162.475e6
    bw_hz = 16e3                     # NBFM occupied band (Carson, 2 x (5 + 3) kHz): the SNR reference and the box
    duration_s = 0.8
    max_f_off_hz = 1500.0
    max_t_off_s = 2e-4               # continuous carrier: the case starts on the air
    confirm_expected = False         # no SAME burst in these cases: VERIFIED is the ceiling
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 99.0

    def frames(self, rng):
        u = rng.random()
        kind = "voice" if u < 0.72 else ("wat" if u < 0.86 else "wat_end")
        dev, truth = nwr_audio(rng, self.fs, self.duration_s, kind)
        x = np.exp(1j * (2 * np.pi * np.cumsum(dev) / self.fs + rng.uniform(0, 2 * np.pi))).astype(np.complex64)
        return x, dict(truth, kind=kind)

    def check(self, truth, d):
        """No identity to compare (no SAME in these cases): the WAT measurement must match the truth."""
        f = d.fields
        if truth.get("kind") == "wat":
            return bool(f.get("wat_present"))
        if truth.get("kind") == "voice":
            return not f.get("wat_present")
        return True


SYNTH = NoaaWeatherRadioSynth()
