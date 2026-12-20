"""Host audio for the SAME decoder and the NOAA Weather Radio tone measurements, batched on NumPy or CuPy.

    a, fs_a, f_off = fm_audio(iq, fs, chan_cut_hz=10e3)        # NBFM / WFM discriminator -> audio at ~12.5 kHz
    a, fs_a, f_c = am_audio(iq, fs, chan_cut_hz=4.5e3)         # AM envelope (modulation index) -> audio
    t = tone_track(a, fs_a, 1050.0)                            # the NWR warning alarm tone: per-frame presence

Every function takes (..., N) rows (one emission or host hypothesis per row) and returns per-row results.

fm_audio: complex low-pass at `chan_cut_hz` (FIR, about 1.3 ms of taps), the frequency discriminator
(core.dsp.fm.inst_freq), the per-row mean removed (the carrier offset, returned), resampled to AUDIO_FS with the
rational polyphase resampler (its anti-alias filter is the audio band limit) and low-passed at `audio_cut_hz`.
The audio is in Hz of deviation. AUDIO_FS = 12.5 kHz puts exactly 24 samples in a 1.92 ms SAME bit.
am_audio: complex low-pass, |y| divided by its row mean, minus 1 (the modulation index m(t) of (1 + m(t)) carrier
envelopes), resampled the same way.
tone_track: the audio mixed with the tone frequency and summed over frames of `frame_s`; the frame's tone fraction
|G|^2 / (L/2 sum a^2) is 1 for a pure tone at the frequency and about 1 / L for noise; the frequency is refined
from the phase advance of G between consecutive tone frames (resolution well inside the WAT's +-0.3 %).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..backend import to_host, xp_of
from ._util import flat, unflat
from .filters import fir_filter, lowpass_taps
from .fm import inst_freq
from .resample import resample_to

AUDIO_FS = 12500.0


def _odd(n: float, lo: int = 31) -> int:
    n = max(int(round(n)), lo)
    return n if n % 2 else n + 1


def chan_taps(fs: float, cut_hz: float, xp, span_s: float = 1.3e-3):
    """Low-pass taps of the channel filter (Hamming, about span_s long, odd)."""
    return lowpass_taps(_odd(span_s * fs), min(cut_hz, 0.45 * fs), fs, xp=xp)


def _to_audio(a, fs: float, fs_out: float, audio_cut_hz: float):
    xp = xp_of(a)
    y, fs2 = resample_to(a, fs, fs_out, method="poly") if abs(fs - fs_out) > 1e-6 * fs_out else (a, fs)
    if audio_cut_hz < 0.45 * fs2:
        y = fir_filter(y, lowpass_taps(_odd(8e-3 * fs2, 63), audio_cut_hz, fs2, xp=xp))
    return y.astype(xp.float32), float(fs2)


def fm_audio(iq, fs: float, chan_cut_hz: float, audio_cut_hz: float = 3800.0, fs_out: float = AUDIO_FS):
    """(audio (..., Na) float32 Hz of deviation, achieved audio rate, carrier offset (...) Hz)."""
    xp = xp_of(iq)
    x2, bshape = flat(iq)
    y = fir_filter(x2, chan_taps(fs, chan_cut_hz, xp)) if chan_cut_hz < 0.45 * fs else x2
    f = inst_freq(y, fs, same_length=True)
    off = f.mean(axis=-1, dtype=xp.float64)
    a = (f - off[:, None].astype(xp.float32)).astype(xp.float32)
    out, fs2 = _to_audio(a, fs, fs_out, audio_cut_hz)
    return unflat(out, bshape), fs2, unflat(off, bshape)


def am_audio(iq, fs: float, chan_cut_hz: float = 4500.0, audio_cut_hz: float = 3800.0, fs_out: float = AUDIO_FS):
    """(audio (..., Na) float32 modulation index, achieved audio rate, mean envelope (...))."""
    xp = xp_of(iq)
    x2, bshape = flat(iq)
    y = fir_filter(x2, chan_taps(fs, chan_cut_hz, xp)) if chan_cut_hz < 0.45 * fs else x2
    e = xp.abs(y).astype(xp.float32)
    m = e.mean(axis=-1, dtype=xp.float64)
    a = (e / xp.maximum(m, 1e-30)[:, None].astype(xp.float32) - 1.0).astype(xp.float32)
    out, fs2 = _to_audio(a, fs, fs_out, audio_cut_hz)
    return unflat(out, bshape), fs2, unflat(m, bshape)


class ToneTrack(NamedTuple):
    frac: object          # (B, F) float32 tone fraction per frame (backend)
    on: np.ndarray        # (B, F) bool, host
    n_on: np.ndarray      # (B,) frames with the tone
    duration_s: np.ndarray    # (B,) longest run of tone frames (s)
    freq_hz: np.ndarray   # (B,) frequency over the tone frames (nan when none)
    level: np.ndarray     # (B,) rms of the tone over its frames, in audio units x sqrt(2) (peak)
    frame_s: float


def tone_track(audio, fs: float, f0: float, frame_s: float = 0.04, on_frac: float = 0.6) -> ToneTrack:
    """Per-frame presence of a tone at f0 in (B, N) audio (module docstring). Host transfer: the per-frame
    fractions and phases of the frames (a few hundred values per row)."""
    xp = xp_of(audio)
    x2, _ = flat(audio)
    B, N = x2.shape
    Lf = max(int(round(frame_s * fs)), 8)
    F = N // Lf
    if F < 1:
        z = np.zeros((B, 0), dtype=bool)
        return ToneTrack(xp.zeros((B, 0), dtype=xp.float32), z, np.zeros(B, int), np.zeros(B), np.full(B, np.nan),
                         np.zeros(B), frame_s)
    k = xp.arange(F * Lf, dtype=xp.float64) * (f0 / fs)
    k -= xp.floor(k)
    ph = xp.exp(-2j * math.pi * k)
    x = x2[:, : F * Lf].astype(xp.float64)
    G = (x * ph[None, :]).reshape(B, F, Lf).sum(axis=-1)
    E = (x * x).reshape(B, F, Lf).sum(axis=-1)
    frac = ((G.real ** 2 + G.imag ** 2) / xp.maximum(0.5 * Lf * E, 1e-30)).astype(xp.float32)
    fr, Gh, Eh = to_host(frac), to_host(G), to_host(E)
    on = fr > on_frac
    n_on = on.sum(axis=1)
    dur = np.zeros(B)
    freq = np.full(B, np.nan)
    lev = np.zeros(B)
    for b in range(B):
        if not n_on[b]:
            continue
        r = np.concatenate([[0], on[b].astype(np.int8), [0]])
        d = np.diff(r)
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        dur[b] = float((en - st).max()) * Lf / fs
        both = on[b, 1:] & on[b, :-1]
        if both.any():
            rot = (Gh[b, 1:] * np.conj(Gh[b, :-1]))[both].sum()
            freq[b] = f0 + float(np.angle(rot)) / (2 * math.pi * Lf / fs)
        else:
            freq[b] = f0
        lev[b] = float(np.sqrt(2.0 * Eh[b, on[b]].sum() / (on[b].sum() * Lf)))
    return ToneTrack(frac, on, n_on, dur, freq, lev, Lf / fs)


__all__ = ["AUDIO_FS", "fm_audio", "am_audio", "tone_track", "ToneTrack", "chan_taps"]
