"""NOAA Weather Radio (NWR), signature: a continuous constant-envelope NBFM carrier on one of the seven channels, with
deviation in the NWR range and voice-band audio that is not digital FSK, or the 1050 Hz warning alarm tone, or SAME.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; reference implementation bluetooth_le.py):

  front_end(iq, fs)  channel filter +-10 kHz (about 1.3 ms of Hamming taps), the frequency discriminator, its mean
                     removed (the carrier offset), the audio resampled to 12.5 kHz and band-limited to 3.8 kHz; works
                     on (B, N) rows (one emission per row), NumPy or CuPy
  search(fe)         per row: (1) the envelope pair test, (2) the deviation, (3) the voice band, (4) the digital-FSK
                     vetoes, (5) the 1050 Hz tone and the SAME sync (nacw.core.dsp.same); per-row scalars come back to
                     the host at the end
  VERIFIER           NoaaWeatherRadioVerifier: verified when the envelope bound is below 1e-4 and every other test
                     passes, on one of the seven channels (centre rule `set`, +-12.5 kHz)

Evidence form (phase 5F): "window". The envelope pair test is the continuous-carrier test over the whole cut and the
other tests (deviation, voice band, vetoes) are statements about the whole window too: one window event over the cut
on the 16 kHz channel, carrying the floored bound when every test passed.

What it can tell apart
----------------------
  * Noise, with an analytic bound. Channel-filter outputs spaced M = L + 40 samples apart (L the filter length; the
    extraction adds at most about 33 samples of correlation) are independent under white Gaussian noise, so the ratio
    R = p1 / (p1 + p2) of the powers of a disjoint pair is exactly uniform on (0, 1) (two i.i.d. exponentials). A
    pair agrees when |R - 1/2| < delta = 0.1: probability 2 delta = 0.2 under noise, about 1 for a constant envelope
    (an NBFM carrier at 20 dB stays within |R - 1/2| < 0.04). With k agreeing pairs of the K in the window,
    P(Bin(K, 0.2) >= k) is the exact false-alarm probability of the test on noise; K is about 190 in 0.8 s at 50 kHz,
    so a clean carrier reaches 0.2^190 = 10^-133. The pairs cover the whole window: a burst, a gap or a carrier that
    switches off loses its pairs, so this is also the continuous-carrier (100 % duty) test.
  * Wide-band and non-constant-envelope emissions (OFDM, 8-VSB, Mb/s GFSK, AM, a 25 kHz slice of a 150 kHz FM
    broadcast signal): fail the envelope test, the deviation window (99.9th percentile of |audio| 0.5-6.5 kHz) or the
    voice band. The voice-band test is syllabic: over 50 ms frames, the discriminator's 300-3000 Hz density over its
    3.8-5.5 kHz density (where NBFM voice has only discriminator noise), and the 90th percentile of that ratio must
    reach 4 dB. Voice's loud frames clear it even near the FM threshold where the window average does not (the real
    162.400 MHz station of the X410 look at about 8 dB CNR: 5.9 dB in the loud frames, -6.8 dB in the median frame;
    a window-average version of this test rejected it). Noise and steady wide-band modulations have no loud frames
    (1.3-2.6 dB on 8 synthetic and 4 real empty-channel noise records).
  * Digital FSK and C4FM (P25 phase 1, DMR, NXDN, POCSAG, FLEX; NRZ AFSK such as APRS or MDC-1200): the squared
    derivative of the audio of a symbol stream has a spectral line at the symbol rate. At 512, 1200, 1600, 2400, 3200
    and 4800 Hz (+-0.3 %) the strongest bin is compared with the median / ln 2 of the bins 2-7 % away; a line above
    10 dB fixes the symbol timing (its phase marks the transitions), the audio is sampled at the symbol centres, and
    if fewer than NEAR0_MAX (18 %) of those samples lie near zero (|s| < 0.12 x the 95th percentile) the levels are
    discrete (2- or 4-level FSK keeps away from zero; voice has its mode there: measured 0.24-0.53 for synthetic
    voice at 10-20 dB, 0.00-0.11 for continuous P25 C4FM and DMR 4-FSK from 8 to 30 dB). A line above 30 dB vetoes on
    its own. Constant-amplitude FSK audio is also caught by its levels at all times: fewer than 20 % of the audio
    samples below 0.2 x the 99th percentile of |audio| vetoes (voice 50-80 %). The 1050 Hz WAT and SAME (both
    constant-amplitude tones) are excused from the level tests when they are found.
  * What comes back with a period (2026-12-28: 37 of 1600 trains of equal frames, repeated noise and stepped carriers verified): the pairs of the envelope test are the same few again and again,
    so their number says nothing, and the audio of a station that speaks is never like itself after 0.2 s (audio_repeats). The 1050 Hz WAT is taken out first; SAME is excused.
  * A carrier that is not there all the time (steadiness: the weakest 10 ms of the channel below a twentieth of the strongest): a station never stops, and what a carrier's coming on does to
    the discriminator is a click, not speech.
  * Not NWR because it is not on an NWR channel: the centre rule tries only 162.400-162.550 MHz.

What it cannot tell apart
-------------------------
Another analog NBFM voice transmitter on one of the seven NWR channels (a federal LMR user, a misplaced or
cross-border transmitter, another NWR transmitter on the same channel): only the channel plan separates it. The bound
is therefore floored at 10^-5 (LOG10_FLOOR): the envelope test's own number is a statement about noise, not about
other NBFM voice. Near the FM threshold the envelope test loses its pairs and the audio drowns in clicks: synthetic
voice verifies 10/10 at 10 dB, 21/30 at 7.5 dB, 0/30 at 5 dB (SNR over 16 kHz); the real 162.400 MHz station at about
8 dB verifies. Without SAME nothing in the signal is digital, so stage 3 cannot confirm NWR on its own (VERIFIED is the
ceiling). The digital-FSK vetoes are empirical (measured rates in `false_alarm`).

Sources: NWSI 10-1712 (April 2022) A.1-A.1.4 (deviation, 6 dB / octave pre-emphasis, WAT 1050 Hz +- 0.3 % at
+-4..5 kHz, voice 20-90 % modulation), the catalog record noaa_weather_radio (seven channels 162.400-162.550 MHz,
25 kHz raster, 16 kHz occupied band, 100 % duty).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import same
from ...core.dsp._util import fft_of, flat
from ...core.dsp.elsewhere import self_likeness
from ...core.dsp.filters import fir_filter
from ...core.dsp.fm import inst_freq
from ...core.dsp.same_audio import AUDIO_FS, _to_audio, chan_taps, tone_track
from ...core.dsp.segments import row_percentiles
from ...core.channels import NWR_CHANNELS_HZ
from ...core.extent import STANDARD, STRETCH, Extent
from ...core.tails import log10_binom_sf  # noqa: F401
from ..base import Verifier, log10_pattern_pfa

WAVEFORM_ID = "noaa_weather_radio"

CHAN_CUT_HZ = 10e3                  # +-5 kHz deviation + 3 kHz audio + receiver offset
AUDIO_CUT_HZ = 3800.0
DEV_RANGE_HZ = (500.0, 6500.0)      # 99.9th percentile of |audio|: NWSI A.1.4 voice 1-4.5 kHz, peaks 5 kHz; WAT 4-5 kHz
BAND = (300.0, 3000.0)              # voice band (record: 300-3000 Hz audio)
ABOVE = (3800.0, 5500.0)            # just above it: discriminator noise only for NBFM voice
BAND_FRAME_S = 0.05                 # the voice-band test works on 50 ms frames ...
BAND_QUANTILE = 90                  # ... and takes the 90th percentile of their density ratios
BAND_DENSITY_MIN = 2.5              # voice-band density over the density just above, in the loud frames (4 dB)
DIGITAL_RATES_HZ = (512.0, 1200.0, 1600.0, 2400.0, 3200.0, 4800.0)
RATE_TOL = 0.003
LINE_DB_ALONE = 30.0                # a symbol-rate line this strong vetoes on its own
LINE_DB_LEVELS = 10.0               # from here the symbol-centre levels decide
NEAR0_MAX = 0.18                    # fewer symbol-centre samples near zero than this: discrete levels
LEVEL_Q_MIN = 0.2                   # fewer audio samples below 0.2 x p99 than this: constant-amplitude FSK audio
STEADY = 0.05                       # weakest over strongest 10 ms of the channel's power: a station never stops (as fm_broadcast.STEADY)
STEADY_BLOCK_S = 10e-3
REPEAT_LAG_S = (0.2, 0.4)
NOTCH_HZ = 25.0
HARMONICS_MAX = 0.15                # a square wave's third is 0.11
REPEAT_MAX = 0.6                    # voice 0.02 to 0.27, equal frames and steps 0.77 to 1.00 at 10 and 25 dB
PAIR_DELTA = 0.1
PAIR_GAP = 40                       # samples added to the filter length between pair samples
LOG10_FLOOR = -5.0
WAT_HZ = 1050.0
WAT_TOL = 0.003 + 0.002             # NWSI +- 0.3 %, plus the spread of the frame-phase estimate
WAT_FILL = 0.3                      # fraction of the window the WAT must fill
CHANNEL_HZ = 16e3                   # the window event's band: the 16 kHz occupied band of an NWR channel


@dataclass
class NwrFront:
    y: object                       # (B, N) complex64 after the channel filter (backend)
    fs: float
    audio: object                   # (B, Na) float32 discriminator audio, Hz of deviation, at fs_audio (backend)
    fs_audio: float
    disc: object                    # (B, N) float32 discriminator minus its mean, at fs (backend)
    f_off: np.ndarray               # (B,) carrier offset, Hz (host)
    n_taps: int


def front_end(iq, fs: float) -> NwrFront:
    """Channel filter, discriminator, carrier offset, audio at 12.5 kHz (module docstring), (B, N) or (N,)."""
    xp = xp_of(iq)
    x2, _ = flat(iq)
    h = chan_taps(fs, CHAN_CUT_HZ, xp)
    y = fir_filter(x2.astype(xp.complex64), h) if CHAN_CUT_HZ < 0.45 * fs else x2.astype(xp.complex64)
    f = inst_freq(y, fs, same_length=True)
    L = int(h.shape[-1])
    e = min(L, f.shape[1] // 4)
    off = f[:, e: f.shape[1] - e].mean(axis=1, dtype=xp.float64) if f.shape[1] > 2 * e else f.mean(axis=1, dtype=xp.float64)
    d = (f - off[:, None].astype(xp.float32)).astype(xp.float32)
    a, fs_a = _to_audio(d, fs, AUDIO_FS, AUDIO_CUT_HZ)
    return NwrFront(y, float(fs), a, fs_a, d, to_host(off).astype(np.float64), L)


def envelope_pairs(fe: NwrFront):
    """(K pairs, k agreeing pairs per row (B,) host) of the envelope pair test (module docstring)."""
    xp = xp_of(fe.y)
    B, N = fe.y.shape
    M = fe.n_taps + PAIR_GAP
    a0, a1 = fe.n_taps, N - fe.n_taps
    J = max((a1 - a0) // M, 0) // 2 * 2
    if J < 2:
        return 0, np.zeros(B, dtype=np.int64)
    idx = a0 + M * xp.arange(J)
    p = (xp.abs(fe.y[:, idx]) ** 2).astype(xp.float64)
    p1, p2 = p[:, 0::2], p[:, 1::2]
    r = p1 / xp.maximum(p1 + p2, 1e-300)
    k = (xp.abs(r - 0.5) < PAIR_DELTA).sum(axis=1)
    return J // 2, to_host(k).astype(np.int64)


def symbol_lines(audio, fs: float):
    """Symbol-rate lines and the levels at the symbol centres they imply, two (B, rates) host arrays:
    ratio  strongest bin within +-RATE_TOL of the rate in the periodogram (Hann, zero-padded 4x) of the squared audio
           derivative, over the median / ln 2 of the bins 2-7 % away;
    near0  the audio sampled at the symbol centres (the line's phase marks the transitions; the centres are half a
           symbol later), the fraction of samples within 0.12 x their 95th percentile of zero."""
    xp = xp_of(audio)
    B, Na = audio.shape
    v = xp.diff(audio, axis=1).astype(xp.float32) ** 2
    v = v - v.mean(axis=1, keepdims=True)
    nv = v.shape[1]
    nfft = 1 << int(math.ceil(math.log2(max(4 * nv, 64))))
    V = fft_of(v).rfft(v * xp.asarray(np.hanning(nv).astype(np.float32))[None, :], nfft, axis=1)
    P = V.real ** 2 + V.imag ** 2
    df = fs / nfft
    ratio = np.zeros((B, len(DIGITAL_RATES_HZ)))
    near0 = np.ones((B, len(DIGITAL_RATES_HZ)))
    cols, parts = [], []                    # (which, rate index) and its (B,) device values: one transfer at the end
    for j, R in enumerate(DIGITAL_RATES_HZ):
        if R * 1.07 >= 0.5 * fs:
            continue
        c = np.arange(int(math.floor(R * (1 - RATE_TOL) / df)) - 2, int(math.ceil(R * (1 + RATE_TOL) / df)) + 3)
        fl = np.concatenate([np.arange(int(R * 0.93 / df), int(R * 0.98 / df)), np.arange(int(R * 1.02 / df), int(R * 1.07 / df))])
        Pc = P[:, xp.asarray(c)]
        kb = xp.argmax(Pc, axis=1)
        pk = xp.take_along_axis(Pc, kb[:, None], axis=1)[:, 0]
        flo = xp.median(P[:, xp.asarray(fl)], axis=1) / math.log(2.0)
        cols.append((0, j))
        parts.append((pk / xp.maximum(flo, 1e-30)).astype(xp.float64))
        K = int((Na - 2) / (fs / R)) - 1
        if K < 16:
            continue
        kk = xp.asarray(c)[kb]
        fr = kk.astype(xp.float64) * df
        X = xp.take_along_axis(V, kk[:, None], axis=1)[:, 0]          # the line's phase (symmetric window: no offset)
        T = fs / fr
        t0 = xp.mod((-xp.angle(X) / (2 * math.pi)) * T + 0.5 + 0.5 * T, T)      # v[n] sits between n and n + 1
        t = t0[:, None] + xp.arange(K, dtype=xp.float64)[None, :] * T[:, None]
        i0 = xp.clip(xp.floor(t).astype(xp.int64), 0, Na - 2)
        w = (t - i0).astype(xp.float32)
        s = xp.take_along_axis(audio, i0, axis=1) * (1 - w) + xp.take_along_axis(audio, i0 + 1, axis=1) * w
        A = row_percentiles(xp.abs(s), (95,))[0]
        cols.append((1, j))
        parts.append((xp.abs(s) < 0.12 * A[:, None]).mean(axis=1).astype(xp.float64))
    if parts:                               # phase 8F3: one transfer (was two reads per rate)
        h = to_host(xp.stack(parts, axis=1))
        for i, (which, j) in enumerate(cols):
            (ratio if which == 0 else near0)[:, j] = h[:, i]
    return ratio, near0


def voice_band_ratio(fe: NwrFront):
    """(B,) host: the 90th percentile over 50 ms frames of the discriminator's mean periodogram density in 300-3000 Hz
    over its density in 3800-5500 Hz. Voice is syllabic: its loud frames stand well above the discriminator noise
    just above the voice band even when the window average does not (a real NWR station at about 8 dB CNR: 5.9 dB in
    the loud frames, -6.8 dB in the median frame); noise and steady modulations have no loud frames (noise: 1.3-2.6
    dB over 8 synthetic and 4 real empty-channel records)."""
    xp = xp_of(fe.disc)
    B, N = fe.disc.shape
    L = max(int(BAND_FRAME_S * fe.fs), 64)
    F = N // L
    if F < 3:
        return np.zeros(B)
    seg = fe.disc[:, : F * L].reshape(B, F, L) * xp.asarray(np.hanning(L).astype(np.float32))
    X = fft_of(seg).rfft(seg, axis=-1)
    P = X.real ** 2 + X.imag ** 2
    f = np.fft.rfftfreq(L, 1.0 / fe.fs)
    inb = xp.asarray(np.nonzero((f >= BAND[0]) & (f <= BAND[1]))[0])
    abv = xp.asarray(np.nonzero((f >= ABOVE[0]) & (f <= min(ABOVE[1], 0.45 * fe.fs)))[0])
    r = P[:, :, inb].mean(axis=-1) / xp.maximum(P[:, :, abv].mean(axis=-1), 1e-30)
    return to_host(row_percentiles(r.astype(xp.float32), (BAND_QUANTILE,))[0]).astype(np.float64)


def steadiness(fe: NwrFront):
    """(B,) host: the weakest 10 ms of the channel's power over the strongest, the filter's ends left out. A weather station is on all the time. Where the carrier is not there the discriminator
    reads nothing of it, and the one click of its coming on is no modulation (2026-12-28: exact silence, then a dead carrier: the click alone gave the peak deviation and the loud frame; verified
    on the device engine, refused on NumPy only because the click came out at 8 kHz there)."""
    xp = xp_of(fe.y)
    B, N = fe.y.shape
    L, e = max(int(STEADY_BLOCK_S * fe.fs), 16), fe.n_taps
    F = (N - 2 * e) // L
    if F < 2:
        return np.ones(B)
    y = fe.y[:, e: e + F * L]
    p = (y.real ** 2 + y.imag ** 2).reshape(B, F, L).mean(axis=2)
    return to_host(p.min(axis=1) / xp.maximum(p.max(axis=1), 1e-30)).astype(np.float64)


def audio_repeats(audio, fs: float, tone_hz: np.ndarray):
    """(repeats, harmonics), (B,) host each. repeats: the largest normalised autocorrelation of the audio at lags of 0.2 to 0.4 s (a quarter to half of a shorter window). Speech is like itself for a few pitch periods, not after 0.2 s;
    a train of equal frames, noise with a period, a carrier stepped round a few frequencies is, however long the period. `tone_hz` (B,): a warning tone found in the row, or NaN; it repeats too, so it
    and its two harmonics are taken out first (a stepped carrier whose frame has a harmonic at 1050 Hz has others). harmonics: the power of those two
    over the tone's (0 without one): the steps of a carrier 1050 times a second make some, an audio oscillator does not."""
    xp = xp_of(audio)
    B, n = audio.shape
    lo, hi = int(min(REPEAT_LAG_S[0] * fs, 0.25 * n)), int(min(REPEAT_LAG_S[1] * fs, 0.5 * n))
    harmonics = np.zeros(B)
    if hi - lo < 8:
        return np.zeros(B), harmonics
    F = fft_of(audio)
    if np.isfinite(tone_hz).any():
        f = np.fft.rfftfreq(n, 1.0 / fs)[None, :]
        t = np.nan_to_num(np.asarray(tone_hz, dtype=np.float64), nan=-1e9)[:, None]
        near = [xp.asarray(np.abs(f - h * t) <= NOTCH_HZ) for h in (1, 2, 3)]
        A = F.rfft(audio.astype(xp.float32), axis=1)
        P = A.real ** 2 + A.imag ** 2
        p = to_host(xp.stack([(P * m).sum(axis=1) for m in near])).astype(np.float64)
        harmonics = np.where(np.isfinite(tone_hz), (p[1] + p[2]) / np.maximum(p[0], 1e-30), 0.0)
        audio = F.irfft(A * ~(near[0] | near[1] | near[2]), n, axis=1)
    return self_likeness(audio, lo, hi), harmonics


def search(fe: NwrFront) -> dict:
    """Every test of the module docstring on every row; host arrays (B,) / (B, rates); `_same` the SAME search."""
    xp = xp_of(fe.audio)
    B = fe.y.shape[0]
    K, k = envelope_pairs(fe)
    env = np.array([log10_binom_sf(int(ki), K, 2 * PAIR_DELTA) for ki in k]) if K else np.zeros(B)
    a = fe.audio
    absa = xp.abs(a)
    pc = row_percentiles(absa, (50, 99, 99.9))
    q = (absa < (0.2 * pc[1])[:, None]).mean(axis=1)               # 0.2 x the float32 p99, as it always was
    p50, p99, p999, q = to_host(xp.stack([pc[0].astype(xp.float64), pc[1].astype(xp.float64), pc[2].astype(xp.float64),
                                          q.astype(xp.float64)]))   # phase 8F3: one transfer (was four)
    band = voice_band_ratio(fe)
    lines, near0 = symbol_lines(a, fe.fs_audio)
    wat = tone_track(a, fe.fs_audio, WAT_HZ)
    wat_fill = wat.n_on / max(wat.on.shape[1], 1)
    wat_ok = (wat_fill >= WAT_FILL) & (np.abs(np.nan_to_num(wat.freq_hz, nan=0.0) - WAT_HZ) <= WAT_TOL * WAT_HZ)
    # several emissions: each one's bursts demodulated as in a call of its own (phase 8F3, row-independent)
    ss = same.search(a, fe.fs_audio, rows_per_group=1) if B > 1 else same.search(a, fe.fs_audio)
    hits = np.bincount(ss.bursts.row[ss.kind > 0], minlength=B) if ss.bursts.n else np.zeros(B, dtype=np.int64)
    npos = (np.bincount(ss.bursts.row, weights=np.maximum(ss.count_host - same.SYNC_LEN + 1, 0), minlength=B)
            if ss.bursts.n else np.zeros(B))
    same_pfa = np.array([log10_pattern_pfa(same.SYNC_CHECKED, same.SYNC_MAX_ERR, max(npos[b], 1), int(hits[b]), n_patterns=2)
                         if hits[b] else 0.0 for b in range(B)])
    repeats, harmonics = audio_repeats(a, fe.fs_audio, np.where(wat_ok, wat.freq_hz, np.nan))
    return {"K": K, "k": k, "log10_env": env, "steady": steadiness(fe), "f_off": fe.f_off, "dev_p50": p50, "dev_p99": p99, "dev_p999": p999,
            "level_q": q, "band": band, "repeats": repeats, "harmonics": harmonics, "lines": lines, "near0": near0, "wat_fill": wat_fill, "wat_hz": wat.freq_hz,
            "wat_ok": wat_ok, "wat_dur": wat.duration_s, "same_hits": hits, "same_log10_pfa": same_pfa,
            "same_ok": same_pfa <= -4.0, "_wat": wat, "_same": ss}


def decide(r: dict, i: int = 0) -> tuple[bool, list[str], list[str]]:
    """(signature present, what passed, what failed) for row i."""
    ok, bad = [], []
    if r["K"] and r["log10_env"][i] <= -4.0:
        ok.append(f"constant envelope in {int(r['k'][i])}/{r['K']} pairs (noise bound 10^{r['log10_env'][i]:.0f})")
    else:
        bad.append(f"envelope not constant ({int(r['k'][i])}/{r['K']} pairs agree, noise bound 10^{r['log10_env'][i]:.1f})")
    if r["steady"][i] < STEADY:
        bad.append(f"the carrier is not there all the time (its weakest 10 ms holds {100 * r['steady'][i]:.2g} % of the strongest)")
    dv = r["dev_p999"][i]
    (ok if DEV_RANGE_HZ[0] <= dv <= DEV_RANGE_HZ[1] else bad).append(f"peak deviation {dv:.0f} Hz")
    (ok if r["band"][i] >= BAND_DENSITY_MIN else bad).append(
        f"voice-band audio {10 * math.log10(max(r['band'][i], 1e-12)):.0f} dB above the 3.8-5.5 kHz density in the loud frames")
    tones = bool(r["wat_ok"][i] or r["same_ok"][i])
    ldb = 10 * np.log10(np.maximum(r["lines"][i], 1e-12))
    if not tones:
        for j, R in enumerate(DIGITAL_RATES_HZ):
            if ldb[j] > LINE_DB_ALONE:
                bad.append(f"digital FSK: symbol-rate line at {R:.0f} Hz ({ldb[j]:.0f} dB)")
            elif ldb[j] > LINE_DB_LEVELS and r["near0"][i][j] < NEAR0_MAX:
                bad.append(f"digital FSK: {R:.0f} Hz line ({ldb[j]:.0f} dB), only {100 * r['near0'][i][j]:.0f} % of the "
                           "symbol-centre samples near zero")
        if r["level_q"][i] < LEVEL_Q_MIN:
            bad.append(f"audio sits at discrete levels ({100 * r['level_q'][i]:.0f} % below 0.2 x its 99th percentile)")
    if r["repeats"][i] > REPEAT_MAX and not r["same_ok"][i]:
        bad.append(f"the audio repeats itself after 0.2 s or more ({100 * r['repeats'][i]:.0f} %)")
    if r["harmonics"][i] > HARMONICS_MAX and not r["same_ok"][i]:
        bad.append(f"the 1050 Hz tone has harmonics of {100 * r['harmonics'][i]:.0f} % of its power")
    if r["wat_ok"][i]:
        ok.append(f"1050 Hz WAT at {r['wat_hz'][i]:.1f} Hz in {100 * r['wat_fill'][i]:.0f} % of the window")
    if r["same_ok"][i]:
        ok.append(f"SAME sync in {int(r['same_hits'][i])} bursts (10^{r['same_log10_pfa'][i]:.0f})")
    return not bad, ok, bad


class NoaaWeatherRadioVerifier(Verifier):
    """Continuous NBFM voice / WAT / SAME carrier on the seven NWR channels."""

    waveform_id = WAVEFORM_ID
    name = "NOAA Weather Radio (continuous NBFM)"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "set:" + ",".join(f"{c:.0f}" for c in NWR_CHANNELS_HZ) + ":12.5e3"
    min_snr_db = 0.0
    min_duration_s = 0.2
    signature = ("continuous constant-envelope NBFM carrier on 162.400-162.550 MHz (25 kHz raster): envelope pair test, "
                 "peak deviation 0.5-6.5 kHz, voice-band (300-3000 Hz) audio density >= 4 dB above 3.8-5.5 kHz in the loudest "
                 "10 % of 50 ms frames, not digital "
                 "FSK (no 512-4800 Hz symbol-rate line with discrete levels at the symbol centres, audio not at constant "
                 "levels), or the 1050 Hz WAT, or a SAME sync")
    false_alarm = ("noise: exact binomial tail P(Bin(K, 0.2) >= k) of the envelope pair test (independent pairs, uniform "
                   "power ratio under Gaussian noise); floored at 1e-5 because another analog NBFM voice transmitter on an "
                   "NWR channel passes every test (only the channel plan separates it); digital FSK / C4FM vetoed by "
                   "symbol-rate lines with discrete levels and by constant audio levels, a signal that comes back by its audio after 0.2 s (empirical). Measured: 300 noise "
                   "records of 0.8 s, 0 verified, smallest envelope bound 10^-3.6; the 14 other registered waveforms' frames "
                   "on the NWR channel at 10 / 20 / 30 dB (210 cases), 0 verified; continuous P25 C4FM, DMR 4-FSK, POCSAG "
                   "512 / 1200 / 2400, AFSK-1200 at 10-30 dB, 0 verified")
    sources = ("NWSI 10-1712 (April 2022) A.1-A.1.4", "catalog record noaa_weather_radio (NWS NWR channel plan)")

    evidence_form = "window"            # the continuous-carrier (envelope pair) test and its companions cover the whole cut
    extent = Extent(STANDARD, 16e3, "emission designator 16K0F3E", STRETCH, "a station is on all the time")
    occupied_hz = CHANNEL_HZ

    def bound_events(self, events, search):
        """The window event's term (the envelope bound floored at LOG10_FLOOR, present only when every whole-window
        test passed); None without it."""
        ps = [e.log10_p for e in events if e.window and e.log10_p is not None]
        return min(ps) if ps else None

    # phase 8F3: the batched contract, native. The rows of a call are grouped by length; each group is one front end and
    # one search (every test per row; the SAME bursts of each row demodulated as alone: same.search(rows_per_group=1));
    # verify_iq is the one-row case. The handoff names the row of the batched search (`_row`).
    rows_native = True
    row_bytes_factor = 8.0            # pool peak of one call / its rows' bytes: 7.5 at 1 and 4 rows of 1 s (phase 8F3)

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            fe = front_end(stack_rows(X, ids, n), fs)
            r = search(fe)
            for b, i in enumerate(ids):
                out[i] = self._result(fe, r, b, n, fs, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        return self._result(fe, search(fe), 0, int(iq.shape[-1]), fs, fc)

    def _result(self, fe, r, b: int, n: int, fs: float, fc: float):
        """The VerifyResult of row b of a (batched) front end and search (n samples at fs)."""
        good, ok, bad = decide(r, b)
        env = float(r["log10_env"][b])
        events = [self.window_event(fc, 0.0, n / fs, log10_p=(max(env, LOG10_FLOOR) if good else None),
                                    stats={"pairs": int(r["K"]), "agree": int(r["k"][b])})]
        pfa = self.bound_events(events, {})
        j = int(np.argmax(r["lines"][b]))
        meas = {"carrier_offset_hz": round(float(r["f_off"][b])), "channel_mhz": round(fc / 1e6, 4),
                "deviation_p999_hz": round(float(r["dev_p999"][b])), "deviation_p50_hz": round(float(r["dev_p50"][b])),
                "voice_band_db": round(10 * math.log10(max(float(r["band"][b]), 1e-12)), 1),
                "envelope_pairs": int(r["K"]), "envelope_agree": int(r["k"][b]), "log10_noise_bound": round(env, 1),
                "digital_line_db": round(10 * math.log10(max(float(r["lines"][b][j]), 1e-12)), 1),
                "audio_repeats": round(float(r["repeats"][b]), 2), "digital_line_rate_hz": DIGITAL_RATES_HZ[j], "symbol_near0": round(float(r["near0"][b][j]), 3),
                "level_q": round(float(r["level_q"][b]), 3), "wat_fill": round(float(r["wat_fill"][b]), 3),
                "wat_hz": (round(float(r["wat_hz"][b]), 2) if np.isfinite(r["wat_hz"][b]) else None),
                "same_sync_bursts": int(r["same_hits"][b])}
        ev = ("; ".join(ok) + f", log10 Pfa {pfa:.1f} (floor {LOG10_FLOOR:.0f}: other NBFM voice on the channel)") if good \
            else "not NWR: " + "; ".join(bad)
        handoff = {"same_sync_bursts": int(r["same_hits"][b]), "_front_end": fe, "_search": r, "_row": b}
        return self.result(pfa, score=-(pfa if pfa is not None else 0.0), evidence=ev, measurements=meas, handoff=handoff,
                           events=events)


VERIFIER = NoaaWeatherRadioVerifier()
