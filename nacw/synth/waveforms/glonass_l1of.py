"""Test transmitter: several satellites of the GLONASS L1 standard-precision signal at once, one on each of several channels.

Written from the interface control document (edition 5.1), not from the receiver: the ranging code by its recursion (3.3.2.1), strings of 76 arbitrary data bits with the check bits solved from
the seven sums and the overall one (4.7, written here by bit position: the data bits numbered as the Hamming positions 3, 5, 6, 7, 9 ... that are no powers of two), relative code, meander and
time mark (3.3.2.2). Nothing in the bits is a time, an orbit or a health word; delays and Dopplers are drawn independently of each other, and the samples exist in memory only.

SNR is that of all satellites together in 8.33 MHz: C/N0 = SNR + 69.2 dB for one alone."""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from ._base import Synth

CHIP_HZ, F0_HZ, STEP_HZ = 511e3, 1602e6, 562.5e3
CENTRE_HZ = 1601.71875e6
MARK = "111110001101110101000010010110"
PLACES = [p for p in range(3, 90) if p & (p - 1)][:77]             # Hamming positions of data bits 9 to 85


def code() -> np.ndarray:
    """+-1 chips of one period: s[n] = s[n - 5] xor s[n - 9] of the register's input, seen seven stages on."""
    s = [1] * 9
    while len(s) < 9 + 511:
        s.append(s[-5] ^ s[-9])
    return 1.0 - 2.0 * np.array(s[2: 2 + 511])


def string(rng, data=None) -> np.ndarray:
    """200 elements (0 / 1) of 10 ms: one string with arbitrary data and a valid check."""
    d = np.concatenate([rng.integers(0, 2, 76) if data is None else np.asarray(data), [0]])          # bits 9 .. 84, and 85 idle
    beta = [int(sum(d[i] for i, p in enumerate(PLACES) if p >> q & 1) & 1) for q in range(7)]
    beta.append(int((sum(beta) + d.sum()) & 1))
    b = np.concatenate([beta, d])[::-1]                            # 85 first
    t = np.cumsum(b) & 1
    return np.concatenate([np.stack([t, t ^ 1], axis=1).ravel(), [int(c) for c in MARK]]).astype(np.int8)


def satellite(fs: float, n: int, offset: float, doppler: float, delay_s: float, elements: np.ndarray, turn: float, f_c: float) -> np.ndarray:
    """n samples of code x elements on the channel's offset and Doppler, the code's rate with it; each sample the mean of the code over its own duration."""
    c = np.concatenate([code()] * 2)
    run = np.concatenate([[0.0], np.cumsum(c)])
    out, w = np.empty(n, np.complex64), CHIP_HZ / fs
    at = lambda x: run[x.astype(int)] + (x - np.floor(x)) * c[np.minimum(x.astype(int), 1021)]                    # noqa: E731
    for a in range(0, n, 1 << 20):
        t = np.arange(a, min(n, a + (1 << 20))) / fs
        u = (t * (1 + doppler / f_c) - delay_s) * CHIP_HZ + 511.0 * 10
        ms = np.floor(u / 511.0).astype(int)
        v = u - 511.0 * ms
        out[a: a + len(t)] = (at(v + w) - at(v)) / w * (1.0 - 2.0 * elements[ms // 10]) * np.exp(2j * np.pi * (((offset + doppler) * t + turn) % 1.0))
    return out


def sky(rng, fs: float, seconds: float, channels, levels_db=None, dopplers=None, f_mid: float = CENTRE_HZ, lead: int | None = None) -> tuple[np.ndarray, dict]:
    """Satellites on `channels` in a band centred on f_mid; `lead`: elements of the first string that went by before the start."""
    q = max(int(fs // 2.15e6), 1)                                  # each satellite is made at fs / q and set on its place among the lines of the whole
    n = int(seconds * fs) // q * q
    lines, m = np.zeros(n, np.complex64), n // q
    lead = int(rng.integers(0, 200)) if lead is None else lead
    levels = rng.uniform(-4, 0, len(channels)) if levels_db is None else np.asarray(levels_db, float)
    dop = rng.uniform(-5e3, 5e3, len(channels)) if dopplers is None else np.asarray(dopplers, float)
    p = 10 ** (levels / 10)
    k = int(seconds * 100) + 3
    for i, c in enumerate(channels):
        e = np.concatenate([string(rng) for _ in range((k + lead) // 200 + 1)])[lead: lead + k]
        f = F0_HZ + c * STEP_HZ
        at = int(round((f - f_mid) * n / fs))
        S = sfft.fft(satellite(fs / q, m, f - f_mid - at * fs / n, dop[i], float(rng.uniform(0, 0.01)), e, float(rng.random()), f))
        lines[(np.fft.fftfreq(m, 1 / m).astype(np.int64) + at) % n] += np.float32(q * np.sqrt(p[i] / p.sum())) * S
    x = sfft.ifft(lines, overwrite_x=True)
    return x, {"channels": [int(c) for c in channels], "doppler_hz": dop.tolist()}


class GlonassL1ofSynth(Synth):
    waveform_id = "glonass_l1of"
    fs = 9e6
    fc_hz = CENTRE_HZ
    bw_hz = 8.3345e6
    max_f_off_hz = 50.0
    max_t_off_s = 1e-3
    duration_s = 2.304                # 2^11 x 3^4 x 5^3 samples (the transforms are short work); one whole string of every satellite: the start is drawn so that it fits
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        ch = [-7, *sorted(int(c) for c in rng.choice(np.arange(-6, 6), 4, replace=False)), 6]                 # (both ends: the band is as wide as the plan)
        x, truth = sky(rng, self.fs, self.duration_s, ch, lead=int(rng.integers(175, 200)))
        return x[:-8], truth                                       # (`case` puts eight zeros behind it)

    def check(self, truth, d):
        got = set(d.fields.get("channels", ()))
        return bool(got) and got <= set(truth["channels"])


SYNTH = GlonassL1ofSynth()
