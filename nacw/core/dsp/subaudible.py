"""Sub-audible signalling under FM voice: a CTCSS tone, or the repeated 23-bit Golay word of a digital coded squelch (DCS, CDCSS). Everything here works below 300 Hz of the
discriminator's output; the voice band is neither read nor returned. The number of a DCS code is not returned either: it says which group of users a transmission is for.

Two separate things are measured of each transmission:

  * what it is (`ctcss_hz`, `dcs`), a parameter of the channel. Against ANOTHER steady line or ANOTHER repeated word this is worth little: a line somewhere in 60 to 260 Hz falls
    within TONE_TOL of one of the 51 tones in two cases of five, 1.3 bits; and the 104 codes at any of the 23 places are 2,392 of the 2^23 words, 11.8 bits (inverted, each of them is another
    of the 104, so polarity adds none and cannot be told), less those for the timings and rates tried: 7 to 9 bits (`dcs_net_bits`), however often the word comes back. Repeats of one word are one word.
  * what does not make it (`log10_p`), the bound of the second look (stage2_verify/waveforms/lmr_analog_nbfm.py): noise, the residue of speech, a carrier that drifts. None of them
    holds a line, or repeats itself after 171.1 ms.
      tone   the transmission in pieces of SEG_S side by side. In each the strongest line of 60 to 262 Hz lies within SEG_HZ + TONE_TOL of the tone, and its phase within SEG_RAD of
             that of one continuous sine. A piece does both by chance with q = P_DENSE 2 (SEG_HZ + TONE_TOL f) / 202 Hz x SEG_RAD / pi; k of the M pieces: the binomial tail, summed
             over the 51 tones, times what fitting a phase and a frequency gives away (two pieces' phases, and FIT places of the fit).
             (The number is about sources without a line. It says nothing against one with a line: the verifier does not rest on it.)
      code   n bits read against the repeated word with e errors: 2^-(n/2) times the ways to place e/2 errors in n/2 bits (neighbouring bits of a signal without content below 60 Hz are not
             independent: two count as one), times the words, places, timings and rates tried.
             Against a sender that repeats itself the repeats are worth nothing and the word counts once: the verifier floors the number at what is left (FLOOR_DCS there).
    Mains hum: a tone within MAINS_HZ of a multiple of 60 Hz (179.9 Hz always, 118.8 and 241.8 Hz when they are read that near) has no log10_p.

Sources: ETSI TS 103 236 V1.1.1: 4.1 and table 1 (tones), 4.2 and table 2 (word: nine code bits, least significant first, fixed bits 12 to 10 = 100, eleven check bits of the
(23,12) Golay code; 134.4 bit/s, a 1 is a positive shift), 6.1.3 (+-0.75 %), table 3 (300 to 500 Hz of deviation at 12.5 kHz, 400 to 800 Hz at 25 kHz). TIA-603 through the public overview
at repeater-builder.com (tech-info/ctcss/ctcss-overview.html): 12 % of the deviation, 500 Hz to 1 kHz in amateur sets, 134.4 +-0.4 bit/s, turn-off code of 0.2 s of alternating
bits at twice the rate = a 134.4 Hz square wave; 118.8 and 179.9 Hz are the tones that hum opens. The 51 tones: catalogue record `ctcss` (ETSI's 39 and 12 that radios add); the 104 codes: the
83 standard ones and the 21 that radios add.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..tails import log10_binom_sf
from ._util import fft_len, fft_of

TONES = (67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 150.0, 151.4,
         156.7, 159.8, 162.2, 165.5, 167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5, 206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1)
CODES = tuple(int(c, 8) for c in (
    "023 025 026 031 032 036 043 047 051 053 054 065 071 072 073 074 114 115 116 122 125 131 132 134 143 145 152 155 156 162 165 172 174 205 212 223 225 226 243 244 245 246 "
    "251 252 255 261 263 265 266 271 274 306 311 315 325 331 332 343 346 351 356 364 365 371 411 412 413 423 431 432 445 446 452 454 455 462 464 465 466 503 506 516 523 526 "
    "532 546 565 606 612 624 627 631 632 654 662 664 703 712 723 731 732 734 743 754").split())
DCS_BAUD, DCS_BITS, DCS_OS = 134.4, 23, 10
DCS_RATE_TOL = 0.003                  # +-0.4 bit/s
BAND_HZ = (60.0, 262.0)
TONE_TOL = 0.005
TONE_DEV_HZ = (120.0, 1300.0)
TONE_DB = 14.0                        # a tone stands this far above the median of the sub-audible band
DCS_DEV_HZ = (120.0, 1300.0)
DCS_FIT = 0.75                        # share of the sub-audible energy that the repeated word explains
MIN_S = 0.35
EDGE_S = 0.02                         # left out at both ends of a transmission: the filter's and the keying's transients
# the second look
SEG_S, SEG_HZ, SEG_RAD = 0.14, 2.0, 0.6
P_DENSE = 4.0                         # the strongest line of noise, speech residue or drift is this much likelier at the worst place of the band than on average (tests/test_wf_lmr_analog_nbfm.py)
FIT = 4.0
SEG_SHARE = 0.75                      # of the pieces, at least, hold the tone
TONE_SHARE = 0.7                      # of the power of the sub-audible band, at least, is the tone's: the lines of a frame rate come in combs (0.41 and 0.57 on two carriers of a stored
                                      # look at 450-470 MHz, lines at 12 and 14 times 1 / 60 ms; tones 0.75 and more at 6 dB, 0.97 under speech)
MAINS_HZ = 0.4
PROOF_DEV_HZ = (200.0, 1100.0)
MIN_WORDS = 3.0
OFF_HZ, OFF_S, OFF_SHARE = 134.4, 0.14, 0.6      # the turn-off code: the line of the last OFF_S of the transmission


def dcs_word(code: int) -> np.ndarray:
    """The 23 bits of a code in the order sent."""
    d = [(code >> i) & 1 for i in range(9)] + [0, 0, 1]
    r = 0
    for b in d + [0] * 11:
        r = (r << 1) | b
        if r & 0x800:
            r ^= 0xAE3
    return np.array(d + [(r >> (10 - i)) & 1 for i in range(11)], dtype=np.uint8)


@lru_cache(maxsize=1)
def _words() -> dict:
    out: dict = {}
    for inv in (0, 1):
        for c in CODES:
            w = dcs_word(c) ^ inv
            for k in range(DCS_BITS):
                out.setdefault(int("".join(map(str, np.roll(w, k))), 2), []).append(f"{c:03o}{'I' if inv else 'N'}")
    return out


def _tone(f: np.ndarray, amp: np.ndarray, T: float) -> dict:
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    k = int(np.flatnonzero(band)[amp[band].argmax()])
    a, b, c = (amp[k - 1], amp[k], amp[k + 1]) if 0 < k < len(amp) - 1 else (0.0, amp[k], 0.0)
    q = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    hz = float(f[k] + q * (f[1] - f[0]))
    near = min(TONES, key=lambda t: abs(t - hz))
    far = band & (np.abs(f - hz) > 4 / T)
    db = 20 * math.log10(max(b, 1e-9) / max(float(np.median(amp[far])) if far.any() else 1e-9, 1e-9))
    ok = db >= TONE_DB and TONE_DEV_HZ[0] <= b <= TONE_DEV_HZ[1] and abs(hz - near) <= max(TONE_TOL * near, 0.15 / T)
    return {"line_hz": round(hz, 2), "line_dev_hz": round(float(b)), "line_db": round(db, 1), "ctcss_hz": near if ok else None}


def log10_tone(k: int, m: int) -> float:
    """log10 of the bound on k of m pieces holding one and the same listed tone in one and the same phase, by chance."""
    if k < 3:
        return 0.0
    ph = SEG_RAD / math.pi
    s = sum(10 ** log10_binom_sf(k, m, min(1.0, P_DENSE * 2 * (SEG_HZ + TONE_TOL * f) / (BAND_HZ[1] - BAND_HZ[0]) * ph)) for f in TONES)
    return min(0.0, math.log10(max(s, 1e-300)) + math.log10(FIT) - 2 * math.log10(ph))


def log10_code(n: int, errors: int, tried: int) -> float:
    """log10 of the bound on n bits agreeing with a repeated code word but for `errors`, with `tried` timings and rates."""
    m, e = n // 2, (errors + 1) // 2
    return min(0.0, math.log10(len(_words()) * tried) + math.log10(sum(math.comb(m, i) for i in range(min(e, m) + 1))) - m * math.log10(2.0))


def _pieces(low, fl: float, spans: list) -> list:
    """Per stretch [a, b) of low (S, J): (peak frequency of every piece, the piece spectra's transform at any frequency)."""
    xp = xp_of(low)
    L = int(round(SEG_S * fl))
    where = [(s, a + i * L) for s, (a, b) in enumerate(spans) for i in range(max(0, (b - a) // L))]
    if not where:
        return [(np.zeros(0), np.zeros((0, L)), np.zeros(0)) for _ in spans]
    rows = xp.asarray(np.array([w[0] for w in where]))[:, None]
    at = np.array([w[1] for w in where])
    x = low[rows, xp.asarray(at)[:, None] + xp.arange(L)[None, :]]
    x = (x - x.mean(axis=1, keepdims=True)) * xp.asarray((0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(L) + 0.5) / L)).astype(np.float32))
    nf = 8 * fft_len(L, real=True)
    f = np.arange(nf // 2 + 1) * fl / nf
    lo, hi = int(np.searchsorted(f, BAND_HZ[0])), int(np.searchsorted(f, BAND_HZ[1]))
    A = to_host(xp.abs(fft_of(x).rfft(x, nf, axis=1)[:, lo - 1: hi + 1])).astype(np.float64)
    x = to_host(x).astype(np.float64)
    k = A[:, 1:-1].argmax(axis=1) + 1
    i = np.arange(len(k))
    p, q, r = A[i, k - 1], A[i, k], A[i, k + 1]
    c = p - 2 * q + r
    hz = f[lo - 1 + k] + np.where(c < 0, 0.5 * (p - r) / np.where(c < 0, c, -1), 0) * (f[1] - f[0])
    s = np.array([w[0] for w in where])
    return [(hz[s == j], x[s == j], at[s == j] / fl) for j in range(len(spans))]


def _steady(pieces, hz: float, tone: float, fl: float) -> tuple[int, int, float]:
    """(pieces that hold the tone, pieces, log10 of the bound)."""
    f, x, at = pieces
    m = len(f)
    if m < 3:
        return 0, m, 0.0
    t = np.arange(x.shape[1]) / fl
    c = (x * np.exp(-2j * np.pi * hz * t)).sum(axis=1) * np.exp(-2j * np.pi * hz * at)
    # one phase and one small frequency error for all pieces: the best of a grid of +-0.35 turns over the transmission
    d = np.linspace(-0.35, 0.35, 15) / max(at[-1] - at[0], SEG_S)
    u = c / np.maximum(np.abs(c), 1e-30)
    z = u[None, :] * np.exp(-2j * np.pi * d[:, None] * (at - at.mean())[None, :])
    j = int(np.abs(z.sum(axis=1)).argmax())
    ph = np.angle(z[j] * np.conj(z[j].sum()))
    k = int(((np.abs(ph) <= SEG_RAD) & (np.abs(f - tone) <= SEG_HZ + TONE_TOL * tone)).sum())
    return k, m, log10_tone(k, m)


def _turn_off(x: np.ndarray, fs: float) -> bool:
    """The transmission's last OFF_S are a 134.4 Hz wave (the word itself has nothing there: the first null of its spectrum)."""
    L = int(OFF_S * fs)
    if len(x) < 2 * L:
        return False
    y = x[-L:] - x[-L:].mean()
    c = 2 * abs((y * np.exp(-2j * np.pi * OFF_HZ * np.arange(L) / fs)).mean())
    return bool(0.5 * c * c >= OFF_SHARE * float((y ** 2).mean()) and DCS_DEV_HZ[0] <= c <= 1.3 * DCS_DEV_HZ[1])


def _code(x: np.ndarray, fs: float) -> dict:
    """x: the sub-audible signal of one transmission at fs, about DCS_OS samples a bit."""
    off = _turn_off(x, fs)
    if off:
        x = x[: len(x) - int(0.22 * fs)]
    x = x - x.mean()
    n = int(len(x) * DCS_BAUD * (1 - DCS_RATE_TOL) / fs) - 1
    none = {"dcs": False, "dcs_fit": 0.0, "dcs_words": round(max(n, 0) / DCS_BITS, 1)}
    if n < 2 * DCS_BITS:
        return none
    c = np.concatenate([[0.0], np.cumsum(x)])
    r = int(math.ceil(DCS_RATE_TOL * n / 0.6))                         # the last bit within 0.15 of its place about the middle
    rates = DCS_BAUD * (1 + DCS_RATE_TOL * np.arange(-r, r + 1) / max(r, 1))
    sps = np.repeat(fs / rates, DCS_OS)[:, None]
    ph = np.tile(np.arange(DCS_OS) / DCS_OS, len(rates))[:, None]
    s = np.diff(np.interp((ph + np.arange(n + 1)[None, :]) * sps, np.arange(len(c)), c), axis=1) / sps       # (timings, bits)
    fold = np.stack([s[:, j::DCS_BITS].mean(axis=1) for j in range(DCS_BITS)], axis=1)
    count = np.array([len(range(j, n, DCS_BITS)) for j in range(DCS_BITS)])
    fit = (count * fold ** 2).sum(axis=1) / max(n * float((x ** 2).mean()), 1e-12)
    b = int(fit.argmax())
    word, dev = fold[b] > 0, float(np.abs(fold[b]).mean())
    known = int("".join("1" if v else "0" for v in word), 2) in _words()
    ok = known and fit[b] >= DCS_FIT and DCS_DEV_HZ[0] <= dev <= DCS_DEV_HZ[1]
    out = dict(none, dcs=bool(ok), dcs_fit=round(float(fit[b]), 2))
    if ok:
        wrong = int(((s[b] > 0) != np.resize(word, n)).sum())
        proof = n >= MIN_WORDS * DCS_BITS and PROOF_DEV_HZ[0] <= dev <= PROOF_DEV_HZ[1]
        out.update(dcs_dev_hz=round(dev), dcs_turn_off=off, dcs_bits=n, dcs_wrong=wrong, dcs_net_bits=round(DCS_BITS - math.log2(len(_words()) * len(fit)), 1),
                   log10_p=log10_code(n, wrong, len(fit)) if proof else 0.0)
    return out


def subaudible(a) -> list[dict]:
    """Per stretch of nbfm.NbfmRows: the strongest line of 60 to 262 Hz (line_hz, line_dev_hz, line_db), ctcss_hz (a listed tone or None), dcs (a code word repeats; which one is not
    said), dcs_fit, dcs_words (how many the stretch holds), and with a tone or a code log10_p, the bound on noise, speech or drift giving it (0 where the second look may not rest on it).
    over_voice: the power of 60 to 262 Hz over that of 300 to 1200 Hz. Empty for a stretch shorter than MIN_S."""
    S = len(a)
    if not S:
        return []
    xp = xp_of(a.audio)
    F = fft_of(a.audio)
    N = a.audio.shape[1]
    i = xp.arange(N)[None, :]
    t0, t1 = np.ceil(a.t0 * a.fa).astype(np.int64), np.minimum(np.floor(a.t1 * a.fa).astype(np.int64), N)
    u = (i - xp.asarray(t0)[:, None]) / xp.asarray(np.maximum(t1 - t0, 1))[:, None]
    w = xp.where((u >= 0) & (u < 1), 0.5 - 0.5 * xp.cos(2 * np.pi * u), 0).astype(xp.float32)
    nf = 2 * fft_len(N, real=True)
    f = np.arange(nf // 2 + 1) * a.fa / nf
    K = int(np.searchsorted(f, 300.0))
    W = xp.abs(F.rfft(a.audio * w, nf, axis=1))
    A = to_host(W[:, :K]).astype(np.float64) * 2 / np.maximum(t1 - t0, 1)[:, None] / 0.5
    k300, k1200 = K, int(np.searchsorted(f, 1200.0))
    above = to_host((W[:, k300: k1200] ** 2).sum(axis=1)).astype(np.float64) * (2 / np.maximum(t1 - t0, 1) / 0.5) ** 2      # 300 to 1200 Hz, one number: is there anything but the line
    del W
    D = F.rfft(a.audio, nf, axis=1)[:, :K]
    J = fft_len(int(math.ceil(DCS_OS * DCS_BAUD / (a.fa / nf))), real=True)
    J += J % 2
    lowd = F.irfft(D, J, axis=1) * np.float32(J / nf)
    low = to_host(lowd).astype(np.float64)
    fl = J * a.fa / nf
    spans = [(int(math.ceil((a.t0[s] + EDGE_S) * fl)), min(int((a.t1[s] - EDGE_S) * fl), J)) if a.t1[s] - a.t0[s] >= MIN_S else (0, 0) for s in range(S)]
    pieces = _pieces(lowd, fl, spans)
    band = (f[:K] >= BAND_HZ[0]) & (f[:K] <= BAND_HZ[1])
    out = []
    for s in range(S):
        T = a.t1[s] - a.t0[s]
        if T < MIN_S:
            out.append({})
            continue
        r = _tone(f[:K], A[s], T)
        r["over_voice"] = round(float((A[s][band] ** 2).sum() / max(above[s], 1e-30)), 2)
        if r["ctcss_hz"] is None:
            r.update(_code(low[s, spans[s][0]: spans[s][1]], fl))
        else:
            k, m, lp = _steady(pieces[s], r["line_hz"], r["ctcss_hz"], fl)
            # the power of the line's own lobe (+-2 / T of a Hann window) in the band's
            share = float((A[s][band & (np.abs(f[:K] - r["line_hz"]) <= 2.5 / T)] ** 2).sum() / max(float((A[s][band] ** 2).sum()), 1e-30))
            hum = abs(r["line_hz"] - 60 * round(r["line_hz"] / 60)) < MAINS_HZ
            proof = k >= SEG_SHARE * m and share >= TONE_SHARE and not hum and PROOF_DEV_HZ[0] <= r["line_dev_hz"] <= PROOF_DEV_HZ[1]
            r.update(dcs=False, tone_pieces=k, pieces=m, tone_share=round(share, 2), mains=bool(hum), log10_p=lp if proof else 0.0)
        out.append(r)
    return out
