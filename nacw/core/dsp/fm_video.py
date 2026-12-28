"""Analogue television on an FM carrier: the line and field synchronisation of 525 / 60 and 625 / 50 composite video (wave 3J).

    r = search(x, fs)      # Sync or None

The discriminator's output is averaged to 2.5 million samples a second and moved to the host (a tenth of a megabyte for 50 ms). There, for both systems and both polarities:
  1. pieces of 48 lines are folded at the line period; the synchronising pulse is the 4.7 us stretch that lies lowest in the fold;
  2. a line counts when that stretch, in that line alone, lies below nearly all the rest of it (the picture never goes below the tip of the pulse);
  3. the field pulse: for three lines the signal lies at the tip for most of the time (broad pulses). It has to come at the field period at least once more.
  4. the porches: right before and right after the pulse the signal lies at one level, the blanking level, clear of the tip. A sweep that repeats near the line rate (a chirp) is at its
     two ends there;
  5. the pulse stays where it is in the line from one piece to the next (a clock 100 ppm off moves it by 0.3 us), as no sweep of another period does.
Numbers: ITU-R BT.1700 / SMPTE 170M (525 lines: 63.5556 us, field 262.5 lines; 625 lines: 64 us, 312.5 lines; pulse 4.7 us; broad pulses 27.1 / 27.3 us in half lines). No picture is formed: a line's content is
only compared with the level of its own pulse, and nothing of it is returned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of

RATE = 2.5e6
SYSTEMS = {"NTSC": (1.001 / 15750, 262.5), "PAL": (1 / 15625, 312.5)}       # line period (s), lines a field
PULSE_S = 4.7e-6
PIECE = 48
MIN_SECONDS = 0.045


@dataclass
class Sync:
    system: str
    lines: int                         # lines judged
    good: int                          # lines whose pulse lies below the rest of the line
    fields: int                        # field pulses at the field period
    line_hz: float
    field_hz: float
    polarity: int
    swing_hz: float                    # pulse tip to the bulk of the picture
    porch: float                       # (level after the pulse - tip) / (picture - tip)
    step: float                        # |level before - level after the pulse| / (picture - tip)
    steady: float                      # share of the pieces whose pulse lies where that of the piece before lay, within a sample
    spread: float                      # of the carrier's envelope: standard deviation over mean
    t0: float = 0.0
    t1: float = 0.0


def baseband(x, fs: float) -> tuple[np.ndarray, float, float]:
    """(instantaneous frequency in Hz averaged to about RATE, its rate, spread of the envelope) on the host."""
    xp = xp_of(x)
    q = max(1, int(round(fs / RATE)))
    p = x[1:] * x[:-1].conj()
    n = len(p) // q * q
    f = xp.angle(p[:n].reshape(-1, q).sum(axis=1)) * (fs / (2 * math.pi))
    a = xp.abs(x[: n]).reshape(-1, q).mean(axis=1)
    return to_host(f).astype(np.float64), fs / q, float(to_host(a.std() / xp.maximum(a.mean(), 1e-30)))


def _judge(f: np.ndarray, fs: float, system: str, sign: int) -> Sync | None:
    T, per_field = SYSTEMS[system]
    y = sign * f
    n_line = T * fs
    w = max(3, int(round(0.8 * PULSE_S * fs)))
    lines, good, tips, bodies, before, after, place = 0, 0, [], [], [], [], []
    c = np.concatenate([[0.0], np.cumsum(y)])
    nb = int(n_line)
    k = 0
    while (k + PIECE) * n_line + w + 2 < len(y):
        first = k * n_line
        at = (first + np.arange(PIECE)[:, None] * n_line + np.arange(nb)[None, :]).astype(int)          # (lines, places in a line)
        m = (c[at + w] - c[at]) / w                                                                     # the mean of w samples from each place on
        fold = np.median(m, axis=0)
        j = int(fold.argmin())
        near = np.abs((np.arange(nb) - j + nb // 2) % nb - nb // 2) <= 1
        tip = m[:, near].min(axis=1)
        away = np.abs((np.arange(nb) - j + nb // 2) % nb - nb // 2) > 1.6 * w
        lines += PIECE
        ok = (m[:, away] > tip[:, None]).mean(axis=1) > 0.97
        good += int(ok.sum())
        if ok.any():
            tips.append(float(np.median(tip[ok])))
            bodies.append(float(np.median(m[:, away][ok])))
        deep = np.roll(fold, nb // 2 - j) < fold[j] + 0.15 * (np.median(fold) - fold[j])              # the floor of the pulse: its middle is its place, the lowest point may lie anywhere on it
        lo = nb // 2 - int(np.argmin(deep[nb // 2:: -1])) + 1
        hi = nb // 2 + int(np.argmin(deep[nb // 2:])) - 1
        place.append((int(first) + j + 0.5 * (lo + hi) - nb // 2) % n_line)
        line = np.median(y[at], axis=0)
        before.append(float(line[(j - np.array([2, 3])) % nb].mean()))                                  # the front porch, 1.5 us
        after.append(float(fold[(j + w + 3) % nb]))                                                     # the back porch, from 1.2 us after the pulse
        k += PIECE
    if lines == 0 or good < 0.5 * lines:
        return None
    move = np.abs((np.diff(place) + 0.5 * n_line) % n_line - 0.5 * n_line)
    tip, body = float(np.median(tips)), float(np.median(bodies))
    low = (y < tip + 0.25 * (body - tip)).astype(np.float64)
    r = int(2.6 * n_line)
    s = np.convolve(low, np.ones(r) / r, mode="valid")
    marks = []
    i = 0
    while i < len(s):
        if s[i] > 0.6:
            e = i + int(3 * n_line)
            marks.append(i + int(s[i: e].argmax()))
            i = e
        else:
            i += 1
    # the marks that stand whole fields apart from the first such pair on
    best = 0
    for a in marks:
        d = (np.array(marks) - a) / (per_field * n_line)
        best = max(best, int(((np.abs(d - np.round(d)) < 1.2 / per_field) & (d > -0.5)).sum()))
    return Sync(system, lines, good, best, 1 / T, 1 / (per_field * T), sign, body - tip,
                (float(np.median(after)) - tip) / (body - tip), abs(float(np.median(before)) - float(np.median(after))) / (body - tip), float((move <= 1.6).mean()) if len(move) else 0.0, 0.0, 0.0, len(y) / fs)


def search(x, fs: float) -> Sync | None:
    f, r, spread = baseband(x, fs)
    f = f - np.median(f)
    out = [s for name in SYSTEMS for sign in (1, -1) if (s := _judge(f, r, name, sign)) is not None]
    if not out:
        return None
    best = max(out, key=lambda s: (s.fields, s.good))
    best.spread = spread
    return best
