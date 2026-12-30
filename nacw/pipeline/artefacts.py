"""Lines that are no communications waveform (phases 11A, 12G): the receiver's own, and clocks heard through its port.

A detector marks everything that stands above the noise, and on the 44 recorded wide looks more than a third of the boxes nothing
labelled lay on steady unmodulated lines. In the averaged spectrum of the whole look a line that is always there stands out by 10 to 70 dB.
What is known of its source differs, and so does what is written:

  the receiver's own (how = "receiver artefact")
      ~DC_spur_LO_leakage     the leakage of its local oscillator, at the tuned frequency
      ~receiver_clock_line    a line the radio shows with nothing on its port: only from a profile of that radio (pipeline.receiver_profile)
      ~receiver_image         no line: its copy of an emission elsewhere in the look (pipeline.images)
  clock interference, source unknown (how = "clock interference")
      ~clock_interference     recognised by its own properties in the recording: with other lines on the harmonics of one clock, or lines
                              30.8 to 35 kHz apart (a spread-spectrum clock); or listed for the site (record clock_interference, `site_clocks`)
      ~spur_comb              on a regular comb of about 1 MHz

`find_lines(av)` lists the steady lines; `name_lines` names them; `measure_boxes` measures detector boxes in the recording, batched on the
arrays of its backend. `label_open` gives a box that every other rule left open the label as a best guess (CANDIDATE, never more) when the line explains it:
  * the box covers the line and holds no burst: its band carried the same power just before and after it (`on_db`), and in the
    averaged spectrum lines of the named kinds hold at least LINE_SHARE of the box's power above the noise; or
  * the line itself holds LINE_SHARE of the box's power during the box (a clock that is switched on and off).
A box that a stage verified or confirmed is never touched, and one that verified events cross only by the second rule, so an emission on top of a clock line keeps
its label. A guess stage 1 made about the box's track, from its width, place and timing alone, gives way.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..core.backend import to_host, xp_of
from ..core.dsp import box_spectra as bs
from ..core.types import Level
from .receiver_profile import Profile, converter_clock, find_profile, fit_clocks, oscillator, serial_of, sidebands

NFFT, TRANSFORMS, MIN_TRANSFORMS = 1 << 19, 240, 32
NEAR_HZ, NEAR_BINS = 6e3, 16         # a line also stands out from the spectrum this close to it: a narrowband carrier is all shoulders
BLOCK = 512                       # bins of the local noise reference (its median)
LINE_DB = 7.0                     # a steady line stands this far above it in the average
STEADY_DB = 4.0                   # ... and its mean of dB is within this of the dB of its mean (noise: 2.5; a burst: tens)
LINE_BINS, LINE_HZ = 4, 600.0        # ... and is no wider than this at a quarter of its power (the window's own width there is 2 bins)
SAME_LINE_HZ = 4e3                # peaks closer than this are one line
CENTRE_COLUMNS = 1.5              # the centre leakage lies within this many detector columns of the tuned frequency
CENTRE_LINE_HZ = 2e3              # the leakage is a line on a cusp of flicker noise: this wide at a quarter of its power (a 4800 Bd FSK: 3 kHz)
CENTRE_MAX_COLUMNS = 8.0          # ... in a box at most this wide
COMB_SPACING = (0.995e6, 1.005e6)
COMB_MIN_TEETH = 12
SSC_SPACING, SSC_WINDOW, SSC_MIN_LINES, SSC_FILL = (30.8e3, 35.0e3), 4e6, 12, 0.3
LINE_SHARE = 0.4
CENTRE_SHARE = 0.05               # the leakage holds at least this much of a box about the tuned frequency, in the average or during the box (measured: 0.11 and
                                  # more on 161 recorded boxes; an emission tuned to, whose spectrum has a peak there too: 0.03 at most)
CENTRE_ON_DB, CENTRE_LINE_ON_DB = 10.0, 20.0     # ... and a box whose power steps up by the first is a burst, by the second even where one line holds it (recorded leakage: 9.2 dB
                                  # at most), but for one that begins the recording: a receiver settling (15 to 26 dB, 99 % one line)
STEADY_ON_DB = 1.0                # a box with no more power than its band had just before and after holds no burst
STEADY_SIGMA = 8.0                # ... nor does one whose step in power is within this many standard deviations of noise (the detector
                                  # keeps the largest of some 10^6 cells: 5 are reached by chance)
MAX_LINE_BOX_HZ = 15e6            # a wider box is not a line's
LINE_COLUMNS = 24                 # ... nor one with more detector columns per named line in it (a line's box is 3 to 20 columns wide; a 10 MHz
                                  # box of Wi-Fi at 50 MSps with two clock lines in it has 100 per line)
NOISE_BURST_S = 2e-4              # only for guesses at bursts this long at least: a pulse of a microsecond in a box of milliseconds leaves its mean power as it was
NOISE_SIGMA, NOISE_STEP_DB = 5.0, 0.5   # a box holds nothing but noise: no step in power beyond what chance gives, nothing in the average (is_noise)
SKIRT_HZ, SKIRT_DB = (0.25e6, 3e6), 1.0   # the oscillator's phase noise: this far from the tuned frequency (nearer, a station tuned to has the same
                                  # shape), even on both sides and falling by this much per octave
GUESS = 0.9                       # confidence of a named line's label
HOW_ARTEFACT, HOW_CLOCK = "receiver artefact", "clock interference"       # shown to be the receiver's own, or a clock of unknown source
UNKNOWN = "a clock heard through the port or in the receiver, source unknown"
AVERAGE_SAMPLES, BOX_SAMPLES = 1 << 22, 1 << 24       # of one batch on the device: 34 MB of the average, 0.4 GB of box spectra
MEMORY_S = 8.0                    # a stream's average (Growing) forgets what is older than this
MIN_FFT, BOX_FFT, PSD_PLACES = 4096, 1 << 18, 4     # (of the labels' boxes at most BOX_FFT)
                                  # a box's transform is at least this long; a box longer than its transform is averaged over this many


@dataclass
class Line:
    f: float
    db: float                     # above the local noise, in bins of the averaged spectrum
    width: float                  # Hz at a quarter of its power
    kind: str = ""                # "centre", "own" (the receiver's profile), "clock", "comb" or "" (steady, nothing else known)
    name: str = ""
    narrow: bool = True           # an unmodulated line; else a hump of some kHz, a line's only as a tooth of a comb (a clock that jitters)
    spacing: float = 0.0          # of a spread-spectrum clock's lines: the power between two of them is its own


def arrays_of(iq):
    """numpy or cupy: the namespace of the recording's backend (core.capture.CaptureIQ)."""
    if getattr(iq, "backend", None) == "cupy":
        import cupy
        return cupy
    return np


# ------------------------------------------------------------------------------------------------ the averaged spectrum
def add_transforms(iq, starts, n: int, acc, lg, weight: float = 1.0) -> None:
    """Add the power of the transforms of n samples from `starts` on, and its logarithm, to the sums `acc` and `lg`, one by one and in order."""
    xp = xp_of(acc)
    w = xp.asarray(np.hanning(n).astype(np.float32))
    step = 1 if xp is np else max(1, AVERAGE_SAMPLES // n)
    for i in range(0, len(starts), step):
        here = starts[i: i + step]
        for p in bs.power(bs.transform(iq.read_rows(here, [n] * len(here), n, xp) * w, xp)):
            q = xp.log10(p + 1e-12)
            acc += p if weight == 1.0 else weight * p
            lg += q if weight == 1.0 else weight * q


class Average:
    """The averaged fine spectrum of a look: TRANSFORMS transforms of NFFT samples spread over it, on the arrays of the recording's backend
    (phase 12G). P: mean power per bin; base: the local noise reference; steady: dB between the mean and the geometric mean (host
    arrays: they are read a few bins at a time from here on)."""

    def __init__(self, iq, nfft: int = NFFT, transforms: int = TRANSFORMS):
        xp = arrays_of(iq)
        n = min(nfft, 1 << int(math.floor(math.log2(max(iq.n_total // MIN_TRANSFORMS, 1024)))))
        k = max(1, min(transforms, iq.n_total // n))
        acc, lg = xp.zeros(n), xp.zeros(n)
        add_transforms(iq, np.linspace(0, iq.n_total - n, k).astype(int), n, acc, lg)
        self._read(acc, lg, k, k, iq.rate, iq.fc)

    @classmethod
    def of_sums(cls, acc, lg, weight: float, k: float, rate: float, fc: float) -> "Average":
        """The average from the weighted sums of its transforms' powers and of their logarithms (Growing); `k`: as many equal transforms it is worth."""
        av = cls.__new__(cls)
        av._read(acc, lg, weight, k, rate, fc)
        return av

    def _read(self, acc, lg, weight: float, k: float, rate: float, fc: float) -> None:
        n, xp = len(acc), xp_of(acc)
        self.P = to_host(xp.fft.fftshift(acc)) / weight
        self.steady = 10 * (np.log10(self.P + 1e-12) - to_host(xp.fft.fftshift(lg)) / weight)
        self.k = k
        self.n, self.df, self.f0, self.fc, self.rate = n, rate / n, fc - 0.5 * rate, fc, rate
        b = self.block = max(8, min(BLOCK, n // 16))
        m = n // b * b
        self.medians = np.median(self.P[:m].reshape(-1, b), axis=1)
        self.base = np.concatenate([np.repeat(self.medians, b), np.full(n - m, self.medians[-1])])

    def low_base(self, i: int, j: int, pct: float) -> float:
        """np.percentile(self.base[i:j], pct), from the blocks: a box's surroundings are 10^4 to 10^5 bins of a few hundred values."""
        b, last = self.block, len(self.medians) - 1
        x, y = min(i // b, last), min((j - 1) // b, last)
        v = self.medians[x: y + 1]
        c = np.full(len(v), b)
        c[-1] = j - y * b                                      # the last block also stands for the bins after it
        c[0] -= i - x * b
        o = np.argsort(v, kind="stable")
        cum = np.cumsum(c[o])
        at = (j - i - 1) * (pct / 100.0)
        k = int(math.floor(at))
        lo, hi = (float(v[o[np.searchsorted(cum, q, side="right")]]) for q in (k, min(k + 1, j - i - 1)))
        return lo + (hi - lo) * (at - k)

    def index(self, f: float) -> int:
        return int(np.clip(round((f - self.f0) / self.df), 0, self.n))

    def share(self, lo: float, hi: float, bands: list) -> float:
        """The fraction of the power above the noise in [lo, hi] that lies in `bands`. The noise is the 20th percentile of the
        local references of the box's surroundings (three widths, at least 5 MHz), so a hump under the box counts."""
        a, b = self.index(lo), max(self.index(hi), self.index(lo) + 1)
        w = max(3 * (hi - lo), 5e6)
        ref = self.low_base(self.index(lo - w), max(self.index(hi + w), self.index(lo - w) + 1), 20)
        spread = 1.0 + 2.0 / math.sqrt(self.k)                # the average's own ripple is not power above the noise
        ex = np.maximum(self.P[a:b] - ref * spread, 0.0)
        tot = float(ex.sum())
        if tot <= 0:
            return 0.0
        m = np.zeros(b - a, dtype=bool)
        for x, y in bands:
            i, j = self.index(max(x, lo)) - a, self.index(min(y, hi)) - a
            if y > lo and x < hi:
                m[max(i, 0): max(j, i + 1)] = True
        return float(ex[m].sum()) / tot


    def step(self, lo: float, hi: float, column_hz: float) -> float:
        """How far the box's band stands above the bands beside it in the average, dB: three widths (three columns at least) on either side, a
        column away, at the 20th percentile of the local noise references."""
        w = 3 * max(hi - lo, 3 * column_hz)
        ref = [self.low_base(i, j, 20) for i, j in ((self.index(lo - w), self.index(lo - column_hz)), (self.index(hi + column_hz), self.index(hi + w))) if j > i]
        a, b = self.index(lo), max(self.index(hi), self.index(lo) + 1)
        return 10 * math.log10(max(float(self.P[a:b].mean()), 1e-20) / max(min(ref), 1e-20)) if ref and b <= self.n else math.inf


    def level(self, lo: float, hi: float) -> float:
        """The local noise reference in [lo, hi], dB (the median: a line in the band does not count)."""
        i = min(self.index(lo), self.n - 1)
        return 10 * math.log10(max(self.low_base(i, max(self.index(hi), i + 1), 50), 1e-20))

    def skirt(self, lo: float, hi: float) -> bool:
        """Does the band lie on the skirt of the receiver's own oscillator: a cusp of phase noise about the tuned frequency (18 dB high on an X310, a few
        MHz wide)? The spectrum is then the same at equal distances on both sides, at half the distance of the box, at the box and at twice, and falls
        from each to the next. A carrier the radio is tuned to is flat; an emission beside the tuned frequency is on one side. (A busy Wi-Fi channel
        the radio is tuned to can have this shape in the average: `explains` asks for a quiet box as well.)"""
        d, w = abs(0.5 * (lo + hi) - self.fc), hi - lo
        if d <= 0.25 * w:                                    # a box about the centre is judged by the outer half of a side
            d, w = 0.375 * w, 0.25 * w
        if d <= 0.5 * w or not SKIRT_HZ[0] <= d <= SKIRT_HZ[1] or 2 * d + 0.5 * w > 0.49 * self.rate:
            return False
        ls = [(self.level(self.fc - x - v, self.fc - x + v), self.level(self.fc + x - v, self.fc + x + v)) for x, v in ((0.5 * d, 0.25 * w), (d, 0.5 * w), (2 * d, 0.5 * w))]
        return all(abs(a - b) <= SKIRT_DB for a, b in ls) and all(a - b >= SKIRT_DB for x, y in zip(ls, ls[1:]) for a, b in zip(x, y))


class Growing:
    """The averaged spectrum of a look as far as a stream has shown it (the live loop, phase 15L): each piece of time added counts by its length,
    and what is older than MEMORY_S fades. The transforms are as long as Average's when half-overlapping ones of the first `seconds` allow it."""

    def __init__(self, rate: float, fc: float, seconds: float, xp):
        self.rate, self.fc = float(rate), float(fc)
        self.n = min(NFFT, 1 << int(math.floor(math.log2(max(2.0 * seconds * rate / (MIN_TRANSFORMS + 1), 1024)))))
        self.acc, self.lg = xp.zeros(self.n), xp.zeros(self.n)
        self.count = 0
        self.span = 0.0                                       # seconds of the stream it stands for, held or not
        self.seconds = self.squares = 0.0                     # sums of the transforms' weights, and of their squares

    def passed(self, seconds: float) -> None:
        """`seconds` more of the stream went by: what is held counts for no more than the rest of MEMORY_S."""
        if self.span + seconds > MEMORY_S:
            a = max(MEMORY_S - seconds, 0.0) / self.span if self.span else 0.0
            self.acc *= a
            self.lg *= a
            self.span, self.seconds, self.squares = self.span * a, self.seconds * a, self.squares * a * a
        self.span += seconds

    def add(self, iq, starts, seconds: float) -> None:
        """Transforms from these first samples stand for `seconds` of the time that went by."""
        w = seconds / len(starts)
        add_transforms(iq, starts, self.n, self.acc, self.lg, w)
        self.count += len(starts)
        self.seconds += seconds
        self.squares += w * seconds

    @property
    def share(self) -> float:
        """The share of the time that was there to be averaged."""
        return self.seconds / self.span if self.span else 0.0

    def average(self) -> Average:
        return Average.of_sums(self.acc, self.lg, self.seconds, self.seconds ** 2 / self.squares, self.rate, self.fc)


class NoAverage:
    """Where too little of a look is known to average it (snippets of a band that is quiet most of the time): no line, no skirt, nothing to compare a
    box's band with. What a box shows by itself is all there is."""

    def __init__(self, rate: float, fc: float):
        self.rate, self.fc = float(rate), float(fc)

    def share(self, lo, hi, bands) -> float:
        return 0.0

    def step(self, lo, hi, column_hz) -> float:
        return math.inf

    def skirt(self, lo, hi) -> bool:
        return False


def find_lines(av: Average, line_db: float = LINE_DB) -> list[Line]:
    """The steady lines of the averaged spectrum, by frequency; and its steady humps of some kHz (`narrow` False)."""
    s = 10 * np.log10(np.maximum(av.P, 1e-20) / np.maximum(av.base, 1e-20))
    near = np.maximum(np.roll(s, 1), np.roll(s, -1))
    pk = np.flatnonzero((s >= line_db) & (av.steady <= STEADY_DB) & (s >= near))
    out: list[Line] = []
    taken = np.zeros(av.n, dtype=bool)
    r = max(1, int(SAME_LINE_HZ / av.df))
    h = max(NEAR_BINS, int(NEAR_HZ / av.df))
    for i in pk[np.argsort(-s[pk])]:
        if taken[i]:
            continue
        alone = av.P[i] >= 10 ** (line_db / 10) * np.median(av.P[max(0, i - h): i + h + 1])
        a = b = int(i)
        while a > 0 and s[a - 1] > s[i] - 6 and i - a < 6 * r:
            a -= 1
        while b < av.n - 1 and s[b + 1] > s[i] - 6 and b - i < 6 * r:
            b += 1
        taken[max(0, min(a, i - r)): max(b, i + r) + 1] = True
        narrow = bool(alone and b - a + 1 <= max(LINE_BINS, LINE_HZ / av.df))
        f = float(i) if narrow else 0.5 * (a + b)
        out.append(Line(av.f0 + f * av.df, float(s[i]), (b - a + 1) * av.df, narrow=narrow))
    return sorted(out, key=lambda x: x.f)


# ------------------------------------------------------------------------------------------------ what a line belongs to
def radio_of(meta: dict) -> str:
    """"n320", "x410", ... of a recording's SigMF global object ("" when it does not say)."""
    g = meta.get("global", meta)
    text = f"{g.get('argus:radio', '')} {g.get('core:hw', '')}".lower()
    return next((r for r in ("n320", "n310", "x410", "x310") if r in text), "")


def recording_meta(data_path) -> dict:
    """The SigMF metadata beside a recording ({} without)."""
    p = Path(data_path)
    try:
        return json.loads(p.with_name(p.name[: -len("-data")] + "-meta").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def radio_of_recording(data_path) -> str:
    return radio_of(recording_meta(data_path))


def receiver_of(iq, library: dict, column_hz: float, profile: str | None = None) -> "Artefacts":
    """The artefacts of a recording: its averaged spectrum and its lines, named (`profile`: the receiver's profile, a file, a folder or "none"; by
    default the one kept for the serial in the metadata, pipeline.receiver_profile.find_profile)."""
    return Artefacts.of(iq, library, column_hz=column_hz, **receiver_facts(recording_meta(iq.path), iq.rate, profile))


def receiver_facts(meta: dict, rate: float, profile: str | None = None) -> dict:
    """What Artefacts.of asks about the receiver, from a recording's metadata."""
    radio = radio_of(meta)
    return {"radio": radio, "profile": find_profile(serial_of(meta), profile), "clock_hz": converter_clock(meta, rate, radio), "serial": serial_of(meta)}


class Grids:
    """What the library knows about a radio and a site: `usable`, the band the radio passes (record receiver_clock_line), and the clocks heard at the
    site (record clock_interference, `site_clocks`; none for a recording whose metadata name neither a radio of the site nor, when
    they give a serial, one of its serials)."""

    def __init__(self, library: dict, radio: str, serial: str = ""):
        e = next((x for x in library["entries"] if x.get("usable_hz")), {})
        self.usable = float((e.get("usable_hz") or {}).get(radio, 0.0))
        site = next((x["site_clocks"] for x in library["entries"] if x.get("site_clocks")), {})
        here = radio in (site.get("radios") or {}) and (not serial or serial in [str(x) for x in site["radios"][radio]])
        self.grids = [g for g in site.get("clocks", []) if here and g["radio"] in ("any", radio)]

    def bands(self, lo: float, hi: float) -> list[tuple[float, float, dict]]:
        """The spread-spectrum clocks' bands that meet [lo, hi]."""
        out = []
        for g in self.grids:
            if g.get("spread_ppm"):
                s = g["spacing_hz"]
                for k in range(max(1, int(lo / s)), int(hi / s) + 2):
                    w = k * s * 0.5e-6 * g["spread_ppm"]
                    if k * s + w > lo and k * s - w < hi:
                        out.append((k * s - w, k * s + w, g))
        return out

    def name(self, f: float, df: float) -> str:
        """The grid a line at f (resolved to df) lies on, "" for none; a spread clock's band counts."""
        for g in self.grids:
            s = g["spacing_hz"] * (1 + g.get("ppm", 0.0) * 1e-6)
            k = round(f / s)
            if k >= 1 and abs(f - k * s) <= max(1.0 * df, (g["tol_ppm"] + 0.5 * g.get("spread_ppm", 0.0)) * 1e-6 * f):
                return f"{g['name']} x {k}"
        return ""

    def folded(self, f: float, df: float, fc: float, rate: float) -> str:
        """The grid of a line beyond the radio's usable band, read where it folded in from: one rate away, past the other edge."""
        if not self.usable or abs(f - fc) <= 0.5 * self.usable:
            return ""
        g = self.name(f - math.copysign(rate, f - fc), df)
        return f"{g}, folded at the converter" if g else ""


def fit_comb(lines: list[Line], df: float) -> tuple[float, float, list[Line]] | None:
    """(spacing, offset, teeth) of a regular comb of about 1 MHz among the lines: COMB_MIN_TEETH or more distinct teeth within a
    run at least half full, and three times as many as chance puts there. None without one."""
    f = np.array([x.f for x in lines if not x.kind])
    if len(f) < COMB_MIN_TEETH:
        return None
    best = None
    tol = max(4e3, 1.5 * df)
    for sp in np.arange(COMB_SPACING[0], COMB_SPACING[1] + 1, 50.0):
        ph = np.sort(f % sp)
        ph2 = np.concatenate([ph, ph + sp])
        n = np.searchsorted(ph2, ph + 2 * tol, side="right") - np.arange(len(ph))
        i = int(n.argmax())
        if best is None or n[i] > best[0]:
            best = (int(n[i]), float(sp), float(ph[i] + tol) % sp)
    n, sp, off = best
    k = np.round((f - off) / sp)
    m = np.abs(f - off - k * sp) <= 1.5 * tol
    teeth = len(set(k[m].astype(int).tolist()))
    if teeth < COMB_MIN_TEETH or teeth < 0.5 * (np.ptp(k[m]) + 1) or teeth < 3 * len(f) * 3 * tol / sp:
        return None
    A = np.vstack([np.ones(int(m.sum())), k[m]]).T
    off, sp = np.linalg.lstsq(A, f[m], rcond=None)[0]
    k = np.round((f - off) / sp)
    on = {float(x) for x in f[np.abs(f - off - k * sp) <= 1.5 * tol]}
    return float(sp), float(off), [x for x in lines if x.f in on]


def fit_spread_clocks(lines: list[Line], df: float) -> list[tuple[float, float, float, list[Line]]]:
    """Spread-spectrum clocks among the unnamed lines: [(f_lo, f_hi, spacing, lines)]. A clock swept by the 30 to 34 kHz triangle
    that computer clocks use is a hump of steady lines one modulation rate apart. In a window of SSC_WINDOW at least SSC_MIN_LINES lines
    must agree on one spacing of 30.8 to 35 kHz: their phasors at that spacing add up to a Rayleigh power of 10 or more and of 0.6 of
    their number (random lines reach 10 once in e^10 spacings), and fill SSC_FILL of the places between the first and the last (stations
    200 kHz apart are on every sixth place of 33.3 kHz). Of no service: its rasters are multiples of 6.25 or 15 kHz."""
    if df > 2.5e3:
        return []
    ls = [x for x in lines if not x.kind and x.narrow]
    f = np.array([x.f for x in ls])
    sp = np.arange(SSC_SPACING[0], SSC_SPACING[1], 0.08 * SSC_SPACING[0] ** 2 / SSC_WINDOW)
    runs: list = []
    lo = f[0] if len(f) else 0.0
    while len(f) and lo <= f[-1]:
        i, j = np.searchsorted(f, [lo, lo + SSC_WINDOW])
        if j - i >= SSC_MIN_LINES:
            ph = np.exp(2j * np.pi * (f[i:j, None] - f[i]) / sp[None, :])
            tot = ph.sum(axis=0)
            z = np.abs(tot) ** 2 / (j - i)
            k = int(z.argmax())
            if z[k] >= max(10.0, 0.6 * (j - i)):
                on = np.flatnonzero(np.cos(np.angle(ph[:, k]) - np.angle(tot[k])) > 0.7) + i
                places = np.unique(np.round((f[on] - f[on[0]]) / sp[k])).size
                if places < max(SSC_MIN_LINES / 2, SSC_FILL * ((f[on[-1]] - f[on[0]]) / sp[k] + 1)):
                    lo += 0.5 * SSC_WINDOW
                    continue
                runs.append((float(f[on[0]]), float(f[on[-1]]), float(sp[k]), [ls[q] for q in on]))
        lo += 0.5 * SSC_WINDOW
    return runs


def name_lines(lines: list[Line], av: Average, grids: Grids, column_hz: float, profile: Profile | None = None, clock_hz: float = 0.0) -> list[Line]:
    """Sets every line's kind and name, where a rule gives one: the centre; a line of the receiver's profile; a clock of the site; the comb; a
    spread-spectrum clock; the harmonics of one clock. `clock_hz`: the converter's clock, which the profile's mixing products fold against."""
    off = max(3 * av.df, 2e3, float(profile.leakage.get("max_offset_hz", 0.0)) + av.df if profile is not None else 0.0)
    lo = oscillator(lines, av.fc, av.df) if profile is not None else av.fc
    for x in lines:
        if (x.narrow or x.width <= CENTRE_LINE_HZ) and abs(x.f - av.fc) <= off:
            x.kind, x.name = "centre", "local oscillator leakage at the tuned frequency"
        elif x.narrow:
            own = (profile.name(x.f, av.df) or profile.moving(x.f, av.df, lo, clock_hz or av.rate)) if profile is not None else ""
            g = own or grids.name(x.f, av.df) or grids.folded(x.f, av.df, av.fc, av.rate)
            if g:
                x.kind, x.name = "own" if own else "clock", g
    if profile is not None:
        ls = [x for x in lines if x.narrow]
        for i, j in sidebands(ls, {i for i, x in enumerate(ls) if x.kind == "own"}).items():
            if not ls[i].kind:
                ls[i].kind, ls[i].name = "own", f"sideband of the receiver's line at {ls[j].f / 1e6:.4f} MHz"
    c = fit_comb(lines, av.df)
    if c is not None:
        for x in c[2]:
            x.kind, x.name = "comb", f"comb of {c[0] / 1e6:.4f} MHz, {len(c[2])} teeth"
    for _, _, sp, ls in fit_spread_clocks(lines, av.df):
        for x in ls:
            x.kind, x.name, x.spacing = "clock", f"spread-spectrum clock, lines every {sp / 1e3:.1f} kHz", sp
    left = [x for x in lines if not x.kind and x.narrow]
    for c in fit_clocks([x.f for x in left], strength=[x.db for x in left]):                    # harmonics of one clock, whoever recorded them and wherever
        for x in left:
            k = round(x.f / c["spacing_hz"])
            if not x.kind and k >= 1 and abs(x.f - k * c["spacing_hz"]) <= c["tol_hz"]:
                x.kind, x.name = "clock", f"{c['spacing_hz'] / 1e6:.4f} MHz clock ({c['lines']} harmonics in this look) x {k}"
    return lines


# ------------------------------------------------------------------------------------------------ the boxes in the recording
def _db(x: float, y: float) -> float:
    return round(10 * math.log10(max(x, 1e-20) / max(y, 1e-20)), 2)


def held(iq, start: int, n: int) -> bool:
    """Are samples [start, start + n) there? A source that holds only parts of its time says so itself (`holds`: a stream so far, snippets)."""
    return iq.holds(start, n) if hasattr(iq, "holds") else start >= 0 and start + n <= iq.n_total


def measure_box(iq, t0: float, t1: float, f_lo: float, f_hi: float, bin_hz: float, row_s: float, max_fft: int = 1 << 20) -> dict:
    """measure_boxes of one box."""
    return measure_boxes(iq, [(t0, t1, f_lo, f_hi, bin_hz, row_s)], max_fft)[0]


def measure_boxes(iq, boxes: list[tuple], max_fft: int = 1 << 20) -> list[dict]:
    """What the recording holds under every box (t0, t1, f_lo, f_hi, column Hz, row s) (tools/unlabelled_account.py lists the fields):
    snr_db, on_db, left_db, right_db, line_share, line_hz, rbw_hz, obw_hz, obw_fc_hz, mirror_db, around_on_db, band_db; at_start where the recording begins with the box. Boxes of
    one transform length are measured together on the recording's arrays; a box's numbers do not depend on the others."""
    out: list[dict] = [{} for _ in boxes]
    groups: dict[int, list[int]] = {}
    for i, (t0, t1, *_) in enumerate(boxes):
        n, s = int(round((t1 - t0) * iq.rate)), int(round(t0 * iq.rate))
        if n >= 256 and held(iq, s, n):
            groups.setdefault(bs.padded_nfft(n, MIN_FFT, max_fft), []).append(i)
    xp = arrays_of(iq)
    for nfft, ids in sorted(groups.items()):
        step = 1 if xp is np else max(1, BOX_SAMPLES // (3 * nfft))
        for k in range(0, len(ids), step):
            for i, m in zip(ids[k: k + step], _measure(iq, [boxes[i] for i in ids[k: k + step]], nfft, xp)):
                out[i] = m
    return out


def _measure(iq, boxes: list[tuple], nfft: int, xp) -> list[dict]:
    """measure_boxes of boxes with one transform length: their spectra and those just before and after them, then sums over ranges
    of bins, all on `xp`; one table comes back."""
    r, fc = iq.rate, iq.fc
    df = r / nfft

    def ix(f):
        return min(max(round((f - fc) / df + nfft / 2), 0), nfft)
    J = len(boxes)
    pieces, near, geo, first = [], [], [], []               # (start, length); box -> rows of its neighbours; bin ranges
    for t0, t1, *_ in boxes:
        pieces.append((int(round(t0 * r)), int(round((t1 - t0) * r))))
    for b, (_, _, f_lo, f_hi, bin_hz, row_s) in enumerate(boxes):
        s, n = pieces[b]
        gap, m = int(2 * row_s * r), int(np.clip(n, 256, nfft))
        near.append([])
        first.append(s <= gap)
        for a in (s - gap - m, s + n + gap):
            if held(iq, a, m):
                near[b].append(len(pieces))
                pieces.append((a, m))
        a, z, w = ix(f_lo), max(ix(f_hi), ix(f_lo) + 1), f_hi - f_lo
        around, side, c = max(5 * w, 10e6), max(w, 3 * bin_hz), max(1, int(bin_hz / df / 2))      # c: half a detector column
        lo = ix(f_lo - around)
        geo.append({"a": a, "z": z, "lo": lo, "c": c, "n": (ix(f_hi + around) - lo) // c, "left": (ix(f_lo - bin_hz - side), ix(f_lo - bin_hz)),
                    "right": (ix(f_hi + bin_hz), ix(f_hi + bin_hz + side)), "mirror": (ix(2 * fc - f_hi), max(ix(2 * fc - f_lo), ix(2 * fc - f_hi) + 1)),
                    "x": ix(f_lo - 10e6), "y": ix(f_hi + 10e6), "g": int(bin_hz / df)})
    P = bs.piece_spectra(iq, [p[0] for p in pieces], [p[1] for p in pieces], nfft, PSD_PLACES, xp)
    a, z = [g["a"] for g in geo], [g["z"] for g in geo]
    floor = xp.zeros(J)
    for c in sorted({g["c"] for g in geo}):                 # half columns in the surroundings: the percentile is one of means
        at = [b for b in range(J) if geo[b]["c"] == c]
        cnt = [geo[b]["n"] for b in at]
        floor[xp.asarray(at)] = bs.low_percentile(bs.block_means(P, at, [geo[b]["lo"] for b in at], cnt, c), cnt, 20)
    ex = bs.excess(P, list(range(J)), a, z, floor)
    # sums over ranges of bins: of each box's own row, then of its neighbours in time
    want: list[tuple] = []
    for b, g in enumerate(geo):
        want += [(b, g["a"], g["z"]), (b, *g["left"]), (b, *g["right"]), (b, *g["mirror"])]
        for q in (b, *near[b]):
            want += [(q, g["a"], g["z"]), (q, g["x"], max(g["x"], g["a"] - g["g"])), (q, min(g["y"], g["z"] + g["g"]), g["y"]), (q, 0, nfft)]
    sums = to_host(bs.range_sum(P, *zip(*want)))
    tot, top, line, x05, x95, floor = (v.tolist() for v in to_host(xp.stack([v.astype(xp.float64) for v in (*ex, floor)])))
    out, k = [], 0
    for b, ((s, n), (_, _, f_lo, f_hi, bin_hz, _), g) in enumerate(zip(pieces, boxes, geo)):
        w = f_hi - f_lo
        a, z = g["a"], g["z"]
        pin = float(sums[k]) / (z - a)
        m: dict = {"rbw_hz": round(r / min(n, nfft), 1), "snr_db": _db(pin, floor[b])}
        for q, name in ((1, "left"), (2, "right")):
            i, j = g[name]
            m[f"{name}_db"] = _db(float(sums[k + q]) / (j - i), pin) if j - i >= max(1, g["g"]) else ""
        if tot[b] > 0:
            x, y = int(x05[b]), int(x95[b])
            m["line_share"] = round(line[b] / tot[b], 3)
            m["line_hz"] = round(fc + (a + top[b] - nfft / 2) * df, 1)
            m["obw_hz"], m["obw_fc_hz"] = round((y - x + 1) * df, 1), round(fc + (a + 0.5 * (x + y) - nfft / 2) * df, 1)
        i, j = g["mirror"]
        m["mirror_db"] = _db(float(sums[k + 3]) / (j - i), pin)
        k += 4
        # own row and neighbours: (power in the band, in the 10 MHz on both sides without the box and a column beside it, of the whole look)
        width = max(g["x"], a - g["g"]) - g["x"] + g["y"] - min(g["y"], z + g["g"])
        rows = [(float(q[0]) / (z - a), float(q[1] + q[2]) / width if width > 0 else 0.0, float(q[3]) / nfft)
                for q in sums[k: k + 4 * (1 + len(near[b]))].reshape(-1, 4)]
        k += 4 * (1 + len(near[b]))
        if near[b]:
            m["on_db"] = _db(pin, min(q[0] for q in rows[1:]))
            if rows[0][1] > 0:
                m["around_on_db"] = _db(rows[0][1], min(q[1] for q in rows[1:]))
            m["band_db"] = _db(rows[0][2], min(q[2] for q in rows[1:]))
        if first[b]:
            m["at_start"] = True                                # nothing before it in the recording
        out.append(m)
    return out


# ------------------------------------------------------------------------------------------------ the labels
@dataclass
class Artefacts:
    """The artefacts of one look: the average, its lines (named where a rule names them) and the grids."""

    av: Average
    lines: list[Line]
    grids: Grids
    _held: dict = field(default_factory=dict, repr=False)       # (lo, hi) -> in_box: a line's boxes are drawn on the same few columns

    @classmethod
    def of(cls, iq, library: dict, radio: str, column_hz: float, profile: Profile | None = None, clock_hz: float = 0.0,
           serial: str = "") -> "Artefacts":
        return cls.of_average(Average(iq), library, radio, column_hz, profile, clock_hz, serial)

    @classmethod
    def of_average(cls, av: Average, library: dict, radio: str, column_hz: float, profile: Profile | None = None, clock_hz: float = 0.0,
                   serial: str = "") -> "Artefacts":
        g = Grids(library, radio, serial)
        return cls(av, name_lines(find_lines(av), av, g, column_hz, profile, clock_hz), g)

    def in_box(self, lo: float, hi: float) -> tuple[list[Line], list[tuple[float, float]], float]:
        """(the named lines in [lo, hi], strongest first; their bands; the share of the box's average power they hold)."""
        if (lo, hi) not in self._held:
            self._held[(lo, hi)] = self._in_box(lo, hi)
        return self._held[(lo, hi)]

    def _in_box(self, lo: float, hi: float) -> tuple[list[Line], list[tuple[float, float]], float]:
        ls = sorted((x for x in self.lines if x.kind and lo <= x.f <= hi), key=lambda x: -x.db)
        bands = [(x.f - h, x.f + h) for x in ls for h in [max(2 * self.av.df, x.width, 0.55 * x.spacing)]]
        for a, b, g in self.grids.bands(lo, hi):
            if self.av.share(lo, hi, [(a, b)]) >= 0.2:                    # the spread clock is really there
                bands.append((a, b))
                ls.append(Line(0.5 * (a + b), 0.0, b - a, "clock", f"{g['name']} x {round(0.5 * (a + b) / g['spacing_hz'])} (spread spectrum)"))
        return ls, bands, (self.av.share(lo, hi, bands) if bands else 0.0)


def is_centre(lo: float, hi: float, fc: float, column_hz: float) -> bool:
    """Is the box the tuned centre's: around it and narrow."""
    c = 0.5 * (lo + hi)
    return lo - 0.5 * column_hz <= fc <= hi + 0.5 * column_hz and hi - lo <= CENTRE_MAX_COLUMNS * column_hz and abs(c - fc) <= max(CENTRE_COLUMNS * column_hz, 0.25 * (hi - lo))


def sigma_of(on_db: float, bandwidth_hz: float, seconds: float) -> float:
    """The step in power `on_db` of a box in standard deviations of the noise's own (time x bandwidth independent values)."""
    return (10 ** (on_db / 10) - 1) * math.sqrt(max(bandwidth_hz * seconds, 1.0))


def explains(art: Artefacts, m: dict, lo: float, hi: float, column_hz: float, seconds: float = 0.0,
             labelled: bool = False, holds: bool = False) -> tuple[str, str] | None:
    """(kind, why) of the artefact that explains a box of this length measured as `m` (measure_box), or None (module docstring).
    `labelled`: the box carries stage 1's guess, which the leakage at the centre replaces only when the average has an unmodulated line
    there and the box peaks on it or holds no burst, or when the line holds the box's power (a narrowband emission tuned to the centre peaks
    there too, but is no line). Leakage is there all the time at one level, so the line must hold CENTRE_SHARE of the box, and the box
    may not step up by CENTRE_ON_DB (by CENTRE_LINE_ON_DB where the line holds it: a carrier keyed on the tuned frequency); a box that fills the recording has no time outside it and is not taken for steady. `holds`: verified events cross the box: only a line that holds the box's
    power during the box is it (they stay listed as its contents)."""
    if hi - lo > MAX_LINE_BOX_HZ or not m:
        return None
    on = float(m["on_db"]) if m.get("on_db") not in (None, "") else 0.0
    ls, bands, share = art.in_box(lo, hi)
    compared = m.get("on_db") not in (None, "")                         # there was a time outside the box to compare it with
    quiet = on <= STEADY_ON_DB or (seconds > 0 and sigma_of(on, hi - lo, seconds) < STEADY_SIGMA)
    keyed = on >= CENTRE_LINE_ON_DB and not m.get("at_start")            # a carrier that is switched on: no leakage
    if not holds and is_centre(lo, hi, art.av.fc, column_hz):
        here = m.get("line_hz") not in (None, "") and abs(float(m["line_hz"]) - art.av.fc) <= max(2 * float(m["rbw_hz"]), 3e3)
        line = any(x.kind == "centre" for x in ls)
        held = float(m.get("line_share") or 0.0)
        steady = max(held, share) >= CENTRE_SHARE and on < CENTRE_ON_DB
        if line and steady and (here or compared and quiet) or here and held >= LINE_SHARE and not keyed:
            return "centre", f"the box lies on the tuned frequency {art.av.fc / 1e6:.4f} MHz"
    if not holds and compared and quiet and m.get("mirror_db") not in (None, "") and art.av.skirt(lo, hi) and abs(float(m["mirror_db"])) <= max(
            1.5, 3 * 4.34 * math.sqrt(2.0 / max((hi - lo) * seconds, 1.0))):
        return "centre", (f"on the phase-noise skirt of the oscillator tuned to {art.av.fc / 1e6:.4f} MHz, "
                          f"as strong at the mirror frequency ({float(m['mirror_db']):+.1f} dB) during the box")
    if not ls or hi - lo > LINE_COLUMNS * column_hz * len(ls):
        return None
    if not holds and quiet and share >= LINE_SHARE:
        return ls[0].kind, f"{ls[0].name} at {ls[0].f / 1e6:.4f} MHz, always on, holds {share:.2f} of the box's average power" + source(ls[0].kind)
    own = float(m.get("line_share") or 0.0)
    if own >= LINE_SHARE and m.get("line_hz") not in (None, ""):
        f = float(m["line_hz"])
        x = next((x for x in ls if abs(x.f - f) <= 2 * float(m["rbw_hz"]) + x.width), None)
        if x is not None and not (keyed and x.kind == "centre"):
            return x.kind, f"{x.name} at {x.f / 1e6:.4f} MHz holds {own:.2f} of the box's power" + source(x.kind)
    return None


def is_noise(av: Average, m: dict, lo: float, hi: float, column_hz: float, seconds: float) -> bool:
    """Does a box measured as `m` hold nothing but the receiver's noise: its power does not step up against just before and after by more than
    chance gives, and nothing stands in its band in the average of the whole look either? A detector draws a few such boxes in every look, most beside
    the tuned frequency, and stage 1 reads them as the band's weak device: they are narrow, short and at no interval."""
    return m.get("on_db") not in (None, "") and sigma_of(float(m["on_db"]), hi - lo, seconds) < NOISE_SIGMA and av.step(lo, hi, column_hz) < NOISE_STEP_DB


NOISE = "nothing of its own in the box: no step in power when it begins, and in the average its band stands no higher than those beside it"
RECORD_OF = {"centre": "receiver_dc_spur", "own": "receiver_clock_line", "comb": "receiver_spur_comb", "clock": "clock_interference",
             "image": "receiver_image"}                       # the last one from pipeline.images


def source(kind: str) -> str:
    """What the evidence says of a line's source."""
    return "; " + UNKNOWN if kind in ("comb", "clock") else ""


def how_of(kind: str) -> str:
    return HOW_CLOCK if kind in ("comb", "clock") else HOW_ARTEFACT


def guessed(b) -> bool:
    """A box whose only label is stage 1's guess about its track: width, place and timing, which a line of the receiver has too (a comb
    tooth in the 850 MHz uplink reads as an uplink, the centre leakage as an ISM 900 device)."""
    from .boxes import HOW_ALWAYS_ON, HOW_TRACK
    return b.level == Level.CANDIDATE and b.how in (HOW_TRACK, HOW_ALWAYS_ON) and b.entry not in RECORD_OF.values()


def track_artefact(boxes: list) -> tuple[str, str, float] | None:
    """(label, record, share) of the receiver artefact that holds at least half of a track's boxes' time, None without one."""
    tot = sum(float(b.region.dur) for b in boxes)
    by: dict = {}
    for b in boxes:
        if b.how in (HOW_ARTEFACT, HOW_CLOCK):
            by[(b.label, b.entry)] = by.get((b.label, b.entry), 0.0) + float(b.region.dur)
    if not by or tot <= 0:
        return None
    (lab, rec), s = max(by.items(), key=lambda x: x[1])
    return (lab, rec, s / tot) if s >= 0.5 * tot else None


def burst_records(library: dict) -> set:
    """The records of emissions that come in bursts of NOISE_BURST_S or more: a guess at one is withdrawn from a box of noise."""
    return {e["id"] for e in library["entries"] if e.get("temporal") in ("bursty", "either") and e.get("kind") != "cross_track"
            and float((e.get("burst_s") or {}).get("min") or 0.0) >= NOISE_BURST_S}


def question(art: Artefacts, library: dict, bursts: set, lo: float, hi: float, column_hz: float, labelled: bool, entry: str, holds: bool) -> tuple[bool, bool] | None:
    """What the last rules ask about a box: (may a line of the receiver or of a clock explain it, does it lie where the radio folds), or None when no
    rule could name it and it need not be measured. `labelled`: it carries stage 1's guess, at record `entry`; `holds`: verified events cross it."""
    from .leftovers import exclusive_record
    line = hi - lo <= MAX_LINE_BOX_HZ and (bool(art.in_box(lo, hi)[0]) or is_centre(lo, hi, art.av.fc, column_hz) or art.av.skirt(lo, hi))
    # past the band the radio passes, what is there may have folded in: the band's licence says nothing
    folds = art.grids.usable > 0 and abs(0.5 * (lo + hi) - art.av.fc) > 0.5 * art.grids.usable
    if line or labelled and entry in bursts and not holds or not (labelled or holds or folds or exclusive_record(library, lo, hi) is None):
        return line, folds
    return None


def answer(art: Artefacts, m: dict, bursts: set, lo: float, hi: float, column_hz: float, seconds: float, labelled: bool, entry: str, holds: bool,
           line: bool, folds: bool) -> tuple[str, str, str]:
    """What the measurements `m` say of a box `question` asked about: ("line", record, evidence): this artefact; ("noise", "", evidence): stage 1's guess is
    withdrawn; ("band", "", ""): open, the band's licence may name it (pipeline.leftovers); ("", "", ""): it stays as it is."""
    ex = explains(art, m, lo, hi, column_hz, seconds, labelled, holds) if line else None
    if ex is not None:
        return "line", RECORD_OF[ex[0]], ex[1]
    if labelled and entry in bursts and not holds and is_noise(art.av, m, lo, hi, column_hz, seconds):
        return "noise", "", NOISE
    if labelled or holds or folds:                                     # the guess stands, or the contents are what is known
        return "", "", ""
    return "band", "", ""


def how_of_record(rec: str) -> str:
    return how_of(next(k for k, r in RECORD_OF.items() if r == rec))


def label_open(by_tid: dict, iq, library: dict, art: Artefacts | None = None, profile: str | None = None) -> tuple[int, int, Artefacts | None]:
    """The boxes every other rule left open (how = none), or that carry only stage 1's guess about their track: one that an artefact
    explains takes its record's label as a best guess; of the open ones left, one that is a burst in a band licensed to one service takes that service's (pipeline.leftovers).
    A guess at something that
    comes in bursts of NOISE_BURST_S or more is withdrawn from a box that holds nothing but noise (is_noise). Returns (artefact boxes, licensed-band boxes, the artefacts)."""
    from .confidence import CANDIDATE_CONF_CAP
    from .boxes import HOW_NONE
    from .leftovers import label_licensed
    todo = [(bx, i) for bx in by_tid.values() for i, b in enumerate(bx) if b.level == Level.DETECTED or guessed(b)]
    if not todo:
        return 0, 0, art
    labels = {e["id"]: e["label"] for e in library["entries"]}
    bursts = burst_records(library)
    art = art or receiver_of(iq, library, float(todo[0][0][todo[0][1]].region.bin_hz), profile)
    n = 0
    left, measured, look = [], {}, []

    def facts(b) -> tuple:
        return b.level > Level.DETECTED, b.entry, bool(b.contains)
    for bx, i in todo:
        r = bx[i].region
        q = question(art, library, bursts, float(r.f_lo), float(r.f_hi), float(r.bin_hz), *facts(bx[i]))
        if q is not None:
            look.append((bx, i, q))
    regions = [bx[i].region for bx, i, _ in look]
    ms = measure_boxes(iq, [(float(r.t0), float(r.t0 + r.dur), float(r.f_lo), float(r.f_hi), float(r.bin_hz), float(r.row_s)) for r in regions], BOX_FFT)
    for (bx, i, q), r, m in zip(look, regions, ms):
        b = bx[i]
        kind, rec, why = answer(art, m, bursts, float(r.f_lo), float(r.f_hi), float(r.bin_hz), float(r.dur), *facts(b), *q)
        if kind == "noise":
            bx[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_NONE, evidence=why)
        elif kind == "band":
            left.append((bx, i))
            measured[id(r)] = m
        elif kind == "line":
            bx[i] = replace(b, label="~" + labels.get(rec, rec), level=Level.CANDIDATE, entry=rec, how=how_of_record(rec), waveform="",
                            evidence=why, confidence=min(GUESS, CANDIDATE_CONF_CAP))
            n += 1
    return n, label_licensed(left, measured, iq, library), art
