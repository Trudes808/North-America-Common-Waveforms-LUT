"""The profile of one receiver: the steady lines it shows with nothing on its port, and how each moves when it is retuned (phase 12G).

Only what a radio shows with nothing connected is its own; a steady line heard with the antenna on may come from any clock near it
(pipeline.artefacts keeps the two apart), and another user's radio has other lines. A profile is made for one radio, named by its serial number, from recordings taken with nothing connected
(tools/receiver_profile.py build), kept outside the library, and read by file mode (`nacw classify --receiver-profile`, or found by the serial in
the recording's metadata). A receiver's line moves in one of three ways, and `build` tells them apart by looking at several tunings:

    fixed      the same absolute frequency whatever the tuning: a clock's harmonic that enters before the mixer.
               `lines` lists those seen from two tunings or more; `clocks` the spacings whose multiples many of them are (`fit_clocks`);
    product    f = LO + k LO + n R, wrapped into the band: a harmonic of the local oscillator against the converter's clock R (200 MHz in both
               radios of this bench), folded at the converter. `products` lists the k seen; they predict the line at a tuning never looked at;
    offset     a fixed distance from the local oscillator (`offsets`); at 0 the leakage itself (`leakage`), which on some radios lies a few kHz
               from the frequency asked for, as the oscillator is only tuned in steps.

A spread-spectrum clock is a band (`spread`), and what a named line carries symmetrically on both sides is its sidebands. A line seen once
where another look covers the same frequency and does not show it is in no list. A profile says "not an emission" and nothing more:
file mode uses it for best guesses (pipeline.artefacts).
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FORMAT = 1
MAX_K = 12                        # harmonics of the oscillator looked for, either side
USABLE = 0.49                     # of the rate: a line nearer the band's edge is not expected to be seen
FIXED_PPM = 1.0                   # a fixed line is found again within this (or 1.5 bins)
SEEN_MIN, SEEN_SHARE = 2, 0.5     # a fixed line is seen from two tunings or more, and from half of those that cover it
OFFSET_MIN = 3                    # an offset from three: every look covers it, so its place is compared with every line there is
CLOCK_SPACING = (5e6, 260e6)
CLOCK_MIN_LINES, CLOCK_BITS = 4, 10.0
SIDEBAND_HZ, SIDEBAND_DB = 0.5e6, 10.0       # sidebands lie this close to a line at least this much stronger, in pairs
ENV = "NACW_RECEIVER_PROFILES"               # a folder of <serial>.json (empty: none are looked up)


# ------------------------------------------------------------------------------------------------ one look's lines
def serial_of(meta: dict) -> str:
    """The radio's serial number in a SigMF global object ("" without one)."""
    g = meta.get("global", meta)
    m = re.search(r"serial[ :=]+(\w+)", str(g.get("core:hw", "")))
    return str(g.get("argus:radio_serial") or (m.group(1) if m else ""))


def converter_clock(meta: dict, rate: float, radio: str) -> float:
    """The clock the radio's converter ran at: the metadata's master clock, else the family's one that the rate divides, else the rate."""
    from ..integrations.usrp_rates import RADIOS
    g = meta.get("global", meta)
    if g.get("argus:master_clock_rate_hz"):
        return float(g["argus:master_clock_rate_hz"])
    m = re.search(r"master_clock_rate[ =]+([\d.]+(?:e\d+)?)", str(g.get("core:hw", "")))
    if m:
        return float(m.group(1))
    return next((m for m in (RADIOS.get(radio, {}).get("mcrs") or []) if abs(m / rate - round(m / rate)) < 1e-6), float(rate))


@dataclass
class Seen:
    """The lines of one look: `lines` are artefacts.Line; `lo` the oscillator (the leakage's frequency where it is off the tuned one)."""

    fc: float
    rate: float
    clock: float
    df: float
    lines: list
    lo: float = 0.0
    name: str = ""

    def __post_init__(self):
        self.lo = self.lo or oscillator(self.lines, self.fc, self.df)

    def covers(self, f: float) -> bool:
        return abs(f - self.fc) <= USABLE * self.rate

    def tol(self, f: float) -> float:
        return max(1.5 * self.df, FIXED_PPM * 1e-6 * f)


LEAKAGE_HZ = 8e3


def oscillator(lines: list, fc: float, df: float) -> float:
    """Where the local oscillator is: the strongest line within LEAKAGE_HZ of the tuned frequency when it is more than a bin away from it."""
    near = [x for x in lines if x.narrow and abs(x.f - fc) <= LEAKAGE_HZ]
    f = max(near, key=lambda x: x.db).f if near else fc
    return f if abs(f - fc) > df else fc


def product(f: float, lo: float, clock: float, tol: float, ks=None) -> int | None:
    """The smallest |k| (of `ks`, default 1 to MAX_K either side) for which f = lo + k lo + n clock within `tol`, None without one. k = -1, a multiple
    of the clock itself, does not move and is a fixed line."""
    for k in sorted(ks if ks is not None else range(-MAX_K, MAX_K + 1), key=abs):
        if k not in (0, -1):
            e = (f - lo - k * lo + 0.5 * clock) % clock - 0.5 * clock
            if abs(e) <= tol:
                return k
    return None


def sidebands(lines: list, named: set) -> dict[int, int]:
    """{index of a line: index of the named line it is a sideband of}: both of a pair at equal distances from a line at least
    SIDEBAND_DB stronger."""
    out: dict[int, int] = {}
    f = np.array([x.f for x in lines])
    for i in sorted(named, key=lambda i: -lines[i].db):
        near = [j for j in np.flatnonzero(np.abs(f - f[i]) <= SIDEBAND_HZ) if j != i and lines[j].db <= lines[i].db - SIDEBAND_DB]
        for j in near:
            if any(abs(f[j] + f[k] - 2 * f[i]) <= 2 * max(lines[j].width, lines[k].width) and k != j for k in near):
                out.setdefault(int(j), int(i))
    return out


# ------------------------------------------------------------------------------------------------ the profile
@dataclass
class Profile:
    serial: str
    radio: str
    lines: list[dict] = field(default_factory=list)          # f_hz, db (strongest), seen, covered
    clocks: list[dict] = field(default_factory=list)         # spacing_hz, lines
    products: list[dict] = field(default_factory=list)       # k, db, seen
    offsets: list[dict] = field(default_factory=list)        # d_hz, db, seen, covered
    spread: list[dict] = field(default_factory=list)         # lo_hz, hi_hz, spacing_hz, seen
    leakage: dict = field(default_factory=dict)              # seen, db, max_offset_hz
    looks: list[dict] = field(default_factory=list)          # fc_hz, rate, clock_hz, lines, unexplained
    built: str = ""
    format: int = FORMAT

    def name(self, f: float, df: float) -> str:
        """The fixed line, clock or spread clock a line at f (resolved to df) is, "" for none."""
        tol = max(1.5 * df, FIXED_PPM * 1e-6 * f)
        x = min(self.lines, key=lambda x: abs(x["f_hz"] - f), default=None)
        if x is not None and abs(x["f_hz"] - f) <= tol:
            return f"line of this receiver, seen in {x['seen']} of {x['covered']} looks with nothing on the port"
        for c in self.clocks:
            k = round(f / c["spacing_hz"])
            if k >= 1 and abs(f - k * c["spacing_hz"]) <= tol:
                return f"{c['spacing_hz'] / 1e6:.4f} MHz clock of this receiver x {k}"
        if any(s["lo_hz"] - s["spacing_hz"] <= f <= s["hi_hz"] + s["spacing_hz"] for s in self.spread):
            return "spread-spectrum clock of this receiver"
        return ""

    def moving(self, f: float, df: float, lo: float, clock: float) -> str:
        """The line at f as one that moves with the tuning (oscillator at lo, converter clock), "" when it is none."""
        k = product(f, lo, clock, 1.5 * df + 100.0, [p["k"] for p in self.products])
        if k is not None:
            return f"mixing product of this receiver: {k + 1} x the oscillator against its {clock / 1e6:g} MHz clock"
        d = next((o["d_hz"] for o in self.offsets if abs(f - lo - o["d_hz"]) <= 1.5 * df + 100.0 + self.leakage.get("max_offset_hz", 0.0)), None)
        return f"line of this receiver {d / 1e6:+.4f} MHz from its oscillator" if d is not None else ""

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path) -> "Profile":
        d = json.loads(Path(path).expanduser().read_text())
        if d.get("format") != FORMAT:
            raise ValueError(f"{path}: receiver profile of format {d.get('format')!r}, this version reads {FORMAT}")
        return cls(**d)


def profile_dir() -> Path | None:
    """The folder of the profiles: $NACW_RECEIVER_PROFILES (empty: none), else ~/.config/nacw/receivers."""
    d = os.environ.get(ENV)
    return (Path(d).expanduser() if d else None) if d is not None else Path("~/.config/nacw/receivers").expanduser()


def find_profile(serial: str, given: str | None = None) -> Profile | None:
    """The profile file mode uses for a recording: the file `given` ("none": no profile; a folder: looked up there), else
    <profile_dir()>/<serial>.json when the recording names its radio and the file is there. A file given that is another radio's is an error."""
    if given == "none":
        return None
    p = Path(given).expanduser() if given else profile_dir()
    if p is None:
        return None
    if given and not p.is_dir():
        prof = Profile.load(p)
        if serial and prof.serial and prof.serial != serial:
            raise ValueError(f"{p} is the profile of radio {prof.serial}; the recording was made with {serial}")
        return prof
    p = p / f"{serial}.json"
    return Profile.load(p) if re.fullmatch(r"\w+", serial or "") and p.is_file() else None


# ------------------------------------------------------------------------------------------------ made from looks with nothing on the port
CLOCK_MAX_LINES = 800           # lines the search for clocks looks at, the strongest first: its work grows with their square, and no recorded look has more than 423


def fit_clocks(freqs, tol_ppm: float = 0.5, min_tol: float = 400.0, strength=None) -> list[dict]:
    """The clocks whose harmonics these lines are: [{spacing_hz, lines, tol_hz}]. A spacing within CLOCK_SPACING has CLOCK_MIN_LINES lines or more on
    its multiples, CLOCK_BITS bits beyond chance: each line on a multiple is worth log2 of spacing over tolerance, less the choice of the
    lines among all and of the spacing. The one worth most comes first, then again on what is left. The least spacing, 5 MHz, is
    wider than any raster of channels that lie on its own multiples (stations on 100 or 200 kHz are as near to one as chance has it).
    Of more than CLOCK_MAX_LINES lines only the strongest count (`strength`: dB of each; without it the first): a source that repeats every
    millisecond shows thousands, and the search then took many minutes."""
    f = np.asarray(freqs, dtype=float)
    if len(f) > CLOCK_MAX_LINES:
        f = f[np.argsort(-np.asarray(strength, dtype=float), kind="stable")[:CLOCK_MAX_LINES]] if strength is not None else f[:CLOCK_MAX_LINES]
    f = np.sort(f)
    out = []
    alive = None                                                           # the spacings that still had enough lines the last time: taking lines away gives none more
    while len(f) >= CLOCK_MIN_LINES:
        tol = np.maximum(min_tol, tol_ppm * 1e-6 * f)
        N = len(f)
        choose = np.array([math.lgamma(N + 1) - math.lgamma(n + 1) - math.lgamma(N - n + 1) for n in range(N + 1)]) / math.log(2)
        cand = np.unique(np.concatenate([x / np.arange(max(1, math.ceil(x / CLOCK_SPACING[1])), int(x / CLOCK_SPACING[0]) + 1) for x in f]))
        cand = cand[(cand >= CLOCK_SPACING[0]) & (cand <= CLOCK_SPACING[1])]
        bits = math.log2(max(len(cand), 1))                                # the choice of the spacing, whether it has to be counted again or not
        if alive is not None:
            cand = cand[np.isin(cand, alive, assume_unique=True)]
        best, enough = None, [cand[:0]]
        for i in range(0, len(cand), 128):
            s = cand[i: i + 128, None]
            n = (np.abs(f - np.round(f / s) * s) <= tol).sum(axis=1)
            score = (n - 1) * np.log2(s[:, 0] / (2 * tol.mean())) - choose[n] - bits       # one line sets the spacing
            score[n < CLOCK_MIN_LINES] = -np.inf
            enough.append(cand[i: i + 128][n >= CLOCK_MIN_LINES])
            j = int(score.argmax())
            if score[j] >= CLOCK_BITS and (best is None or score[j] > best[0]):
                best = (float(score[j]), float(s[j, 0]))
        if best is None:
            break
        alive, s = np.concatenate(enough), best[1]
        for _ in range(3):
            k = np.round(f / s)
            on = np.abs(f - k * s) <= tol
            s = float((f[on] * k[on]).sum() / (k[on] ** 2).sum())
        out.append({"spacing_hz": round(s, 3), "lines": int(on.sum()), "tol_hz": round(float(tol.max()), 1)})
        if not on.any():
            break
        f = f[~on]
    return out


def look_lines(iq, meta: dict, radio: str, name: str = "") -> Seen:
    """The steady lines of one recording."""
    from .artefacts import Average, find_lines
    av = Average(iq)
    return Seen(iq.fc, iq.rate, converter_clock(meta, iq.rate, radio), av.df, find_lines(av), name=name)


def build(looks: list[Seen], serial: str, radio: str) -> Profile:
    """The profile that looks at several tunings show (module docstring)."""
    from .artefacts import fit_spread_clocks
    p = Profile(serial, radio)
    own = [[x for x in s.lines if x.narrow] for s in looks]
    kind: list[dict[int, str]] = [{} for _ in looks]                       # line index -> what it was explained as
    leaks = [(max((x.db for x in ls if abs(x.f - s.fc) <= LEAKAGE_HZ), default=None), abs(s.lo - s.fc)) for s, ls in zip(looks, own)]
    if any(d is not None for d, _ in leaks):
        p.leakage = {"seen": sum(d is not None for d, _ in leaks), "db": round(max(d for d, _ in leaks if d is not None), 1),
                     "max_offset_hz": round(max(o for d, o in leaks if d is not None), 1)}
    wander = p.leakage.get("max_offset_hz", 0.0)                           # where no leakage shows, the oscillator may be this far off
    for q, (s, ls) in enumerate(zip(looks, own)):
        kind[q].update({i: "leakage" for i, x in enumerate(ls) if abs(x.f - s.fc) <= LEAKAGE_HZ})

    def again(place) -> list[list[tuple[int, int]]]:
        """Clusters of unexplained lines at one place(look, line) in looks of different tunings."""
        todo = sorted((place(looks[q], x), q, i) for q, ls in enumerate(own) for i, x in enumerate(ls) if i not in kind[q])
        groups, cur = [], []
        for v, q, i in todo:
            tol = looks[q].tol(own[q][i].f) if place is fixed else 1.5 * looks[q].df + wander
            if cur and (v - cur[-1][0] > tol or v - cur[0][0] > 3 * tol):
                groups.append(cur)
                cur = []
            cur.append((v, q, i))
        return groups + ([cur] if cur else [])

    def fixed(s, x) -> float:
        return x.f

    def offset(s, x) -> float:
        return x.f - s.lo

    def keep(groups, what, covers, least=SEEN_MIN, share=SEEN_SHARE) -> list[dict]:
        out = []
        for g in groups:
            tunings = {round(looks[q].fc / 1e5) for _, q, _ in g}
            v = float(np.median([a for a, _, _ in g]))
            cov = len({round(s.fc / 1e5) for s in looks if covers(s, v)} | tunings)
            if len(tunings) >= least and len(tunings) >= share * cov:
                for _, q, i in g:
                    kind[q][i] = what
                out.append({"v": round(v, 1), "db": round(max(own[q][i].db for _, q, i in g), 1), "seen": len(tunings), "covered": cov})
        return out
    p.lines = [{"f_hz": x.pop("v"), **x} for x in keep(again(fixed), "fixed", lambda s, f: s.covers(f))]
    ks: dict[int, list] = {}
    for q, (s, ls) in enumerate(zip(looks, own)):
        for i, x in enumerate(ls):
            k = product(x.f, s.lo, s.clock, 1.5 * s.df) if i not in kind[q] else None
            if k is not None:
                ks.setdefault(k, []).append((q, i))
    ks = {k: v for k, v in ks.items() if len({q for q, _ in v}) >= SEEN_MIN}         # once may be chance: tunings and lines both like round numbers
    for v in ks.values():
        for q, i in v:
            kind[q][i] = "product"
    p.products = [{"k": k, "db": round(max(own[q][i].db for q, i in v), 1), "seen": len({q for q, _ in v})} for k, v in sorted(ks.items())]
    p.offsets = [{"d_hz": x.pop("v"), **x} for x in keep(again(offset), "offset", lambda s, d: abs(d) <= USABLE * s.rate, OFFSET_MIN, 0.0)]
    p.clocks = fit_clocks([x["f_hz"] for x in p.lines], strength=[x["db"] for x in p.lines])
    for q, ls in enumerate(own):
        kind[q].update({i: "sideband" for i in sidebands(ls, set(kind[q])) if i not in kind[q]})
    bands: list[dict] = []
    for q, (s, ls) in enumerate(zip(looks, own)):
        for lo, hi, sp, on in fit_spread_clocks([x for i, x in enumerate(ls) if i not in kind[q]], s.df):
            b = next((b for b in bands if lo <= b["hi_hz"] and hi >= b["lo_hz"]), None)
            if b is None:
                bands.append(b := {"lo_hz": lo, "hi_hz": hi, "spacing_hz": round(sp, 1), "seen": 0})
            b.update(lo_hz=round(min(lo, b["lo_hz"]), 1), hi_hz=round(max(hi, b["hi_hz"]), 1), seen=b["seen"] + 1)
            on = {id(x) for x in on}
            kind[q].update({i: "spread" for i, x in enumerate(ls) if id(x) in on})
    p.spread = bands
    for q, (s, ls) in enumerate(zip(looks, own)):
        p.looks.append({"fc_hz": s.fc, "rate": s.rate, "clock_hz": s.clock, "lines": len(ls), **Counter(kind[q].values()), "unexplained": len(ls) - len(kind[q])})
    return p
