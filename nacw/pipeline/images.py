"""The receiver's image of an emission is not a second emitter (phase 17A).

A quadrature receiver whose two arms are not equal in gain and phase shows every signal twice: at its place f, and 25 to 60 dB weaker at the
mirrored place 2 fc - f about the tuned frequency fc, with its spectrum reversed. A strong packet's image is strong enough to decode: P25, DMR,
FLEX, Bluetooth BR/EDR, 802.11b and FM with RDS verify and confirm on it (phase 16F). The waveform is right, the frequency is not.

`find_images` works on the results of the stages, for every waveform alike:

  1. a find with a twin: two finds of one waveform that overlap in time, at frequencies that add up to twice the tuned one within the channel's
     tolerance (TOL_WIDTH of its width, at most TOL_HZ);
  2. the same content, asked of the recording and not of the decoders (few events carry an identity, and two channels of one trunked system carry the
     same one): the spectrum X of the time they share holds X(-k) = a conj(X(k)) over the channel when one is the image of the other. The share of
     the weaker one's power that is the mirrored copy of the stronger, |sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2), is SAME or more;
  3. the image is at least MARGIN_DB weaker.

Where an image was found, the other finds of that waveform at the same place are asked 2 and 3 as well, twin or not: an emission that goes on is
not found in both places every time. Two emitters at mirrored frequencies with content of their own keep their labels, whatever their powers.
Where the waveform's own search reports the sense of the spectrum (`stats["pol"]`: Bluetooth BR/EDR, P25), the evidence says whether it is reversed.

A relative, the edge of the band: in a complex recording of rate r the frequencies fc - r/2 and fc + r/2 are one and the same, and what lies there is
found at both ends. The recording cannot say which end is right. One find is kept, at the lower end, its evidence names both; the other is a copy.

What becomes of a copy: its events leave the pool, the emitters and the tracks that rest on them (`clean`, `settle_again`), so no box, track or
identity counts them; a box they fill gets the best guess `~receiver_image` (how = "receiver artefact"), its evidence says of what and by how many dB.
The spectra are made on the arrays of the recording's backend, all pairs of one transform length together; three sums a pair come back.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from ..core.backend import to_host
from ..core.dsp import box_spectra as bs
from ..core.types import Event, Level

MARGIN_DB = 20.0              # an image is this much weaker at least (N320: 36 to 37 dB, X410: none seen)
SAME = 0.5                    # half of the power at the weaker place is the mirrored copy of the stronger
TOL_WIDTH, TOL_HZ = 0.4, 0.4e6    # how far two finds may be from mirrored places: of the channel's width, and at most
MIN_OVERLAP = 0.5             # ... and how much of the shorter one's time they share
MIN_FFT, MAX_FFT, PLACES = 4096, 1 << 20, 4        # one transform holds a packet; an emission that goes on is asked at four places
BATCH_SAMPLES = 1 << 24
ENTRY = "receiver_image"      # the record of the label


@dataclass
class Find:
    """One event of one waveform, wherever it was listed."""

    waveform: str
    e: Event

    @property
    def fc(self) -> float:
        return self.e.fc

    @property
    def width(self) -> float:
        return self.e.f_hi - self.e.f_lo


@dataclass
class Copy:
    """A find that is a copy of another one: the receiver's image of it ("image") or the same samples at the other end of the band ("edge")."""

    waveform: str
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    window: bool
    of_hz: float                    # where the emission is
    about_hz: float                 # the tuned frequency
    kind: str = "image"
    db: float = 0.0                 # weaker than the original by
    share: float = 1.0              # of its power that is the copy
    reversed: bool | None = None    # the sense of its spectrum against the original's, where the waveform reports it

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    def event(self) -> Event:
        return Event(self.t0, self.t1, self.f_lo, self.f_hi, window=self.window)

    def why(self) -> str:
        if self.kind == "edge":
            return (f"the edge of the band: the same samples as the {self.waveform} emission at {self.of_hz / 1e6:.2f} MHz, which carries the label; the "
                    "recording cannot say which of the two frequencies is right")
        sense = "" if self.reversed is None else ", its spectrum reversed" if self.reversed else ", its spectrum not reversed"
        return (f"the receiver's image of the {self.waveform} emission at {self.of_hz / 1e6:.2f} MHz at the same instant, mirrored about the tuned "
                f"{self.about_hz / 1e6:.4f} MHz, {self.db:.1f} dB weaker{sense}")


def tolerance(width: float) -> float:
    return min(TOL_WIDTH * width, TOL_HZ)


# ------------------------------------------------------------------------------------------------ pairs of finds
def finds_of(results) -> list[Find]:
    """Every event of (waveform, verifier's result, demodulator's result), each place in time and frequency once per waveform."""
    seen, out = set(), []
    for w, *rs in results:
        for r in rs:
            for e in (r.events or []) if r is not None else []:
                k = (w, round(e.t0, 5), round(e.t1, 5), round(e.fc / 1e4))
                if k not in seen and e.t1 > e.t0 and e.f_hi > e.f_lo:
                    seen.add(k)
                    out.append(Find(w, e))
    return out


def _pairs(finds: list[Find], partner, least: float) -> list[tuple[int, int]]:
    """(i, j), once each, of finds of one waveform that overlap in time where j lies at `partner(fc of i)` and at least `least` widths from i."""
    out = set()
    by: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(finds):
        by[f.waveform].append(i)
    for ids in by.values():
        cell = TOL_HZ
        grid: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for i in ids:
            grid[round(finds[i].fc / cell)].append((finds[i].e.t0, i))
        longest = {k: max(finds[i].e.t1 - t for t, i in v) for k, v in grid.items()}
        for v in grid.values():
            v.sort()
        for i in ids:
            a = finds[i]
            for f in partner(a.fc):
                for k in range(round(f / cell) - 1, round(f / cell) + 2):
                    v = grid.get(k)
                    if not v:
                        continue
                    for t, j in v[bisect_left(v, (a.e.t0 - longest[k], -1)): bisect_right(v, (a.e.t1, len(finds)))]:
                        b = finds[j]
                        w = min(a.width, b.width)
                        if (i != j and abs(b.fc - f) <= tolerance(w) and abs(a.fc - b.fc) >= least * w
                                and min(a.e.t1, b.e.t1) - max(a.e.t0, b.e.t0) >= MIN_OVERLAP * min(a.e.t1 - a.e.t0, b.e.t1 - b.e.t0)):
                            out.add((min(i, j), max(i, j)))
    return sorted(out)


# ------------------------------------------------------------------------------------------------ what the recording says
def compare(iq, places: list[tuple[float, float, float, float]]) -> list[tuple[float, float] | None]:
    """For (t0, t1, offset, width): (power at fc + offset over that at fc - offset in dB, the share of the weaker one's power that is the mirrored
    copy of the stronger). None where the recording does not hold the time or the band."""
    from .artefacts import arrays_of, held
    xp = arrays_of(iq)
    out: list = [None] * len(places)
    groups: dict[int, list] = defaultdict(list)
    for i, (t0, t1, off, w) in enumerate(places):
        s, n = int(math.ceil(t0 * iq.rate)), int((t1 - t0) * iq.rate)
        if n >= 64 and held(iq, s, n) and abs(off) + 0.5 * w <= 0.5 * iq.rate and abs(off) > 0.5 * w:
            nfft = bs.padded_nfft(n, MIN_FFT, MAX_FFT)
            starts, m = bs.places(s, n, nfft, PLACES)
            groups[nfft] += [(i, a, m) for a in starts]
    got: dict[int, list] = defaultdict(list)
    for nfft, rows in sorted(groups.items()):
        step = 1 if xp is np else max(1, BATCH_SAMPLES // nfft)
        for q in range(0, len(rows), step):
            here = rows[q: q + step]
            X = bs.transform(bs._windowed(iq.read_rows([r[1] for r in here], [r[2] for r in here], nfft, xp), [r[2] for r in here], xp), xp)
            sums = []
            for r, (i, _, _) in enumerate(here):
                _, _, off, w = places[i]
                a = max(1, int(math.ceil((abs(off) - 0.5 * w) / iq.rate * nfft)))
                b = min(nfft // 2 - 1, max(a + 1, int((abs(off) + 0.5 * w) / iq.rate * nfft)))
                up, down = X[r, a: b + 1], X[r, nfft - b: nfft - a + 1][::-1]             # bin k and bin -k
                c = (up * down).sum()
                sums.append(xp.stack([(up.real ** 2 + up.imag ** 2).sum(), (down.real ** 2 + down.imag ** 2).sum(), c.real, c.imag]))
            for (i, _, _), s in zip(here, to_host(xp.stack(sums))):
                got[i].append(s)
    for i, v in got.items():
        up, down = (float(sum(x[k] for x in v)) for k in (0, 1))
        c = sum(math.hypot(float(x[2]), float(x[3])) for x in v)            # each place by itself: the image's phase may drift
        if up > 0 and down > 0:
            db = 10 * math.log10(up / down)
            out[i] = (db if places[i][2] > 0 else -db, min(1.0, c * c / (up * down)))
    return out


def _sense(e: Event) -> int | None:
    p = (e.stats or {}).get("pol")
    return int(p) if p is not None else None


def find_images(iq, results) -> list[Copy]:
    """The copies among the finds of `results` [(waveform, VerifyResult | None, DemodResult | None)] in the recording `iq` (module docstring)."""
    finds = finds_of(results)
    fc, rate = float(iq.fc), float(iq.rate)
    out: list[Copy] = []
    copies: set[int] = set()

    def ask(pairs: list[tuple[int, int | None]]) -> list[tuple[int, int | None, float, float]]:
        """(the weaker, the stronger, dB, share) of the pairs that are one emission; the stronger None when no find lies there."""
        places = []
        for i, j in pairs:
            a, b = finds[i].e, finds[j].e if j is not None else finds[i].e
            off = 0.5 * (a.fc - b.fc) if j is not None else a.fc - fc
            places.append((max(a.t0, b.t0), min(a.t1, b.t1), off, min(finds[i].width, b.f_hi - b.f_lo)))
        got = []
        for (i, j), m in zip(pairs, compare(iq, places)):
            if m is None or m[1] < SAME or abs(m[0]) < MARGIN_DB or j is None and m[0] > 0:
                continue
            got.append((i, j, -m[0], m[1]) if m[0] < 0 else (j, i, m[0], m[1]))
        return got

    def add(i: int, j: int | None, db: float, share: float) -> None:
        if i in copies:
            return
        copies.add(i)
        e, of = finds[i].e, finds[j].e if j is not None else None
        p, q = _sense(e), _sense(of) if of is not None else None
        out.append(Copy(finds[i].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, of.fc if of is not None else 2 * fc - e.fc, fc, "image", db, share,
                        None if p is None or q is None else p != q))
    for x in ask(_pairs(finds, lambda f: (2 * fc - f,), 1.0)):
        add(*x)
    if out:                                                     # the other finds at the places of the images
        at = [(c.waveform, c.fc, tolerance(c.f_hi - c.f_lo)) for c in out]
        more = [i for i, f in enumerate(finds) if i not in copies and any(w == f.waveform and abs(f.fc - x) <= tol for w, x, tol in at)]
        for x in ask([(i, None) for i in more]):
            add(*x)
    # the edge of the band: of two finds of the same samples the lower one keeps the label
    for i, j in _pairs(finds, lambda f: (f - rate, f + rate), 1.0):
        hi, lo = (i, j) if finds[i].fc > finds[j].fc else (j, i)
        if hi in copies or lo in copies:
            continue
        copies.add(hi)
        e = finds[hi].e
        out.append(Copy(finds[hi].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, finds[lo].fc, fc, "edge"))
    return out


# ------------------------------------------------------------------------------------------------ what becomes of them
class Copies:
    """The copies of one recording, asked by time and frequency (a packet is listed by several results, some of them in a window's own time)."""

    def __init__(self, copies: list[Copy]):
        self.copies = sorted(copies, key=lambda c: c.t0)
        self.t0 = [c.t0 for c in self.copies]
        self.longest = max((c.t1 - c.t0 for c in copies), default=0.0)

    def __bool__(self) -> bool:
        return bool(self.copies)

    def of(self, waveform: str, e: Event) -> Copy | None:
        """The copy this event is, None when it is none."""
        for c in self.copies[bisect_left(self.t0, e.t0 - self.longest - 1e-5): bisect_right(self.t0, e.t1)]:
            if (c.waveform == waveform and abs(c.fc - e.fc) <= tolerance(min(c.f_hi - c.f_lo, e.f_hi - e.f_lo))
                    and min(c.t1, e.t1) - max(c.t0, e.t0) >= MIN_OVERLAP * min(c.t1 - c.t0, e.t1 - e.t0)):
                return c
        return None

    def without(self, waveform: str, v, d):
        """(v, d) without the events that are copies, their bound and integrity bits counted again; the same objects when none is one."""
        from .attribution import restrict_demod, restrict_verify
        out = []
        for r, restrict in ((v, restrict_verify), (d, restrict_demod)):
            keep = [e for e in r.events if self.of(waveform, e) is None] if r is not None and r.events else None
            if keep is not None and len(keep) < len(r.events):
                n = restrict(r, keep, "without the receiver's copies")
                r = replace(n, evidence=r.evidence) if keep else n
            out.append(r)
        return tuple(out)

    def clean(self, pool):
        """The pool without the copies (the pool itself when it holds none)."""
        from .boxes import ResultPool
        if pool is None or not self.copies:
            return pool
        new = ResultPool(pool.looks)
        for it in pool.items:
            v, d = self.without(it.waveform, it.v, it.d)
            new.add(it.waveform, it.entry, v, d, it.role, it.looks)
        return new

    def is_copy(self, em) -> bool:
        """Does an emitter (pipeline.emitters.Emitter) rest on copies alone?"""
        es = [e for r in (em.v, em.d) if r is not None for e in r.events or []]
        return bool(es) and all(self.of(em.waveform, e) is not None for e in es)

    def settle_again(self, tracks: list, rows: list[dict], pool, observed) -> int:
        """A track whose label rests on copies: what its own evidence without them (`pool`, cleaned) reaches is its level; below verified it is open
        again. Returns how many rows changed."""
        from .attribution import Support, attribute
        from .cascade import back_to_signal
        from .confidence import ladder
        from .windows import pay
        n = 0
        for t, r in zip(tracks, rows):
            cl = r.get("_class")
            if cl is None or cl.level < Level.VERIFIED or not t.regions:
                continue
            sup = Support.of(t, observed)
            mine = [c for c in self.copies if c.waveform == cl.waveform_id and c.f_hi > t.f_lo and c.f_lo < t.f_hi and sup.owns(c.event())]
            if not mine:
                continue
            best = (Level.DETECTED, 0.0, 0.0, "")
            for it in pool.items:
                if it.waveform == cl.waveform_id:
                    a = attribute(sup, it.v, it.d)
                    v, d = pay(a.v, a.d, it.looks)
                    lv, conf, _ = ladder(0.0, v, d)
                    best = max(best, (lv, conf, float(d.integrity_bits) if d is not None and d.ok else 0.0, v.evidence if v is not None else ""), key=lambda x: x[:3])
            if best[0] >= cl.level:
                continue
            n += 1
            if best[0] < Level.VERIFIED:
                back_to_signal(r, f"its {cl.waveform_id} finds are copies the receiver made: {mine[0].why()}")
                continue
            cl.level, cl.confidence, cl.integrity_bits = best[:3]
            cl.verified_by = f"{cl.waveform_id}: {best[3]}"
            r.update(level=cl.level.name.lower(), confidence=round(cl.confidence, 3), integrity_bits=round(cl.integrity_bits, 1), verified_by=cl.verified_by[:300],
                     estimate="~" + cl.label if cl.level < Level.CONFIRMED else cl.label)
        return n

    def label(self, by_tid: dict, observed, library: dict, guess: bool = True) -> int:
        """The boxes a copy fills that nothing else labelled at verified or better: `~receiver_image`, a best guess (`guess` False: open). A box over what
        was kept at the edge of the band says so. Returns how many boxes are a copy's."""
        from .artefacts import GUESS, how_of_record
        from .attribution import PAD_BINS, PAD_ROWS
        from .boxes import BAND_COVER_MIN, HOW_NONE, band_cover, box_support
        from .confidence import CANDIDATE_CONF_CAP
        if not self.copies:
            return 0
        label = next(e["label"] for e in library["entries"] if e["id"] == ENTRY)
        n = 0
        for bs_ in by_tid.values():
            for i, b in enumerate(bs_):
                r = b.region
                pt, pf = PAD_ROWS * float(r.row_s), PAD_BINS * float(r.bin_hz)
                here = [c for c in self.copies[bisect_left(self.t0, r.t0 - pt - self.longest): bisect_right(self.t0, r.t0 + r.dur + pt)] if c.t1 > r.t0 - pt]
                if not here:
                    continue
                if b.level >= Level.VERIFIED:
                    c = next((c for c in here if c.kind == "edge" and c.waveform == b.waveform and r.f_lo - pf <= c.of_hz <= r.f_hi + pf), None)
                    if c is not None:
                        bs_[i] = replace(b, evidence=f"{b.evidence}; at the edge of the band: {c.of_hz / 1e6:.2f} and {c.fc / 1e6:.2f} MHz are one frequency here")
                    continue
                sup = box_support(r, observed)
                mine = [c for c in here if c.f_hi > r.f_lo - pf and c.f_lo < r.f_hi + pf and sup.owns(c.event())]
                if not mine or b.contains or band_cover([c.event() for c in mine], r.f_lo, r.f_hi, float(r.bin_hz)) < BAND_COVER_MIN:
                    continue
                c = max(mine, key=lambda c: c.t1 - c.t0)
                n += 1
                if guess:
                    bs_[i] = replace(b, label="~" + label, level=Level.CANDIDATE, confidence=min(GUESS, CANDIDATE_CONF_CAP), waveform="", entry=ENTRY,
                                     how=how_of_record(ENTRY), evidence=c.why())
                elif b.level > Level.DETECTED:
                    bs_[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_NONE, evidence=c.why())
        return n
