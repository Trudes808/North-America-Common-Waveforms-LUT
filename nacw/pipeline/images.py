"""The receiver's image of an emission is not a second emitter (phase 17A).

A quadrature receiver whose two arms are not equal in gain and phase shows every signal twice: at its place f, and 25 to 60 dB weaker at the
mirrored place 2 fc - f about the tuned frequency fc, with its spectrum reversed. A strong packet's image is strong enough to decode: P25, DMR,
FLEX, Bluetooth BR/EDR, 802.11b and FM with RDS verify and confirm on it (phase 16F). The waveform is right, the frequency is not.

`find_images` asks the results of the stages, for every waveform alike, one question a find: what lies at the mirrored place at that instant?

  * The answer is read from the recording, not from the decoders: few events carry an identity, two channels of one trunked system carry the same one, and
    a third of the images on the recorded looks have no twin among the finds (the packet itself was not decoded). The spectrum X of the find's first
    instant holds X(-k) = a conj(X(k)) over the channel when one place is the image of the other. The share of the find's power that is the mirrored copy
    of what lies there, |sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2), is SAME or more for an image (0.86 to 0.99 on 23 images of one look; no
    other find of it had more than 0.27), and over the whole event WHOLE or more (an event is the burst, and a burst can begin with an image and
    go on with a packet of its own).
  * The image is at least MARGIN_DB weaker.

Two emitters at mirrored frequencies with content of their own keep their labels, whatever their powers and identities. Where the twin was found and the
waveform's search reports the sense of the spectrum (`stats["pol"]`: Bluetooth BR/EDR, P25), the evidence says whether it is reversed. A find whose
first instant is long (a narrow channel's) is asked FEW times a channel first, and every time only where one of these was an image.

A relative, the edge of the band: in a complex recording of rate r the frequencies fc - r/2 and fc + r/2 are one and the same, and what lies there is
found at both ends. The recording cannot say which end is right. One find is kept, at the lower end, its evidence names both; the other is a copy.

Places to ask about that are no finds (phase 18I). A search may decode a packet it does not count (Bluetooth LE data: an access address no link may have). Its
place is asked too (`VerifyResult.places`): what is an image there is one whatever the packet was. It is never counted, labelled or part of a bound
(`Copy.listed` False: no event is taken out for it).

Where only cut-outs of the band were delivered (ARGUS's frequency-mode snippets) the source answers `compare` itself, from the two cut-outs at the mirrored
places (integrations.argus.mirror: the same statistic); a place whose mirrored side was not delivered has no answer (`missing`).

What becomes of a copy: its events leave the pool, the emitters and the tracks that rest on them (`clean`, `settle_again`), so no box, track or
identity counts them; a box they fill gets the best guess `~receiver_image` (how = "receiver artefact"), its evidence says of what and by how many dB.
The spectra are made on the arrays of the recording's backend, all finds of one transform length together; four sums a find come back.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from ..core.backend import to_host
from ..core.dsp import box_spectra as bs
from ..core.types import Event, Level

MARGIN_DB = 20.0              # an image is this much weaker at least (N320: 36 to 37 dB, X410: none seen)
SAME, WHOLE = 0.5, 0.1        # of the power at a find's first instant, and over its whole event, that is the mirrored copy of what lies there
FIRST_BT, FIRST_S = 64.0, 20e-6    # the first instant: this many independent values of the channel, at least so long
LONG_S, FEW = 1e-3, 4         # a first instant longer than this is asked about FEW times a channel, spread over the finds there
TOL_WIDTH, TOL_HZ = 0.4, 0.4e6    # how far two finds may be from one place, or from mirrored ones: of the channel's width, and at most
MIN_OVERLAP = 0.5             # ... and how much of the shorter one's time they share
MIN_FFT, MAX_FFT, PLACES = 1024, 1 << 20, 4        # one transform holds a packet; an emission that goes on is asked at four places
BATCH_SAMPLES = 1 << 24
ENTRY = "receiver_image"      # the record of the label


@dataclass
class Find:
    """One event of one waveform, wherever it was listed."""

    waveform: str
    e: Event
    listed: bool = True             # False: a place a search asks about, no find of it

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
    twin: bool = True               # the original was found too, as the same waveform
    listed: bool = True             # a find is this copy (False: a packet no search counts pointed at it)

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
        what = f"the {self.waveform} emission" if self.twin else "what lies"
        return (f"the receiver's image of {what} at {self.of_hz / 1e6:.2f} MHz at the same instant, mirrored about the tuned "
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
    for w, *rs in results:                                 # ... and the places a search names without counting what it found there
        for r in rs:
            for e in getattr(r, "places", None) or []:
                k = (w, round(e.t0, 5), round(e.t1, 5), round(e.fc / 1e4))
                if k not in seen and e.t1 > e.t0 and e.f_hi > e.f_lo:
                    seen.add(k)
                    out.append(Find(w, e, False))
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
def compare(iq, places: list[tuple[float, float, float, float]], until: list | None = None, missing: set | None = None) -> list[tuple[float, float] | None]:
    """compare_band, or the answer of a source that holds cut-outs of the band (`mirrored`: integrations.argus.stream). For those: `until`, the end of each
    find, up to which a stretch may move to where both places were delivered; `missing` takes the indices of the places whose mirrored side was not."""
    f = getattr(iq, "mirrored", None)
    return compare_band(iq, places) if f is None else f(places, until, missing)


def compare_band(iq, places: list[tuple[float, float, float, float]]) -> list[tuple[float, float] | None]:
    """For (t0, t1, offset, width): (power at fc + offset over that at fc - offset in dB, the share of the power at either place that is the mirrored
    copy of the other). None where the recording does not hold the time or the band."""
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
            by_k: dict[int, list] = defaultdict(list)                       # finds of one width are summed together: bins a to a + K - 1, and their mirrors
            for r, (i, _, _) in enumerate(here):
                _, _, off, w = places[i]
                k = max(2, int(w / iq.rate * nfft))
                by_k[k].append((r, i, min(max(1, int(round(abs(off) / iq.rate * nfft - 0.5 * k))), nfft // 2 - k)))
            for k, v in by_k.items():
                at = xp.asarray(np.array([a for _, _, a in v]))[:, None] + xp.arange(k)[None, :]
                r = xp.asarray(np.array([x[0] for x in v]))[:, None]
                up, down = X[r, at], X[r, nfft - at]
                c = (up * down).sum(axis=1)
                sums = to_host(xp.stack([(up.real ** 2 + up.imag ** 2).sum(axis=1), (down.real ** 2 + down.imag ** 2).sum(axis=1), c.real, c.imag]))
                for n, (_, i, _) in enumerate(v):
                    got[i].append(sums[:, n])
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


def is_image(m: tuple[float, float] | None, share: float) -> bool:
    return m is not None and m[0] <= -MARGIN_DB and m[1] >= share


def find_images(iq, results, asked: dict | None = None) -> list[Copy]:
    """The copies among the finds of `results` [(waveform, VerifyResult | None, DemodResult | None)] in the recording `iq` (module docstring). `asked` takes
    what became of the question where cut-outs are read: {"answered": finds, "missing": finds whose mirrored side was not delivered}."""
    finds = finds_of(results)
    fc, rate = float(iq.fc), float(iq.rate)
    spots: dict[tuple, list[int]] = defaultdict(list)          # one place in time and frequency, whatever waveforms were found there
    for i, f in enumerate(finds):
        if abs(f.fc - fc) > 0.5 * f.width:
            spots[(round(f.e.t0, 5), round(f.fc / 1e4), round(f.width / 1e3))].append(i)
    first = {k: max(FIRST_BT / finds[v[0]].width, FIRST_S) for k, v in spots.items()}
    channel: dict[tuple, list[tuple]] = defaultdict(list)
    for k in sorted(spots):
        channel[(round(k[1] * 10.0 / max(k[2], 10)), k[2])].append(k)
    now, later = [], {}
    for c, ks in channel.items():
        some = ks if first[ks[0]] <= LONG_S or len(ks) <= FEW else [ks[int(n)] for n in np.linspace(0, len(ks) - 1, FEW)]
        now += some
        later[c] = [k for k in ks if k not in set(some)] if len(some) < len(ks) else []

    def ask(ks: list[tuple]) -> dict[tuple, tuple[float, float]]:
        def place(k, whole):
            f = finds[spots[k][0]]
            return f.e.t0, f.e.t1 if whole else min(f.e.t1, f.e.t0 + first[k]), f.fc - fc, f.width
        gone: set = set()
        ms = compare(iq, [place(k, False) for k in ks], [finds[spots[k][0]].e.t1 for k in ks], gone)
        if asked is not None:
            asked["answered"] = asked.get("answered", []) + [finds[spots[k][0]].e for k, m in zip(ks, ms) if m is not None]
            asked["missing"] = asked.get("missing", []) + [finds[spots[ks[i]][0]].e for i in sorted(gone)]
        got = {k: m for k, m in zip(ks, ms) if is_image(m, SAME)}
        whole = compare(iq, [place(k, True) for k in got])
        return {k: m for (k, m), w in zip(got.items(), whole) if is_image(w, WHOLE)}
    images = ask(now)
    hit = {(round(k[1] * 10.0 / max(k[2], 10)) + d, k[2]) for k in images for d in (-1, 0, 1)}
    images.update(ask([k for c in sorted(hit) for k in later.get(c, ())]))
    copies = {i: m for k, m in images.items() for i in spots[k]}
    twin = {}
    for i, j in _pairs(finds, lambda f: (2 * fc - f,), 1.0) if copies else []:
        twin.update({a: b for a, b in ((i, j), (j, i)) if a in copies and b not in copies and finds[b].listed})
    out = []
    for i, (db, share) in sorted(copies.items()):
        e, of = finds[i].e, finds[twin[i]].e if i in twin else None
        p, q = _sense(e), _sense(of) if of is not None else None
        out.append(Copy(finds[i].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, of.fc if of is not None else 2 * fc - e.fc, fc, "image", -db, share,
                        None if p is None or q is None else p != q, of is not None, finds[i].listed))
    # the edge of the band: of two finds of the same samples the lower one keeps the label
    for i, j in _pairs(finds, lambda f: (f - rate, f + rate), 1.0):
        hi, lo = (i, j) if finds[i].fc > finds[j].fc else (j, i)
        if hi in copies or lo in copies or not (finds[hi].listed and finds[lo].listed):
            continue
        copies[hi] = (0.0, 1.0)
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
        self._cleaned: tuple | None = None                  # (pool, results in it, the pool without the copies): asked for tracks, then for boxes

    def __bool__(self) -> bool:
        return bool(self.copies)

    def counts(self) -> dict:
        """{"image:<waveform>" or "edge:<waveform>": finds}, and how many of the images had a twin among the finds."""
        n = Counter(f"{c.kind}:{c.waveform}" for c in self.copies)
        return {**dict(sorted(n.items())), "with_twin": sum(c.kind == "image" and c.twin for c in self.copies)}

    def of(self, waveform: str, e: Event) -> Copy | None:
        """The copy this event is, None when it is none."""
        for c in self.copies[bisect_left(self.t0, e.t0 - self.longest - 1e-5): bisect_right(self.t0, e.t1)]:
            if (c.listed and c.waveform == waveform and abs(c.fc - e.fc) <= tolerance(min(c.f_hi - c.f_lo, e.f_hi - e.f_lo))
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
        if self._cleaned is not None and self._cleaned[0] is pool and self._cleaned[1] == len(pool.items):
            return self._cleaned[2]
        new = ResultPool(pool.looks)
        for it in pool.items:
            v, d = self.without(it.waveform, it.v, it.d)
            new.add(it.waveform, it.entry, v, d, it.role, it.looks)
        self._cleaned = (pool, len(pool.items), new)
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
            mine = [c for c in self.copies if c.listed and c.waveform == cl.waveform_id and c.f_hi > t.f_lo and c.f_lo < t.f_hi and sup.owns(c.event())]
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
        """The boxes a copy fills that nothing else labelled at verified or better: `~receiver_image`, a best guess (`guess` False: open); narrower packets
        in such a box stay listed as its contents, and a box that is one piece of a copy the detector split is the copy's too. A box over what was kept at the edge of the band says so. Returns how many boxes are a copy's."""
        from .artefacts import GUESS, how_of_record
        from .attribution import PAD_BINS, PAD_ROWS
        from .boxes import BAND_COVER_MIN, HOW_NONE, _piece_of, band_cover, box_support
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
                mine = [c for c in here if c.f_hi > r.f_lo - pf and c.f_lo < r.f_hi + pf and (sup.owns(c.event()) or _piece_of(c.event(), sup.boxes[0], sup.observed)
                                                                                               and min(c.t1, r.t0 + r.dur) - max(c.t0, r.t0) >= 0.5 * r.dur)]
                if not mine or band_cover([c.event() for c in mine], r.f_lo, r.f_hi, float(r.bin_hz)) < BAND_COVER_MIN:
                    continue
                c = max(mine, key=lambda c: (min(c.f_hi, r.f_hi) - max(c.f_lo, r.f_lo), c.t1 - c.t0))      # the one that fills most of it
                n += 1
                if guess:
                    bs_[i] = replace(b, label="~" + label, level=Level.CANDIDATE, confidence=min(GUESS, CANDIDATE_CONF_CAP), waveform="", entry=ENTRY,
                                     how=how_of_record(ENTRY), evidence=c.why())
                elif b.level > Level.DETECTED:
                    bs_[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_NONE, evidence=c.why())
        return n
