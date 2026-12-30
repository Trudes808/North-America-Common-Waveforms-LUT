"""Tight boxes (phase 21T): where an emission was found inside a detector box that is clearly wider than it, the output box takes the emission's own extents.

A detector box is a mask's outline: it ends on the detector's cells, joins what lies closer than the mask resolves and takes in skirts. What stage 2 and 3 found in it is placed much
better, and every waveform says how well (core.extent: a declaration beside its signature). This step runs after every box has its label, changes none of them, and makes the set of
boxes that goes out:

  * emissions (`Emissions`, `held`): the packets, transmissions and always-on emitters of the recording, once each, with the level and the label their own evidence gives them
    (boxes._judge on the events of that one emission, with the penalty of the whole search);
  * a box is *clearly too wide* for an emission that lies in it when on an axis the emission states it reaches more than one detector cell beyond it on a side, and by more than SHARE of
    the emission's own extent in all (`wide_for`);
  * a box that is too wide for everything found in it, at least one emission of which has the level asked for, is replaced by one child per emission. A child has the emission's extents on the
    axes it states and the box's on the others; its label and level are the emission's. An emission reached from two boxes is one child;
  * what is left of the box stays as open `signal` (`remains`): strips beside the children, cut in frequency first and then in time inside a child's band, if at most MAX_PIECES of them hold energy
    above the floor and they are no more than MOSTLY of the box, each from its first to its last row that does; else the whole box, marked as the parent of its children. A strip at the floor goes, and is counted;
  * every other box stays as it is. In particular a box one of its emissions fits, a box whose name comes from something that is not placed in it, and a box nothing was found in: an inherited
    label and a best guess tighten nothing.

Once a box is replaced, everything verified in it gets a child, not only what has the level asked for: else a verified packet beside a confirmed one would vanish from the output."""
from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import registry
from ..core.backend import to_host
from ..core.library import shown_as
from ..core.extent import BURST, DECODED, FRAMES, NOT_STATED, STRETCH
from ..core.tracks import Region
from ..core.types import Level
from .boxes import HOW_LINKED, HOW_OWN, BoxLabel, Identities, ResultPool, _judge, _merge_contents

SHARE_HZ = 0.5                # a box is clearly too wide when it is wider than an emission by more than this share of the emission's own width ...
SHARE_S = 0.25                # ... or longer by more than this share of its own duration (and by more than one detector cell on a side)
LIES_IN = 0.5                 # an emission lies in a box that holds this much of it, on both axes
SAME = 0.5                    # two waveforms' finds that overlap by this much of their union are one emission
MAX_PIECES = 6                # more strips than this with energy in them: the whole box stays instead
MOSTLY = 0.5                  # strips with energy that are more of the box than this: it is mostly something else, which a cut at a passing packet would spoil; it stays whole
ABOVE = 2.0                   # power over the floor (3 dB) that counts as energy in a strip, in one of its columns or in one of its rows
SKIRT = 0.01                  # of a child's power density (20 dB down) is what transmit masks allow beside it while it is on: its skirt, not something else (IEEE 802.11-2020 17.3.9.3,
                              # Bluetooth Core vol 6 part A 3.2.2)
SKIRT_NEAR = 5.0              # ... and so many times that within half its width of its edges, where every spectrum still falls
LN_FALSE = 16.0               # ... and more than noise averaged as often reaches in e^-16 of the pieces asked about
LEVELS = {"confirmed": Level.CONFIRMED, "verified": Level.VERIFIED}
HOW_SLICE = "slice of an emitter"      # a child drawn on an always-on emitter
CHILD, REMAINDER, PARENT, BOX = "tightened", "remainder", "parent", "box"


# ------------------------------------------------------------------------------------------------ the rule
@dataclass
class Found:
    """One emission: where it was found (`at`: what a box is compared with to say whether it lies in it) and what its waveform states of its extent (`own`, None where nothing)."""

    waveform: str
    at: tuple                      # (t0, t1, f_lo, f_hi)
    own: tuple                     # (t0, t1, f_lo, f_hi), None where not stated or, in time, where it is on as long as it is looked at
    whole: bool                    # a burst: it is drawn with all of its extent; else what is left of it in the box
    level: Level = Level.DETECTED
    label: object = None           # file mode: its BoxLabel; live: its SnippetLabel fields
    part: object = None            # what it was made from
    forms: dict = field(default_factory=dict)      # waveform -> (at, own), where several waveforms were found at one place and none has been chosen yet

    @property
    def placed(self) -> bool:
        """Does its waveform state anything of its extent? What does not (an LTE carrier whose MIB was not read) gets no box of its own."""
        return self.own[0] is not None or self.own[2] is not None

    def drawn(self, t0: float, t1: float, f_lo: float, f_hi: float) -> tuple:
        """The box of this emission as found in the box given: its own extents where it states them, that box's where it does not."""
        a, b, lo, hi = self.own
        if a is None or not self.whole:
            a, b = (t0, t1) if a is None else (max(a, t0), min(b, t1))
        return a, b, f_lo if lo is None else lo, f_hi if hi is None else hi


EPS_S = 1e-8                  # boxes of one frame and the next touch


def area(box: tuple) -> float:
    return (box[1] - box[0]) * (box[3] - box[2])


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def lies_in(e: Found, box: tuple, cell: tuple, pieces_of: str = "") -> bool:
    """Does the box (t0, t1, f_lo, f_hi) hold LIES_IN of the emission on both axes? One detector row of time is enough of one that is on for long, and of a packet of the waveform `pieces_of`,
    which the detector cut into the pieces this box is named for."""
    t0, t1, lo, hi = e.at
    row, col = cell
    if overlap(lo, hi, box[2] - col, box[3] + col) < LIES_IN * (hi - lo) or overlap(lo, hi, box[2], box[3]) <= 0:
        return False
    if e.whole and e.waveform != pieces_of:
        return overlap(t0, t1, box[0] - row, box[1] + row) >= LIES_IN * (t1 - t0) and overlap(t0, t1, box[0], box[1]) > 0
    return overlap(t0, t1, box[0], box[1]) >= min(row, LIES_IN * (t1 - t0))


def wide_for(e: Found, box: tuple, cell: tuple) -> tuple[bool, bool]:
    """(too long, too wide): is the box clearly larger than the emission in time and in frequency? False on an axis that is not stated; of an emission that states nothing the band it is
    taken to have is asked, so that a box about that one alone is never cut."""
    out = []
    for k, share, c in ((0, SHARE_S, cell[0]), (2, SHARE_HZ, cell[1])):
        a, b = e.own[k: k + 2] if e.placed or k == 0 else e.at[k: k + 2]
        if a is None:
            out.append(False)
            continue
        before, after = max(a - box[k], 0.0), max(box[k + 1] - b, 0.0)
        out.append(max(before, after) > c * (1 + 1e-6) and before + after > share * (b - a))
    return out[0], out[1]


def replaced_by(found: list, box: tuple, cell: tuple, ask: Level) -> list:
    """The emissions a box is replaced by: everything placed in it, when one of them has the level asked for and the box fits none of what was found ([]: it stays)."""
    if not any(e.placed and e.level >= ask for e in found) or not all(any(wide_for(e, box, cell)) for e in found):
        return []
    return [e for e in found if e.placed]


# ------------------------------------------------------------------------------------------------ the emissions of a recording
def _near(a, b) -> bool:
    return abs((a[2] + a[3]) - (b[2] + b[3])) <= min(a[3] - a[2], b[3] - b[2])      # centres within half a width


def _runs_of(xs: list, frames: bool, join_s: float) -> list[list]:
    """The events [(t0, t1, f_lo, f_hi, ..., the event last)] of one waveform as emissions [t0, t1, f_lo, f_hi, its events]: the events of one burst, or the frames of one transmission (gaps up to
    join_s), on one carrier. A burst whose decode places it (Event.emission) is where that says; an event that only knows the energy burst around it belongs to every such one in it."""
    exact = [] if frames else [x for x in xs if x[-1].emission is not None]
    if exact and len(exact) < len(xs):
        out, rest = sorted(_runs_of(exact, False, 0.0), key=lambda g: g[0]), []
        starts, longest = [g[0] for g in out], max(g[1] - g[0] for g in out)
        for x in (x for x in xs if x[-1].emission is None):
            of = [g for g in out[bisect.bisect_left(starts, x[0] - longest): bisect.bisect_right(starts, x[1])] if _near(x, g) and overlap(x[0], x[1], g[0], g[1]) >= SAME * (g[1] - g[0])]
            for g in of:
                g[4].append(x)
            rest += [] if of else [x]
        return out + _runs_of(rest, False, 0.0)
    out, open_ = [], []
    for x in sorted(xs, key=lambda x: (x[0], x[2])):
        open_ = [g for g in open_ if g[1] >= x[0] - join_s]
        for g in open_:
            if _near(x, g) and (frames or overlap(x[0], x[1], g[0], g[1]) >= SAME * min(x[1] - x[0], g[1] - g[0])):
                g[0], g[1] = min(g[0], x[0]), max(g[1], x[1])
                g[4].append(x)
                break
        else:
            g = [*x[:4], [x]]
            out.append(g)
            open_.append(g)
    return out


class Emissions:
    """The packets and transmissions the pooled results place in the recording, each once; their labels are made when asked for."""

    def __init__(self, pool: ResultPool, emitters: list | None = None, sp=None):
        self.pool, self.ids = pool, Identities(pool)
        by: dict = {}
        for i, it in enumerate(pool.items):
            ex = getattr(registry.verifier(it.waveform), "extent", None)
            if ex is None or ex.time == STRETCH or ex.time == ex.band == NOT_STATED:
                continue
            for which, r in (("v", it.v), ("d", it.d)):
                for e in (r.events or []) if r is not None else []:
                    if not e.window and e.t1 > e.t0:
                        a, b, lo, hi = ex.of(e)
                        by.setdefault(it.waveform, []).append((e.t0 if a is None else a, e.t1 if b is None else b, e.f_lo if lo is None else lo, e.f_hi if hi is None else hi,
                                                               lo is None, i, which, a is None, e))
        units = []
        for w, xs in by.items():
            ex = registry.verifier(w).extent
            for t0, t1, _, _, evs in _runs_of(xs, ex.time != BURST, ex.join_s if ex.time == FRAMES else 0.0):
                lo, hi = float(np.median([x[2] for x in evs])), float(np.median([x[3] for x in evs]))
                timed, placed = not all(x[7] for x in evs), not any(x[4] for x in evs)
                at, own = (t0, t1, lo, hi), (*((t0, t1) if timed else (None, None)), *((lo, hi) if placed else (None, None)))
                units.append(Found(w, at, own, ex.time == BURST, part=list(evs), forms={w: (at, own)}))
        self.units = self._one_each(units)
        self.units.sort(key=lambda u: u.at[0])
        self._t0 = [u.at[0] for u in self.units]
        self._longest = max((u.at[1] - u.at[0] for u in self.units), default=0.0)
        self.held = held(emitters or [])
        self.sp = sp

    @staticmethod
    def _one_each(units: list) -> list:
        """Bursts two waveforms found at the same place (a legacy preamble and the format behind it, an advertiser and the beacon it sends) are one emission: which waveform's it is the box rule
        says of all their events together (Found.part)."""
        out, open_ = [], []
        for u in sorted(units, key=lambda u: (u.at[0], u.at[2])):
            open_ = [x for x in open_ if x.at[1] > u.at[0]]
            for x in open_:
                a, b = x.at, u.at
                if x.whole and u.whole and u.waveform not in x.forms and all(
                        overlap(a[k], a[k + 1], b[k], b[k + 1]) >= SAME * (max(a[k + 1], b[k + 1]) - min(a[k], b[k])) for k in (0, 2)):
                    x.part += u.part
                    x.forms.update(u.forms)
                    break
            else:
                out.append(u)
                open_.append(u)
        return out

    def _settle(self, u: Found) -> Found:
        """The label and level of an emission: the box rule on its events alone."""
        if u.label is not None:
            return u
        own: dict = {}
        for x in u.part:
            own.setdefault(x[5], {"v": [], "d": []})[x[6]].append(x[-1])
        es = [x[-1] for x in u.part]                         # (the rule asks how much of the box the events cover: of theirs, all of it)
        b = _judge(BoxLabel(place(u.at[0], u.at[1], min(e.f_lo for e in es), max(e.f_hi for e in es)), -1, 0), own, set(), self.pool, self.ids, None, 0.0)
        if len(u.forms) > 1:                                # several waveforms at one place: the one the rule names
            u.waveform = b.waveform if b.waveform in u.forms else u.waveform
            u.at, u.own = u.forms[u.waveform]
        u.level, u.label = b.level, b
        return u

    def near(self, box: tuple, cell: tuple, pieces_of: str = "") -> list:
        """The packets and transmissions that lie in a box, at any level, settled."""
        i = bisect.bisect_left(self._t0, box[0] - cell[0] - self._longest)
        j = bisect.bisect_right(self._t0, box[1] + cell[0])
        got = [self._settle(u) for u in self.units[i:j] if u.at[1] >= box[0] - cell[0] and any(lies_in(replace(u, at=at), box, cell, pieces_of) for at, _ in u.forms.values())]
        return [u for u in got if lies_in(u, box, cell, pieces_of)]

    def in_box(self, box: tuple, cell: tuple, pieces_of: str = "") -> list:
        """The emissions at verified or above that lie in a box; of a main waveform and the parts of its emission at one place (a station and its HD Radio) the main one."""
        out = [u for u in self.near(box, cell, pieces_of) if u.level >= Level.VERIFIED]
        for u in self.held:
            x = replace(u, at=(box[0], box[1], *u.at[2:]))
            if lies_in(x, box, cell) and self._shows(u, box):
                out.append(u)
        return out

    def _shows(self, u: Found, box: tuple) -> bool:
        from .emitters import makes
        return makes(self.sp, u.part, max(box[2], u.at[2]), min(box[3], u.at[3]))


def place(t0: float, t1: float, f_lo: float, f_hi: float, like=None) -> Region:
    """A region of the output set; `like`: the detector region it lies in."""
    if like is None:
        return Region("", f_lo, f_hi, t0, t1 - t0, -1, 0.0, 0.0, 0.0, 0.0, 0.0)
    return replace(like, f_lo=f_lo, f_hi=f_hi, t0=t0, dur=t1 - t0, meta_path=None, ann_index=None, frame=int(t0 / like.frame_s) if like.frame_s else like.frame)


def held(emitters: list) -> list:
    """The always-on emitters of the recording: their band is stated, their time is the box's. Those of one record at one centre are parts of one emission (the station; its HD Radio), and one inside the
    band of another of its record (an NB-IoT anchor between a carrier's resource blocks) goes with that one."""
    from .emitters import _resource_blocks
    out = []
    for e in sorted((e for e in emitters if e.always and e.level >= Level.VERIFIED), key=lambda e: -(e.f_hi - e.f_lo)):
        ex = getattr(registry.verifier(e.waveform), "extent", None)
        if ex is None or ex.band == NOT_STATED:
            continue
        lo, hi = (e.fc - 0.5 * ex.band_hz, e.fc + 0.5 * ex.band_hz) if ex.band_hz else (e.f_lo, e.f_hi)
        said = ex.band != DECODED or bool(_resource_blocks(e))      # (a carrier whose width no MIB gave: the spectrum's guess at it is no extent)
        main, parts = e.entry.get("waveforms") or [], set(e.entry.get("coexist") or [])
        host = next((o for o in out if o.part.entry.get("id") == e.entry.get("id") and o.waveform != e.waveform and overlap(lo, hi, *o.at[2:]) >= 0.9 * (hi - lo)
                     and (abs(o.part.fc - e.fc) < 50e3 or o.waveform in parts or e.waveform in parts or e.waveform not in main)), None)
        if host is not None:
            ranked = [w for w in main if w in (host.waveform, e.waveform)]
            if ranked and ranked[0] == e.waveform:         # the station's own waveform speaks for the sidebands beside it
                e, was = host.part, e
                host.waveform, host.level, host.label, host.part = was.waveform, was.level, _of_emitter(was, host.label.also), was
            host.label.also.append((e.waveform, e.level))
            continue
        if any(o.waveform == e.waveform and abs(o.part.fc - e.fc) < 50e3 for o in out):
            continue
        out.append(Found(e.waveform, (-math.inf, math.inf, lo, hi), (None, None, *((lo, hi) if said else (None, None))), False, e.level, _of_emitter(e, []), e))
    return sorted(out, key=lambda u: u.at[2])


def _of_emitter(e, also: list) -> BoxLabel:
    lab = shown_as(e.entry, e.waveform, e.variant)
    sure = e.level == Level.CONFIRMED
    d = e.d if sure else None
    return BoxLabel(None, -1, 0, lab if sure else "~" + lab, e.level, float(e.confidence), e.waveform, e.entry.get("id", ""), HOW_SLICE, log10_pfa=e.log10_pfa,
                    bits=float(e.bits) if sure else 0.0, also=also, payload=getattr(d.payload, "value", str(d.payload)) if d is not None else "not_attempted",
                    encryption=d.encryption or "" if d is not None else "", evidence=f"the {e.waveform} carrier at {e.fc / 1e6:.4f} MHz, {e.level.name.lower()}")


# ------------------------------------------------------------------------------------------------ energy
class CellPower:
    """The recording's power on the detector's own cells: a row is one of its transforms, a column rate / bin_hz-th of the band. Transforms run on the arrays of the recording's
    backend, a frame at a time; what is asked of a frame is answered from sums on the host."""

    FRAMES_FOR_FLOOR = 48

    def __init__(self, iq, region):
        from .artefacts import arrays_of
        self.iq, self.xp = iq, arrays_of(iq)
        self.n = max(8, int(round(region.row_s * iq.rate)))
        cols = max(1, int(round(iq.rate / region.bin_hz)))
        self.per = max(1, self.n // cols)                    # transform bins of a column
        self.cols = self.n // self.per
        self.col_hz, self.row_s, self.lo = iq.rate / self.cols, self.n / iq.rate, iq.fc - 0.5 * iq.rate
        self.rows = 512
        self.floor = None
        self.win = self.xp.asarray(np.hanning(self.n).astype(np.float32))

    def grid(self, k: int) -> np.ndarray:
        """(rows, cols) mean power of block k of `rows` rows (the detector's frame k)."""
        xp, n = self.xp, self.n
        R = max(1, min(self.rows, (1 << 24) // n))
        out = []
        for a in range(0, self.rows, R):
            s = (k * self.rows + a) * n
            m = min(R, max(0, self.iq.n_total - s) // n, self.rows - a)
            if m <= 0:
                break
            x = self.iq.read_rows([s], [m * n], m * n, xp).reshape(m, n) * self.win
            if xp is np:
                from scipy import fft
                X = fft.fft(x, axis=1)
            else:
                from cupyx.scipy import fft
                X = fft.fft(x, axis=1)
            p = xp.fft.fftshift(X.real ** 2 + X.imag ** 2, axes=1)[:, : self.cols * self.per]
            out.append(p.reshape(m, self.cols, self.per).mean(axis=2))
        return to_host(xp.concatenate(out)).astype(np.float64) if out else np.zeros((0, self.cols))

    def learn_floor(self, frames: list) -> None:
        """The noise floor of every column: the quietest tenth of the frames, and of the 1/16 of the band around it (a carrier that is always on is no floor)."""
        ks = [frames[i] for i in sorted({int(x) for x in np.linspace(0, len(frames) - 1, min(len(frames), self.FRAMES_FOR_FLOOR))})]
        means = [g.mean(axis=0) for g in map(self.grid, ks) if len(g)]
        if not means:
            self.floor = np.full(self.cols, math.inf)
            return
        q = np.percentile(np.array(means), 10, axis=0)
        w = max(8, self.cols // 32)
        pad = np.pad(q, w, mode="edge")
        self.floor = np.percentile(np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1), 10, axis=1)


_X = np.concatenate([1.0 + np.geomspace(1e-3, 1.0, 200), np.geomspace(2.02, 60.0, 200)])
_G = _X - 1.0 - np.log(_X)             # P(mean of k exponentials > x) <= exp(-k (x - 1 - ln x))


def _limit(k: float, tries: int) -> float:
    """Power over the floor that noise averaged over k independent bins does not reach in any of `tries` places."""
    return max(ABOVE, float(np.interp((LN_FALSE + math.log(max(tries, 1))) / max(k, 1.0), _G, _X)))


def energy_in(cum: np.ndarray, floor: np.ndarray, per: int, r0: int, r1: int, c0: int, c1: int, kids: list = ()) -> tuple[bool, float, tuple | None]:
    """(does this piece hold energy, its mean power over the floor, the rows from the first to the last that hold some by themselves or None): as a whole, in one of its columns or in one of its rows. cum: sums over rows of the block's cells, one row more; `kids`: the
    children in the block (_children_in), whose skirts are not counted. Two neighbouring bins of a Hann-weighted transform count as one."""
    s = (cum[r1, c0:c1] - cum[r0, c0:c1]) / floor[c0:c1]
    nr, nc = r1 - r0, c1 - c0
    mean = float(s.sum()) / (nr * nc)
    rows = (np.diff(cum[r0: r1 + 1, c0:c1], axis=0) / floor[c0:c1]).mean(axis=1)
    for a, z, lo, hi, density in kids:
        a, z = max(a, r0), min(z, r1)
        if z > a:
            c, near = np.arange(c0, c1) + 0.5, 0.5 * (hi - lo) + 1.0
            skirt = SKIRT * density / floor[c0:c1] * np.where((c > lo - near) & (c < hi + near), SKIRT_NEAR, 1.0)
            s = s - (z - a) * skirt
            rows[a - r0: z - r0] -= skirt.mean()
    col, row = max(1.0, 0.5 * per), max(1.0, 0.5 * per * nc)
    on = np.flatnonzero(rows > _limit(row, nr))
    span = (r0 + int(on[0]), r0 + int(on[-1]) + 1) if len(on) else None
    return bool(span is not None or s.sum() / (nr * nc) > _limit(nr * row, 1) or (s / nr).max() > _limit(nr * col, nc)), mean, span


# ------------------------------------------------------------------------------------------------ what is left
def remains(box: tuple, children: list[tuple]) -> list[tuple]:
    """The box less its children as rectangles: the bands no child reaches over all of the box's time, then in every other band the time between the children. All are
    (t0, t1, f_lo, f_hi); bands beside each other with the same gaps are one."""
    t0, t1, lo, hi = box
    cs = [(max(a, t0), min(b, t1), max(x, lo), min(y, hi)) for a, b, x, y in children]
    cs = [c for c in cs if c[1] > c[0] and c[3] > c[2]]
    edges = sorted({lo, hi, *(c[2] for c in cs), *(c[3] for c in cs)})
    out: list[list] = []
    for a, b in zip(edges, edges[1:]):
        busy, gaps, at = sorted((c[0], c[1]) for c in cs if c[2] < b and c[3] > a), [], t0
        for x, y in busy:
            if x > at:
                gaps.append((at, x))
            at = max(at, y)
        if at < t1:
            gaps.append((at, t1))
        if out and out[-1][2] == gaps and out[-1][1] == a:
            out[-1][1] = b
        else:
            out.append([a, b, gaps])
    return [(x, y, a, b) for a, b, gaps in out for x, y in gaps]


@dataclass
class Piece:
    """One box of the output set."""

    kind: str                      # BOX, CHILD, REMAINDER or PARENT
    label: BoxLabel                # its region is this piece's
    of: list = field(default_factory=list)            # the BoxLabels of the detected boxes it comes from
    axes: tuple = ()               # of a child: what its own extent is stated on ("time", "band")
    found: object = None           # of a child: its emission
    children: list = field(default_factory=list)      # of a parent: the numbers of its children
    db: float | None = None        # of a remainder: its mean power over the floor
    n: int = 0                     # number in the table

    def row(self, capture: str) -> dict:
        """A row of lut_tight.csv."""
        ex = getattr(registry.verifier(self.label.waveform), "extent", None) if self.kind == CHILD else None
        r = self.label.row(capture, "", "")
        out = {"capture": capture, "part": f"T{self.n}", "kind": self.kind, **{k: r[k] for k in ("t0_s", "t1_s", "f_lo_hz", "f_hi_hz", "label", "level", "confidence", "waveform", "entry", "how",
                                                                                                "own_events", "also", "contains", "label_type", "basis", "log10_pfa", "integrity_bits")}}
        rs = [b.region for b in self.of] or [self.label.region]
        out.update(axes=";".join(self.axes), time_from=ex.time if ex and "time" in self.axes else "", band_from=ex.band if ex and "band" in self.axes else "",
                   boxes=";".join(f"{b.track}/{b.box}" for b in self.of or [self.label]), detected_t0_s=round(min(r.t0 for r in rs), 7), detected_t1_s=round(max(r.t0 + r.dur for r in rs), 7),
                   detected_f_lo_hz=round(min(r.f_lo for r in rs), 1), detected_f_hi_hz=round(max(r.f_hi for r in rs), 1), children=";".join(f"T{k}" for k in self.children),
                   over_floor_db="" if self.db is None else self.db)
        return out


@dataclass
class TightSet:
    pieces: list
    stats: dict
    strips_db: dict = field(default_factory=dict)          # "kept", "dropped": the mean power over the floor of the strips beside children, dB


def tighten(boxes: list[BoxLabel], em: Emissions, iq=None, ask: Level = Level.CONFIRMED) -> TightSet:
    """The output set of a recording's labelled boxes (module docstring), in time order. `iq`: the recording (core.capture.CaptureIQ), None: the energy of what is left is not known,
    and a replaced box stays as the parent of its children."""
    from .images import ENTRY as IMAGE
    st: Counter = Counter()
    split: list = []                                       # (BoxLabel, box, cell, [Found])
    others: dict = {}                                      # id of such a box -> what was found in it and cannot be drawn
    out: list = []
    for b in boxes:
        r = b.region
        box, cell = (r.t0, r.t0 + r.dur, r.f_lo, r.f_hi), (float(r.row_s), float(r.bin_hz))
        pieces_of = b.waveform if b.n_split and b.how in (HOW_OWN, HOW_LINKED) else ""
        found = [] if b.entry == IMAGE else em.in_box(box, cell, pieces_of)
        if b.level >= Level.VERIFIED and b.waveform and b.how in (HOW_OWN, HOW_LINKED):
            found = _joint(b, found, em, box, cell, pieces_of)
        placed = b.level < Level.VERIFIED or not b.waveform or any(b.waveform in _names(e) for e in found if e.placed)
        new = replaced_by(found, box, cell, ask) if placed else []
        if new:
            split.append((b, box, cell, new))
            others[id(b)] = [e for e in found if not e.placed]
        else:
            out.append(Piece(BOX, b))
            if any(e.level >= ask for e in found):
                st["fits" if placed else "named_by_something_not_placed"] += 1
    kids, of = _children(split)
    out += kids
    st.update(boxes=len(boxes), replaced=len(split), divided=sum(len(x[3]) > 1 for x in split), children=len(kids))
    db = {"kept": [], "dropped": []}
    out += _rest(split, of, others, kids, iq, st, db)
    out.sort(key=lambda p: (p.label.region.t0, p.label.region.f_lo, p.kind != PARENT, p.label.region.f_hi))
    for k, p in enumerate(out):
        p.n = k
    for p in out:
        if p.kind == PARENT:
            p.children = [c.n for c in out if c.kind == CHILD and any(o is p.of[0] for o in c.of)]
    return TightSet(out, dict(st), db)


def _names(e: Found) -> set:
    return {e.waveform} | {w for w, _ in (e.label.also if e.label is not None else [])}


def _joint(b: BoxLabel, found: list, em: Emissions, box: tuple, cell: tuple, pieces_of: str) -> list:
    """Packets that reach the box's level only together (three frames of 16 check bits each) are one emission of the output, from the first to the last: dividing them would leave none of them at
    that level."""
    mine = [e for e in found if b.waveform in _names(e)]
    if any(e.level >= b.level for e in mine):
        return found
    us = [u for u in em.near(box, cell, pieces_of) if u.waveform == b.waveform]
    if len(us) < 2:
        return found
    at = (min(u.at[0] for u in us), max(u.at[1] for u in us), min(u.at[2] for u in us), max(u.at[3] for u in us))
    own = tuple(None if any(u.own[k] is None for u in us) else at[k] for k in range(4))
    whole = Found(b.waveform, at, own, all(u.whole for u in us), b.level, replace(b, evidence=f"{len(us)} emissions judged together: {b.evidence}"), us)
    return [e for e in found if e not in mine] + [whole]


def _children(split: list) -> tuple[list, dict]:
    """(one child per emission and place, {id of a replaced box: its children})."""
    drawn: dict = {}                                       # emission -> [[t0, t1, f_lo, f_hi, [boxes], axes]]
    for b, box, _, got in split:
        for e in got:
            a, z, lo, hi = e.drawn(*box)
            axes = tuple(n for n, k in (("time", 0), ("band", 2)) if e.own[k] is not None)
            here = drawn.setdefault(id(e), (e, []))[1]
            same = next((x for x in here if e.whole and e.own[0] is not None or overlap(a, z, x[0], x[1]) > EPS_S and overlap(lo, hi, x[2], x[3]) > 0), None)
            if same is None:
                here.append([a, z, lo, hi, [b], axes])
            else:
                same[:4] = min(a, same[0]), max(z, same[1]), min(lo, same[2]), max(hi, same[3])
                same[4].append(b)
    kids, of = [], {}
    for e, places in drawn.values():
        for a, z, lo, hi, bs, axes in places:
            b0 = bs[0]
            p = Piece(CHILD, replace(e.label, region=place(a, z, lo, hi, b0.region), track=b0.track, box=b0.box), bs, axes, e)
            kids.append(p)
            for b in bs:
                of.setdefault(id(b), []).append(p)
    return kids, of


def _rest(split: list, of: dict, others: dict, kids: list, iq, st: Counter, db: dict) -> list:
    """What is left of every replaced box: strips that hold energy, the whole box, or nothing."""
    if not split:
        return []
    spans = sorted(((c.label.region.t0, c.label.region.t0 + c.label.region.dur, c.label.region.f_lo, c.label.region.f_hi) for c in kids))
    starts, longest = [s[0] for s in spans], max(s[1] - s[0] for s in spans)
    asks = []                                              # (box, its strips)
    for b, box, cell, _ in split:
        near = [s for s in spans[bisect.bisect_left(starts, box[0] - longest): bisect.bisect_right(starts, box[1])] if s[1] > box[0] and s[2] < box[3] and s[3] > box[2]]
        asks.append((b, box, cell, near, remains(box, near)))
    power: dict = {}                                       # (box, strip) -> (energy?, its power over the floor, from, until), None: too narrow to tell
    if iq is not None:
        by_cell: dict = {}
        for k, a in enumerate(asks):
            by_cell.setdefault(a[2], []).append(k)
        for ks in by_cell.values():
            power.update(_measure(iq, [(k, asks[k]) for k in ks], st))
    out = []
    for k, (b, box, cell, near, strips) in enumerate(asks):
        held_ = [(p.label.waveform, p.label.level) for p in of[id(b)]] + [(e.waveform, e.level) for e in others[id(b)]]
        if iq is None:
            keep, whole = [], True
        else:
            said = [(s, power.get((k, m))) for m, s in enumerate(strips)]
            st["slivers"] += sum(x is None for _, x in said)
            st["at_the_floor"] += sum(x is not None and not x[0] for _, x in said)
            keep = [((max(s[0], x[2] - cell[0]), min(s[1], x[3] + cell[0]), *s[2:]), x[1]) for s, x in said if x is not None and x[0]]      # (a row of room, and nothing before or after)
            for _, x in said:
                if x is not None:
                    db["kept" if x[0] else "dropped"].append(round(10 * math.log10(max(x[1], 1e-9)), 2))
            whole = len(keep) > MAX_PIECES or sum(area(s) for s, _ in keep) > MOSTLY * area(box)
        if whole:
            st["parents_kept"] += 1
            out.append(Piece(PARENT, BoxLabel(b.region, b.track, b.box, contains=_counted(held_),
                                              evidence=f"what was found in it has boxes of its own ({len(of[id(b)])})"), [b]))
            continue
        st["remainders"] += len(keep)
        for (a, z, lo, hi), p in keep:
            in_it = [(e.waveform, e.level) for e in others[id(b)] if overlap(lo, hi, *e.at[2:]) >= LIES_IN * (e.at[3] - e.at[2])]
            out.append(Piece(REMAINDER, BoxLabel(place(a, z, lo, hi, b.region), b.track, b.box, contains=_counted(in_it), evidence="left of a detected box; holds energy above the floor"), [b],
                             db=round(10 * math.log10(max(p, 1e-9)), 1)))
    return out


def _counted(held_: list) -> list:
    """[(waveform, level)] as a box's `contains`: [(waveform, best level, how many)], best first."""
    n = Counter(w for w, _ in held_)
    return [(w, lv, n[w]) for w, lv, _ in _merge_contents([(w, lv, 1) for w, lv in held_])]


def _measure(iq, asks: list, st: Counter) -> dict:
    """{(box, strip): (does it hold energy, power over the floor, from when, until when it does)} of the strips of boxes on one grid of cells. A cell a child touches is the child's, and the one beside it (the skirts of its
    transform); a strip of which nothing is left then is a sliver and has no entry. Strips are cut at the detector's frames."""
    cp = CellPower(iq, asks[0][1][0].region)
    todo: dict = {}
    for k, (b, box, cell, near, strips) in asks:
        for m, (a, z, lo, hi) in enumerate(strips):
            r0, r1 = a / cp.row_s, z / cp.row_s
            c0, c1 = (lo - cp.lo) / cp.col_hz, (hi - cp.lo) / cp.col_hz
            r0, r1 = _inner(r0, a > box[0], 1), _inner(r1, z < box[1], -1)
            c0, c1 = _inner(c0, lo > box[2], 1), _inner(c1, hi < box[3], -1)
            c0, c1 = max(c0, 0), min(c1, cp.cols)
            if r1 <= r0 or c1 <= c0:
                continue
            for f in range(r0 // cp.rows, (r1 - 1) // cp.rows + 1):
                todo.setdefault(f, []).append(((k, m), max(r0 - f * cp.rows, 0), min(r1 - f * cp.rows, cp.rows), c0, c1))
    frames = sorted(todo)
    if not frames:
        return {}
    cp.learn_floor(frames)
    kids = {k: [(near_[0] / cp.row_s, near_[1] / cp.row_s, (near_[2] - cp.lo) / cp.col_hz, (near_[3] - cp.lo) / cp.col_hz) for near_ in near] for k, (_, _, _, near, _) in asks}
    out: dict = {}
    for f in frames:
        g = cp.grid(f)
        cum = np.concatenate([np.zeros((1, cp.cols)), np.cumsum(g, axis=0)])
        here: dict = {}                                    # box -> its children in this frame
        for key, r0, r1, c0, c1 in todo[f]:
            r1 = min(r1, len(g))
            if r1 <= r0:
                continue
            if key[0] not in here:
                here[key[0]] = _children_in(cum, f * cp.rows, kids[key[0]], len(g))
            yes, p, span = energy_in(cum, cp.floor, cp.per, r0, r1, c0, c1, here[key[0]])
            if not yes and energy_in(cum, cp.floor, cp.per, r0, r1, c0, c1)[0]:
                st["skirts"] += 1
            was = out.get(key)
            n = r1 - r0
            on = (None, None) if not yes else (r0 + f * cp.rows, r1 + f * cp.rows) if span is None else (span[0] + f * cp.rows, span[1] + f * cp.rows)
            if was is not None:
                yes, p, n = was[0] or yes, (was[1] * was[2] + p * n) / (was[2] + n), was[2] + n
                on = (on if was[3] is None else (was[3], was[4] if on[1] is None else on[1]))
            out[key] = (yes, p, n, *on)
    st["frames_read"] += len(frames)
    return {k: (yes, p, a and a * cp.row_s, z and z * cp.row_s) for k, (yes, p, _, a, z) in out.items()}


def _children_in(cum: np.ndarray, first: int, kids: list, rows: int) -> list:
    """The children [(rows from, to, columns from, to)] on in a frame that begins at row `first`, in its own rows, each with its mean power in a cell."""
    out = []
    for a, b, lo, hi in kids:
        r0, r1 = max(int(math.floor(a)) - first, 0), min(int(math.ceil(b)) - first, rows)
        c0 = min(max(int(round(lo)), 0), cum.shape[1] - 1)
        c1 = min(max(int(round(hi)), c0 + 1), cum.shape[1])
        if r1 > r0:
            out.append((r0, r1, lo, hi, float(cum[r1, c0:c1].sum() - cum[r0, c0:c1].sum()) / ((r1 - r0) * (c1 - c0))))
    return out


def _inner(x: float, beside: bool, way: int) -> int:
    """The first whole cell of a strip from its edge x inwards (`way` +1 at a lower edge, -1 at an upper one); beside a child one cell further."""
    if not beside:
        return int(round(x))
    return int(math.ceil(x - 1e-6)) + 1 if way > 0 else int(math.floor(x + 1e-6)) - 1


def of_capture(cap: dict, rows: list[dict], ask: str = "confirmed") -> TightSet:
    """The output set of a classified capture (cascade.run_capture's rows and what it left in `cap`); its seconds are in the statistics."""
    import time
    t0 = time.perf_counter()
    ctx = (cap.get("box_stats") or {}).get("_ctx") or {}
    boxes = [b for r in rows for b in r.get("_boxes", [])]
    pool = ctx.get("pool")
    copies = cap.get("copies")
    if copies and pool is not None:
        pool = copies.clean(pool)
    if pool is None or ctx.get("band_evidence"):
        out = tighten(boxes, Emissions(ResultPool()), None, LEVELS[ask])
    else:
        out = tighten(boxes, Emissions(pool, ctx.get("emitters"), ctx.get("spectrum")), ctx.get("source"), LEVELS[ask])
    out.stats["seconds"] = round(time.perf_counter() - t0, 3)
    return out


__all__ = ["BOX", "CHILD", "Emissions", "Found", "LEVELS", "PARENT", "Piece", "REMAINDER", "TightSet", "held", "lies_in", "place", "remains", "replaced_by", "tighten", "wide_for"]
