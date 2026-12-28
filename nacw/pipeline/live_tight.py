"""Tight boxes in the live modes (phase 21T): what lies in a detection that is clearly too wide for it, with its own start, stop and band edges.

The rule is file mode's (pipeline.tighten: `lies_in`, `wide_for`, `replaced_by`); what is known of a detection here is less, and what each piece of it allows is this:

  * its own samples were decoded: the packets of that decode, in time and in frequency;
  * a search of its channel found packets in it (live_basis): those packets, in time and in frequency, with the level of their entry, which is an estimate for each of them;
  * it is named for what is held on its place, or holds it (live_names): a station, a cell, a narrow channel, a packet channel. The entry says where in the band that is, and nothing of when: the
    frequency axis only. Two waveforms that explain a detection equally are one emission with both names.

Times that had to be measured again (ARGUS's time-only snippets drop the detector's) have no packets put into them, so there the frequency axis is all that tightens.
Nothing is said of the energy beside the children: the detection itself stays, as their parent, open. No label, level or name is decided here."""
from __future__ import annotations

import math
import time

import numpy as np

from ..core import registry
from ..core.extent import BURST, FRAMES, MEASURED, NOT_STATED, STRETCH
from ..core.types import Level
from .attribution import restrict_demod
from .confidence import ladder
from .live_basis import PACKET, SAMPLES, of_place
from .tighten import LEVELS, Found, _runs_of, lies_in, overlap, replaced_by

MOST = 32                      # children of one detection


def entry_band(e, whole_band: bool = True, parts: tuple = ()) -> tuple[float, float] | None:
    """The band an entry's emission occupies, None where only a frame of it could say: the standard's width about its carrier or channel, else the carrier as measured. `whole_band`: the loop hears all
    of the band; put together from cut-outs, a spectrum ends a carrier where the cut-outs do. `parts`: waveforms held at its centre as parts of it (a station's HD Radio sidebands)."""
    ex = getattr(registry.verifier(e.waveform_id), "extent", None)
    if ex is None or ex.band == NOT_STATED or ex.band == MEASURED and not whole_band:
        return None
    if ex.band_hz:
        c, w = (e.carrier or e.channel or (e.params.fc_hz,))[0], max([ex.band_hz, *(registry.verifier(x).extent.band_hz for x in parts)])
        return c - 0.5 * w, c + 0.5 * w
    if not e.carrier or e.waveform_id == "lte_downlink" and not e.identity.get("dl_bandwidth_rb"):      # (an LTE carrier without its MIB: a guess at its width is no extent)
        return None
    return e.carrier[0] - 0.5 * e.carrier[1], e.carrier[0] + 0.5 * e.carrier[1]


def _by_place(es: list, bands: list) -> list[tuple[list, list]]:
    """[(entries, bands)]: entries on one place, which explain a detection equally, together; stations and channels beside each other apart."""
    out: list = []
    for e, b in sorted(zip(es, bands), key=lambda x: x[1]):
        if out and b[0] < max(x[1] for x in out[-1][1]):
            out[-1][0].append(e)
            out[-1][1].append(b)
        else:
            out.append(([e], [b]))
    return out


class LiveTight:
    """The part of LiveClassifier that draws children (mixed into it; module docstring)."""

    def _init_tight(self) -> None:
        self._places: dict[int, list] = {}                 # detection -> [(entry or "", [places (t0, t1, f_lo, f_hi, timed, placed, whole)])], stream time
        self._held_ids: dict[int, list] = {}               # detection -> the entries `contains` counts
        self._own_places: dict[int, list] = {}             # detection -> the places of its own decode
        self._tight_moved: list = []                       # detections whose places changed, for pop_tight
        self.whole_band = True                             # False: the band is put together from cut-outs (integrations.argus.loop)
        self.tight_s = 0.0

    # ------------------------------------------------------------------ in
    @staticmethod
    def _places_of(w: str, events: list, at: float) -> list:
        """The packets or transmissions these events of one waveform are, in stream time: [(t0, t1, f_lo, f_hi, timed, placed, whole, events)]."""
        ex = getattr(registry.verifier(w), "extent", None)
        if ex is None or ex.time in (STRETCH, NOT_STATED) and ex.band == NOT_STATED:
            return []
        xs = []
        for e in events:
            if e.window or e.t1 <= e.t0:
                continue
            a, b, lo, hi = ex.of(e)
            xs.append((e.t0 if a is None else a, e.t1 if b is None else b, e.f_lo if lo is None else lo, e.f_hi if hi is None else hi, lo is None, a is None, e))
        out = []
        for t0, t1, _, _, evs in _runs_of(xs, ex.time != BURST, ex.join_s if ex.time == FRAMES else 0.0):
            out.append((t0 + at, t1 + at, float(np.median([x[2] for x in evs])), float(np.median([x[3] for x in evs])), not all(x[5] for x in evs), not any(x[4] for x in evs),
                        ex.time == BURST, [x[-1] for x in evs]))
        return out

    def _tight_packets(self, e, w: str, packets: list, at: float, ids: list) -> None:
        """Packets of entry e that a search found (live_basis), and the detections they were put into."""
        if not self.cfg.tighten or not ids:
            return
        t0 = time.perf_counter()
        ps = [p[:7] for p in self._places_of(w, packets, at)]
        if ps:
            for i in ids:
                self._places.setdefault(i, []).append((e.eid, ps))
                self._tight_moved.append(i)
        self.tight_s += time.perf_counter() - t0

    def _tight_own(self, own, cl, view) -> None:
        """The decode of a detection's own samples: each packet that passes by itself is one, else all of them together."""
        d = next((x for x in cl.demod if x.waveform_id == cl.waveform_id and x.ok and x.events), None)
        if not self.cfg.tighten or own is None or d is None:
            return
        t0 = time.perf_counter()
        ps = self._places_of(cl.waveform_id, d.events, own.src_t0 + view.w0)
        good = [p for p in ps if len(p[7]) == len(d.events) or ladder(0.0, None, restrict_demod(d, p[7], "own box"))[0] >= Level.CONFIRMED]
        if ps and not good:
            good = [(min(p[0] for p in ps), max(p[1] for p in ps), min(p[2] for p in ps), max(p[3] for p in ps), all(p[4] for p in ps), all(p[5] for p in ps), all(p[6] for p in ps))]
        self._own_places[own.det_id] = [p[:7] for p in good]
        self.tight_s += time.perf_counter() - t0

    def _forget_tight(self, i: int) -> None:
        for x in (self._places, self._held_ids, self._own_places):
            x.pop(i, None)

    # ------------------------------------------------------------------ out
    def pop_tight(self) -> list[int]:
        """The detections packets were put into since the last call."""
        out, self._tight_moved = self._tight_moved, []
        return list(dict.fromkeys(out))

    def tight_of(self, i: int) -> list[dict]:
        """The children of detection i: [{label, level, waveform, entry, basis, t0, t1, f_lo, f_hi, stated}] in stream time and absolute Hz; [] when it is not too wide for what is in it."""
        d = self._boxes.get(i)
        if d is None or not self.cfg.tighten:
            return []
        t0 = time.perf_counter()
        out = self._tight_of(i, d)
        self.tight_s += time.perf_counter() - t0
        return out

    def _band_of(self, e) -> tuple[float, float] | None:
        parts = tuple(x.waveform_id for x in self.ledger.entries.values() if x.kind == "sibling" and x.parent == e.eid and x.waveform_id == "hd_radio_fm" and x.level >= Level.VERIFIED)
        return entry_band(e, self.whole_band, parts)

    def _tight_of(self, i: int, d) -> list[dict]:
        lab, es = self.label_of(i), self.ledger.entries
        if lab is None:
            return []
        box, cell = (d.t0, d.end, d.f_lo, d.f_hi), (d.row_s or 1e-6, d.bin_hz or 1.0)
        found: list = []

        def add(place: tuple, text: str, level: Level, e, basis: str) -> None:
            a, b, lo, hi, timed, placed, whole = place
            f = Found(e.waveform_id if e is not None else "", (a, b, lo, hi), (*((a, b) if timed else (None, None)), *((lo, hi) if placed else (None, None))), whole, level,
                      {"label": text, "level": level.name.lower(), "waveform": e.waveform_id if e is not None else "", "entry": e.eid if e is not None else "", "basis": basis})
            if lies_in(f, box, cell):
                found.append(f)
        named = [es[x] for x in lab.explained_by if x in es]
        own = lab.status == "own_decode"
        if own:
            for p in self._own_places.get(i, ()):
                add(p, lab.label, Level.CONFIRMED, named[0] if named else None, SAMPLES)
        for eid, ps in self._places.get(i, ()):
            e = es.get(eid)
            if e is None or e.level < Level.VERIFIED or own and named and e.eid == named[0].eid:
                continue
            for p in ps:
                if not any(f.label["entry"] == eid and overlap(p[0], p[1], *f.at[:2]) > 0.5 * (p[1] - p[0]) and overlap(p[2], p[3], *f.at[2:]) > 0.5 * (p[3] - p[2]) for f in found):
                    add(p, "~" + e.label, e.level, e, PACKET)       # (two searches of a channel may both have found it)
        by_packets = {f.label["entry"] for f in found}
        sure = [e for e in named if e.level >= Level.VERIFIED and e.kind != "sibling"]
        if sure and not own and not any(e.eid in by_packets for e in sure):
            bands = [self._band_of(e) for e in sure]
            if all(b is not None for b in bands):
                groups = _by_place(sure, bands)
                if len(groups) > 1 and any(registry.verifier(e.waveform_id).extent.time == BURST for e in sure):      # one of them sent a packet here, and which is not known
                    groups = [(sure, bands)]
                for es_, bs in groups:
                    text = lab.label if len(es_) == len(sure) else "~" + es_[0].label
                    lo, hi = min(b[0] for b in bs), max(b[1] for b in bs)
                    add((-math.inf, math.inf, lo, hi, False, True, False), text, min(e.level for e in es_), es_[0], of_place(es_, lo, hi))
        elif sure and not own:
            sure = []
        placed = own or not sure or any(f.label["entry"] in {e.eid for e in sure} for f in found) or bool(by_packets & {e.eid for e in named})
        for eid in self._held_ids.get(i, ()):
            e = es.get(eid)
            if e is None or e.level < Level.VERIFIED or eid in by_packets or (b := self._band_of(e)) is None:
                continue
            add((-math.inf, math.inf, *b, False, True, False), "~" + e.label, e.level, e, of_place([e], *b))
        if not placed:                                     # named by something that cannot be placed in it
            return []
        out = []
        for f in replaced_by(found, box, cell, LEVELS[self.cfg.tighten_level])[:MOST]:
            a, z, lo, hi = f.drawn(*box)
            out.append({**f.label, "t0": a, "t1": z, "f_lo": lo, "f_hi": hi, "stated": [n for n, k in (("time", 0), ("band", 2)) if f.own[k] is not None]})
        return sorted(out, key=lambda c: (c["t0"], c["f_lo"]))


__all__ = ["LiveTight", "entry_band"]
