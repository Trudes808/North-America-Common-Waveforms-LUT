"""What a box of the live loop is called (phase 19N): a rule asked of the box and of what is held now, not of the way the box took through the queues.

A detection joins an entry at the gate, waits, is measured, is folded, is parked and taken (scheduler, intake, live_emitters). That decides what is searched and measured, and
it depends on what else the library holds: a box that also fits 802.15.4 waits for that search, and meanwhile another shape of it goes elsewhere. So the entry a box ended up
with is no answer to what the box is. Once an entry is verified, its name goes to boxes by this rule alone, in this order:

  1. The box's own samples were decoded (`own_decode`): that.
  2. A search found packets in the box: the entry of those packets. Entries whose packets fill it about equally (SAME of the best) are all named.
  3. The band's emitters (stations, cells, narrow channels): the one whose band holds the larger part of the box, else those of one record that hold half of its power and
     cover the larger part of its width (LiveEmitters._emit_hits).
  4. The packet channels that are held, if the box fits them: the look-up on its place, width and length admits a packet of that waveform there (Intake.sight), or channel and
     box cover the larger part of each other. Every one is named. The look-up's order among them is not asked: by width and length alone it picked the wrong one of two Bluetooth
     waveforms more often than it helped, and what was looked for and not found must not stand in the way of what was.
  5. A piece of a channel narrower than any packet of it (Entry.in_channel; not of a Wi-Fi channel, in which others hop): the nearest one. A narrow channel (P25, DMR): the boxes that hold it
     and are no wider than twice what the detector may draw it at. An entry without a channel (an uplink): the shapes it was found in.

Entries of one record name a box together, and only if their bands cover NAME_SHARE of its width (emitters.cover_share, the same as in file mode); two records that both do
are both named, `A|B`. A box none of this explains keeps what its own entry says below verified, and is open where that entry is verified: the ledger knows nothing of
that kind on the box's place. Either way `contains` lists what is held inside its band and does not fill it: emitters that are always on and channels found by their peak, and packet
channels when a packet was found during the box.

A name is asked again when an entry in the box's band changed, as long as the loop holds the samples of its time (iq_horizon_s); older boxes keep theirs."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import replace

from ..core.types import Level
from .confidence import CANDIDATE_CONF_CAP
from .emitters import ALWAYS, BAND, NAME_SHARE, PEAKS, cover_share
from .intake import Sighting, _wide
from .ledger import Entry

SAME = 0.9                     # of the best entry's share of the box's time: packets of another entry that fill it this well explain it as well
REMEMBER = 50000               # boxes whose place is remembered


def band_of(e: Entry) -> tuple[float, float]:
    """The band an entry's evidence speaks for: its carrier, its channel, the narrow channel at the centre of the box it was found in, else its most seen footprint."""
    if e.carrier or e.channel:
        c, w = e.carrier or e.channel
        return c - 0.5 * w, c + 0.5 * w
    if e.waveform_id in PEAKS:
        return e.params.fc_hz - 0.5 * BAND[e.waveform_id], e.params.fc_hz + 0.5 * BAND[e.waveform_id]
    fp = max(e.footprints, key=lambda f: (f.n, f.bw))
    return fp.f_lo, fp.f_hi


def _says(x) -> tuple | None:
    return None if x is None else (x.label, x.entry_level, x.explained_by, x.coresident)


class LiveNames:
    """The part of LiveClassifier that names boxes (mixed into it; module docstring)."""

    def _init_names(self) -> None:
        self._boxes: dict[int, object] = {}                # detection -> the detection without its samples
        self._named: dict[int, object] = {}                # detection -> its DetectionLabel by the rule (absent: its own entry's word)
        self._contents: dict[int, list] = {}               # detection -> [(waveform, level, entries)] held inside it
        self._inside_of: dict[int, set] = {}               # detection -> the records of those
        self._name_sig: dict[str, tuple] = {}              # entry -> what a name takes from it, when last asked
        self._name_ver: dict[str, int] = {}                # look -> version of its emitters, when last asked
        self._name_ask: set = set()                        # detections to ask again: packets were found in them
        self.seconds.setdefault("names", 0.0)

    # ------------------------------------------------------------------ out
    def label_of(self, i: int):
        """The label of detection i: the rule's name, else what its own entry says below verified, else open."""
        lab = self.labels.get(i)
        if lab is None or lab.status == "own_decode" or i not in self._boxes:
            return lab
        out = self._named.get(i)
        if out is None:
            e = self.ledger.entries.get(lab.explained_by[0]) if lab.explained_by else None
            sure = lab.entry_level in ("verified", "confirmed") or e is not None and e.level >= Level.VERIFIED
            sure = sure or lab.library_entry in self._inside_of.get(i, ())       # a best guess at the kind that is known to be inside it and not to fill it
            out = replace(lab, label="signal", entry_level="detected", confidence=0.0, explained_by=[], library_entry="", coresident=[]) if sure else lab
        c = self._contents.get(i)
        return replace(out, contains=c) if c else out

    # ------------------------------------------------------------------ in
    def _name_new(self, dets: list) -> None:
        """A frame's boxes: remembered and named at once."""
        t0 = time.perf_counter()
        new = []
        for d in dets:
            if d.parent:
                continue
            self._boxes[d.det_id] = replace(d, source=None, rate=d.rate or getattr(d.source, "rate", 0.0), fc_cap=d.fc_cap or getattr(d.source, "fc", 0.0), data_path=None, meta={k: True for k in ("times_measured",) if d.meta.get(k)})
            new.append(d.det_id)
        while len(self._boxes) > REMEMBER:
            i = next(iter(self._boxes))
            for x in (self._boxes, self._named, self._contents, self._inside_of):
                x.pop(i, None)
            self._forget_tight(i)
        self._name_all(new)
        self.seconds["names"] += time.perf_counter() - t0

    def _name_again(self) -> None:
        """After work: the boxes of the bands in which something changed."""
        if not self.cfg.keep_labels:
            return
        t0 = time.perf_counter()
        sig = {e.eid: (int(e.level), e.label, e.library_entry, round(e.confidence, 4), *band_of(e)) for e in self.ledger.entries.values() if e.level >= Level.VERIFIED}
        moved = [s[-2:] for k, s in sig.items() if self._name_sig.get(k) != s] + [s[-2:] for k, s in self._name_sig.items() if sig.get(k) != s]
        self._name_sig = sig
        vers = {k: b.version for k, b in self._ebands.items() if b is not None}
        looks = {k for k, v in vers.items() if self._name_ver.get(k) != v}
        self._name_ver = vers
        ask, self._name_ask = self._name_ask, set()
        if moved or looks or ask:
            since = self.now - self.cfg.iq_horizon_s if self.cfg.iq_horizon_s is not None else -math.inf
            lo, hi = min((m[0] for m in moved), default=math.inf), max((m[1] for m in moved), default=-math.inf)
            todo = []
            for i in reversed(self._boxes):                # (in the order they came)
                d = self._boxes[i]
                if d.end < since:
                    break
                if i in ask or d.look in looks or (d.f_lo < hi and d.f_hi > lo and any(d.f_lo < b and d.f_hi > a for a, b in moved)):
                    todo.append(i)
            self._name_all(todo)
        self.seconds["names"] += time.perf_counter() - t0

    def _name_all(self, ids: list) -> None:
        held = [(e, *band_of(e)) for e in self.ledger.entries.values() if e.level >= Level.VERIFIED and e.kind != "sibling"]
        sibs: dict = {}
        for e in self.ledger.entries.values():
            if e.kind == "sibling" and e.level >= Level.VERIFIED:
                sibs.setdefault(e.parent, []).append(e)
        spans, holders = [(e, *e.span()) for e, _, _ in held], {}                   # (the ledger does not change while names are asked)
        for i in ids:
            d, was = self._boxes[i], (self._named.get(i), self._contents.get(i))
            es, level, how = self._name_of(i, d, spans, holders) if held else ([], None, "")
            if es:
                self._named[i] = self._name_text(d, es, level, [s for e in es for s in sibs.get(e.eid, ())])
            else:
                self._named.pop(i, None)
            c, recs, inside = self._name_contents(i, d, {e.eid for e in es}, held)
            if inside or i in self._held_ids:
                self._held_ids[i] = inside
            if recs:
                self._inside_of[i] = recs
            else:
                self._inside_of.pop(i, None)
            if c:
                self._contents[i] = c
            else:
                self._contents.pop(i, None)
            if _says(was[0]) != _says(self._named.get(i)) or was[1] != self._contents.get(i):
                self._guess_moved.append(i)

    # ------------------------------------------------------------------ the rule
    def _name_of(self, i: int, d, spans: list, holders: dict) -> tuple:
        """(entries, level, how) that name detection i, or ([], None, ''). `spans`: the entries at verified or better with their spans; `holders`: who holds a channel, once asked."""
        led, es = self.ledger, self.ledger.entries
        inside = {k: v for k, v in self._packets_in.get(i, {}).items() if k in es and es[k].level >= Level.VERIFIED}
        if inside:
            top = max(inside.values())
            got = [es[k] for k, v in inside.items() if v >= SAME * top]
            return self._name_order(d, got, {}), min(e.level for e in got), "packets"
        b = self._ebands.get(d.look)
        k = self._emit_hits(b, d.f_lo, d.f_hi) if b is not None else None
        if k is not None and (got := [es[x] for x in k[0] if x in es]):
            return got, k[3], k[1]
        share = lambda e: min(d.f_hi, band_of(e)[1]) - max(d.f_lo, band_of(e)[0])                                                     # noqa: E731
        car = [e for e in led.carrier_match(d.f_lo, d.f_hi, d.bin_hz) if share(e) >= NAME_SHARE * d.bw]
        if car:
            e = max(car, key=lambda e: (round(share(e) / d.bw, 3), int(e.level), -abs(e.fc - d.fc), e.fc))
            return [e], e.level, "carrier"
        s = self._with_found(d, self.sight(d)) if self.cfg.sweeps else Sighting()
        longest = lambda e: ((self._records.get(e.library_entry) or {}).get("burst_s") or {}).get("max")                                      # noqa: E731
        fit: dict = {}
        for w, f in s.keys:
            if (w, f) not in holders:
                holders[w, f] = self._holder(w, f) if any(e.waveform_id == w for e, _, _ in spans) else None
            e = holders[w, f]
            if e is not None and e.kind != "sibling" and self._name_short(d, w, s.burst_max.get(w)):
                fit[e.eid] = max(fit.get(e.eid, 0.0), s.score[w])
        here = [e for e, a, b in spans if a < d.f_hi and b > d.f_lo]
        for e in here:                                     # and those whose channel and the box cover the larger part of each other, whatever the look-up says of its length
            c = e.channel
            if c and e.waveform_id not in ALWAYS and min(d.f_hi, c[0] + 0.5 * c[1]) - max(d.f_lo, c[0] - 0.5 * c[1]) >= NAME_SHARE * max(d.bw, c[1]) and self._name_short(d, e.waveform_id, longest(e)):
                fit.setdefault(e.eid, 0.0)
        if fit:
            groups: dict = {}
            for x, v in fit.items():
                groups.setdefault(es[x].library_entry, []).append(es[x])
            full = {r: lv for r, g in groups.items() if (lv := self._name_level(d, g)) is not None}
            if full:
                got = [e for r in full for e in groups[r]]
                return self._name_order(d, got, fit), min(full[e.library_entry] for e in got), "channel"
        part = [e for e in here if e.waveform_id not in ALWAYS
                and e.in_channel(d.f_lo, d.f_hi, d.bin_hz, led.tol) and not _wide(e.waveform_id)
                and self._name_short(d, e.waveform_id, longest(e))]
        if part:
            near = min(abs(e.fc - d.fc) for e in part)
            got = [e for e in part if abs(e.fc - d.fc) <= near + 0.5 * d.bin_hz]
            return self._name_order(d, got, {}), min(e.level for e in got), "fragment"
        width = lambda e: float(((self._records.get(e.library_entry) or {}).get("bandwidth_hz") or {}).get("max") or 0.0)                       # noqa: E731
        own = [e for e in here if (d.f_lo <= e.fc <= d.f_hi and self._name_level(d, [e]) is not None if e.waveform_id in PEAKS else not e.channel and not e.carrier
                                   and e.same_footprint(d.f_lo, d.f_hi, d.bin_hz, led.tol) and NAME_SHARE * d.bw <= max(width(e), d.bin_hz))]
        if own:                                            # (an uplink: its evidence was found in boxes of this shape)
            return self._name_order(d, own, {}), min(e.level for e in own), "footprint"
        return [], None, ""

    def _name_short(self, d, w: str, longest: float | None) -> bool:
        """No longer than a burst of its record; not asked of a time the plug-in had to measure (time-only snippets), nor of a wide channel, whose frames follow so closely
        that the detector draws them as one."""
        return bool(d.meta.get("times_measured")) or _wide(w) or self._short_enough(d, longest)

    @staticmethod
    def _name_level(d, es: list) -> Level | None:
        """The best level at which these entries of one record cover the larger part of the box, or None."""
        for lv in (Level.CONFIRMED, Level.VERIFIED):
            at = [band_of(e) for e in es if e.level >= lv]
            if at and cover_share(at, d.f_lo, d.f_hi, d.bin_hz) >= NAME_SHARE:
                return lv
        return None

    @staticmethod
    def _name_order(d, es: list, fit: dict) -> list:
        return sorted(es, key=lambda e: (-round(fit.get(e.eid, 0.0), 6), -int(e.level), round(abs(e.fc - d.fc)), e.fc, e.waveform_id))

    def _name_text(self, d, es: list, level: Level, sibs: list):
        """The label: each record once, by its entry's own label, by the record's where its entries here are of several kinds."""
        from .scheduler import DetectionLabel
        by: dict = {}
        for e in es:
            by.setdefault(e.library_entry, []).append(e.label)
        names = [x[0] if len(set(x)) == 1 else self._record_labels.get(r, x[0].split("/")[0]) for r, x in by.items()]
        return DetectionLabel(d.det_id, "~" + "|".join(dict.fromkeys(names)), "explained" if all(e.state != "pending" for e in es) else "pending", level.name.lower(),
                              min(min(e.confidence for e in es), CANDIDATE_CONF_CAP), [e.eid for e in es] + [s.eid for s in sibs], es[0].library_entry, self.now, [s.label_text for s in sibs])

    def _name_contents(self, i: int, d, named: set, held: list) -> tuple[list, set, list]:
        """([(waveform, level, entries)] held inside the box's band and not named by it, their records, the entries)."""
        n: Counter = Counter()
        recs: set = set()
        best: dict = {}
        inside: list = []
        crossed = self._packets_by.get(i, ())
        for e, a, b in held:
            if a >= d.f_hi or b <= d.f_lo or e.eid in named or b - a >= d.bw or min(b, d.f_hi) - max(a, d.f_lo) < 0.5 * (b - a):
                continue
            if e.waveform_id in ALWAYS or e.waveform_id in PEAKS and self._emitter_entry(e) or e.eid in crossed:
                n[e.waveform_id] += 1
                recs.add(e.library_entry)
                inside.append(e.eid)
                best[e.waveform_id] = max(best.get(e.waveform_id, e.level), e.level)
        return sorted(((w, best[w].name.lower(), k) for w, k in n.items()), key=lambda x: (-int(Level[x[1].upper()]), -x[2], x[0])), recs, inside


__all__ = ["LiveNames", "band_of"]
