"""The receiver's image of an emission is no entry of the ledger (phase 17A): pipeline.images, asked by the live loop.

A result that would open or raise an entry is asked first: each of its finds, from the samples it was found in, what lies at the mirrored place at that instant
(images.find_images). Finds that are copies are taken out, and the bound and the integrity bits are counted again; what is left decides. This happens once
for every rise in level of a channel, not for every box, and needs no entry at the mirrored frequency: the emission itself may not have been searched for yet.

What was a copy is remembered. An entry in its band that is parked, or settled on stage 1's word, is asked by its newest boxes: when half of them are copies it
takes the best guess `~receiver_image`, as file mode's boxes do.

Where the source holds cut-outs of the band only (ARGUS's frequency-mode snippets, phase 18I) the same question is put to the cut-outs at the two places. An image
is taken out as above. A result whose finds have no answer, because nothing was delivered at the mirrored frequency at that time, stands: an emission at least 20 dB
stronger than something decodable would have been detected and cut. Its entry says so (`verified_by`), and `unasked` holds which cut would answer
(integrations.argus.loop.wanted_cuts).

A search may name places it does not count a find at (VerifyResult.places); they are asked as well, and what is a copy there is remembered.

Not here: the edge of the band. Two channels one sample rate apart hold the same samples and become two entries (file mode keeps one).

Hardly here: the products of clipping and mixing (images.find_products). They are asked of two finds of one waveform, and a live search hands over one channel's: only
finds of one result are compared. What is missing: finds of the last seconds kept with their keys and their stream time, handed in beside the result that asks, and a way
back for an entry that a product opened before the message itself was searched for."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

from ..core.types import Level
from . import images as im
from .attribution import freq_overlaps
from .confidence import CANDIDATE_CONF_CAP, ladder


ASKED = 8                 # boxes of an entry that are asked


class _Shifted:
    """A window of a source (scheduler.WindowSource) as find_images reads a recording: sample 0 is the window's first."""

    def __init__(self, view):
        self.base, self.at = view.base, int(round(view.w0 * view.rate))
        self.rate, self.fc, self.backend = view.rate, view.fc, getattr(view.base, "backend", "numpy")
        self.n_total = int(self.base.n_total) - self.at
        if hasattr(self.base, "mirrored"):                 # it holds cut-outs, and answers images.compare itself
            self.mirrored = self._mirrored

    def _mirrored(self, places, until=None, missing=None):
        dt = self.at / self.rate
        return self.base.mirrored([(a + dt, b + dt, off, w) for a, b, off, w in places], None if until is None else [t + dt for t in until], missing)

    def holds(self, start: int, n: int) -> bool:
        from .artefacts import held
        return held(self.base, start + self.at, n)

    def read_rows(self, starts, counts, width: int, *xp):
        return self.base.read_rows([int(s) + self.at for s in starts], counts, width, *xp)


class LiveImages:
    """The part of LiveClassifier that keeps the receiver's copies out of the ledger (mixed into it; module docstring)."""

    def _init_images(self) -> None:
        self._copies: deque = deque(maxlen=4000)           # (look, copy in stream time)
        self.copies_s = 0.0                                # seconds spent asking (part of the searches' own)
        self.unasked: dict[str, tuple[float, float]] = {}  # entry -> (centre, width) of the cut that would answer the question for it (phase 18I)

    def _own_finds(self, w: str, v, d, view, src_t0: float, look: str) -> tuple:
        """(v, d, was there a copy) of a waveform's results in a window: without the finds that are the receiver's copies."""
        if not self.cfg.images or not hasattr(getattr(view, "base", None), "read_rows") or not hasattr(view.base, "n_total"):
            return v, d, False
        asked: dict = {}
        found = self._ask(w, v, d, view, src_t0, look, asked)
        some = any(c.listed for c in found)
        if some:
            v, d = im.Copies(found).without(w, v, d)
        lost, kept = asked.get("missing", []), len(asked.get("answered", [])) - sum(c.listed for c in found)
        if lost:
            self.stats["images_unasked"] += len(lost)
            if kept <= 0:                                  # nothing that is left was asked
                e = max(lost, key=lambda e: e.t1 - e.t0)
                note = {"image_unasked": (2.0 * view.fc - e.fc, e.f_hi - e.f_lo)}
                if v is not None:
                    v = replace(v, measurements={**v.measurements, **note})
                elif d is not None:
                    d = replace(d, fields={**d.fields, **note})
        return v, d, some

    def _ask(self, w: str, v, d, view, src_t0: float, look: str, asked: dict | None = None) -> list:
        """The copies among a search's finds, remembered in stream time."""
        t0 = time.perf_counter()
        try:
            found = im.find_images(_Shifted(view), [(w, v, d)], asked)
        finally:
            self.copies_s += time.perf_counter() - t0
        self.stats["images_asked"] += len((asked or {}).get("answered", []))
        if found:
            self.stats["copies"] += sum(c.listed for c in found)
            at = src_t0 + view.w0
            self._copies.extend((look, replace(c, t0=c.t0 + at, t1=c.t1 + at)) for c in found)
        return found

    def _ask_places(self, w: str, v, view, src_t0: float, look: str) -> None:
        """What a search decoded and does not count: only whether a copy lies there (phase 18I). Its finds are asked by _own_finds, when they would raise an entry."""
        if v is None or not v.places or not self.cfg.images or not hasattr(getattr(view, "base", None), "read_rows") or not hasattr(view.base, "n_total"):
            return
        self._ask(w, replace(v, events=None), None, view, src_t0, look)
        v.places = []                                      # once

    def _image_unasked(self, e, cl) -> None:
        """An entry takes a result (scheduler._apply_cl): does it rest on finds the question could not be asked of?"""
        note = next((x for r in cl.verify if r.waveform_id == cl.waveform_id and (x := r.measurements.get("image_unasked"))), None) or \
            next((x for r in cl.demod if r.waveform_id == cl.waveform_id and (x := (r.fields or {}).get("image_unasked"))), None)
        if note is None:
            self.unasked.pop(e.eid, None)
            return
        self.unasked[e.eid] = note
        e.verified_by = f"{e.verified_by}; not asked whether it is the receiver's image: nothing was delivered at {note[0] / 1e6:.2f} MHz then"

    def _own_emitter(self, em, view, src_t0: float, look: str):
        """An emitter found by a search of channels, or None when it rests on copies."""
        v, d, some = self._own_finds(em.waveform, em.v, em.d, view, src_t0, look)
        if not some:
            em.v, em.d = v, d
            return em
        level, conf, _ = ladder(0.0, v, d)
        if level < Level.VERIFIED:
            self.stats["copies_refused"] += 1
            return None
        em.v, em.d, em.level, em.confidence = v, d, min(level, em.level), min(conf, em.confidence)
        return em

    def _own_result(self, cl, view, src_t0: float, look: str) -> None:
        """A ladder's result (Classification) without the copies it rests on; below verified it is no result."""
        w = cl.waveform_id
        i = next((i for i in reversed(range(len(cl.verify))) if cl.verify[i].waveform_id == w), None)
        j = next((j for j in reversed(range(len(cl.demod))) if cl.demod[j].waveform_id == w), None)
        v, d, some = self._own_finds(w, cl.verify[i] if i is not None else None, cl.demod[j] if j is not None else None, view, src_t0, look)
        if i is not None:
            cl.verify[i] = v
        if j is not None:
            cl.demod[j] = d
        if not some:
            return
        level, conf, why = ladder(0.0, v, d)
        cl.integrity_bits = float(d.integrity_bits) if d is not None and d.ok else 0.0
        if level < cl.level:
            cl.level, cl.confidence, cl.evidence = level, conf, why
        if cl.level < Level.VERIFIED:
            self.stats["copies_refused"] += 1
            cl.level, cl.confidence, cl.evidence = Level.DETECTED, 0.0, "the receiver's image of another emission"

    def _copy_guess(self, e) -> None:
        """An entry no stage identified, most of whose boxes are copies, is named so."""
        if not self._copies or not self.cfg.guesses or e.waveform_id or e.kind != "detection" or e.stage_level > Level.CANDIDATE:
            return
        ds = [d for d in list(self._evidence.get(e.eid, ()))[-ASKED:] if hasattr(d.source, "read_rows") and hasattr(d.source, "n_total")]
        ds = [d for d in ds if d.source is ds[-1].source]
        c = next((c for look, c in reversed(self._copies) if look == e.look and ds and freq_overlaps(c.f_lo, c.f_hi, ds[-1].f_lo - ds[-1].bin_hz, ds[-1].f_hi + ds[-1].bin_hz)
                  and c.f_hi - c.f_lo >= 0.3 * ds[-1].bw), None)
        if c is None:
            return
        t0 = time.perf_counter()
        got = [im.is_image(m, im.SAME) for m in im.compare(ds[-1].source, [(d.t0 - d.src_t0, d.end - d.src_t0, c.fc - ds[-1].source.fc, c.f_hi - c.f_lo) for d in ds])]
        self.copies_s += time.perf_counter() - t0
        if 2 * sum(got) >= len(got):
            from .artefacts import GUESS, how_of_record
            e.guess(self._record_labels.get(im.ENTRY, im.ENTRY), im.ENTRY, Level.CANDIDATE, min(GUESS, CANDIDATE_CONF_CAP), how_of_record(im.ENTRY), c.why())
            self._reach(e, "guessed")
            self.stats["guessed_copy"] += 1


__all__ = ["LiveImages"]
