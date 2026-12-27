"""The live loop on snippet batches: what ARGUS hands a classifier in, a label per snippet out.

    loop = StreamLoop(library, center_hz=2437e6)
    labels = loop.feed(batch)            # one detector frame or several: the gate only, never a measurement or a decode
    loop.work(0.02)                      # 20 ms of the backlog
    for x in loop.changes(): ...         # the labels that changed since the last call
    loop.live.ledger                     # what is on each channel

The loop itself is pipeline.scheduler.LiveClassifier, unchanged: every tuned band is a `SnippetStream` (a recording put together from the
snippets), so the channel searches, the band scan and stages 2 and 3 run as they do on a recording, over as many snippets as their
window holds. Both snipper modes work the same way; a time-only snippet holds the whole band for its interval and one annotation per
detection.

What a batch does not say is worked out here: a frame without a detection sends nothing (counted from the frame numbers and their usual
step), and a frequency-mode snippet does not carry the tuned centre (`center_hz`, else a centre that holds every box seen). A frame number that
goes back means the application was started again: a new stream, the same ledger.

The receiver's image (phase 18I, frequency mode). The loop asks every result that would open or raise an entry (pipeline.live_images). A box is a claim of its own here:
an image on a channel where a real emitter was confirmed would be written with that entry's label. So every box with another at the mirrored frequency at its time is
asked too, a frame at a time and for at most BOXES_SHARE of what `work` is given: when most of its power is the mirrored copy of what lies there and it is 20 dB weaker or more, its label is the best guess
`~receiver_image`. The ledger is not touched by it.
"""
from __future__ import annotations

import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field

import numpy as np

from ...core import registry
from ...core.annotation import snippet_basis
from ...core.library import DEFAULT_LIBRARY, load_library
from ...core.types import Level
from ...pipeline import images as im
from ...pipeline.artefacts import GUESS
from ...pipeline.scheduler import Detection, LiveClassifier, LiveConfig
from .geometry import frame_geometry
from .messages import SnippetBatchMessage, batch_of
from .on_times import on_times
from .snipper import SnipperConfig
from .stream import SnippetStream

LEVELS = {"detected": "open detection", "candidate": "best guess", "verified": "verified", "confirmed": "confirmed"}
# identities of infrastructure a label may carry: codes and numbers only, no free text and nothing that names a private network or a device
LABEL_IDENTITY = ("pci", "nid1", "nid2", "duplex", "dl_bandwidth_rb", "tx_ports", "pi", "pty", "callsign", "call_sign", "facility_id", "country", "tsid",
                  "nac", "wacn", "system_id", "rfss_id", "site_id", "colour_code", "colour_codes", "channel", "mode", "baud", "chip_rate_hz", "variant")
_PLACE = {"t0": ("t0_s", 6), "t1": ("t1_s", 6), "f_lo": ("f_lo_hz", 1), "f_hi": ("f_hi_hz", 1)}
MERGED_HZ = 25e6                             # a box wider than this holds several emitters, or a carrier with little traffic: no one burst in it is its time
BOXES_SHARE = 0.25                           # of the time `work` is given, at most, for asking boxes whether they are the receiver's image
LATE_FRAMES = 4                              # a frame at most this many steps old is late; older, the application started again


@dataclass
class SnippetLabel:
    """What the ledger can say of one detection (one annotation of a snippet) now."""

    ref: object                              # the caller's name of the snippet
    frame: int
    annotation: int
    f_lo_hz: float
    f_hi_hz: float
    t0_s: float                              # stream time
    dur_s: float
    label: str = "signal"                    # "~label": an estimate, inherited from the channel's entry; bare: these samples were decoded
    level: str = "open detection"            # open detection | best guess | verified | confirmed: how far the ENTRY behind the label got
    confidence: float = 0.0
    payload: str = "not_attempted"
    identity: dict = field(default_factory=dict)
    waveform: str = ""
    entry: str = ""                          # ledger entry
    also: list = field(default_factory=list)  # labels of other waveforms held on the same channel
    contains: list = field(default_factory=list)      # [{waveform, level, events}]: held inside the box's band and not what the box is; `events` counts the channels or stations
    final: bool = False                      # no work is pending for it
    basis: str = ""                          # what the label rests on for THIS box, a word of core.annotation.BASES: decoded_here | packet_here | emitter_piece (always on, the box
                                             # lies in its band) | channel_entry (found there at another time: it says nothing of this box) | rule_receiver_image | none ('': not read yet)
    evidence: str = ""                       # why the box itself is not what its channel's entry is (the receiver's image of another emission)
    children: list = field(default_factory=list)      # [{label, level, waveform, entry, basis, t0_s, t1_s, f_lo_hz, f_hi_hz, stated}]: what lies in this detection when it is clearly too
                                             # wide for it, each with its own start, stop and band edges (pipeline.live_tight); the detection itself is then open as their parent
    used: float = 1.0                        # share of the snippet's band that is certainly its own (integrations.argus.stream)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Tuned:
    """One tuned band of one channel."""

    look: str
    src: SnippetStream
    src_t0: float
    rate: float
    fc: float
    geo: dict
    aligned: bool = True                     # frame numbers and sample indices follow the application's frame length
    last: int = 0
    step: int = 0
    steps: Counter = field(default_factory=Counter)
    end: float = 0.0


class StreamLoop:
    def __init__(self, library: dict | None = None, ledger=None, config: LiveConfig | None = None, center_hz: float | dict | None = None,
                 snipper: SnipperConfig | None = None, detector_cols: int = 1024, hold_s: float = 5.0, hold_bytes: int = 2 << 30,
                 backend: str | None = None, on_release=None, remember: int = 50000, fold_db: float = -25.0, receiver: dict | None = None,
                 tighten: bool | None = None, tighten_level: str | None = None):
        self.library = library or load_library(None, str(DEFAULT_LIBRARY))
        cfg = config or LiveConfig()
        cfg.tighten = cfg.tighten if tighten is None else bool(tighten)      # (pipeline.live_tight; `config` says the same)
        cfg.tighten_level = tighten_level or cfg.tighten_level
        cfg.iq_horizon_s = min(hold_s, cfg.iq_horizon_s or hold_s)
        if receiver is not None:                           # {"core:hw": "USRP N320", "core:serial": ...}: the message does not say which radio it is
            cfg.receiver = dict(receiver)
        self.live = LiveClassifier(self.library, ledger=ledger, config=cfg)
        self.live.whole_band = False
        if ledger is not None:                             # stream time goes on from where the saved ledger ended
            self.live.now = max((e.last_seen for e in ledger.entries.values()), default=0.0)
        self.center_hz, self.snipper, self.cols = center_hz, snipper or SnipperConfig(), int(detector_cols)
        self.hold_s, self.hold_bytes, self.backend, self.on_release, self.fold_db = hold_s, hold_bytes, backend, on_release, fold_db
        self.tuned: dict[int, _Tuned] = {}
        self._span: dict[int, list] = {}
        self.labels: dict[int, SnippetLabel] = {}          # detection id -> what was last said of it
        self._order: deque = deque()
        self._of_entry: dict[str, set] = {}                # entry -> the detections that carry it
        self._sig: dict[str, tuple] = {}
        self._fresh: set = set()
        self._mirrors: deque = deque()                     # frames of frequency-mode boxes with another at the mirrored place, not asked yet: (_Tuned, [(id, place)])
        self._mirror_credit = 0.0                          # seconds the questions may still take
        self._image_of: dict[int, im.Copy] = {}            # detection id -> of what it is the receiver's image
        self._images_new: list = []                        # ... those not reported by `changes` yet
        self.boxes_asked_s = 0.0
        self._image_label = next((e["label"] for e in self.library["entries"] if e.get("id") == im.ENTRY), im.ENTRY)
        self.remember = int(remember)
        self.stats = Counter()

    # ------------------------------------------------------------------ in
    def feed(self, batch) -> list[SnippetLabel]:
        """Take a batch (messages.batch_of: a SnippetBatchMessage, an object like one, or dicts). Returns one label per annotation, in the batch's
        order: what the ledger can say now."""
        batch: SnippetBatchMessage = batch_of(batch)
        by: dict = {}
        for i, s in enumerate(batch.snippets):
            by.setdefault((s.channel, s.frame_number), []).append((i, s))
        out: dict = {}
        for ch, fr in sorted(by, key=lambda k: (k[0], k[1]) if not self._goes_back(*k) else (k[0], k[1] + (1 << 60))):
            out.update(self._frame(ch, fr, by[(ch, fr)]))
        self.stats["snippets"] += len(batch.snippets)
        return [x for i in sorted(out) for x in out[i]]

    def _goes_back(self, ch: int, fr: int) -> bool:
        t = self.tuned.get(ch)
        return t is not None and fr < t.last - LATE_FRAMES * max(t.step, 1)

    def _center(self, ch: int, snips: list) -> tuple[float, bool]:
        """(tuned centre, known?) of a frame's snippets."""
        s = snips[0]
        if s.band_center_hz:
            return float(s.band_center_hz), True
        c = self.center_hz.get(ch) if isinstance(self.center_hz, dict) else self.center_hz
        if c:
            return float(c), True
        for s in snips:                                    # a full-rate snippet that is not centred on its box: time-only, its centre is the band's
            a = s.annotations
            if s.decimation == 1 and (len(a) != 1 or abs(0.5 * (a[0].freq_lower_hz + a[0].freq_upper_hz) - s.center_freq_hz) > 1.0):
                return float(s.center_freq_hz), True
        return 0.0, False

    def _guess(self, ch: int, rate: float, lo: float, hi: float) -> float:
        """A centre that holds every box seen: the middle of what was seen, on the detector's column grid (which has an edge at the centre)."""
        sp = self._span.setdefault(ch, [lo, hi])
        sp[0], sp[1] = min(sp[0], lo), max(sp[1], hi)
        t = self.tuned.get(ch)
        if t is not None and t.rate == rate and sp[0] >= t.fc - 0.5 * rate - 1.0 and sp[1] <= t.fc + 0.5 * rate + 1.0:
            return t.fc
        if sp[1] - sp[0] > rate * 1.001:                   # another band: start over
            sp[0], sp[1] = lo, hi
        df = rate / self.cols
        fc = lo + round((0.5 * (sp[0] + sp[1]) - lo) / df) * df
        print(f"note: channel {ch}: no tuned centre given (--center-hz); taking {fc / 1e6:.4f} MHz from the boxes seen", file=sys.stderr)
        return fc

    def _tune(self, ch: int, fr: int, snips: list) -> _Tuned:
        rate = float(snips[0].orig_sample_rate_hz)
        edges = [(a.freq_lower_hz, a.freq_upper_hz) for s in snips for a in s.annotations] or [(snips[0].center_freq_hz,) * 2]
        fc, known = self._center(ch, snips)
        if not known:
            fc = self._guess(ch, rate, min(e[0] for e in edges), max(e[1] for e in edges))
        t = self.tuned.get(ch)
        if t is not None and t.rate == rate and abs(t.fc - fc) < 1.0 and not self._goes_back(ch, fr):
            return t
        if t is not None:
            self.stats["restarts" if t.rate == rate and abs(t.fc - fc) < 1.0 else "retunes"] += 1
            t.src.release_all()
        geo = frame_geometry(rate, self.cols)
        first = min(s.orig_sample_start for s in snips)
        FS = geo["frame_samples"]
        aligned = fr >= 1 and (fr - 1) * FS <= first < fr * FS
        src = SnippetStream(rate, fc, backend=self._backend(), hold_s=self.hold_s, hold_bytes=self.hold_bytes, snipper=self.snipper,
                            fold_db=self.fold_db, on_release=self.on_release, origin=(fr - 1) * FS if aligned else first)
        look = f"argus ch{ch} {fc / 1e6:.4f} MHz {rate / 1e6:g} MSps"
        t = self.tuned[ch] = _Tuned(look, src, self.live.now, rate, fc, geo, aligned)
        return t

    def _backend(self) -> str:
        from ...core.backend import default_xp
        return self.backend or default_xp().__name__

    def _frame(self, ch: int, fr: int, items: list) -> dict:
        t = self._tune(ch, fr, [s for _, s in items])
        FS, src = t.geo["frame_samples"], t.src
        now = lambda f: t.src_t0 + (f * FS - src.origin) / t.rate                                    # noqa: E731
        late = bool(t.last) and fr <= t.last
        if t.last and not late:
            t.steps[fr - t.last] += 1
            t.step = min(k for k, n in t.steps.items() if n >= 0.05 * sum(t.steps.values()))
            if t.aligned:                                  # frames the detector looked at and found empty send nothing: they count all the same
                for f in range(t.last + t.step, min(fr, t.last + 500 * t.step), t.step):
                    self.live.submit([], now(f), t.look)
                    self.stats["empty_frames"] += 1
        frame = []
        for _, s in items:
            iq = s.samples()
            if s.codec and iq is not None and self.on_release is not None:
                self.on_release(s.ref)                     # decoded: the compressed bytes are not needed any more
            frame.append((s.orig_sample_start, iq, s.sample_rate_hz, s.center_freq_hz, [(a.freq_lower_hz, a.freq_upper_hz) for a in s.annotations],
                          s.ref if not s.codec else None))
        if any(f[1] is not None for f in frame) and not src.stats["snippets"]:
            self.live._ebands.pop(t.look, None)            # (a band first seen without samples was taken for one that cannot be searched)
        used = src.add(frame)
        has_iq = src.stats["snippets"] > 0
        end = now(fr) if t.aligned else t.src_t0 + (max(s.orig_sample_start + s.orig_sample_count for _, s in items) - src.origin) / t.rate
        dets, keys, of = [], [], []
        for (i, s), u, f, sn in zip(items, used, frame, src.added):
            t0 = t.src_t0 + (s.orig_sample_start - src.origin) / t.rate
            when, meta = [(0, s.orig_sample_count)] * len(s.annotations), {}
            if f[1] is not None and s.decimation == 1 and abs(s.center_freq_hz - t.fc) < 1.0:              # time-only: the boxes' own times
                when = on_times(f[1], [((a.freq_lower_hz - t.fc) / t.rate, (a.freq_upper_hz - t.fc) / t.rate) for a in s.annotations], t.geo["fft_size"])
                meta = {"times_measured": True}
                when = [(0, s.orig_sample_count) if a.freq_upper_hz - a.freq_lower_hz > MERGED_HZ else w for a, w in zip(s.annotations, when)]
            for k, (a, (u0, u1)) in enumerate(zip(s.annotations, when)):
                dets.append(Detection(a.freq_lower_hz, a.freq_upper_hz, t0 + u0 / t.rate, (u1 - u0) / t.rate, src if has_iq else None, t.src_t0, "recording",
                                      fr, t.geo["bin_hz"], t.geo["row_s"], t.geo["frame_s"], t.look, t.rate, t.fc, meta=dict(meta)))
                keys.append((i, k, s.ref, u))
                of.append(sn)
        self.live.submit(dets, end, t.look, count_frame=not late)
        if self.live.cfg.images and has_iq and (pairs := mirrored_boxes(t, dets, of)):
            self._mirrors.append((t, [(dets[i].det_id, p) for i, p in pairs]))
        self.stats["frames"] += not late
        self.stats["late_frames"] += late
        t.last = max(t.last, fr)
        if src.held_s < 0.9 * self.live.cfg.iq_horizon_s and src.held_bytes > 0.9 * src.hold_bytes:
            self.live.cfg.iq_horizon_s = max(0.1, src.held_s)      # the buffers do not reach back as far as the loop may ask
        out: dict = {}
        for d, (i, k, ref, u) in zip(dets, keys):
            x = SnippetLabel(ref, fr, k, d.f_lo, d.f_hi, round(d.t0, 6), round(d.dur, 6), used=round(u, 3))
            self.labels[d.det_id] = x
            self._order.append(d.det_id)
            self._read(d.det_id, x)
            out.setdefault(i, []).append(x)
        while len(self._order) > self.remember:
            self._drop(self._order.popleft())
        return out

    # ------------------------------------------------------------------ work
    def work(self, budget_s: float) -> dict:
        """Work the backlog for about this long (LiveClassifier.step: one item may run over, and the next calls pay it back)."""
        t0 = time.perf_counter()
        self._mirror_credit = min(self._mirror_credit, 0.0) + BOXES_SHARE * budget_s
        while self._mirrors and self._mirror_credit > 0:   # (one frame may run over; the next calls pay it back)
            t1 = time.perf_counter()
            self._ask_boxes(*self._mirrors.popleft())
            self._mirror_credit -= time.perf_counter() - t1
            self.boxes_asked_s += time.perf_counter() - t1
        return self.live.step(max(0.0, budget_s - (time.perf_counter() - t0)))

    def _ask_boxes(self, t: _Tuned, here: list) -> None:
        """Which of these boxes of one frame [(detection id, place)] are the receiver's image of another one of it?"""
        for (i, (a, b, off, w)), m in zip(here, im.compare(t.src, [p for _, p in here])):
            self.stats["image_boxes_asked"] += m is not None
            if im.is_image(m, im.SAME) and i in self.labels:
                self._image_of[i] = im.Copy("", a, b, t.fc + off - 0.5 * w, t.fc + off + 0.5 * w, False, t.fc - off, t.fc, db=-m[0], share=m[1], twin=False)
                self._images_new.append(i)
                self.stats["image_boxes"] += 1

    def warm_up(self, rate: float, fc: float) -> float:
        """Compile what the loop runs on the device for this band, on a second of noise cut into snippets."""
        src = SnippetStream(rate, fc, backend=self._backend(), hold_s=1e9, snipper=self.snipper)
        src.n = src._ch.n = src.n_total = int(rate)
        rng = np.random.default_rng(1)
        frame = []
        for k, D in enumerate((1, 3, 12, 30, 48, 80, 200, 500)):
            n = int(0.1 * rate / D)
            iq = src._ch.xp.asarray((rng.standard_normal(2 * n, dtype=np.float32)).view(np.complex64))
            bw = 0.8 * rate / D
            f = fc if D == 1 else fc + (k / 8.0 - 0.45) * rate
            frame.append((int(0.0137 * rate) + (int(0.1 * rate) if D == 1 else 0), iq, rate / D, f, [(f - 0.5 * bw, f + 0.5 * bw)], None))
        src.add(frame)
        s = self.live.warm_up(src)
        src.release_all()
        src.free()
        return s

    # ------------------------------------------------------------------ labels
    def _read(self, i: int, x: SnippetLabel) -> bool:
        """Bring a label up to what the ledger says; True when that changed it."""
        lab = self.live.label_of(i)
        if lab is None:
            return False
        es = [self.live.ledger.entries[e] for e in lab.explained_by if e in self.live.ledger.entries]
        e = es[0] if es else None
        old = (x.label, x.level, x.payload, x.entry, x.final, x.confidence, len(x.identity), x.basis, x.contains, x.children)
        text, level, conf = lab.label, lab.entry_level, lab.confidence
        if e is not None and lab.status != "own_decode" and len(lab.explained_by) == 1:         # the entry may have come further since
            text = "signal" if e.level < Level.CANDIDATE else "~" + e.label
            level, conf = e.level.name.lower(), min(e.confidence, 0.95) if e.level >= Level.CANDIDATE else 0.0
        x.label, x.level, x.confidence = text, LEVELS[level], round(float(conf), 3)
        x.payload = e.payload if e is not None and e.level >= Level.VERIFIED else "not_attempted"
        x.identity = {k: v for k, v in e.identity.items() if k in LABEL_IDENTITY} if e is not None else {}
        x.waveform = e.waveform_id if e is not None else ""
        x.also = list(lab.coresident)
        x.contains = [{"waveform": w, "level": lv, "events": n} for w, lv, n in lab.contains]
        x.final = lab.status == "dropped" or (e.state != "pending" if e is not None else lab.status == "explained")       # (explained by no entry: open by the rule of live_names)
        x.basis = self.live.basis(i, x.f_lo_hz, x.f_hi_hz)
        x.children = [{**{k: v for k, v in c.items() if k not in _PLACE}, "level": LEVELS[c["level"]], **{n: round(c[k], p) for k, (n, p) in _PLACE.items()}} for c in self.live.tight_of(i)]
        c = self._image_of.get(i)
        if c is not None and lab.status != "own_decode":   # a box of its own mind: whatever is on its channel, this is an image
            guess = self.live.cfg.guesses
            x.label, x.level, x.confidence = ("~" + self._image_label, "best guess", GUESS) if guess else ("signal", "open detection", 0.0)
            x.payload, x.identity, x.waveform, x.also, x.final, x.evidence, x.basis, e = "not_attempted", {}, "", [], True, c.why(), "", None
            x.children = []
        x.basis = snippet_basis(x)
        eid = e.eid if e is not None else ""
        if eid != x.entry or i not in self._of_entry.get(eid, ()):
            self._of_entry.get(x.entry, set()).discard(i)
            if eid:
                self._of_entry.setdefault(eid, set()).add(i)
            x.entry = eid
        return old != (x.label, x.level, x.payload, x.entry, x.final, x.confidence, len(x.identity), x.basis, x.contains, x.children)

    def changes(self) -> list[SnippetLabel]:
        """The labels that changed since the last call (whatever raised, merged or settled an entry changes the labels of its detections)."""
        sig = {e.eid: (e.level, e.label, e.state, e.payload, e.confidence, len(e.identity)) for e in self.live.ledger.entries.values()}
        moved = [i for i, s in self._sig.items() if sig.get(i) != s] + [i for i in sig if i not in self._sig]
        moved += [i for i in self._of_entry if i not in sig and i not in self._sig]      # opened and folded into another between two calls (phase 19L: their boxes stayed open)
        self._sig = sig
        out = []
        for i in self.live.pop_tight():
            if i in self.labels and self._read(i, self.labels[i]):
                out.append(self.labels[i])
        for i in self.live.pop_guessed():                  # (a guess may name a box that another entry's id stands first on)
            if i in self.labels and self._read(i, self.labels[i]):
                out.append(self.labels[i])
        for i in self._images_new:
            if i in self.labels and self._read(i, self.labels[i]):
                out.append(self.labels[i])
        self._images_new = []
        for eid in moved:
            for i in list(self._of_entry.get(eid, ())):
                if i in self.labels and self._read(i, self.labels[i]):
                    out.append(self.labels[i])
            if eid not in sig and not self._of_entry.get(eid):
                self._of_entry.pop(eid, None)
        return out

    def _drop(self, i: int) -> None:
        x = self.labels.pop(i, None)
        self._image_of.pop(i, None)
        self.live.labels.pop(i, None)
        if x is not None:
            self._of_entry.get(x.entry, set()).discard(i)
            if (m := self.live._members.get(x.entry)) and i in m:
                m.remove(i)

    def summary(self) -> dict:
        c = Counter(x.level for x in self.labels.values())
        return {"now_s": round(self.live.now, 3), "entries": Counter(e.level.name.lower() for e in self.live.ledger.entries.values()),
                "labels": dict(c), "stats": dict(self.stats), "bands": {t.look: {**t.src.stats, "held_s": round(t.src.held_s, 3), "held_mb": round(t.src.held_bytes / 1e6, 1)}
                                                                         for t in self.tuned.values()}}


MARGIN = 0.1 * 10.0 ** (im.MARGIN_DB / 10.0)     # of the energy of a box that could be an image, in the box at the mirrored place: less than MARGIN_DB, because a
                                             # box's energy counts what lies beside the emission in it


def mirrored_boxes(t: _Tuned, dets: list, snips: list) -> list[tuple[int, tuple]]:
    """The boxes of one frame's cut-outs that have another box, of much more energy, at the frequency mirrored about the tuned centre at the same time:
    [(which, the place pipeline.images.compare is asked about)]. `snips`: the stream's snippet of each. None in time-only mode."""
    if t.src.whole_only() or len(dets) < 2:
        return []
    f0, f1 = np.array([d.f_lo - t.fc for d in dets]), np.array([d.f_hi - t.fc for d in dets])
    a, b = np.array([d.t0 for d in dets]), np.array([d.t0 + d.dur for d in dets])
    held = np.minimum(f1[:, None], -f0[None, :]) - np.maximum(f0[:, None], -f1[None, :]) >= 0.25 * (f1 - f0)[:, None]      # (two boxes may hold a channel)
    held &= (a[:, None] < b[None, :]) & (b[:, None] > a[None, :])
    held &= (np.abs(f0 + f1) > f1 - f0)[:, None]                                                                         # (a box over the centre is its own mirror)
    held &= np.array([s is not None for s in snips])[:, None] & np.array([s is not None for s in snips])[None, :]
    near = np.flatnonzero(held.any(axis=0) | held.any(axis=1))
    if not len(near):
        return []
    e = np.zeros(len(dets))
    e[near] = t.src.energies([snips[i] for i in near])
    held &= e[None, :] >= MARGIN * e[:, None]
    return [(int(i), (dets[i].t0 - t.src_t0, dets[i].t0 + dets[i].dur - t.src_t0, 0.5 * float(f0[i] + f1[i]), float(f1[i] - f0[i])))
            for i in np.flatnonzero(held.any(axis=1))]


def restart_ledger(path):
    """A saved ledger to go on from. Entries that were still being worked lost their samples with the process: those not verified yet are
    dropped (they come back with their next detection), verified ones wait for a longer search as before."""
    from ...pipeline.ledger import Ledger
    led = Ledger.load(path)
    led.resume()
    return led


# =========================================================================================== what to ask the snipper for
@dataclass
class CutRequest:
    """What the classifier would ask ARGUS's snipper for (a proposal: docs/ARGUS_BRIDGE.md; nothing in ARGUS answers it yet)."""

    channel: int
    f_center_hz: float
    width_hz: float                          # to keep, neighbours' roll-off included
    duration_s: float
    waveform: str
    reason: str


def wanted_cuts(loop: StreamLoop, most: int = 8) -> list[CutRequest]:
    """The cuts that would help most now: channels verified and not confirmed, then boxes whose best guess was never verified; last, for what was verified or
    confirmed without an answer to whether it is the receiver's image (phase 18I), the mirrored band. That one is asked for last because the detector
    saw nothing there: an image's original is 20 dB stronger than the image and is hardly missed."""
    out = []
    for ch, t in loop.tuned.items():
        for eid, (f, w) in loop.live.unasked.items():
            e = loop.live.ledger.entries.get(eid)
            if e is not None and e.look == t.look and e.level >= Level.VERIFIED:
                out.append((1, -e.detections, CutRequest(ch, f, 2.0 * w, 0.25, e.waveform_id, f"{e.eid} at {e.fc / 1e6:.3f} MHz: is it the receiver's image? "
                                                         "nothing was delivered at the mirrored frequency")))
        for e in loop.live.ledger.entries.values():
            w = e.waveform_id or (e.waveforms[0] if e.waveforms else "")
            v = registry.verifier(w) if w else None
            if v is None or e.look != t.look or e.level >= Level.CONFIRMED or min(e.level, e.stage_level) < Level.CANDIDATE or e.kind == "sibling":
                continue
            if e.level == Level.VERIFIED and registry.demodulator(w) is None:
                continue
            s = max(0.25, 4.0 * float(getattr(v, "min_duration_s", 0.0) or 0.0))
            out.append((-int(e.level), -e.detections, CutRequest(ch, e.fc, 2.0 * float(v.bandwidth_hz), s, w,
                                                                 "verified, not confirmed" if e.level == Level.VERIFIED else "best guess, not verified")))
    return [x[2] for x in sorted(out, key=lambda x: x[:2])[:most]]


__all__ = ["CutRequest", "LEVELS", "SnippetLabel", "StreamLoop", "restart_ledger", "wanted_cuts"]
