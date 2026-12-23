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
"""
from __future__ import annotations

import sys
from collections import Counter, deque
from dataclasses import asdict, dataclass, field

import numpy as np

from ...core import registry
from ...core.library import DEFAULT_LIBRARY, load_library
from ...core.types import Level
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
MERGED_HZ = 25e6                             # a box wider than this holds several emitters, or a carrier with little traffic: no one burst in it is its time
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
    final: bool = False                      # no work is pending for it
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
                 backend: str | None = None, on_release=None, remember: int = 50000, fold_db: float = -25.0, receiver: dict | None = None):
        self.library = library or load_library(None, str(DEFAULT_LIBRARY))
        cfg = config or LiveConfig()
        cfg.iq_horizon_s = min(hold_s, cfg.iq_horizon_s or hold_s)
        if receiver is not None:                           # {"core:hw": "USRP N320", "core:serial": ...}: the message does not say which radio it is
            cfg.receiver = dict(receiver)
        self.live = LiveClassifier(self.library, ledger=ledger, config=cfg)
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
        dets, keys = [], []
        for (i, s), u, f in zip(items, used, frame):
            t0 = t.src_t0 + (s.orig_sample_start - src.origin) / t.rate
            when = [(0, s.orig_sample_count)] * len(s.annotations)
            if f[1] is not None and s.decimation == 1 and abs(s.center_freq_hz - t.fc) < 1.0:              # time-only: the boxes' own times
                when = on_times(f[1], [((a.freq_lower_hz - t.fc) / t.rate, (a.freq_upper_hz - t.fc) / t.rate) for a in s.annotations], t.geo["fft_size"])
                when = [(0, s.orig_sample_count) if a.freq_upper_hz - a.freq_lower_hz > MERGED_HZ else w for a, w in zip(s.annotations, when)]
            for k, (a, (u0, u1)) in enumerate(zip(s.annotations, when)):
                dets.append(Detection(a.freq_lower_hz, a.freq_upper_hz, t0 + u0 / t.rate, (u1 - u0) / t.rate, src if has_iq else None, t.src_t0, "recording",
                                      fr, t.geo["bin_hz"], t.geo["row_s"], t.geo["frame_s"], t.look, t.rate, t.fc))
                keys.append((i, k, s.ref, u))
        self.live.submit(dets, end, t.look, count_frame=not late)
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
        return self.live.step(budget_s)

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
        lab = self.live.labels.get(i)
        if lab is None:
            return False
        es = [self.live.ledger.entries[e] for e in lab.explained_by if e in self.live.ledger.entries]
        e = es[0] if es else None
        old = (x.label, x.level, x.payload, x.entry, x.final, x.confidence, len(x.identity))
        text, level, conf = lab.label, lab.entry_level, lab.confidence
        if e is not None and lab.status != "own_decode" and len(lab.explained_by) == 1:         # the entry may have come further since
            text = "signal" if e.level < Level.CANDIDATE else "~" + e.label
            level, conf = e.level.name.lower(), min(e.confidence, 0.95) if e.level >= Level.CANDIDATE else 0.0
        x.label, x.level, x.confidence = text, LEVELS[level], round(float(conf), 3)
        x.payload = e.payload if e is not None and e.level >= Level.VERIFIED else "not_attempted"
        x.identity = {k: v for k, v in e.identity.items() if k in LABEL_IDENTITY} if e is not None else {}
        x.waveform = e.waveform_id if e is not None else ""
        x.also = list(lab.coresident)
        x.final = lab.status == "dropped" or (e is not None and e.state != "pending")
        eid = e.eid if e is not None else ""
        if eid != x.entry or i not in self._of_entry.get(eid, ()):
            self._of_entry.get(x.entry, set()).discard(i)
            if eid:
                self._of_entry.setdefault(eid, set()).add(i)
            x.entry = eid
        return old != (x.label, x.level, x.payload, x.entry, x.final, x.confidence, len(x.identity))

    def changes(self) -> list[SnippetLabel]:
        """The labels that changed since the last call (whatever raised, merged or settled an entry changes the labels of its detections)."""
        sig = {e.eid: (e.level, e.label, e.state, e.payload, e.confidence, len(e.identity)) for e in self.live.ledger.entries.values()}
        moved = [i for i, s in self._sig.items() if sig.get(i) != s] + [i for i in sig if i not in self._sig]
        self._sig = sig
        out = []
        for i in self.live.pop_guessed():                  # (a guess may name a box that another entry's id stands first on)
            if i in self.labels and self._read(i, self.labels[i]):
                out.append(self.labels[i])
        for eid in moved:
            for i in list(self._of_entry.get(eid, ())):
                if i in self.labels and self._read(i, self.labels[i]):
                    out.append(self.labels[i])
            if eid not in sig and not self._of_entry.get(eid):
                self._of_entry.pop(eid, None)
        return out

    def _drop(self, i: int) -> None:
        x = self.labels.pop(i, None)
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
    """The cuts that would help most now: channels verified and not confirmed, then boxes whose best guess was never verified."""
    out = []
    for ch, t in loop.tuned.items():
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
