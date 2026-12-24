"""One entry for a caller that must not wait: `classify_batch(batch)`.

    from nacw.integrations.argus import ArgusClassifier
    clf = ArgusClassifier(center_hz=2437e6)
    result = clf.classify_batch(batch)          # under a millisecond or a few: a look at the ledger, no measurement, no decode
    result.snippets[0].label, .level            # what the ledger can say now
    clf.updates()                               # labels given earlier that have changed since
    clf.close()

`classify_batch` puts the batch into a queue and answers from the ledger as it stands. One worker thread takes the batches in and works the backlog
(loop.StreamLoop), at most `budget_fraction` of the time. A box the ledger knows gets its label at once; a new one is an "open detection" until the
worker has something to say, which `updates()` (or the `on_update` callback, called from the worker) delivers.

**Buffers.** Nothing is copied. The samples of a snippet are read later, by the worker, so the caller must leave them alone until they are free. A
buffer is free when its `owner` has been let go of (a Python object, a capsule around a shared_ptr: its destructor runs) or, the same moment, when
`on_release(ref)` is called. That happens when the samples are `hold_s` old, when more than `hold_bytes` are held (the oldest first), when a band
is left, and at close(); always after the device work that reads them has finished. Batches that arrive while more than `max_queue` wait are
refused as a whole (`result.accepted` False, their buffers are free at once): the loop is behind, and says so.

`configure()`, `classify_batch()` and `shutdown()` at module level drive one shared classifier, which is all an embedded interpreter has to call.
"""
from __future__ import annotations

import sys
import threading
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass, field

from ...core import stage_engine
from ...core.annotation import snippet_basis
from ...core.types import Level
from ...pipeline.live_basis import of_place
from .loop import LABEL_IDENTITY, LEVELS, SnippetLabel, StreamLoop
from .messages import CODECS, SnippetBatchMessage, UnsupportedCodec, batch_of

ORDER = {v: i for i, v in enumerate(LEVELS.values())}


@dataclass
class SnippetResult:
    """The answer for one snippet: its best-supported annotation's label, and every annotation's."""

    ref: object
    label: str = "signal"
    level: str = "open detection"
    confidence: float = 0.0
    payload: str = "not_attempted"
    identity: dict = field(default_factory=dict)
    waveform: str = ""
    entry: str = ""
    boxes: list = field(default_factory=list)              # [SnippetLabel], one per annotation


@dataclass
class BatchResult:
    frame_number: int
    snippets: list
    accepted: bool = True
    queued: int = 0                                        # batches that wait for the worker


class _View:
    """What the ledger says of a box, for the calling thread: made by the worker, replaced as a whole, never changed."""

    def __init__(self, loop: StreamLoop | None = None):
        self.index = self.merged = None
        self.carriers: list = []
        if loop is None:
            return
        led = loop.live.ledger
        self.index = led.footprint_index()
        self.merged = dict(led.merged)
        self.entries = dict(led.entries)
        self.tol = led.tol
        self.carriers = [e for e in self.entries.values() if e.carrier and e.level >= Level.VERIFIED]

    def say(self, x: SnippetLabel, bin_hz: float) -> SnippetLabel:
        if self.index is None:
            return x
        lo, hi = x.f_lo_hz, x.f_hi_hz
        es = [e for e in self.index.match(lo, hi, bin_hz)[0] if e.state != "pending" or e.level >= Level.CANDIDATE]
        text = None
        if not es and (m := self.merged.get((round(lo), round(hi)))):
            es = [self.entries[i] for i in m["entries"] if i in self.entries]
            text = (m["label"], m["level"]) if len(es) > 1 else None
        if not es:
            es = [e for e in self.carriers if e.in_carrier(lo, hi, bin_hz, self.tol)]
        if not es:
            return x
        e = max(es, key=lambda e: (int(e.stage_level), int(e.level), e.detections))
        if e.level >= Level.CANDIDATE:
            x.label, x.level, x.confidence = "~" + (text[0] if text else e.label), LEVELS[text[1] if text else e.level.name.lower()], round(min(e.confidence, 0.95), 3)
            x.payload = e.payload if e.level >= Level.VERIFIED else "not_attempted"
            x.identity = {k: v for k, v in dict(e.identity).items() if k in LABEL_IDENTITY}
            x.basis = of_place(es, lo, hi) if e.level >= Level.VERIFIED else ""
        x.basis = snippet_basis(x)
        x.waveform, x.entry, x.final = e.waveform_id, e.eid, e.state != "pending"
        return x


class ArgusClassifier:
    def __init__(self, library: dict | None = None, *, budget_fraction: float = 0.5, max_queue: int = 64, on_update=None, slice_s: float = 0.02,
                 stages: str | None = None, warm_up: tuple | None = None, start: bool = True, **loop_args):
        """`loop_args`: StreamLoop's (center_hz, snipper, ledger, hold_s, hold_bytes, on_release, ...). `warm_up`: (rate, centre) to compile for before
        the first batch (some seconds)."""
        self.on_release = loop_args.pop("on_release", None)
        self.loop = StreamLoop(library, on_release=self._released, **loop_args)
        self.budget_fraction, self.max_queue, self.on_update, self.slice_s, self.stages = float(budget_fraction), int(max_queue), on_update, float(slice_s), stages
        self.stats: Counter = Counter()
        self.last_error = ""
        self._cv = threading.Condition()
        self._in: deque = deque()
        self._out: dict = {}
        self._view = _View()
        self._stop = False
        self._idle = threading.Event()
        self.warm_up_s = self.loop.warm_up(*warm_up) if warm_up else 0.0
        self._thread = threading.Thread(target=self._run, name="nacw-argus", daemon=True)
        if start:
            self._thread.start()

    # ------------------------------------------------------------------ the caller's side
    def classify_batch(self, batch) -> BatchResult:
        batch: SnippetBatchMessage = batch_of(batch)
        for s in batch.snippets:                           # refused here, by name, not later in a thread nobody watches
            if s.codec and s.codec not in CODECS + ("none", "cf32_le"):
                raise UnsupportedCodec(f"snippet codec {s.codec!r}: known are {', '.join(CODECS)}")
        view, out = self._view, []
        for s in batch.snippets:
            bin_hz = s.orig_sample_rate_hz / self.loop.cols
            bx = [view.say(SnippetLabel(s.ref, s.frame_number, k, a.freq_lower_hz, a.freq_upper_hz, s.orig_sample_start / s.orig_sample_rate_hz,
                                        s.orig_sample_count / s.orig_sample_rate_hz), bin_hz) for k, a in enumerate(s.annotations)]
            b = max(bx, key=lambda x: (ORDER[x.level], x.confidence), default=None)
            out.append(SnippetResult(s.ref, *((b.label, b.level, b.confidence, b.payload, b.identity, b.waveform, b.entry) if b else ()), boxes=bx))
        with self._cv:
            full = self._stop or len(self._in) >= self.max_queue
            if not full:
                self._in.append(batch)
                self._idle.clear()
                self._cv.notify()
            n = len(self._in)
        self.stats["batches"] += 1
        self.stats["refused"] += full
        if full:
            for s in batch.snippets:
                self._released(s.ref)
        return BatchResult(batch.frame_number, out, not full, n)

    def updates(self) -> list[SnippetLabel]:
        """The labels that changed since the last call, newest state of each once."""
        with self._cv:
            out, self._out = list(self._out.values()), {}
        return out

    def wait(self, timeout: float | None = None) -> bool:
        """Until every batch given so far is taken in and nothing is left to work (tests, tools; a graph never calls it)."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        """Stop the worker and let go of every buffer."""
        with self._cv:
            self._stop = True
            self._cv.notify()
        if self._thread.is_alive():
            self._thread.join()
        while self._in:
            for s in self._in.popleft().snippets:
                self._released(s.ref)
        for t in self.loop.tuned.values():
            t.src.release_all()

    def _released(self, ref) -> None:
        self.stats["released"] += 1
        if self.on_release is not None and ref is not None:
            self.on_release(ref)

    # ------------------------------------------------------------------ the worker's
    def _run(self) -> None:
        mark, shown = time.perf_counter(), 0.0
        while True:
            with self._cv:
                if not self._in and self._idle.is_set() and not self._stop:
                    self._cv.wait(0.25)
                if self._stop:
                    return
                todo = [self._in.popleft() for _ in range(len(self._in))]
            fed = False
            try:
                with stage_engine.engine(self.stages):
                    todo.reverse()
                    while todo:                            # (no name may keep a batch: its owners are let go of with the samples)
                        self._keep(self.loop.feed(todo.pop()))
                        fed = True
                    now = time.perf_counter()
                    done = self.loop.work(min(now - mark, 1.0) * self.budget_fraction)
                    mark = now
                    if fed or time.perf_counter() - shown > 0.05:
                        self._keep(self.loop.changes())
                        self._view = _View(self.loop)
                        shown = time.perf_counter()
                    if not done["items"]:
                        if self.loop.live.idle() and not self._in:
                            self._keep(self.loop.changes())
                            self._view = _View(self.loop)
                            self._idle.set()
                        else:
                            time.sleep(self.slice_s / 4)
            except Exception as ex:  # noqa: BLE001  one bad batch must not end the classifier: said once per kind, counted always
                self.stats["errors"] += 1
                msg = f"{type(ex).__name__}: {ex}"
                if msg != self.last_error:
                    self.last_error = msg
                    traceback.print_exc(file=sys.stderr)
                time.sleep(self.slice_s)

    def _keep(self, labels: list) -> None:
        if not labels:
            return
        with self._cv:
            for x in labels:
                self._out[(x.ref, x.frame, x.annotation, x.f_lo_hz)] = x
            while len(self._out) > 100000:                 # nobody collects them
                self._out.pop(next(iter(self._out)))
        if self.on_update is not None:
            self.on_update(labels)


# =========================================================================================== one shared classifier
_shared: ArgusClassifier | None = None


def configure(**kw) -> ArgusClassifier:
    """(Re)create the shared classifier. `center_hz` and the snipper's own settings are worth giving: the message carries neither. `ledger_in`: a saved
    ledger to start from; `snipper`: a dict of the `signal_snipper:` settings that shape the samples."""
    global _shared
    shutdown()
    if (p := kw.pop("ledger_in", None)):
        from .loop import restart_ledger
        kw["ledger"] = restart_ledger(p)
    if isinstance(kw.get("snipper"), dict):
        from .snipper import SnipperConfig
        kw["snipper"] = SnipperConfig(**kw["snipper"])
    _shared = ArgusClassifier(**kw)
    return _shared


def classify_batch(batch) -> BatchResult:
    """The shared classifier's answer for a batch (created with the defaults when configure() was not called)."""
    return (_shared or configure()).classify_batch(batch)


def updates() -> list[SnippetLabel]:
    return _shared.updates() if _shared is not None else []


def shutdown(ledger_out: str | None = None) -> None:
    global _shared
    if _shared is not None:
        _shared.close()
        if ledger_out:
            _shared.loop.live.ledger.save(ledger_out)
        _shared = None


__all__ = ["ArgusClassifier", "BatchResult", "SnippetResult", "classify_batch", "configure", "shutdown", "updates"]
