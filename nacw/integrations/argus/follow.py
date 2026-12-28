"""`nacw argus-follow <sink folder>`: the classifier beside ARGUS as it runs today.

The demo's classifier is a process that follows the folder the file sink writes to (rt_decode_daemon.py), so that it can change without
rebuilding the application. This is that process with the live loop in it. The sink's files are only read. It writes, into `--out`:

    ledger.json, ledger.csv        what is on each channel; replaced as a whole when it changed, at most every --flush-s
    labels.jsonl                   one line per label, appended when it is given and again whenever it changes: the last line for a (file,
                                   annotation) holds
    labels/<file>.sigmf-meta       the same as SigMF: the sink's own annotations with the label in core:label and the rest in nacw:*, for a
                                   labelling tool. The sink's metadata stays as it is
    state.json                     how far the folder was read, for a restart
    summary.json                   counts and latencies, at the end
    --metrics-out <file>           the file the demo's dashboard polls (`decode_metrics_json`), in its own format: up to 16 markers, one per
                                   channel seen last

A label says waveform, level, confidence, payload state and the identity codes of infrastructure (loop.LABEL_IDENTITY); no names, no device
addresses and no decoded content.

One frame's snippets are submitted together, when a later frame's file appears or nothing has come for --settle-s. The loop is given the wall time that
passes, times --budget-fraction, in slices of 30 ms, and looks into the folder between them (one search may run longer).
"""
from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from ...core import annotation, stage_engine
from ...core.library import DEFAULT_LIBRARY, load_library
from ...core.types import Level
from ...pipeline.scheduler import LiveConfig
from .loop import SnippetLabel, StreamLoop, restart_ledger
from .messages import SnippetBatchMessage
from .sink import DATA, META, NotReady, read_file, tuned_centre
from .snipper import SnipperConfig

SLICE_S = 0.03
CHANNEL = re.compile(r"_ch(\d+)_(?:f\d+_s\d+|pack\d+)$")
# the classes the dashboard has colours for (spectrogram_visualization.cu, class_color_table), by waveform
FAMILY = {"PSK": ("wifi_80211b_dsss", "ieee802154_oqpsk", "mode_s_adsb_1090", "p25_phase2", "vdl2"), "QAM": ("atsc_tv",),
          "OFDM": ("atsc3", "cv2x", "lte", "nr_", "nbiot", "wifi", "hd_radio", "dji_", "drone_wifi", "remote_id_wifi", "wfb_"), "FSK": ("fm_", "noaa", "bluetooth", "ble", "p25", "dmr", "nxdn", "ysf", "dstar", "aprs", "packet_", "mdc", "ais", "lmr_analog", "flex", "pocsag", "dect", "uat", "itron", "ism900", "zwave", "wisun", "landis", "nordic_esb", "eas", "acars", "remote_id_astm", "analog_video", "radiosonde")}
FAMILY_V2 = {"nr5g": ("nr_",), "ble": ("bluetooth_le", "ble_"), "bfm": ("fm_broadcast",), "he": ("wifi_he",)}


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Follower:
    def __init__(self, folder: Path, out: Path, loop: StreamLoop, *, budget_fraction: float = 1.0, poll_s: float = 0.02, settle_s: float = 0.05,
                 flush_s: float = 1.0, sidecars: bool = True, metrics_out: Path | None = None, marker: str = "label", resume: dict | None = None,
                 center_hz: float | None = None, once: bool = False):
        self.folder, self.out, self.loop = Path(folder), Path(out), loop
        self.budget_fraction, self.poll_s, self.settle_s, self.flush_s, self.once = budget_fraction, poll_s, settle_s, flush_s, once
        self.sidecars, self.metrics_out, self.marker = sidecars, metrics_out, marker
        self.center_hz = center_hz or tuned_centre(self.folder)
        self.out.mkdir(parents=True, exist_ok=True)
        if sidecars:
            (self.out / "labels").mkdir(exist_ok=True)
        self.known: dict[str, int] = {}                    # metadata file -> modification time it was read at
        self.waiting: dict[str, float] = {}                # not complete yet -> first seen
        self.mark = int((resume or {}).get("mark_ns", 0))
        self.done_ns = self.mark
        self.pend: deque = deque()                         # [(channel, frame, snippets, arrival)] in the sink's order
        self.stats: Counter = Counter()
        self.t0 = time.time()
        self.run_info = annotation.run_info("nacw argus-follow", loop.library, {"stages": stage_engine.current_engine()},
                                            {"live": True, "split_wide": loop.live.cfg.split_wide, "guesses": loop.live.cfg.guesses, **({"tighten": loop.live.cfg.tighten_level} if loop.live.cfg.tighten else {})},
                                            annotation.SCHEMA_VERSION if loop.live.cfg.tighten else annotation.SCHEMA_BOXES)
        self.arrived: dict = {}                            # (file, annotation) -> arrival, wall
        self.first: dict = {}                              # ... -> seconds to the first label better than "open detection"
        self.last: dict = {}                               # ... -> seconds to its last change
        self.said: dict = {}                               # ... -> SnippetLabel
        self.dirty: set = set()                            # files whose sidecar is behind
        self.log = open(self.out / "labels.jsonl", "a", buffering=1 << 16)
        self._full_scan = self._flushed = 0.0
        self._ledger_key = None
        self.stop = False
        self.feed_s: list = []                             # arrival -> submitted, per snippet

    # ------------------------------------------------------------------ the folder
    def poll(self) -> int:
        """Read what is new. Returns the snippets read."""
        now = time.monotonic()
        full = now - self._full_scan > 2.0                 # an application started again writes the same names: look at the times too, now and then
        if full:
            self._full_scan = now
        new = []
        try:
            with os.scandir(self.folder) as it:
                for d in it:
                    if d.name.endswith(META) and not d.name.endswith(".source" + META) and (full or d.name not in self.known):
                        data = self.folder / (d.name[: -len(META)] + DATA)
                        try:
                            st = d.stat(follow_symlinks=False)
                            t = os.lstat(data).st_mtime_ns if data.is_symlink() or data.exists() else st.st_mtime_ns
                        except OSError:
                            continue
                        if self.known.get(d.name) == t or t <= self.mark:
                            self.known.setdefault(d.name, t)
                            continue
                        new.append((t, d.name, st.st_mtime_ns))
        except FileNotFoundError:
            return 0
        if full:
            self.waiting = {k: v for k, v in self.waiting.items() if k not in self.known}
        n = 0
        for t, name, arrived in sorted(new):
            try:
                snips = read_file(self.folder / name, self.center_hz)
            except NotReady as ex:
                since = self.waiting.setdefault(name, now)
                if now - since < 10.0:
                    if self.once:
                        self.known[name] = t
                        self.stats["unreadable_files"] += 1
                    continue
                print(f"warning: {ex}: given up", file=sys.stderr)
                self.stats["unreadable_files"] += 1
                snips = []
            if name in self.known:
                self.stats["rewritten_files"] += 1
            self.known[name] = t
            self.done_ns = max(self.done_ns, t)
            self.waiting.pop(name, None)
            self.stats["files"] += 1
            m = CHANNEL.search(name[: -len(META)])
            ch = int(m.group(1)) if m else 0
            for s in snips:
                s.channel = ch
                key = (ch, s.frame_number)
                slot = self._slot(*key)
                if slot is None:
                    self.pend.append(slot := [ch, s.frame_number, [], time.monotonic()])
                slot[2].append(s)
                slot[3] = time.monotonic()
                for k in range(len(s.annotations)):
                    self.arrived[(s.ref[0], s.ref[1] + k)] = arrived * 1e-9
                n += 1
        self.stats["snippets"] += n
        return n

    def _slot(self, ch: int, frame: int) -> list | None:
        """The waiting frame a snippet belongs to: among the newest of its channel only, because an application started again counts from 1."""
        near = [p for p in self.pend if p[0] == ch][-3:]
        for p in reversed(near):
            if p[1] == frame:
                return p
            if p[1] < frame:
                return None
        return None

    def ready(self) -> list:
        """The frames that are complete: a later one of the same channel is there, or nothing came for settle_s."""
        out, now = [], time.monotonic()
        last = {p[0]: p for p in self.pend}
        keep: deque = deque()
        for p in self.pend:
            if last[p[0]] is not p or now - p[3] >= self.settle_s or self.once or self.stop:
                out.append(p)
            else:
                keep.append(p)
        self.pend = keep
        return out

    # ------------------------------------------------------------------ labels
    def say(self, labels: list[SnippetLabel]) -> None:
        now = time.time()
        for x in labels:
            f, k0 = x.ref
            key = (f, k0 + x.annotation)
            at = self.arrived.get(key, now)
            if x.level != "open detection":
                self.first.setdefault(key, now - at)
            self.last[key] = now - at
            self.said[key] = x
            self.dirty.add(f)
            self.log.write(json.dumps({"file": f, "annotation": key[1], "frame": x.frame, "f_lo_hz": x.f_lo_hz, "f_hi_hz": x.f_hi_hz, "t0_s": x.t0_s,
                                       "dur_s": x.dur_s, **self._fields(x), "after_s": round(now - at, 4)}) + "\n")
        self.stats["label_lines"] += len(labels)

    @staticmethod
    def _fields(x: SnippetLabel) -> dict:
        return {"label": x.label, "level": x.level, "confidence": x.confidence, "payload": x.payload, "waveform": x.waveform, "identity": x.identity,
                "entry": x.entry, "also": x.also, "final": x.final, **({"basis": x.basis} if x.basis else {}), **({"evidence": x.evidence} if x.evidence else {}),
                **({"contains": x.contains} if x.contains else {}), **({"children": x.children} if x.children else {})}

    def _sidecar(self, f: str) -> None:
        try:
            j = json.loads((self.folder / (f + META)).read_text())
        except (OSError, ValueError):
            return                                         # the sink's janitor removed it
        g = {k: v for k, v in j.get("global", {}).items() if not k.startswith("nacw:")}
        g.update({"core:dataset": f + DATA, "nacw:sidecar_of": str(self.folder / (f + META)), "nacw:tool": "nacw argus-follow"})
        annotation.declare(g, self.run_info)
        anns, kids = [], []
        for k, a in enumerate(j.get("annotations", [])):
            b = {q: v for q, v in a.items() if q.startswith("core:") or q.startswith("wfgt:")}
            x = self.said.get((f, k))
            anns.append({**b, **annotation.snippet_fields(x)})      # the same fields as file mode's (docs/ANNOTATIONS.md)
            if x is not None and x.children:
                kids += annotation.snippet_children(x, k, b)
        anns += kids                                       # (behind the detections, whose numbers labels.jsonl names)
        write_atomic(self.out / "labels" / (f + META), json.dumps({"global": g, "captures": j.get("captures", []), "annotations": anns}, indent=1) + "\n")
        self.stats["sidecars"] += 1

    def flush(self, last: bool = False) -> None:
        """The files that are behind: the ledger when it changed, the sidecars, the state."""
        now = time.monotonic()
        if not last and now - self._flushed < self.flush_s:
            return
        self._flushed = now
        self.log.flush()
        led = self.loop.live.ledger
        key = tuple((e.eid, int(e.level), e.state, e.label, len(e.footprints)) for e in led.entries.values())
        if last or key != self._ledger_key:
            self._ledger_key = key
            tmp = self.out / "ledger.json.tmp"
            led.save(tmp)
            os.replace(tmp, self.out / "ledger.json")
            led.to_csv(self.out / "ledger.csv.tmp")
            os.replace(self.out / "ledger.csv.tmp", self.out / "ledger.csv")
            self.stats["ledger_writes"] += 1
            write_atomic(self.out / "state.json", json.dumps({"folder": str(self.folder), "mark_ns": self.done_ns if not self.pend else self.mark}) + "\n")
        if self.sidecars:
            end = time.monotonic() + (0.1 * self.flush_s if not last else 1e9)
            while self.dirty and time.monotonic() < end:
                self._sidecar(self.dirty.pop())
        if self.metrics_out is not None:
            write_atomic(self.metrics_out, json.dumps(self.metrics(), indent=1))
        while len(self.arrived) > 4 * self.loop.remember:
            k = next(iter(self.arrived))
            for d in (self.arrived, self.first, self.last, self.said):
                d.pop(k, None)

    def metrics(self) -> dict:
        """rt_metrics.json as spectrogram_visualization.cu reads it."""
        led = self.loop.live.ledger
        es = sorted((e for e in led.entries.values() if e.level >= Level.CANDIDATE and e.kind != "sibling"), key=lambda e: (-e.last_seen, -int(e.level)))[:16]
        c = Counter(self._mark(e) for e in led.entries.values() if e.level >= Level.VERIFIED)
        return {"snippets_seen": self.stats["snippets"], "snippets_with_frames": sum(x.level in ("verified", "confirmed") for x in self.said.values()),
                "frames_decoded": sum(e.level >= Level.VERIFIED for e in led.entries.values()),
                "frames_crc_ok": sum(e.level == Level.CONFIRMED for e in led.entries.values()), "frames_by_modulation": dict(c),
                "uptime_s": round(time.time() - self.t0, 1), "classify_only": True,
                "recent_decodes": [{"f_hz": e.fc, "mod": self._mark(e), "crc_ok": e.level == Level.CONFIRMED,
                                    "f_lo_hz": e.fc - 0.5 * w, "f_hi_hz": e.fc + 0.5 * w, "age_s": round(max(0.0, self.loop.live.now - e.last_seen), 1)}
                                   for e in es for w in [(e.carrier or e.channel or (0, e.params.bw_hz))[1]]]}

    def _mark(self, e) -> str:
        if self.marker == "label":
            return e.label_text
        for name, heads in (FAMILY_V2 if self.marker == "v2" else FAMILY).items():
            if any(e.waveform_id.startswith(h) for h in heads):
                return name
        return "noise" if self.marker == "v2" and not e.waveform_id else e.label_text

    # ------------------------------------------------------------------ the loop
    def run(self, idle_exit_s: float | None = None) -> dict:
        mark = last_new = time.perf_counter()
        busy = owed = 0.0
        with stage_engine.engine(None):
            while not self.stop:
                n = self.poll()
                for ch, fr, snips, _ in self.ready():
                    w = time.time()
                    labs = self.loop.feed(SnippetBatchMessage(snips, fr, ch))
                    self.feed_s += [w - self.arrived[(s.ref[0], s.ref[1])] for s in snips]
                    self.say(labs)
                    if self.once:                          # a finished folder: the stream's own time is the budget
                        self.loop.work(self.budget_fraction * next(iter(self.loop.tuned.values())).geo["frame_s"])
                        self.say(self.loop.changes())
                now = time.perf_counter()
                if n:
                    last_new = now
                # work in short slices, so that a file never waits long for its first answer; what is owed is carried, at most a second of it
                owed = 0.0 if self.once else min(owed + (now - mark) * self.budget_fraction, 1.0)
                mark = now
                worked = 0
                while True:                                # (a loop in debt takes its budget without working: it is paid back at once)
                    b = min(owed, SLICE_S)
                    owed -= b
                    worked += self.loop.work(b)["items"]
                    if owed <= 0.0 or time.perf_counter() - now >= SLICE_S:
                        break
                busy += time.perf_counter() - now
                self.say(self.loop.changes())
                self.flush()
                if self.once and not self.pend:
                    break
                if idle_exit_s is not None and now - last_new > idle_exit_s and not self.pend:
                    break
                if not worked:
                    time.sleep(self.poll_s)
        for ch, fr, snips, _ in self.ready() if self.stop else ():
            self.say(self.loop.feed(SnippetBatchMessage(snips, fr, ch)))
        self.say(self.loop.changes())
        self.flush(last=True)
        for t in self.loop.tuned.values():
            t.src.release_all()
        s = self.summary(busy)
        write_atomic(self.out / "summary.json", json.dumps(s, indent=1, default=str) + "\n")
        self.log.close()
        return s

    def summary(self, busy: float = 0.0) -> dict:
        q = lambda v: {f"p{p}": round(float(np.percentile(v, p)), 3) for p in (50, 90, 99, 100)} if len(v) else {}      # noqa: E731
        lv = Counter(x.level for x in self.said.values())
        n = max(len(self.said), 1)
        live = self.loop.live
        return {"folder": str(self.folder), "wall_s": round(time.time() - self.t0, 2), "stream_s": round(live.now, 3), "files": self.stats["files"],
                "snippets": self.stats["snippets"], "levels": dict(lv), "share_labelled": round(1.0 - lv["open detection"] / n, 4),
                "share_verified_or_better": round((lv["verified"] + lv["confirmed"]) / n, 4),
                "arrival_to_submitted_s": q(self.feed_s), "arrival_to_first_label_s": q(list(self.first.values())),
                "arrival_to_last_change_s": q([self.last[k] for k in self.first]), "at_once": round(sum(v < 0.1 for v in self.first.values()) / max(len(self.first), 1), 3),
                "work_s": {k: round(v, 3) for k, v in live.seconds.items() if v}, "work_per_stream_s": round(sum(live.seconds.values()) / max(live.now, 1e-9), 3),
                "in_step_s": round(busy, 2), "credit_s": round(live.credit, 3), "still_queued": live.intake_summary()["queued"], "ledger": Counter(e.level.name.lower() for e in live.ledger.entries.values()),
                "stats": dict(self.stats), "loop": self.loop.summary()}


# =========================================================================================== the command
def cmd_follow(a) -> int:
    """Follow the folder ARGUS's file sink writes to, and label its snippets as they appear."""
    folder, out = Path(a.folder).expanduser(), Path(a.out).expanduser()
    if folder.resolve() == out.resolve() or folder.resolve() in out.resolve().parents:
        print("--out must not lie inside the sink's folder", file=sys.stderr)
        return 2
    resume, led = None, None
    if a.ledger_in:
        led = restart_ledger(a.ledger_in)
        st = Path(a.ledger_in).with_name("state.json")
        if st.exists() and not a.reread:
            resume = json.loads(st.read_text())
            resume = resume if resume.get("folder") == str(folder) else None
    center = a.center_hz or tuned_centre(folder)
    loop = StreamLoop(load_library(None, a.library), ledger=led, config=LiveConfig(split_wide=a.split_wide, tighten=not a.no_tighten, tighten_level=a.tighten_level), center_hz=center, hold_s=a.hold_s,
                      hold_bytes=int(a.hold_mb * 1e6), detector_cols=a.cols,
                      snipper=SnipperConfig(a.oversample_percent, a.margin_hz, a.fir_taps))
    if a.warm_up_rate and center:
        s = loop.warm_up(a.warm_up_rate, center)
        if not a.quiet:
            print(f"warm-up {s:.1f} s", flush=True)
    f = Follower(folder, out, loop, budget_fraction=a.budget_fraction, poll_s=a.poll_s, settle_s=a.settle_s, flush_s=a.flush_s, sidecars=not a.no_sidecars,
                 metrics_out=Path(a.metrics_out) if a.metrics_out else None, marker=a.marker, resume=resume, center_hz=center, once=a.once)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(f, "stop", True))
    if a.ready_file:
        Path(a.ready_file).write_text(str(os.getpid()))
    with stage_engine.engine(a.stages):
        s = f.run(a.idle_exit)
    if not a.quiet:
        print(json.dumps({k: s[k] for k in ("wall_s", "stream_s", "snippets", "levels", "share_labelled", "arrival_to_submitted_s", "arrival_to_first_label_s",
                                             "arrival_to_last_change_s", "work_per_stream_s", "ledger")}, indent=1))
        print(f"-> {out / 'ledger.csv'}, {out / 'labels.jsonl'}" + (", " + str(out / "labels") if not a.no_sidecars else ""))
    return 0


def add_follow(sub) -> None:
    import argparse
    ap = sub.add_parser("argus-follow", help="follow the folder ARGUS's file sink writes to and label its snippets live", description=__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="sigmf_file_sink.output_dir")
    ap.add_argument("--out", required=True, help="folder for the ledger and the labels (not inside the sink's)")
    ap.add_argument("--center-hz", type=float, default=None, help="the tuned centre (USRP_CENTER_FREQ_HZ): frequency-mode snippets do not say; else guessed from the boxes")
    ap.add_argument("--cols", type=int, default=1024, help="columns of the detector's mask (fine-tuned DINO: 1024)")
    ap.add_argument("--oversample-percent", type=float, default=25.0, help="signal_snipper.oversample_percent")
    ap.add_argument("--margin-hz", type=float, default=0.0, help="signal_snipper.bandwidth_margin_hz (with USRP_SNIP_ADDITIVE_GUARD_HZ: that value, and --oversample-percent 0)")
    ap.add_argument("--fir-taps", type=int, default=129, help="signal_snipper.fir_num_taps")
    ap.add_argument("--budget-fraction", type=float, default=1.0, help="work per second of wall time")
    ap.add_argument("--hold-s", type=float, default=5.0, help="seconds of samples kept for longer searches")
    ap.add_argument("--hold-mb", type=float, default=4000.0, help="... and at most this many megabytes")
    ap.add_argument("--poll-s", type=float, default=0.02)
    ap.add_argument("--settle-s", type=float, default=0.05, help="a frame is complete when nothing came for this long (or a later frame did)")
    ap.add_argument("--flush-s", type=float, default=1.0, help="ledger, sidecars, metrics: written at most this often")
    ap.add_argument("--no-tighten", action="store_true", help="labels without the children of detections that are clearly too wide for what lies in them (docs/ANNOTATIONS.md)")
    ap.add_argument("--tighten-level", choices=("confirmed", "verified"), default="confirmed", help="the least an emission must have reached for that")
    ap.add_argument("--no-sidecars", action="store_true", help="labels.jsonl only")
    ap.add_argument("--metrics-out", default=None, help="also write the dashboard's rt_metrics.json there")
    ap.add_argument("--marker", choices=("label", "v1", "v2"), default="label", help="marker text for the dashboard: the label, or a class it has a colour for")
    ap.add_argument("--ledger-in", default=None, help="go on from this ledger.json; files read before (state.json beside it) are not read again")
    ap.add_argument("--reread", action="store_true", help="with --ledger-in: read them again")
    ap.add_argument("--warm-up-rate", type=float, default=None, help="compile for a band of this rate at --center-hz before starting")
    ap.add_argument("--split-wide", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stages", choices=stage_engine.ENGINES, default=None)
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY))
    ap.add_argument("--once", action="store_true", help="label what is there, on the stream's own time budget, and stop")
    ap.add_argument("--idle-exit", type=float, default=None, help="stop after this many seconds without a new file")
    ap.add_argument("--ready-file", default=None, help="written when the follower starts to look (for scripts)")
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(func=cmd_follow)
