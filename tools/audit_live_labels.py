"""An audit of the live loop's and the ARGUS plug-in's verified and confirmed labels (phase 19L): is any of them false? File mode's audit is
tools/audit_false_positives.py. Nothing here is part of the classifier.

    python -m tools.audit_live_labels replay --out <dir> --look <id> ... [--modes band frequency time_only] [--loops 1]
                                                                 a recorded wide look through the live path; one JSON per look and mode
    python -m tools.audit_live_labels compare --replays <dir> --runs <file mode's runs> [--show]
                                                                 every entry and every box at verified or better against file mode's run of the look
    python -m tools.audit_live_labels told --replays <dir>       whose evidence the level a box is handed rests on
    python -m tools.audit_live_labels deaf --out <dir> --root <folder of deaf-port recordings> ... [--boxes tiles|detector]
    python -m tools.audit_live_labels noise --out <dir> [--rate 50e6 ...] [--trials 4]
    python -m tools.audit_live_labels scenes --out <dir> [--target ...] [--trials 1] [--snr 10 30]
                                                                 the hard sources of audit_false_positives in wide scenes
    python -m tools.audit_live_labels false --replays <dir>      every entry at verified or better of deaf, noise and scenes runs (all of them false)
    python -m tools.audit_live_labels diff <replays before> <replays after>       entries and boxes that differ between two trees

The three modes are the three ways the loop runs: `band` (the wide recording: `nacw live`), `frequency` (ARGUS's frequency-mode snippets: the sink's own where a
sink folder exists, else cut the same way) and `time_only` (its other mode, cut in memory). Every replay gives the loop as much budget as it wants and
a clock that counts calls, so what is compared is what it finds, not how fast the machine is.

The JSON files hold ledgers, and with them names decoded off the air: a scratch folder only. What `compare`, `told`, `false` and `diff` print holds waveforms, places,
levels and counts. A look whose span touches 3450-3550 MHz is replayed whole or from the sink's own snippets; nothing is cut from it here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time as real_time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

KEEP_OUT = (3450e6, 3550e6)
MODES = ("band", "frequency", "time_only")
RANK = {"detected": 0, "candidate": 1, "verified": 2, "confirmed": 3, "open detection": 0, "best guess": 1}
LIVE_MODULES = ("scheduler", "intake", "live_emitters", "accumulate", "grouped", "replay", "live_guesses", "live_average")
WIFI = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be", "wifi_awdl_apple", "wifi_direct_nan")


class CountingClock:
    """time, whose perf_counter counts its calls (1/256 s each): the loop's learned costs, its order and its batches then do not depend on speed."""

    t = 0.0

    def perf_counter(self) -> float:
        CountingClock.t += 1.0 / 256
        return CountingClock.t

    def __getattr__(self, n):
        return getattr(real_time, n)


def count_calls() -> None:
    import importlib.util

    from nacw.integrations.argus import loop
    c = CountingClock()
    for m in [importlib.import_module(f"nacw.pipeline.{m}") for m in LIVE_MODULES if importlib.util.find_spec(f"nacw.pipeline.{m}")] + [loop]:
        if hasattr(m, "time"):
            m.time = c


# ------------------------------------------------------------------------------------------------ replays
def looks() -> dict:
    from tools.wideband_looks import discover
    return {x.id: x for x in discover(None, 0.0)}


def inputs(lk) -> tuple[str, dict]:
    from nacw.core.sigmf_io import collect_inputs
    caps, _, _ = collect_inputs(Path(lk.source), "M12S" if lk.set == "OTA" else None, None, None if lk.set == "OTA" else [lk.data_root])
    return next(iter(caps.items()))


def touches_keep_out(cap: dict) -> bool:
    return cap["fc"] - 0.5 * cap["rate"] < KEEP_OUT[1] and cap["fc"] + 0.5 * cap["rate"] > KEEP_OUT[0]


BUDGET = 1000.0                                             # x real time; --budget
GUESSES = True                                              # the last best guesses; `scenes` turns them off: they never verify, and the thousands of equidistant lines of a
                                                            # periodic source keep their search for clocks busy for many minutes (artefacts.name_lines, fit_clocks)


def _config():
    from nacw.pipeline.scheduler import LiveConfig
    return LiveConfig(max_credit_s=1e6 if BUDGET >= 100 else 30.0, guesses=GUESSES)


def _library():
    from nacw.core.library import DEFAULT_LIBRARY, load_library
    return load_library(None, str(DEFAULT_LIBRARY))


def run_band(stem: str, cap: dict, loops: int) -> dict:
    """The whole band through the live loop, as `nacw live` replays a recording (all of it, not its first 64 M samples)."""
    import functools

    from nacw.core.capture import CaptureIQ
    from nacw.pipeline import replay
    from nacw.pipeline.scheduler import LiveClassifier
    from tools.evaluate_live_realtime import log_detections
    replay.CaptureIQ = functools.partial(CaptureIQ, max_samples=1 << 30)
    live = LiveClassifier(_library(), config=_config())
    log = log_detections(live)
    if BUDGET >= 100:                                        # no batch is cut short by the credit
        live.credit = 1e6
    t0 = real_time.perf_counter()
    res = replay.replay(live, [replay.Play(stem, cap, loops)], BUDGET)
    took = real_time.perf_counter() - t0 - res.warm_up_s
    rows, es = [], live.ledger.entries
    for i, st, t, lo, hi in log:
        lab = (live.label_of if hasattr(live, "label_of") else live.labels.get)(i)
        e = next((es[x] for x in (lab.explained_by if lab else []) if x in es), None)
        rows.append({"play": st, "t0": t, "f_lo": lo, "f_hi": hi, "label": lab.label if lab else "signal", "level": lab.entry_level if lab else "detected",
                     "waveform": e.waveform_id if e is not None else "", "entry": e.eid if e is not None else "", "entries": list(lab.explained_by) if lab else [],
                     "status": lab.status if lab else "", "evidence": "", "basis": live.basis(i, lo, hi) if hasattr(live, "basis") else "",
                     "children": live.tight_of(i) if hasattr(live, "tight_of") else []})
    return _result(live, rows, {"budget": BUDGET, "took_s": took, "overruns": live.stats["overruns"], "overrun_s": live.overrun_s, "average_s": getattr(live, "average_s", 0.0),
                                "items": [x for x in live.trace if x.get("item") == "average"], "longest": sorted(((x["s"], x["item"], x["entry"]) for x in live.trace), reverse=True)[:12]})


def _result(live, rows: list, extra: dict | None = None) -> dict:
    return {"rows": rows, "ledger": live.ledger.to_json(), "stats": dict(live.stats), "seconds": dict(live.seconds), "now": live.now, "tight_s": getattr(live, "tight_s", 0.0), **(extra or {})}


def _frames(cap: dict) -> dict[int, list]:
    """The detector's boxes as full-rate places: {frame number: [SignalSnippet without samples]}."""
    from nacw.integrations.argus.messages import SignalSnippet, SnipAnnotation
    rate, FS = cap["rate"], int(cap["geometry"]["frame_samples"])
    by: dict = {}
    for r in cap["regions"]:
        a, n = int(round(r.t0 * rate)), int(round(r.dur * rate))
        f = a // FS + 1
        by.setdefault(f, []).append(SignalSnippet(f, a, n, rate, rate, 0.5 * (r.f_lo + r.f_hi), 0, None, [SnipAnnotation(r.f_lo, r.f_hi, f"{r.t0}:{r.dur}")]))      # (the label is never read)
    return dict(sorted(by.items()))


def run_plugin(cap: dict, mode: str, loops: int, source=None, observed: list | None = None, late: dict | None = None) -> dict:
    """The same boxes through the plug-in's loop: the sink's own snippets, or cut from the recording as the snipper cuts them. `source`: (a, n) -> full-rate samples
    (a synthetic band); else the recording on disk. `late`: {per_frame: seconds of budget}: a loop that falls behind, and works what waits once the stream is over."""
    from nacw.integrations.argus.loop import StreamLoop
    from nacw.integrations.argus.messages import SignalSnippet, SnippetBatchMessage
    from nacw.integrations.argus.sink import read_folder
    from nacw.integrations.argus.snipper import SnipperConfig, ddc
    from nacw.pipeline.artefacts import recording_meta
    from tools.evaluate_argus_snippets import cutter, frames_of
    rate, fc, FS = cap["rate"], cap["fc"], int(cap["geometry"]["frame_samples"])
    folder = Path(cap["dir"]) / "snippets" if cap.get("dir") else None
    make = None
    if mode == "frequency" and folder is not None and folder.is_dir():
        frames = frames_of(read_folder(folder, fc))
    else:
        if touches_keep_out(cap):
            raise SystemExit("nothing is cut from a look that touches 3450-3550 MHz")
        frames = _frames(cap)
        if source is None:
            make = cutter("time_only" if mode == "time_only" else "recorded", Path(cap["data_path"]), cap["dtype"], rate, fc)
        elif mode == "time_only":
            def make(ss):
                a, b = min(s.orig_sample_start for s in ss), max(s.orig_sample_start + s.orig_sample_count for s in ss)
                return [SignalSnippet(ss[0].frame_number, a, b - a, rate, rate, fc, b - a, source(a, b - a), [x for s in sorted(ss, key=lambda s: s.orig_sample_start) for x in s.annotations], band_center_hz=fc)]
        else:
            def make(ss):
                out = []
                for s in ss:
                    x = s.annotations[0]
                    y, q = ddc(source(s.orig_sample_start, s.orig_sample_count), s.center_freq_hz - fc, rate, x.freq_upper_hz - x.freq_lower_hz, SnipperConfig())
                    out.append(SignalSnippet(s.frame_number, s.orig_sample_start, s.orig_sample_count, rate, rate / q, s.center_freq_hz, len(y), y, [x], band_center_hz=fc))
                return out
    meta = recording_meta(cap["data_path"]).get("global") if cap.get("data_path") else None
    lp = StreamLoop(_library(), config=_config(), center_hz=fc, hold_s=5.0, hold_bytes=16 << 30, receiver=meta)
    lp.warm_up(rate, fc)
    lp.live.credit = 1e6 if late is None else 0.0
    if late is not None:
        lp.live.cfg.max_credit_s = 30.0
    n = cap["n"] // FS
    src0, when = {}, {}
    for k in range(loops):
        for f, ss in frames.items():
            if f > n:
                break
            cut = make(ss) if make else ss
            for j, s in enumerate(cut if make else ()):
                s.ref = (k, f, j)
                when[s.ref] = [tuple(map(float, x.label.split(":"))) for x in s.annotations]      # the detector's own times: the loop measures them again
            lp.feed(SnippetBatchMessage(cut, f))
            t = next(iter(lp.tuned.values()))
            t.src.n = t.src._ch.n = n * FS                       # a live stream has no end: here the loop may know it, as it does of a recording
            src0[k] = t.src_t0 - t.src.origin / rate
            lp.work(1000.0 * FS / rate if late is None else late["per_frame"])
        # the rest of the recording is stream time too
        lp.live.submit([], src0[k] + n * FS / rate, t.look)
        lp.work(1000.0 * FS / rate if late is None else late["per_frame"])
    if late is not None:
        late["left"] = lp.live.backlog()
        lp.live.cfg.max_credit_s = 1e9
        lp.live.credit = 1e9
    lp.work(1000.0)
    lp.changes()
    es, rows = lp.live.ledger.entries, []
    starts = sorted(src0.values())
    for i, x in lp.labels.items():
        st = max((s for s in starts if s <= x.t0_s + 1e-6), default=starts[0])
        lab = (lp.live.label_of if hasattr(lp.live, "label_of") else lp.live.labels.get)(i)
        t0, dur = when[x.ref][x.annotation] if make and x.ref in when else (x.t0_s - st, x.dur_s)
        rows.append({"play": st, "t0": t0, "f_lo": x.f_lo_hz, "f_hi": x.f_hi_hz, "label": x.label, "level": x.level, "waveform": x.waveform, "entry": x.entry,
                     "entries": list(lab.explained_by) if lab else [], "status": lab.status if lab else "", "evidence": x.evidence, "basis": getattr(x, "basis", ""), "dur": dur,
                     "field_evidence": {k: v for k, v in x.to_dict().items() if k not in ("ref", "identity")}})
    x = next(iter(lp.tuned.values())).src
    out = _result(lp.live, rows, {"plug": dict(lp.stats), "snippets": dict(x.stats), "of_entries": len(es)})
    x.release_all()
    return out


def replay_one(name: str, stem: str, cap: dict, mode: str, loops: int, out: Path, source=None, sources: list | None = None) -> dict:
    from nacw.core import stage_engine
    from nacw.stage1_lut import measure_batch
    stage_engine.reset_fallbacks()
    measure_batch.reset_fallbacks()
    CountingClock.t = 0.0
    t0 = real_time.perf_counter()
    r = run_band(stem, cap, loops) if mode == "band" else run_plugin(cap, mode, loops, source)
    r.update(sources=sources, look=name, stem=stem, mode=mode, loops=loops, rate=cap["rate"], fc=cap["fc"], wall=real_time.perf_counter() - t0, stage_fallbacks=stage_engine.fallback_count(),
             stage1_fallbacks=measure_batch.fallback_count())
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name.replace('/', '__')}__{mode}.json").write_text(json.dumps(r, default=str))
    c = Counter(e["level"] for e in r["ledger"]["entries"])
    b = Counter(x["level"] for x in r["rows"])
    print(f"{name} {mode}: {r['wall']:.1f} s, entries {dict(c)}, boxes {dict(b)}, fallbacks {r['stage_fallbacks']}+{r['stage1_fallbacks']}", flush=True)
    return r


def _samples(cap: dict) -> int:
    from nacw.core.capture import _DTYPES
    return Path(cap["data_path"]).stat().st_size // _DTYPES[cap["dtype"]][2]


def _free() -> None:
    import gc
    gc.collect()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass


def replay(a) -> None:
    global BUDGET
    BUDGET = a.budget
    if a.clock == "calls":
        count_calls()
    known = looks()
    for name in a.look:
        lk = known[name]
        stem, cap = inputs(lk)
        cap["n"] = _samples(cap)
        if not cap["regions"]:
            print(f"{name}: the detector drew no box", flush=True)
            continue
        for mode in a.modes:
            f = Path(a.out) / f"{name.replace('/', '__')}__{mode}.json"
            if f.exists() and not a.redo:
                continue
            if mode == "time_only" and touches_keep_out(cap):
                print(f"{name} {mode}: not run (3450-3550 MHz)", flush=True)
                continue
            replay_one(name, stem, cap, mode, a.loops, Path(a.out))
            _free()


# ------------------------------------------------------------------------------------------------ against file mode
def _pairs(text: str) -> list[tuple[str, str]]:
    """`also` / `contains` / `in_band` of file mode's tables: waveform:level[:n];..."""
    return [(p.split(":")[0], p.split(":")[1]) for p in (text or "").split(";") if ":" in p]


class FileRun:
    """What file mode found in a look: emitters, boxes, and what its searches held in a track's band."""

    def __init__(self, folder: Path):
        def rows(n):
            p = folder / n
            if not p.exists():
                return []
            with open(p, newline="") as f:
                return list(csv.DictReader(f))
        self.boxes = rows("lut_boxes.csv")
        for b in self.boxes:
            b["lo"], b["hi"], b["t0"], b["t1"] = (float(b[k]) for k in ("f_lo_hz", "f_hi_hz", "t0_s", "t1_s"))
        self.emitters = [(r["waveform"], r["level"], float(r["fc_hz"]), float(r["f_lo_hz"]), float(r["f_hi_hz"])) for r in rows("lut_emitters.csv")]
        self.held = [(b["waveform"], b["level"], b["lo"], b["hi"]) for b in self.boxes if b["waveform"]]
        self.held += [(w, lv, b["lo"], b["hi"]) for b in self.boxes for w, lv in _pairs(b["also"]) + _pairs(b["contains"])]
        self.held += [(w, lv, float(r["f_lo_hz"]), float(r["f_hi_hz"])) for r in rows("lut_regions.csv") for w, lv in _pairs(r.get("in_band", ""))]
        self.held += [(c["waveform"], c["level"], float(r["f_lo_hz"]), float(r["f_hi_hz"])) for r in rows("lut_regions.csv") for c in json.loads(r.get("coexist") or "[]")]
        self.by_edges = defaultdict(list)
        for b in self.boxes:
            self.by_edges[(round(b["lo"] / 1e3), round(b["hi"] / 1e3))].append(b)

    def at(self, w: str, fc: float, width: float) -> tuple[list, list]:
        """What file mode has at a place, as [(waveform, level)]: (placed there: its emitters on that channel, and boxes no wider than one and a half channels about it; only known to
        lie somewhere in a wider box or track that covers the place)."""
        h = 0.5 * width
        near = [(x, lv) for x, lv, f, lo, hi in self.emitters if abs(f - fc) <= max(0.25 * width, 6e3) or (x != w and lo < fc < hi)]
        far = []
        for x, lv, lo, hi in self.held:
            if min(hi, fc + h) - max(lo, fc - h) >= 0.3 * min(width, hi - lo):
                (near if hi - lo <= 1.5 * width and abs(0.5 * (lo + hi) - fc) <= h else far).append((x, lv))
        return near, far

    def box(self, x: dict) -> dict | None:
        """File mode's own box of a replayed detection (the detector's: the same edges, the nearest in time; time-only mode measures times again)."""
        c = self.by_edges.get((round(x["f_lo"] / 1e3), round(x["f_hi"] / 1e3)), [])
        b = min(c, key=lambda b: abs(b["t0"] - x["t0"]), default=None)
        return b if b is not None and (abs(b["t0"] - x["t0"]) < 2e-3 or b["t0"] < x["t0"] + x.get("dur", 0.0) and b["t1"] > x["t0"]) else None


def entry_place(e: dict) -> tuple[float, float]:
    c = e.get("channel")
    if c:
        return float(c[0]), float(c[1])
    f = max(e["footprints"], key=lambda f: f[3])
    return 0.5 * (f[0] + f[1]), f[1] - f[0]


def verdict_entry(e: dict, fr: FileRun) -> str:
    w, (fc, width) = e["waveform_id"], entry_place(e)
    near, far = fr.at(w, fc, width)
    best = max((RANK[lv] for x, lv in near if x == w), default=-1)
    if best >= 2:
        return "agrees" if best >= RANK[e["level"]] else "file mode verified only"
    if max((RANK[lv] for x, lv in far if x == w), default=-1) >= 2:
        return "file mode has it in a wider box over the place"
    if w in WIFI and any(x in WIFI and RANK[lv] >= 2 for x, lv in near + far):
        return "file mode has another 802.11 format"
    if any(RANK[lv] >= 2 for _, lv in near):
        return "file mode names another waveform"
    return "file mode has it lower" if best >= 0 else "file mode has nothing there"


def verdict_box(x: dict, fr: FileRun, names: tuple = ()) -> tuple[str, dict | None]:
    """`names`: the waveforms of every entry that names the box (a stack, `A|B`, agrees when one of them is file mode's)."""
    b = fr.box(x)
    if b is None:
        return "no box of file mode", None
    w = x["waveform"]
    held = [(b["waveform"], b["level"])] + _pairs(b["also"]) + _pairs(b["contains"])
    own = [RANK[lv] for k, lv in held if k == w or k and k in names]
    if own and max(own) >= 2:
        return "agrees" if max(own) >= RANK[x["level"]] else "file mode verified only", b
    if any(RANK.get(lv, 0) >= 2 for k, lv in held if k):
        return "file mode names another waveform", b
    same = x["label"].lstrip("~").split("/")[0] in b["label"]
    return ("file mode: a best guess of the same name" if same else "file mode: another best guess") if b["level"] == "candidate" else "file mode: open", b


def load(folder: str | Path, only: list | None = None) -> list[dict]:
    out = []
    for p in sorted(Path(folder).glob("*.json")):
        if not only or any(o in p.name for o in only):
            out.append(json.loads(p.read_text()))
    return out


def compare(a) -> None:
    te, tb, show_e, show_b = defaultdict(Counter), defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    for d in load(a.replays, a.look):
        p = Path(a.runs) / d["look"]
        if not (p / "lut_boxes.csv").exists():
            continue
        fr = FileRun(p)
        for e in d["ledger"]["entries"]:
            if RANK[e["level"]] >= 2:
                v = verdict_entry(e, fr)
                te[(d["mode"], e["waveform_id"])][v] += 1
                if v != "agrees":
                    show_e[(d["mode"], v)].append((d["look"], e))
        last = max((x["play"] for x in d["rows"]), default=0.0)
        wave = {e["eid"]: e["waveform_id"] for e in d["ledger"]["entries"] if RANK[e["level"]] >= 2}
        for x in d["rows"]:
            if x["play"] == last and RANK[x["level"]] >= 2:
                v, b = verdict_box(x, fr, tuple(wave[i] for i in x["entries"] if i in wave))
                tb[(d["mode"], x["waveform"])][v] += 1
                if v != "agrees":
                    show_b[(d["mode"], v)][(d["look"], x["label"], x["level"], x["waveform"], x["entry"], f"{b['label']} [{b['level']}, {b['waveform']}, {b['how']}]" if b else "")] += 1
    for title, t in (("entries", te), ("boxes", tb)):
        cols = sorted({v for c in t.values() for v in c}, key=lambda v: (v != "agrees", v))
        print(f"\n## {title} at verified or confirmed\n| mode | waveform | n | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 3))
        for m in MODES:
            rows = [(w, c) for (mm, w), c in sorted(t.items()) if mm == m]
            for w, c in rows + [("**all**", sum((c for _, c in rows), Counter()))]:
                print(f"| {m} | {w} | {sum(c.values())} | " + " | ".join(str(c[v] or "") for v in cols) + " |")
    if a.show:
        for (m, v), es in sorted(show_e.items()):
            print(f"\n### {m}: {v}: {len(es)} entries")
            for look, e in es:
                fc, wd = entry_place(e)
                print(f"  {look.split('MHz')[0]} | {e['waveform_id']} {e['level']} {fc / 1e6:.4f} MHz w {wd / 1e6:.3f} n={e['detections']} {e['eid']} {e['kind']} | {why(e)}")
        for (m, v), c in sorted(show_b.items()):
            print(f"\n### {m}: {v}: {sum(c.values())} boxes")
            for k, n in c.most_common(a.most):
                print(f"  {n:4d} {k[0].split('MHz')[0]} | live {k[1]} {k[2]} ({k[3]} {k[4]}) | file {k[5]}")


def why(e: dict) -> str:
    """The numbers of an entry's evidence, without what may be a name or an address."""
    t = e.get("verified_by", "")
    keep = re.findall(r"log10 Pfa -?[\d.]+|\d+ integrity[^,;]*|injection [\d.]+ %|\d+ blocks|\d+ packets?", t)
    at = [x.get("why", "") for x in e.get("attempts", []) if RANK.get(x.get("level", ""), 0) >= 2][-1:]
    return "; ".join(keep[:4] + at + ([f"{e['integrity_bits']:.0f} bits"] if e.get("integrity_bits") else []))


# ------------------------------------------------------------------------------------------------ what a box is told
def told(a) -> None:
    """Each box at verified or better of the last loop: does the evidence of its level lie in the box? `own`: these samples were decoded. `this channel`: the entry's
    channel (or carrier's band) holds the box, the evidence is another moment's. `beside`: less than half of the box lies in it. `also`: other waveforms at
    verified or better are held at the box's place, so the one it names was a choice."""
    t, rows = defaultdict(Counter), defaultdict(Counter)
    for d in load(a.replays, a.look):
        es = {e["eid"]: e for e in d["ledger"]["entries"]}
        hold = [(e, *entry_band(e)) for e in es.values() if RANK[e["level"]] >= 2]
        last = max((x["play"] for x in d["rows"]), default=0.0)
        for x in d["rows"]:
            if x["play"] != last or RANK[x["level"]] < 2 or x["entry"] not in es:
                continue
            lo, hi, w = x["f_lo"], x["f_hi"], x["f_hi"] - x["f_lo"]
            of = [es[i] for i in x["entries"] if i in es] or [es[x["entry"]]]
            part = union([(max(lo, a0), min(hi, b0)) for a0, b0 in map(entry_band, of)]) / max(w, 1.0)
            k = "own" if x["status"] == "own_decode" else "this channel" if part >= 0.5 else "beside it" if part <= 0.0 else "less than half of the box"
            others = {e["waveform_id"] for e, a0, b0 in hold if e["waveform_id"] != x["waveform"] and min(hi, b0) - max(lo, a0) >= 0.5 * min(w, b0 - a0)}
            t[(d["mode"], x["waveform"])][k] += 1
            t[(d["mode"], x["waveform"])]["others held there"] += bool(others) and k != "own"
            t[(d["mode"], x["waveform"])]["n"] += 1
            if k in ("beside it", "less than half of the box"):
                rows[(d["mode"], k)][(d["look"].split("MHz")[0], x["waveform"], x["level"], x["entry"], f"{entry_place(es[x['entry']])[0] / 1e6:.3f} MHz")] += 1
    cols = ["n", "own", "this channel", "less than half of the box", "beside it", "others held there"]
    print("| mode | waveform | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
    for m in MODES:
        r = [(w, c) for (mm, w), c in sorted(t.items()) if mm == m]
        for w, c in r + [("**all**", sum((c for _, c in r), Counter()))]:
            print(f"| {m} | {w} | " + " | ".join(str(c[k] or "") for k in cols) + " |")
    for (m, k), c in sorted(rows.items()):
        print(f"\n{m}, {k}: {sum(c.values())} boxes")
        for x, n in c.most_common(a.most):
            print(f"  {n:4d} " + " | ".join(x))


def entry_band(e: dict) -> tuple[float, float]:
    """The band of what an entry's level rests on: its carrier, its channel, or (an uplink, which has no channel) the resource blocks its evidence names."""
    m = re.search(r"at (\d+) kHz.*? ([\d.]+) RB at ([\d.]+) MHz", e.get("verified_by", "")) if e["waveform_id"] in ("nr_ul", "lte_ul") else None
    if m is None and e["waveform_id"] == "lte_ul":
        m = re.search(r"()([\d.]+) RB at ([\d.]+) MHz", e.get("verified_by", ""))
    if m:
        lo = float(m[3]) * 1e6
        return lo, lo + float(m[2]) * 12e3 * float(m[1] or 15)
    c = e.get("carrier") or e.get("channel")
    if c:
        return float(c[0]) - 0.5 * float(c[1]), float(c[0]) + 0.5 * float(c[1])
    return min(f[0] for f in e["footprints"]), max(f[1] for f in e["footprints"])


def union(iv: list) -> float:
    n, at = 0.0, -math.inf
    for a, b in sorted(iv):
        n += max(0.0, b - max(a, at))
        at = max(at, b)
    return n


# ------------------------------------------------------------------------------------------------ bands that hold nothing of the library
def tiles(rate: float, fc: float, n: int, seed: int = 1) -> dict:
    """A detector that sees something everywhere: per frame a box over the whole band for the whole frame, and bursts of many widths and lengths at random places. So every
    search the loop has is made, on channels nothing is on: more than any detector would ask of an empty band."""
    from nacw.core.tracks import Region
    from nacw.integrations.argus.geometry import frame_geometry
    geo, rng = frame_geometry(rate), np.random.default_rng(seed)
    FS, regs = geo["frame_samples"], []

    def box(k, lo, hi, r0, r1):
        regs.append(Region("scene", fc - rate / 2 + lo * geo["bin_hz"], fc - rate / 2 + hi * geo["bin_hz"], (k * FS + r0 * geo["fft_size"]) / rate, (r1 - r0) * geo["fft_size"] / rate, k, rate, fc,
                           geo["bin_hz"], geo["row_s"], geo["frame_s"], None, None, "tiles"))
    for k in range(n // FS):
        for c in range(16, 1008, 124):                           # merged boxes over nearly all of the band, all of the time
            box(k, c, c + 122, 0, 512)
        for _ in range(40):
            w = int(min(2 ** rng.uniform(0.6, 8), 400))
            c, h = int(rng.integers(8, 1016 - w)), int(2 ** rng.uniform(1, 8.5))
            r = int(rng.integers(0, 512 - h))
            box(k, c, c + w, r, r + h)
    return {"regions": regs, "geometry": geo, "n_frames": n // FS, "frame_index": list(range(n // FS))}


def deaf(a) -> None:
    """Recordings of a receiver with nothing on its port."""
    count_calls()
    todo = [m for r in a.root for m in sorted(Path(r).expanduser().glob("*/*.sigmf-meta")) if not a.look or any(x in m.name for x in a.look)]
    for meta in todo[a.part::a.parts]:
        m = json.loads(meta.read_text())
        rate, fc = float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"])
        cap = {"rate": rate, "fc": fc, "dtype": m["global"]["core:datatype"], "data_path": meta.with_name(meta.name[:-4] + "data"), "dir": None}
        if touches_keep_out(cap) or not cap["data_path"].exists():
            continue
        cap["n"] = _samples(cap)
        if a.boxes == "detector":
            from nacw.core.sigmf_io import regions_from_masks
            if not (meta.parent / "masks" / "M12S.npz").exists():
                continue
            cap = {**next(iter(regions_from_masks(meta.parent, "M12S").values())), "n": cap["n"], "dir": None}
        else:
            cap.update(tiles(rate, fc, cap["n"]))
        for mode in a.modes:
            name = f"{meta.parent.parent.name}/{meta.name[:-len('.sigmf-meta')]}"
            if (Path(a.out) / f"{name.replace('/', '__')}__{mode}.json").exists():
                continue
            replay_one(name, meta.name[:-len(".sigmf-meta")], cap, mode, a.loops, Path(a.out))
            _free()


def _to_file(x: np.ndarray, rate: float, fc: float, out: Path, name: str) -> dict:
    """A synthetic band as a recording in the scratch folder (the live loop reads recordings), with the boxes of `tiles`."""
    folder = out / "iq" / name.replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "scene.sigmf-data"
    y = (x * (0.05 / max(float(np.sqrt(np.mean(np.abs(x[:: max(1, len(x) // 100000)]) ** 2))), 1e-12)))
    np.clip(np.round(np.stack([y.real, y.imag], axis=1) * 32767), -32768, 32767).astype("<i2").tofile(p)
    (folder / "scene.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "ci16_le", "core:sample_rate": rate, "core:version": "1.0.0"},
                                                        "captures": [{"core:sample_start": 0, "core:frequency": fc}], "annotations": []}))
    return {"rate": rate, "fc": fc, "dtype": "ci16_le", "data_path": p, "dir": None, "n": len(x), **tiles(rate, fc, len(x))}


# a tuning per band of the library whose waveforms the loop can test (none touches 3450-3550 MHz)
TUNINGS = {"fm": 98e6, "vhf": 158e6, "tv": 530e6, "uhf": 458e6, "cell700": 742e6, "lmr800": 858e6, "cell850": 881e6, "cell850_ul": 836e6, "ism900": 915e6, "paging": 930e6, "adsb": 1085e6,
           "aws_ul": 1745e6, "pcs_ul": 1880e6, "pcs": 1960e6, "aws": 2130e6, "ism24": 2440e6, "tdd2500": 2560e6, "cband": 3800e6, "wifi5": 5200e6}


def noise(a) -> None:
    """White noise at every tuning."""
    from nacw.synth.waveforms._base import noise_only
    count_calls()
    for name, fc in list(TUNINGS.items())[a.part::a.parts]:
        for k in range(a.trials):
            rate = float(a.rate[k % len(a.rate)])
            rng = np.random.default_rng([7, k, int(fc / 1e6)])
            run_scene(f"noise/{name}_{rate / 1e6:g}M_{k}", noise_only(int(a.seconds * rate), rng).astype(np.complex64), rate, fc, a)


def run_scene(name: str, x: np.ndarray, rate: float, fc: float, a, extra_boxes: list | None = None, sources: list | None = None) -> None:
    out = Path(a.out)
    if all((out / f"{name.replace('/', '__')}__{m}.json").exists() for m in a.modes):
        return
    cap = _to_file(x, rate, fc, out, name)
    if extra_boxes:
        from nacw.core.tracks import Region
        g = cap["geometry"]
        for f_lo, f_hi in extra_boxes:                            # the source drawn as a detector would draw it, in every frame
            b0, b1 = math.floor((f_lo - fc + rate / 2) / g["bin_hz"]), math.ceil((f_hi - fc + rate / 2) / g["bin_hz"])
            for k in range(cap["n_frames"]):
                cap["regions"].append(Region("scene", fc - rate / 2 + b0 * g["bin_hz"], fc - rate / 2 + b1 * g["bin_hz"], k * g["frame_s"], g["frame_s"], k, rate, fc, g["bin_hz"], g["row_s"],
                                             g["frame_s"], None, None, "source"))
        cap["regions"].sort(key=lambda r: r.t0)
    for m in a.modes:
        replay_one(name, "scene", cap, m, a.loops, out, sources=sources)
        _free()
    Path(cap["data_path"]).unlink()


def scenes(a) -> None:
    """The hard sources of audit_false_positives (no waveform of the library makes them), each made for a target, on channels of the target inside a wide band: every channel of a scene
    holds another source, a box is drawn around each, and the boxes of `tiles` cover the rest."""
    from nacw.core import registry
    from nacw.synth.waveforms._base import resample_complex
    from tools import audit_false_positives as A
    global GUESSES
    GUESSES = False
    count_calls()
    for w in [w for w in A.WAVEFORMS if not a.target or w in a.target][a.part::a.parts]:
        sy = registry.synth(w)
        rate = 50e6 if sy.bw_hz < 12e6 else 100e6
        fc0 = 3800e6 if KEEP_OUT[0] - rate < sy.fc_hz < KEEP_OUT[1] + rate else sy.fc_hz
        todo = [(s, snr) for s in A.OTHER if s not in ("zeros", "noise") and (not a.source or s in a.source) for snr in (a.snr if s not in A.NO_NOISE else a.snr[-1:])]
        for k in range(a.trials):
            rng = A.rng_of("scene", w, k)
            left, i = [todo[j] for j in rng.permutation(len(todo))], 0
            while left:
                name = f"scenes/{w}__{k}_{i}"
                rng = A.rng_of("scene", w, k, i)
                fc = fc0 + float(rng.uniform(-0.3, 0.3)) * rate
                places = channels_in(w, fc, rate, fc0, rng)
                here, left, i = left[: len(places)], left[len(places):], i + 1
                if all((Path(a.out) / f"{name.replace('/', '__')}__{m}.json").exists() for m in a.modes):
                    continue
                n, fs = int(a.seconds * rate), rate
                x = (rng.standard_normal(2 * n, dtype=np.float32)).view(np.complex64) * np.float32(math.sqrt(0.5))
                while fs / 2 >= 1.3 * A.need_rate(w):
                    fs /= 2
                boxes = []
                for f, (s, snr) in zip(places, here):
                    y = np.asarray(A.other_piece(s, w, int(a.seconds * fs), fs, rng), dtype=np.complex64)
                    y = y * np.float32(math.sqrt(10 ** (snr / 10) * sy.bw_hz / rate / max(float(np.mean(np.abs(y) ** 2)), 1e-12)))
                    y = resample_complex(y, fs, rate)[:n]
                    t = np.arange(len(y), dtype=np.float64) * ((f - fc) / rate)
                    x[: len(y)] += (y * np.exp(2j * np.pi * (t - np.floor(t)))).astype(np.complex64)
                    boxes.append((f - 0.5 * sy.bw_hz, f + 0.5 * sy.bw_hz))
                run_scene(name, x, rate, fc, a, boxes, [[f, s, snr] for f, (s, snr) in zip(places, here)])


def channels_in(w: str, fc: float, rate: float, fc0: float, rng, most: int = 8) -> list[float]:
    """Up to `most` channels of the waveform inside the band, its nominal one first."""
    from nacw.core import registry
    from tools import audit_false_positives as A
    half = 0.5 * registry.synth(w).bw_hz
    step = max(A.RASTER.get(w, 2.0 * half), 3.0 * half)
    step = math.ceil(step / A.RASTER[w]) * A.RASTER[w] if w in A.RASTER else step
    cand = [fc0 + k * step for k in range(-2000, 2001) if k and abs(k * step + fc0 - fc) < 0.42 * rate - half and any(lo <= fc0 + k * step <= hi for lo, hi in A.bands_of(w))]
    return [fc0] + [cand[i] for i in rng.permutation(len(cand))[: most - 1]]


def false(a) -> None:
    """All entries at verified or better of runs in which none can be true, and the boxes that carry their level."""
    n, runs, boxes, by = Counter(), Counter(), Counter(), Counter()
    for d in load(a.replays, a.look):
        kind = d["look"].split("/")[0]
        runs[(kind, d["mode"])] += 1
        bad = {}
        for e in d["ledger"]["entries"]:
            if RANK[e["level"]] >= 2:
                bad[e["eid"]] = e
                n[(kind, d["mode"], e["waveform_id"], e["level"])] += 1
                fc, _ = entry_place(e)
                src = min(d.get("sources") or [], key=lambda x: abs(x[0] - fc), default=None)
                if src is not None:
                    by[(e["waveform_id"], src[1], d["mode"])] += 1
                at = f" | {src[1]} {src[2]:g} dB, {(fc - src[0]) / 1e3:+.1f} kHz off it" if src is not None else ""
                print(f"{d['look']}{at} {d['mode']}: {e['waveform_id']} {e['level']} {fc / 1e6:.4f} MHz ({(fc - d['fc']) / 1e6:+.4f} MHz off the centre), {e['kind']}, n={e['detections']} | {why(e)}")
        boxes[(kind, d["mode"])] += sum(RANK[x["level"]] >= 2 for x in d["rows"])
    if by:
        print("\n| waveform named | source | band | frequency | time_only |\n|---|---|---|---|---|")
        for w, src in sorted({k[:2] for k in by}):
            print(f"| {w} | {src} | " + " | ".join(str(by[(w, src, m)] or "") for m in MODES) + " |")
    print("\n| set | mode | runs | entries verified | confirmed | waveforms | boxes told so |\n|---|---|---|---|---|---|---|")
    for (k, m), r in sorted(runs.items()):
        c = {lv: sum(v for (kk, mm, _, l2), v in n.items() if (kk, mm, l2) == (k, m, lv)) for lv in ("verified", "confirmed")}
        ws = Counter({w: 0 for w in ()})
        for (kk, mm, w, _), v in n.items():
            if (kk, mm) == (k, m):
                ws[w] += v
        print(f"| {k} | {m} | {r} | {c['verified']} | {c['confirmed']} | {', '.join(f'{w} {v}' for w, v in ws.most_common())} | {boxes[(k, m)]} |")


def diff(a) -> None:
    """Entries at verified or better, and boxes, of two folders of replays of the same looks."""
    A, B = ({(d["look"], d["mode"]): d for d in load(f, a.look)} for f in a.csv)
    tot = defaultdict(Counter)
    for k in sorted(set(A) & set(B)):
        ea, eb = ([(e["waveform_id"], *entry_place(e), e["level"], e["eid"]) for e in d["ledger"]["entries"] if RANK[e["level"]] >= 2] for d in (A[k], B[k]))
        used, c = set(), tot[k[1]]
        for w, f, wd, lv, i in ea:
            j = min((j for j, y in enumerate(eb) if j not in used and y[0] == w and abs(y[1] - f) <= max(0.2 * wd, 3e3)), key=lambda j: abs(eb[j][1] - f), default=None)
            if j is None:
                c["entries gone"] += 1
                print(f"{k[0]} {k[1]}: gone {w} {f / 1e6:.4f} MHz {lv}")
                continue
            used.add(j)
            if eb[j][3] != lv:
                c["entries at another level"] += 1
                print(f"{k[0]} {k[1]}: {w} {f / 1e6:.4f} MHz {lv} -> {eb[j][3]}")
            else:
                c["entries equal"] += 1
        for j, y in enumerate(eb):
            if j not in used:
                c["entries new"] += 1
                print(f"{k[0]} {k[1]}: new {y[0]} {y[1] / 1e6:.4f} MHz {y[3]}")
        rb = defaultdict(list)
        for x in B[k]["rows"]:
            rb[(round(x["play"], 3), round(x["t0"], 6), round(x["f_lo"]), round(x["f_hi"]))].append(x)
        t = Counter()
        for x in A[k]["rows"]:
            y = rb.get((round(x["play"], 3), round(x["t0"], 6), round(x["f_lo"]), round(x["f_hi"])))
            if not y:
                c["boxes without a partner"] += 1
                continue
            y = y.pop(0)
            p, q = ((z["label"], z["level"], z["waveform"]) for z in (x, y))
            c["boxes equal" if p == q else "boxes that differ"] += 1
            if p != q:
                t[(" ".join(p), " ".join(q))] += 1
        for (p, q), n in t.most_common(a.most):
            print(f"  {n:4d} {p} -> {q}")
    for m, c in tot.items():
        print(m, dict(c))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("replay", "compare", "told", "deaf", "noise", "scenes", "false", "diff", "looks"))
    ap.add_argument("csv", nargs="*", help="diff: two folders of replays")
    ap.add_argument("--out")
    ap.add_argument("--replays")
    ap.add_argument("--runs")
    ap.add_argument("--root", nargs="*", default=[])
    ap.add_argument("--look", nargs="*", default=None)
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--boxes", default="tiles", choices=("tiles", "detector"))
    ap.add_argument("--rate", type=float, nargs="*", default=[50e6, 100e6, 200e6])
    ap.add_argument("--seconds", type=float, default=0.6)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--snr", type=float, nargs="*", default=[10.0, 30.0])
    ap.add_argument("--target", nargs="*", default=None)
    ap.add_argument("--source", nargs="*", default=None)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--most", type=int, default=20)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--budget", type=float, default=1000.0, help="replay, band mode: x real time")
    ap.add_argument("--clock", default="calls", choices=("calls", "wall"), help="replay: wall for timed runs")
    a = ap.parse_args(argv)
    if a.command == "looks":
        print("\n".join(looks()))
        return 0
    {"replay": replay, "compare": compare, "told": told, "deaf": deaf, "noise": noise, "scenes": scenes, "false": false, "diff": diff}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
