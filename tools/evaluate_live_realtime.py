#!/usr/bin/env python3
"""Is live mode real time? Replay bands through the live loop at a budget of B x real time and report what it costs and
how long the ledger takes to fill (PLAN 3.6; phase 7S).

    python tools/evaluate_live_realtime.py --out <dir> --once --band ism100 ...       (a stream that never repeats: see first_pass)
    python tools/evaluate_live_realtime.py --out <dir> --chain --band ism100 ism100_sweep --budgets 1
    python tools/evaluate_live_realtime.py --out <dir> [--band fm_sweep lte700 ism100 lmr800] [--budgets 0.5 1 2]
           [--loops 10] [--reference-budget 1000] [--engine batch|legacy]

Each band is played `--loops` times as continuing stream time (a looped recording presents the same IQ again: what
loop k shows is the backlog of the earlier loops being worked, not new signal), with the default LiveConfig
(splitting on), the stage-1 engine `--engine` (NACW_BACKEND picks NumPy or CuPy), and the budget of each frame
B x the stream time since the previous frame (unused budget carries over up to max_credit_s, so a band whose
detections come in a few frames still gets the whole second of every loop). A reference run of the same band at
`--reference-budget` x real time (credit unbounded, 3 loops) gives the ledger the band ends with when time is no object.

    ... --look d009=<folder with the .sigmf-meta and masks/>      (any recording: a derived look, a live capture; may be repeated)
    ... --file-report <dir>                                       (reports of `nacw classify` on the same recordings)

With `--file-report` every run is also compared with file mode on the same recording (`<dir>/**/<recording>/lut_*.csv`, or
the report folder of a `--look`): the always-on emitters file mode verified (lut_emitters.csv), when the ledger first held each at
VERIFIED or better, and the last loop's boxes one by one (lut_boxes.csv): the same family, one of several named, another
family, no label.

Per band and budget:
  cost        seconds of each kind of work (stage 1, stages 2 / 3, spot checks and their verifier, re-checks, splits,
              split children, co-resident probes, identity follow-ups) as a fraction of the stream time; overruns
  latency     stream seconds from an entry's first sighting to candidate, verified and confirmed (median, worst)
  coverage    the reference ledger's verified / confirmed channels: when the run first held each at the same level (stream
              time from the start), how many were never reached, and the time by which every one of them was
  backlog     pending entries over the stream (unmeasured, measured and due, waiting for back-off or a longer window)
  pending     what is still pending when the stream ends, and why
Writes <dir>/<band>/<budget>/{summary.json, ledger.md} and <dir>/realtime.md (the tables). Timings are wall clock
on this machine: the load average and the GPU's other processes are recorded at the start of every run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")
SWEEP = (OOD / "lut_sweep_2026-11-10_preprocessed_m12s", OOD / "lut_sweep_2026-11-10")
BANDS = {"ism_narrow": ("ota", "n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0"),
         "ism100_sweep": ("sweep", "n320_wifi_2g4_2387-2487"),
         "fm_sweep": ("sweep", "fm_broadcast_85"),
         "lte700": ("ota", "n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1"),
         "ism100": ("ota", "n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0"),
         "lmr800": ("sweep", "lmr_800"),
         "fm_wide50": ("ota", "n320_fm_broadcast_69-119MHz_wide_c94M_r50M_g40_ch1"),        # wide looks, not tuned onto a signal
         "cell850_wide50": ("ota", "n320_cell850_downlink_850-900MHz_offcentre_c875M_r50M_g55_ch1"),
         "cell850ul_wide61": ("ota", "n320_cell850_uplink_814-876MHz_wide_c845M_r61p44M_g45_ch1"),      # clock lines all over (phase 15L)
         "cband200": ("sweep", "n320_cell_cband_tdd_3700-3900MHz"),
         "ism_wide200": ("ota", "n320_ism2g4_2350-2550MHz_wide_c2450M_r200M_g50_ch0"),
         "fm_wide50b": ("sweep", "fm_broadcast_73"), "cell850_wide50b": ("sweep", "cell_850_dl_856.5"),   # other days' looks at the same bands (--chain)
         "fm_ota": ("ota", "n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1")}
WORK = ("stage1", "stage23", "spot", "spot_verify", "recheck", "split", "children", "siblings", "followups", "child_checks", "guesses", "gate", "scheduling")


LOOKS: dict[str, Path] = {}                          # --look NAME=FOLDER


def load_band(name: str) -> tuple[str, dict]:
    from nacw.core.sigmf_io import collect_inputs
    if name in LOOKS:
        caps, _, _ = collect_inputs(LOOKS[name], "M12S", None)
        return next(iter(caps.items()))
    kind, key = BANDS[name]
    if kind == "sweep":
        caps, _, _ = collect_inputs(SWEEP[0], None, None, [SWEEP[1]])
        stem = next(s for s in caps if key in s)
        return stem, caps[stem]
    caps, _, _ = collect_inputs(OOD / "OTA" / key, "M12S", None)
    return next(iter(caps.items()))


def machine() -> dict:
    """Load average and the processes on the GPU (other than the desktop's), for the record."""
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        gpu = "nvidia-smi not available"
    return {"loadavg": [round(x, 2) for x in os.getloadavg()], "gpu_compute_apps": gpu or "none", "time": time.strftime("%H:%M:%S")}


def run(stem: str, cap: dict, budget: float, loops: int, engine: str, max_credit: float | None = None, split: bool = True,
        overrides: dict | None = None, plays: list | None = None, drain_s: float = 0.0):
    from nacw.core.library import DEFAULT_LIBRARY, load_library
    from nacw.pipeline.replay import Play, replay
    from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
    lib = load_library(None, str(DEFAULT_LIBRARY))
    kw = {"split_wide": split, "measure_engine": engine, **(overrides or {})}
    if max_credit is not None:
        kw["max_credit_s"] = max_credit
    live = LiveClassifier(lib, config=LiveConfig(**kw))
    m = machine()
    outside = charge_outside(live)
    log = log_detections(live)
    t0 = time.perf_counter()
    res = replay(live, plays or [Play(stem, cap, loops)], budget, drain_s=drain_s)
    wall = time.perf_counter() - t0
    live.outside_s, live.det_log = outside, log
    return live, res, wall, m


def charge_outside(live) -> dict:
    """Seconds spent in submit (the gate) and step (all of it), timed from outside: what the loop really cost, whether or not
    the classifier charged it to its budget (before phase 9L the gate and the choice of the next item were not)."""
    out = {"submit": 0.0, "step": 0.0, "in_step": 0.0}
    for name in ("submit", "step"):
        fn = getattr(live, name)

        def timed(*a, _fn=fn, _name=name, **k):
            t0 = time.perf_counter()
            out["in_step"] += _name == "step"
            try:
                return _fn(*a, **k)
            finally:
                out["in_step"] -= _name == "step"
                if _name == "step" or not out["in_step"]:                 # sub-channels submitted by a split: inside step already
                    out[_name] += time.perf_counter() - t0
        setattr(live, name, timed)
    return out


def log_detections(live) -> list:
    """(detection id, start of its play, time in the recording, edges) of every detector box submitted."""
    log: list = []
    fn = live.submit

    def submit(dets, *a, **k):
        r = fn(dets, *a, **k)
        log.extend((d.det_id, d.src_t0, d.t0 - d.src_t0, d.f_lo, d.f_hi) for d in dets if not d.parent)
        return r
    live.submit = submit
    return log


def find_report(root: Path | None, stem: str) -> Path | None:
    if root is None:
        return None
    if (root / "lut_boxes.csv").exists():
        return root
    return next((p.parent for p in sorted(root.rglob("lut_boxes.csv")) if p.parent.name == stem), None)


def family(label: str) -> set:
    """The records a label names, without variants and marks: "~WiFi_2.4GHz/OFDM|Bluetooth_LE/1M" -> {WiFi_2.4GHz, Bluetooth_LE}."""
    return {x.strip().lstrip("~").split("/")[0] for x in str(label).split("|")} - {"signal", ""}


def file_references(rep: Path) -> list[dict]:
    """File mode's verified emitters as the reference channels of a run (--reference-file-mode)."""
    import csv
    if not (rep / "lut_emitters.csv").exists():
        return []
    out = []
    for r in csv.DictReader(open(rep / "lut_emitters.csv")):
        if r["level"] in ("verified", "confirmed"):
            half = 0.5 * (float(r["f_hi_hz"]) - float(r["f_lo_hz"])) if r["waveform"] == "nr_fr1_dl" else FILE_HALF_HZ.get(r["waveform"], 8e3)
            out.append({"eid": r["part"], "waveform": r["waveform"], "fc": float(r["fc_hz"]), "half": half, "level": r["level"],
                        "kind": "sibling" if r["waveform"] in ("hd_radio_fm", "nbiot") else "detection", "label": r["estimate"]})
    return sorted(out, key=lambda r: r["fc"])


FILE_HALF_HZ = {"fm_broadcast": 50e3, "hd_radio_fm": 50e3, "lte_downlink": 50e3, "nbiot": 6e6, "atsc_tv": 1e6}      # (NB-IoT is entered on its cell's channel)


def against_file(live, rep: Path) -> dict:
    """The run against file mode's report on the same recording (module docstring)."""
    import csv
    from nacw.core.types import Level
    out: dict = {"report": str(rep)}
    if (rep / "lut_emitters.csv").exists():
        rows = [r for r in csv.DictReader(open(rep / "lut_emitters.csv")) if r["level"] in ("verified", "confirmed")]
        em, times = [], []
        for r in rows:
            f, half = float(r["fc_hz"]), max(0.5 * (float(r["f_hi_hz"]) - float(r["f_lo_hz"])), 8e3)
            tol = {"lte_downlink": 50e3, "nr_fr1_dl": half, "atsc_tv": 1e6, "nbiot": 6e6}.get(r["waveform"], min(half, 100e3) if half > 20e3 else 8e3)
            hits = [e for e in live.ledger.entries.values() if e.waveform_id == r["waveform"] and e.level >= Level.VERIFIED
                    and abs(e.fc - f) <= (tol if e.channel else max(tol, 0.5 * e.params.bw_hz))]
            t = min((x for e in hits for k, x in e.reached.items() if k in ("verified", "confirmed")), default=None)
            lv = max((e.level for e in hits), default=Level.DETECTED)
            em.append({"waveform": r["waveform"], "fc_mhz": round(f / 1e6, 4), "file": r["level"], "live": lv.name.lower() if hits else "missing", "t": t})
            times += [t] if t is not None else []
        out["emitters"] = {"file": len(em), "live": len(times), "confirmed_file": sum(e["file"] == "confirmed" for e in em),
                           "confirmed_live": sum(e["live"] == "confirmed" for e in em), "median_s": round(statistics.median(times), 3) if times else None,
                           "last_s": round(max(times), 3) if times else None, "within_1s": sum(t <= 1.0 for t in times), "rows": em}
    want = {(round(float(b["t0_s"]), 5), round(float(b["f_lo_hz"]) / 1e3), round(float(b["f_hi_hz"]) / 1e3)): b for b in csv.DictReader(open(rep / "lut_boxes.csv"))}
    last = max((x[1] for x in live.det_log), default=0.0)
    c, other, unmatched = {"own": Counter(), "guess": Counter(), "none": Counter()}, Counter(), 0
    for i, st, t0, lo, hi in live.det_log:
        if st != last:
            continue
        b, lab = want.get((round(t0, 5), round(lo / 1e3), round(hi / 1e3))), live.labels.get(i)
        if b is None or lab is None:
            unmatched += 1
            continue
        kind = "own" if b["level"] in ("verified", "confirmed") else "guess" if b["level"] == "candidate" else "none"
        tf, lf = family(b["label"]), family(lab.label) | {f for x in lab.coresident for f in family(x)}
        k = "no label" if not lf else "labelled" if kind == "none" else "same" if lf <= tf else "among several" if tf & lf else "another"
        c[kind][k] += 1
        if k == "another":
            other[(b["label"], b["level"], lab.label)] += 1
    out["boxes"] = {k: dict(v) for k, v in c.items()}
    out["boxes_unmatched"] = unmatched
    out["another_family"] = [[*k, n] for k, n in other.most_common(12)]
    return out


def _q(v: list[float]) -> dict:
    return {"n": len(v), "median_s": round(statistics.median(v), 3), "max_s": round(max(v), 3)} if v else {"n": 0}


def latency(live) -> dict:
    out = {}
    for what in ("candidate", "verified", "confirmed"):
        out[what] = _q([e.reached[what] - e.first_seen for e in live.ledger.entries.values() if what in e.reached and e.kind != "sibling"])
    out["siblings_found"] = _q([e.reached[e.level.name.lower()] - live.ledger.entries[e.parent].first_seen
                                for e in live.ledger.entries.values() if e.kind == "sibling" and e.parent in live.ledger.entries
                                and e.level.name.lower() in e.reached])
    return out


def reference_channels(ref) -> list[dict]:
    """The reference ledger's channels at VERIFIED or CONFIRMED: (waveform, centre, half width, level, kind)."""
    from nacw.core.types import Level
    out = []
    for e in ref.ledger.entries.values():
        if e.level >= Level.VERIFIED and e.waveform_id:
            half = 0.5 * (e.channel[1] if e.channel else e.params.bw_hz)
            out.append({"eid": e.eid, "waveform": e.waveform_id, "fc": e.fc, "half": max(half, 1.0), "level": e.level.name.lower(),
                        "kind": e.kind, "label": e.label_text})
    return sorted(out, key=lambda r: r["fc"])


def coverage(live, refs: list[dict]) -> dict:
    """When the run first held each reference channel at its level or better (stream time from the start of the run), and
    `reached_7s`: how many by the count of the earlier tables, which missed a channel that went straight to CONFIRMED where the
    reference stopped at VERIFIED, and one found from a box of its own where the reference had cut it from a wider one."""
    from nacw.core.types import Level
    times, missing, strict = [], [], 0
    for r in refs:
        lv = Level[r["level"].upper()]
        hits = [e for e in live.ledger.entries.values() if e.waveform_id == r["waveform"] and e.level >= lv and (e.kind == "sibling") == (r["kind"] == "sibling")
                and abs(e.fc - r["fc"]) <= max(r["half"], 0.5 * (e.channel[1] if e.channel else e.params.bw_hz))]
        strict += any(e.kind == r["kind"] and math.isfinite(e.reached.get(r["level"], math.inf)) for e in hits)
        t = min((e.reached.get(k, math.inf) for e in hits for k in ("verified", "confirmed") if Level[k.upper()] >= lv), default=math.inf)
        if math.isfinite(t):
            times.append(t)
        else:
            missing.append(f"{r['label']} {r['fc'] / 1e6:.4f} MHz ({r['level']}{', ' + r['kind'] if r['kind'] != 'detection' else ''})")
    return {"reference": len(refs), "reached": len(times), "reached_7s": strict, "all_by_s": round(max(times), 3) if times and not missing else None,
            "median_s": round(statistics.median(times), 3) if times else None, "last_s": round(max(times), 3) if times else None,
            "missing": missing}


def scrubbed(ledger: dict) -> dict:
    """A ledger's JSON without what a decoder read off the air (evidence texts, identities): labels, levels and boxes only."""
    for e in ledger["entries"]:
        e["identity"], e["verified_by"], e["encryption"] = {}, "", ""
        e["note"] = "" if e["level"] in ("verified", "confirmed") else e["note"]
        for a in e["attempts"]:
            a.pop("why", None)
    return ledger


def pending_at_end(live) -> dict:
    """What is pending when the stream ends, by reason."""
    why = Counter()
    rows = []
    for e in live.ledger.entries.values():
        if e.state != "pending":
            continue
        if e.stage in ("unmeasured", "sighted"):
            r = "unmeasured (intake behind)" if e.stage == "unmeasured" and not getattr(e, "sighting", {}).get("low") else \
                "unmeasured: " + live._waits_for(e)
        elif e.stage == "swept":
            r = "verified, waiting for a longer channel search"
        elif live._next_ok.get(e.eid, -math.inf) > live.now:
            r = "measured, back-off for more signal"
        elif not live._ready(e):
            r = "measured, waiting for a longer window (or its IQ is gone)"
        else:
            r = "measured, due, not worked (budget)"
        r = ("child: " if e.kind == "child" else "") + r
        why[r] += 1
        rows.append({"entry": e.eid, "fc_mhz": round(e.fc / 1e6, 4), "label": e.label_text, "kind": e.kind, "why": r,
                     "attempts": len(e.attempts), "waveforms": ";".join(e.waveforms)})
    looks = [x[0] for x in live._sweep_items()] if hasattr(live, "_sweep_items") else []
    queues = {"channel_searches_due": sum(x < 1 or x == 2 for x in looks), "longer_looks_nothing_waits_for": sum(x == 1.1 for x in looks),
              "siblings_due": sum(1 for (_, _), due in live._sib_queue.items() if due <= live.now),
              "siblings_later": sum(1 for (_, _), due in live._sib_queue.items() if due > live.now),
              "followups": len(live._follow_queue), "splits": len(live._split_queue), "spot_checks": len(live._spots)}
    return {"by_reason": dict(why.most_common()), "queues": queues, "examples": rows[:12], "n": len(rows)}


def backlog_series(res, points: int = 12) -> list[dict]:
    fr = res.frames
    if not fr:
        return []
    step = max(1, len(fr) // points)
    keep = fr[::step] + ([fr[-1]] if (len(fr) - 1) % step else [])
    return [{"t": f["t"], "unmeasured": f["pending_unmeasured"], "measured": f["pending_measured"], "waiting": f["waiting"],
             "entries": f["entries"], "settled": f["settled"], "credit_s": f["credit_s"]} for f in keep]


def summarise(live, res, wall: float, m: dict, refs: list[dict], budget: float) -> dict:
    stream = max(res.frames[-1]["t"] if res.frames else 0.0, live.now)
    secs = {k: round(live.seconds.get(k, 0.0), 3) for k in WORK}
    work = sum(secs.values())                                                 # spot_verify (a spot check's verifier) is apart from spot
    loops = [{"loop": p["loop"], "explained": p["explained_frac"], "attempts": p["attempts"], "measured": p["measured"],
              "stage1_s": p["stage1_s"], "stage23_s": p["stage23_s"], "children_s": p["children_s"], "wall_s": p["wall_s"]} for p in res.plays]
    out = getattr(live, "outside_s", {"submit": 0.0, "step": 0.0})
    paid = work - sum(secs[k] for k in ("gate", "scheduling"))                # the items alone: the accounting before phase 9L
    return {"budget": budget, "stream_s": round(stream, 3), "items_fraction": round(paid / max(stream, 1e-9), 3),
            "loop_fraction": round((out["submit"] + out["step"]) / max(stream, 1e-9), 3), "gate_fraction": round(out["submit"] / max(stream, 1e-9), 4),
            "charged": bool(live.seconds.get("gate")), "intake": live.intake_summary() if hasattr(live, "intake_summary") else None, "wall_s": round(wall, 2), "machine": m,
            "work_s": round(work, 3), "work_fraction": round(work / max(stream, 1e-9), 3),
            "fraction": {k: round(v / max(stream, 1e-9), 4) for k, v in secs.items()}, "seconds": secs,
            "overrun_s": round(live.overrun_s, 3), "overruns": live.stats["overruns"], "deferred": live.stats["deferred"],
            "stats": {k: live.stats[k] for k in ("detections", "explained", "measured", "attempts", "confirmed", "verified", "settled",
                                                   "parked", "spot_checks", "splits", "children", "children_dropped", "stage1_batches",
                                                   "siblings_tried", "followups", "dropped", *(k for k in live.stats if k.startswith("guess")))},
            "guesses": live.guess_summary() if hasattr(live, "guess_summary") else None,
            "latency": latency(live), "coverage": coverage(live, refs), "backlog": backlog_series(res), "pending_end": pending_at_end(live),
            "loops": loops, "costs": live.cost.table()}


def first_pass(live, res, duration_s: float) -> dict:
    """An unlooped stream with every bit of its work done (large budget, drained): the new parameter sets it presents per
    second (box shapes no entry was seen with when they came), and the work all of it took. Below 1 the stream is kept up with at
    1x however long it goes on like this; new sets per second of work is the rate the loop can take in at 1x."""
    out = live.outside_s
    work = out["submit"] + out["step"]
    s = live.stats
    new = s["new_entries"] + s.get("known_channel", 0) + s.get("known_fragment", 0)
    return {"stream_s": round(duration_s, 3), "detections": s["detections"], "new_sets": new, "new_sets_per_s": round(new / duration_s, 1),
            "work_s": round(work, 3), "work_per_stream_s": round(work / duration_s, 3), "sustained_new_sets_per_s_at_1x": round(new / max(work, 1e-9), 1),
            "gate_s": round(out["submit"], 3), "measured": s["measured"], "attempts": s["attempts"], "channels_searched": s.get("sweep_channels", 0),
            "seconds": {k: round(v, 3) for k, v in live.seconds.items()}, "pending": pending_at_end(live)["by_reason"],
            "labelled": sum(e.level.name in ("VERIFIED", "CONFIRMED") for e in live.ledger.entries.values())}


def verdict(s: dict) -> str:
    c, p = s["coverage"], s["pending_end"]
    due = sum(v for k, v in p["by_reason"].items() if "unmeasured" in k or "due" in k)
    ok = not c["missing"] and due == 0 and s["loops"][-1]["explained"] >= 0.99
    return "real time" if ok else "not real time"


def md(results: dict) -> str:
    L = ["# Live mode against real time", ""]
    for band, runs in results.items():
        ref = runs.get("reference", {})
        L += [f"## {band}: {runs['stem']}", "",
              f"Reference ({ref.get('budget', '')} x, 3 loops): {len(runs['refs'])} verified / confirmed channels.", "",
              "| budget | verdict | work / stream (all of the loop) | items alone | gate | stage 1 | stages 2/3 | spot | split + children | siblings + follow-ups | overrun s | "
              "candidate med / max s | verified med / max s | confirmed med / max s | reference reached (7S count) | all by s | pending at end | last loop explained | load |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|---:|---|"]
        for b, s in runs["budgets"].items():
            f, lat, c = s["fraction"], s["latency"], s["coverage"]
            lm = lambda k: f"{lat[k].get('median_s', '-')} / {lat[k].get('max_s', '-')}"  # noqa: E731
            L.append(f"| {b} x | {verdict(s)} | {s['loop_fraction']:.2f} | {s['items_fraction']:.2f} | {s['gate_fraction']:.3f} | {f['stage1']:.3f} | {f['stage23']:.3f} | {f['spot'] + f['spot_verify']:.3f} | "
                     f"{f['split'] + f['children']:.3f} | {f['siblings'] + f['followups']:.3f} | {s['overrun_s']:.2f} | {lm('candidate')} | "
                     f"{lm('verified')} | {lm('confirmed')} | {c['reached']}/{c['reference']} ({c['reached_7s']}) | {c['all_by_s'] if c['all_by_s'] is not None else 'never'} | "
                     f"{s['pending_end']['n']} | {s['loops'][-1]['explained']:.3f} | {s['machine']['loadavg'][0]} |")
        L.append("")
        for b, s in runs["budgets"].items():
            L += [f"### {band} at {b} x", "", f"stream {s['stream_s']} s, wall {s['wall_s']} s, stage-1 batches {s['stats']['stage1_batches']}, "
                  f"measured {s['stats']['measured']}, attempts {s['stats']['attempts']}, deferred {s['deferred']}, overruns {s['overruns']}", "",
                  "Backlog (pending entries): " + "; ".join(f"t {x['t']:.1f}: {x['unmeasured']} unmeasured, {x['measured']} measured "
                                                          f"({x['waiting']} waiting)" for x in s["backlog"]), "",
                  "Pending at the end: " + (json.dumps(s["pending_end"]["by_reason"]) if s["pending_end"]["n"] else "none")
                  + f"; queues {json.dumps(s['pending_end']['queues'])}", ""]
            if s["coverage"]["missing"]:
                L += ["Reference channels not reached: " + "; ".join(s["coverage"]["missing"][:20]), ""]
            L += ["Per loop: " + "; ".join(f"{x['loop']}: {100 * x['explained']:.0f} % explained, {x['attempts']} attempts, "
                                          f"{x['measured']} measured" for x in s["loops"]), ""]
    return "\n".join(L) + "\n"


def unlooped(a, out: Path) -> int:
    """--once and --chain: what a stream that never repeats asks for, and how far a budget gets with it."""
    import ast
    from nacw.pipeline.replay import Play, frames_of
    overrides = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.config)}
    caps = [(b, *load_band(b)) for b in a.band]
    groups = [caps] if a.chain else [[c] for c in caps]
    results = {}
    for g in groups:
        name = "+".join(b for b, _, _ in g)
        plays = [Play(stem, cap, 1) for _, stem, cap in g]
        dur = sum(frames_of(cap)[2] for _, _, cap in g)
        live, res, wall, m = run("", {}, a.reference_budget, 1, a.engine, max_credit=1e6, overrides=overrides, plays=plays, drain_s=4.0)
        fp = dict(first_pass(live, res, dur), machine=m)
        results[name] = {"first_pass": fp, "budgets": {}}
        print(f"{name}: {json.dumps(fp)}", flush=True)
        for p in res.plays:                                                   # a later play on a band the earlier ones filled the ledger for
            print(f"   play {p['capture'][:40]}: {p['t1'] - p['t0']:.2f} s, {p['detections']} detections, {100 * p['explained_frac']:.0f} % explained at once, "
                  f"{p['new_entries']} new entries, wall {p['wall_s']} s", flush=True)
        results[name]["plays"] = res.plays
        refs = reference_channels(live)
        (out / f"{name}_reference.json").write_text(json.dumps(scrubbed(live.ledger.to_json()), default=str))
        for b in (a.budgets if a.chain else []):
            live, res, wall, m = run("", {}, b, 1, a.engine, overrides=overrides, plays=[Play(stem, cap, 1) for _, stem, cap in g])
            s = summarise(live, res, wall, m, refs, b)
            results[name]["budgets"][f"{b:g}"] = s
            (out / f"{name}_{b:g}x_ledger.json").write_text(json.dumps(scrubbed(live.ledger.to_json()), default=str))
            print(f"{name} {b:g}x, unlooped {dur:.2f} s: loop {s['loop_fraction']:.2f} of the stream; coverage {s['coverage']['reached']}/{s['coverage']['reference']}; "
                  f"pending {s['pending_end']['by_reason']}; stats {json.dumps(s['stats'])}", flush=True)
        (out / "unlooped.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat-1x", type=int, default=1, help="runs at 1 x (each after the other; the tables list every one)")
    ap.add_argument("--band", nargs="*", default=None, help=f"of {', '.join(BANDS)} (default: the four of phase 7S, or none with --look)")
    ap.add_argument("--look", action="append", default=[], help="NAME=FOLDER: a recording with its masks (M12S), used as a band of that name")
    ap.add_argument("--reference-file-mode", action="store_true", help="with --file-report: the reference channels are file mode's verified emitters")
    ap.add_argument("--file-report", default=None, help="folder of nacw classify reports on the same recordings: compare every run with file mode")
    ap.add_argument("--budgets", nargs="*", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--loops", type=int, default=10)
    ap.add_argument("--reference-budget", type=float, default=1000.0)
    ap.add_argument("--engine", default=None, choices=["batch", "legacy"], help="stage-1 engine (default: NACW_MEASURE, else batch)")
    ap.add_argument("--config", nargs="*", default=[], help="LiveConfig overrides key=value (Python literals) for the budgeted runs")
    ap.add_argument("--reference-from", default=None, help="realtime.json of an earlier run: reuse its reference channels per band")
    ap.add_argument("--once", action="store_true", help="each band played once at the reference budget and drained: the new parameter sets it presents "
                    "per second and the work they take (first_pass)")
    ap.add_argument("--chain", action="store_true", help="play the bands one after the other as one unlooped stream (its own reference: the same stream "
                    "at the reference budget, drained)")
    a = ap.parse_args(argv)
    LOOKS.update((n, Path(p)) for n, p in (x.split("=", 1) for x in a.look))
    a.band = (a.band if a.band is not None else [] if LOOKS else ["fm_sweep", "lte700", "ism100", "lmr800"]) + list(LOOKS)
    if bad := [b for b in a.band if b not in BANDS and b not in LOOKS]:
        ap.error(f"unknown band {bad}")
    reports = Path(a.file_report) if a.file_report else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.once or a.chain:
        return unlooped(a, out)
    import ast
    overrides = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.config)}
    earlier = json.loads(Path(a.reference_from).read_text()) if a.reference_from else {}
    results = {}
    for band in a.band:
        stem, cap = load_band(band)
        report = find_report(reports / band if reports and (reports / band).is_dir() else reports, stem)
        if a.reference_file_mode and report is not None and (refs := file_references(report)):
            results[band] = {"stem": stem, "refs": refs, "reference": {"budget": "file mode", "from_file": str(report)}, "budgets": {}}
        elif band in earlier:
            refs = earlier[band]["refs"]
            results[band] = {"stem": stem, "refs": refs, "reference": dict(earlier[band]["reference"], from_file=a.reference_from), "budgets": {}}
        else:
            live, res, wall, m = run(stem, cap, a.reference_budget, 3, a.engine, max_credit=1e6)
            refs = reference_channels(live)
            results[band] = {"stem": stem, "refs": refs, "reference": {"budget": a.reference_budget, "wall_s": round(wall, 1), "machine": m,
                                                                      "seconds": {k: round(v, 2) for k, v in live.seconds.items()}},
                             "budgets": {}}
        results[band]["config"] = overrides
        print(f"{band}: reference {len(refs)} channels verified / confirmed ({results[band]['reference'].get('from_file') or 'this run'})", flush=True)
        for b, rep in [(b, k) for b in a.budgets for k in range(a.repeat_1x if b == 1 else 1)]:
            live, res, wall, m = run(stem, cap, b, a.loops, a.engine, overrides=overrides)
            s = summarise(live, res, wall, m, refs, b)
            if report is not None:
                s["file_mode"] = against_file(live, report)
                fm = s["file_mode"]
                print(f"{band} {b:g}x against file mode: emitters {json.dumps({k: v for k, v in fm.get('emitters', {}).items() if k != 'rows'})}; boxes {json.dumps(fm['boxes'])}", flush=True)
            results[band]["budgets"][f"{b:g}" + (f" #{rep + 1}" if rep else "")] = s
            d = out / band / (f"{b:g}x" + (f"_{rep + 1}" if rep else ""))
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(json.dumps(s, indent=1, default=str))
            live.ledger.to_markdown(d / "ledger.md")
            (d / "ledger.json").write_text(json.dumps(scrubbed(live.ledger.to_json()), indent=1, default=str) + "\n")
            (d / "trace.json").write_text(json.dumps({"trace": live.trace, "frames": res.frames, "costs": live.cost.table()}))
            print(f"{band} {b:g}x: {verdict(s)}; work {s['loop_fraction']:.2f} of the stream (items alone {s['items_fraction']:.2f}, gate {s['gate_fraction']:.3f}) ({json.dumps(s['fraction'])}); coverage "
                  f"{s['coverage']['reached']}/{s['coverage']['reference']} (7S count {s['coverage']['reached_7s']}) by {s['coverage']['all_by_s']}; pending {s['pending_end']['by_reason']}; "
                  f"load {m['loadavg']}", flush=True)
            (out / "realtime.json").write_text(json.dumps(results, indent=1, default=str))
            (out / "realtime.md").write_text(md(results))
    print(md(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
