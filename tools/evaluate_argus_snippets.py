#!/usr/bin/env python3
"""The live loop on snippets alone against the live loop on the full band (docs/ARGUS_BRIDGE.md).

    python tools/evaluate_argus_snippets.py --out <dir> --select fm_broadcast_73 wifi_2g4_2387 [--ways band recorded time_only guard long_fir]
           [--loops 2] [--budget 1000]

For recordings that exist both ways (the wide recording and what ARGUS's sink wrote from it), the same boxes at the same times go through
the same loop with the same budget; only where the samples come from differs:

    band         the wide recording (what `nacw live` does)
    recorded     the snippets the sink wrote: frequency mode, 25 % oversampling, a 129-tap low-pass, and nothing else
    keep_folded  the same, using also the frequencies a neighbour folds into (what the rule in integrations.argus.stream leaves out)
    time_only    ARGUS's other snipper mode, cut from the recording in memory: the whole band while anything is on
    guard        frequency mode with the 10 MHz additive guard the demo's v2 classifier sets (USRP_SNIP_ADDITIVE_GUARD_HZ)
    long_fir     frequency mode with 25 % oversampling and a low-pass as long as the decimation needs

The simulated ways use integrations.argus.snipper.ddc, which reproduces the recorded snippets. Nothing cut from a recording is written to disk.
Entries are compared by waveform and channel. The default budget (1000 x real time) leaves out the question of speed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nacw.core import registry, stage_engine  # noqa: E402
from nacw.core.capture import CaptureIQ  # noqa: E402
from nacw.core.library import DEFAULT_LIBRARY, load_library  # noqa: E402
from nacw.core.types import Level  # noqa: E402
from nacw.integrations.argus.geometry import frame_geometry  # noqa: E402
from nacw.integrations.argus.loop import StreamLoop  # noqa: E402
from nacw.integrations.argus.messages import SignalSnippet, SnippetBatchMessage  # noqa: E402
from nacw.integrations.argus.sink import read_folder  # noqa: E402
from nacw.integrations.argus.snipper import SnipperConfig, ddc  # noqa: E402
from nacw.pipeline.artefacts import recording_meta  # noqa: E402
from nacw.stage1_lut import measure_batch  # noqa: E402
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig  # noqa: E402

OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")
WAYS = ("band", "recorded", "keep_folded", "time_only", "guard", "long_fir")


def find(select: list, root: Path = OOD) -> list[tuple[str, Path, Path]]:
    """[(name, snippets folder, wide recording)] of the recorded sink folders whose name (or <folder>/<name>) contains a pattern."""
    out = []
    for pre in sorted(root.glob("*_preprocessed_m12s*")):
        wide = root / pre.name.split("_preprocessed")[0]
        for d in sorted(p for p in pre.iterdir() if p.is_dir()):
            if any(s in f"{pre.name}/{d.name}" for s in select):
                data = wide / d.name / f"{d.name}.sigmf-data"
                if data.exists() and any((d / d.name / "snippets").glob("*.sigmf-meta")):
                    out.append((f"{pre.name}/{d.name}", d / d.name / "snippets", data))
    return out


def recording(data: Path) -> tuple[str, float, float]:
    m = json.loads(data.with_suffix(".sigmf-meta").read_text())
    return m["global"]["core:datatype"], float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"])


def frames_of(snips: list) -> dict[int, list]:
    by: dict = {}
    for s in snips:
        by.setdefault(s.frame_number, []).append(s)
    return dict(sorted(by.items()))


def cutter(way: str, data: Path, dtype: str, rate: float, fc: float):
    """frame's snippets -> the snippets another snipper setting would have made of the same boxes, from the recording, in memory."""
    from nacw.core.backend import default_xp
    xp = default_xp()
    mm = np.memmap(data, dtype={"ci16_le": "<i2", "cf32_le": "<f4"}[dtype], mode="r")
    scale = np.float32(1 / 32768 if dtype == "ci16_le" else 1.0)

    def raw(a: int, n: int):
        x = xp.asarray(np.array(mm[2 * a: 2 * (a + n)])).astype(xp.float32) * scale
        return xp.ascontiguousarray(x).view(xp.complex64)

    def cut(snips: list) -> list:
        if way == "time_only":
            iv: list = []
            for s in sorted(snips, key=lambda s: s.orig_sample_start):
                a, b = s.orig_sample_start, s.orig_sample_start + s.orig_sample_count
                if iv and a <= iv[-1][1]:
                    iv[-1][1] = max(iv[-1][1], b)
                    iv[-1][2] += s.annotations
                else:
                    iv.append([a, b, list(s.annotations)])
            return [SignalSnippet(snips[0].frame_number, a, b - a, rate, rate, fc, b - a, raw(a, b - a), an, band_center_hz=fc) for a, b, an in iv]
        out = []
        for s in snips:
            a = s.annotations[0]
            bw, f0 = a.freq_upper_hz - a.freq_lower_hz, 0.5 * (a.freq_lower_hz + a.freq_upper_hz)
            y, q = ddc(raw(s.orig_sample_start, s.orig_sample_count), f0 - fc, rate, bw, config_of(way))
            out.append(SignalSnippet(s.frame_number, s.orig_sample_start, s.orig_sample_count, rate, rate / q, f0, len(y), y, [a], band_center_hz=fc))
        return out
    return cut


def config_of(way: str) -> SnipperConfig:
    return SnipperConfig(0.0, 10e6) if way == "guard" else SnipperConfig(fir_num_taps=0) if way == "long_fir" else SnipperConfig()


def run(way: str, name: str, folder: Path, data: Path, lib: dict, loops: int, budget: float, split: bool = True) -> tuple:
    """(LiveClassifier, seconds, extra) of one way."""
    dtype, rate, fc = recording(data)
    snips = read_folder(folder, fc)
    frames = frames_of(snips)
    geo = frame_geometry(rate)
    FS = geo["frame_samples"]
    cfg = LiveConfig(split_wide=split, max_credit_s=1e6 if budget >= 100 else 30.0)
    t0 = time.perf_counter()
    if way == "band":
        from nacw.pipeline.replay import _backend
        live = LiveClassifier(lib, config=cfg)
        cap = CaptureIQ(data, dtype, rate, fc, backend=_backend(live))
        live.warm_up(cap)
        dur = cap.duration
        t0 = time.perf_counter()
        for k in range(loops):
            cap.free()
            off = k * dur
            for f in range(1, max(frames) + 1):
                if f * FS / rate > dur:
                    break
                live.submit([Detection(a.freq_lower_hz, a.freq_upper_hz, off + s.orig_sample_start / rate, s.orig_sample_count / rate, cap, off, "recording", f,
                                       geo["bin_hz"], geo["row_s"], geo["frame_s"], name, rate, fc, data, dtype)
                             for s in frames.get(f, []) for a in s.annotations], off + f * FS / rate, name)
                live.step(budget * FS / rate)
        return live, time.perf_counter() - t0, {}
    make = None if way in ("recorded", "keep_folded") else cutter(way, data, dtype, rate, fc)
    lp = StreamLoop(lib, config=cfg, center_hz=fc, snipper=config_of(way), hold_s=5.0, hold_bytes=16 << 30,
                    fold_db=60.0 if way == "keep_folded" else -25.0, receiver=recording_meta(data).get("global"))
    warm = lp.warm_up(rate, fc)
    dur = CaptureIQ(data, dtype, rate, fc).duration
    n_loop = int(dur * rate) // FS
    cut_s = 0.0
    t0 = time.perf_counter()
    for _ in range(loops):                                 # each loop a stream of its own (the frame numbers start over), as each play is above
        for f, ss in frames.items():
            if f > n_loop:
                break
            t1 = time.perf_counter()
            ss = make(ss) if make else ss
            cut_s += time.perf_counter() - t1
            lp.feed(SnippetBatchMessage(ss, f))
            src = lp.tuned[0].src                          # a live stream has no end: here the loop may know it, as it does of a recording
            src.n = src._ch.n = n_loop * FS
            lp.work(budget * FS / rate)
    x = next(iter(lp.tuned.values())).src
    return lp.live, time.perf_counter() - t0 - cut_s, {"warm_up_s": round(warm, 1), **x.stats, "chunks": dict(x._ch.stats), "loop": lp.summary()["labels"]}


def held(live) -> dict:
    """{(waveform, channel centre kHz): level} at verified or better."""
    out: dict = {}
    for e in live.ledger.entries.values():
        if e.level >= Level.VERIFIED:
            k = (e.waveform_id, round(e.fc / 1e3))
            out[k] = max(out.get(k, Level.DETECTED), e.level)
    return out


def match(a: dict, b: dict) -> tuple[list, list]:
    """(entries of `a` that `b` holds: [(key, level in a, level in b)], entries of `a` that it does not): the same waveform within a third of its channel."""
    got, miss = [], []
    for (w, f), lv in a.items():
        v = registry.verifier(w) or registry.demodulator(w)
        tol = max(1.0, min(float(getattr(v, "bandwidth_hz", 0.0) or 0.0) / 3e3, 500.0))
        hit = max((x for (w2, f2), x in b.items() if w2 == w and abs(f2 - f) <= tol), default=None)
        (got.append(((w, f), lv, hit)) if hit is not None else miss.append(((w, f), lv)))
    return got, miss


def boxes(live) -> Counter:
    return Counter(x.entry_level for x in map(live.label_of, live.labels))


def guessed(live) -> dict:
    """{rule: entries, "boxes": the detections an entry with a last best guess labels}, and how much of the look could be averaged."""
    es = {e.eid: e for e in live.ledger.entries.values() if e.how}
    n = Counter(e.how for e in es.values())
    by = Counter(es[x.explained_by[0]].how for x in map(live.label_of, live.labels) if x.explained_by and x.explained_by[0] in es)
    return {"entries": dict(n), "boxes": dict(by), "looks": list(live.guess_summary()["looks"].values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", nargs="+", required=True)
    ap.add_argument("--ways", nargs="+", default=["band", "recorded", "time_only"], choices=WAYS)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--budget", type=float, default=1000.0)
    a = ap.parse_args()
    lib = load_library(None, str(DEFAULT_LIBRARY))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, folder, data in find(a.select):
        ref = None
        for way in dict.fromkeys(["band"] + a.ways):
            stage_engine.reset_fallbacks()
            measure_batch.reset_fallbacks()
            live, secs, extra = run(way, name, folder, data, lib, a.loops, a.budget)
            h = held(live)
            ref = h if way == "band" else ref
            got, miss = match(ref, h)
            _, new = match(h, ref)
            n = sum(boxes(live).values())
            row = {"capture": name, "way": way, "held": len(h), "confirmed": sum(v == Level.CONFIRMED for v in h.values()), "of_band": f"{len(got)}/{len(ref)}",
                   "confirmed_of_band": f"{sum(x == Level.CONFIRMED for _, lv, x in got if lv == Level.CONFIRMED)}/{sum(v == Level.CONFIRMED for v in ref.values())}",
                   "missing": Counter(k[0] for k, _ in miss), "new": [f"{k[0]}@{k[1] / 1e3:.3f}:{lv.name.lower()}" for k, lv in new],
                   "missing_list": [f"{k[0]}@{k[1] / 1e3:.3f}:{lv.name.lower()}" for k, lv in miss],
                   "stage_fallbacks": stage_engine.fallback_count(), "stage1_fallbacks": measure_batch.fallback_count(),
                   "detections": n, "box_levels": dict(boxes(live)), "guesses": guessed(live), "guesses_s": round(live.seconds["guesses"], 3), "work_s": round(secs, 1), **extra}
            rows.append(row)
            tag = name.replace("/", "__")
            live.ledger.save(out / f"{tag}__{way}.json")
            (out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
            bl = row["box_levels"]
            print(f"{name.split('/')[1][:44]:44s} {way:11s} held {row['held']:3d} (conf {row['confirmed']:3d}) of band's {row['of_band']:>8s} conf {row['confirmed_of_band']:>7s} "
                  f"new {len(new):2d} | boxes v+c {100 * (bl.get('verified', 0) + bl.get('confirmed', 0)) / max(n, 1):3.0f}% guess {100 * bl.get('candidate', 0) / max(n, 1):3.0f}% "
                  f"| {secs:5.1f} s | fallbacks {row['stage_fallbacks']}+{row['stage1_fallbacks']} | missing {dict(row['missing'])} | new {row['new'][:6]} "
                  f"| last guesses {row['guesses']['entries']} on boxes {row['guesses']['boxes']}, {row['guesses_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
