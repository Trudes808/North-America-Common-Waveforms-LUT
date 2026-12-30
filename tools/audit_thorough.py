"""What `nacw classify` (thorough) and `nacw classify --quick` call signals that are not in the library: the chance of a false name per box, measured (phase 23E).

    python -m tools.audit_thorough run --out <dir> [--bands 2440 915 ...] [--scenes 4] [--sources other|returning|noise|library]
    python -m tools.audit_thorough deaf --out <dir> --root <folder of recordings with nothing on the port> ... [--max-rate 125e6]
    python -m tools.audit_thorough look --select <look id of tools.wideband_looks> --mode quick|thorough --out <dir>
    python -m tools.audit_thorough table --out <dir>

A scene is half a second at 20 MSps on the centre of a band, holding bursts of sources no waveform of the library makes (tools.audit_false_positives.other_piece: tones, chirps, pulses, random FSK, PSK, OFDM,
spur combs, clipped and periodic noise ...) shaped like the waveforms of that band, or (returning) up to 0.4 s of what defeats a bound that counts samples as independent (REPEATING, and noise repeated at the
own period of the waveform it is shaped like), or only noise, or (library) the test transmitters of waveforms of OTHER bands. Every burst gets a box of its own
size and place or, every other one, a box five times as long and four times as wide. File mode goes through each scene as --quick does and as the command without it does. Until 2026-12-29 the two were called `default` and `thorough`; `table` reads such results as quick. All names at verified or better are false; `library` counts
one as false only when the waveform it names is not the transmitter's or one it shares its signature with."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import cascade
from nacw.pipeline.thorough import Budget
from nacw.synth.waveforms._base import on_power
from tools.audit_false_positives import OTHER, PERIODS, REPEATING, _own, library_piece, noise_only, other_piece, overlap_declared, rng_of

FS, SECONDS, ROWS = 20e6, 0.5, 512
ROW, COL = 1024 / FS, FS / 1024
BANDS = (2440, 915, 155, 460, 860, 98, 125, 1925, 836, 1090, 978, 930, 5250, 2140)
BANDS += (433.92, 1575.42, 2332, 5800, 5900, 137.5, 411, 1621, 4965)      # where the ids of 2026-12-27 are (411: the radiosondes above 400.15 MHz)
SOURCES = [s for s in OTHER if s not in ("zeros", "constant", "noise")]
OWN_PERIOD = "noise at its own period"
RETURNING = (*REPEATING, OWN_PERIOD)
PER_SCENE = 24
MODES = ("quick", "thorough")


def targets(library: dict, fc: float) -> list[str]:
    lo, hi = fc - 0.4 * FS, fc + 0.4 * FS
    return sorted({w for e in library["entries"] if e.get("kind") != "cross_track" for a, b in e.get("freq_ranges_hz", []) if a < hi and b > lo
                   for w in e.get("waveforms") or [] if registry.synth(w) is not None})


def scene(library: dict, mhz: float, k: int, sources: str) -> tuple[np.ndarray, list, list]:
    """(samples, boxes (t0, t1, f_lo, f_hi), what each holds)."""
    fc, rng, n = mhz * 1e6, rng_of("thorough", mhz, k, sources), int(SECONDS * FS)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5)).astype(np.complex64)
    mine = targets(library, fc)
    foreign = [w for w in registry.available("synth") if w not in mine and registry.verifier(w) is not None]
    boxes, what = [], []
    for j in range(PER_SCENE):
        w = mine[int(rng.integers(len(mine)))]
        bw = min(float(registry.synth(w).bw_hz), 0.4 * FS)
        dur = float(np.clip(10 ** rng.uniform(-3.2, -1.2), 4 * ROW, 0.08))
        if sources == "returning":
            dur = float(10 ** rng.uniform(-2.2, -0.4))
        t0 = float(rng.uniform(0.0, SECONDS - dur))
        src = "noise"
        if sources == "other":
            src = SOURCES[(j + k) % len(SOURCES)]
        elif sources == "returning":
            src = RETURNING[(j + k) % len(RETURNING)]
        elif sources == "library":
            src = foreign[int(rng.integers(len(foreign)))]
            bw = float(registry.synth(src).bw_hz)
            if bw > 0.4 * FS:
                continue
        f = fc + float(rng.uniform(-0.45 * FS + bw, 0.45 * FS - bw))
        if src != "noise":
            m = int(dur * FS)
            if src == OWN_PERIOD:
                y = own_period(w, bw, m, rng)
            else:
                y = library_piece(src, dur, FS, rng) if sources == "library" else other_piece(src, w, m, FS, rng)
            y = np.asarray(y, dtype=np.complex64)[:m]
            p = on_power(y) if len(y) else 0.0
            if p <= 0:
                continue
            snr = float(rng.uniform(5, 30))                    # in the source's own width
            i = int(t0 * FS)
            x[i: i + len(y)] += y * np.exp(2j * np.pi * (f - fc) / FS * np.arange(len(y))).astype(np.complex64) * np.float32(math.sqrt(10 ** (snr / 10) * bw / FS / p))
        half = 0.5 * max(bw, 2 * COL)
        a, b, lo, hi = t0, t0 + dur, f - half, f + half
        if j % 2:
            a, b, lo, hi = a - 1.5 * dur, b + 2.5 * dur, lo - 2 * half, hi + 4 * half
        a, b = max(a, 0.0), min(b, SECONDS)
        boxes.append((math.floor(a / ROW) * ROW, min(math.ceil(b / ROW) * ROW, SECONDS), max(fc - 0.5 * FS, fc + math.floor((lo - fc) / COL) * COL), min(fc + 0.5 * FS, fc + math.ceil((hi - fc) / COL) * COL)))
        what.append((src, bool(j % 2)))
    return x, boxes, what


def own_period(w: str, bw: float, n: int, rng) -> np.ndarray:
    """Noise as wide as waveform w that repeats at the period of w's own frames (tools.audit_false_positives.PERIODS), or at any where w has none."""
    T = _own(PERIODS, w, 0.0, rng) or float(10 ** rng.uniform(-4, -1.7))
    m = min(max(int(round(T * FS)), 64), max(n // 3, 64))
    X = np.fft.fft(noise_only(m, rng)) * (np.abs(np.fft.fftfreq(m, 1 / FS)) <= max(0.5 * bw, 0.6 * FS / m))
    return np.resize(np.fft.ifft(X), n)


def regions(boxes: list, fc: float) -> list:
    return [Region("scene", lo, hi, a, b - a, int(a / (ROWS * ROW)), FS, fc, COL, ROW, ROWS * ROW) for a, b, lo, hi in boxes]


def cmd_run(a) -> None:
    lib, out = load_library(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mhz in a.bands:
        for k in range(a.first, a.first + a.scenes):
            path = out / f"{a.sources}_{mhz:g}_{k:02d}.json"
            if path.exists():
                continue
            x, boxes, what = scene(lib, mhz, k, a.sources)
            data = out / f"{path.stem}.sigmf-data"
            (x * 0.02).astype(np.complex64).tofile(data)
            res = {"band": mhz, "sources": a.sources, "boxes": [[*b, *w] for b, w in zip(boxes, what)]}
            for mode in MODES:
                regs = regions(boxes, mhz * 1e6)
                cap = {"regions": regs, "n_frames": int(SECONDS / (ROWS * ROW)), "data_path": data, "dtype": "cf32_le", "rate": FS, "fc": mhz * 1e6, "observed": [(0.0, SECONDS)]}
                t0 = time.time()
                tracks, rows, _, _ = cascade.run_capture("scene", cap, lib, 0.10, quiet=True, attempt_decode=True, thorough=Budget() if mode == "thorough" else None)
                at = {id(r): i for i, r in enumerate(regs)}
                res[mode] = {"seconds": round(time.time() - t0, 1), **({"comb": cap["combed"].stats} if mode == "thorough" else {}),
                             "names": [names(at[id(b.region)], b) for r in rows for b in r["_boxes"] if names(at[id(b.region)], b)["held"]]}
            data.unlink()
            path.write_text(json.dumps(res))
            print(path.stem, {m: (res[m]["seconds"], len(res[m]["names"])) for m in MODES}, [n for n in res["thorough"]["names"]][:6], flush=True)


def names(i: int, b) -> dict:
    held = {w: Level(lv).name.lower() for w, lv, *_ in [*b.contains, *b.also] if lv >= Level.VERIFIED}
    if b.level >= Level.VERIFIED:
        held[b.waveform] = b.level.name.lower()
    return {"box": i, "held": held, "log10_pfa": b.log10_pfa, "evidence": b.evidence[:160] if b.level >= Level.VERIFIED else ""}


def is_false(held: str, src: str) -> bool:
    return registry.synth(src) is None or held != src and not overlap_declared(held, src)


def cmd_table(a) -> None:
    n, bad, boxes, seconds, asked, by = Counter(), defaultdict(Counter), Counter(), Counter(), Counter(), defaultdict(list)
    for p in sorted(Path(a.out).glob("*.json")):
        r = json.loads(p.read_text())
        if "boxes" not in r:
            continue
        r.setdefault("quick", r.get("default"))
        for *_, wide in r["boxes"]:
            boxes[r["sources"], "wide" if wide else "own"] += 1
        for m in MODES:
            seconds[r["sources"], m] += r[m]["seconds"]
            for x in r[m]["names"]:
                src, wide = r["boxes"][x["box"]][4:6]
                false = {w: lv for w, lv in x["held"].items() if is_false(w, src)}
                if false:
                    n[r["sources"], "wide" if wide else "own", m, max(false.values(), key=lambda v: v == "confirmed")] += 1
                    for w, lv in false.items():
                        bad[r["sources"], m][w, lv, src] += 1
        c = r["thorough"]["comb"]
        for w, k in c["asks"].items():
            asked[w] += k
        by[r["sources"]].append(c["waveforms_per_box_max"])
    for (s, g), k in sorted(boxes.items()):
        print(f"{s:8s} {g:5s} boxes {k:5d}: " + "; ".join(f"{m} verified {n[s, g, m, 'verified']}, confirmed {n[s, g, m, 'confirmed']}" for m in MODES))
    for s, x in by.items():
        print(f"{s}: waveforms asked of one box by the comb, at most {max(x)}; seconds " + ", ".join(f"{m} {seconds[s, m]:.0f}" for m in MODES))
    for k, c in bad.items():
        print(*k, c.most_common(20))
    print("channels asked:", dict(asked.most_common()))


def cmd_deaf(a) -> None:
    """Recordings with nothing on the port, their own detector output (masks/M12S.npz)."""
    from nacw import cli
    for root in map(Path, a.root):
        for d in sorted({m.parent.parent for m in root.rglob("masks/M12S.npz")}):
            meta = next(iter(d.glob("*.sigmf-meta")), None)
            if meta is None or not meta.with_suffix(".sigmf-data").exists() or json.loads(meta.read_text())["global"]["core:sample_rate"] > a.max_rate:
                continue
            for mode in MODES:
                o = Path(a.out) / mode / root.name / d.name
                if (o / "lut_boxes.csv").exists():
                    continue
                t0 = time.time()
                cli.main(["classify", str(d), "--masks", "M12S", "--no-write", "--quiet", "--attempt-decode", "--report-dir", str(o), *(["--quick"] if mode == "quick" else [])])
                with open(o / "lut_boxes.csv", newline="") as f:
                    rows = list(csv.DictReader(f))
                held = Counter(x.rsplit(":", 1)[0] for r in rows for x in [f"{r['waveform']}:{r['level']}:1" if r["level"] in ("verified", "confirmed") else "", *r["contains"].split(";")] if x)
                print(f"{mode} {root.name}/{d.name}: {len(rows)} boxes, {dict(Counter(r['level'] for r in rows))}, held {dict(held)}, {time.time() - t0:.0f} s", flush=True)


def borrowed(rows: list, cap: dict) -> dict:
    """Boxes named by a piece of an event while another single box holds that event whole (the spread of a label to boxes of another emission: report of the package on licensed-assisted LTE):
    {"split": boxes whose name rests on split events, "borrowed": those of them that hold no event of the waveform whole while another box does, "by": {waveform:level: n}}."""
    import bisect

    from nacw.pipeline.boxes import HOW_LINKED, HOW_OWN, _piece_of, box_support
    ctx = cap["box_stats"]["_ctx"]
    pool = cap["copies"].clean(ctx["pool"]) if cap.get("copies") else ctx["pool"]
    boxes = [b for r in rows for b in r["_boxes"]]
    regs = sorted((b.region for b in boxes), key=lambda r: r.t0)
    starts, longest = [r.t0 for r in regs], max((r.dur for r in regs), default=0.0)
    evs = defaultdict(list)
    for it in pool.items:
        for x in (it.v, it.d):
            evs[it.waveform] += [e for e in (x.events or []) if not e.window] if x is not None else []
    for xs in evs.values():
        xs.sort(key=lambda e: e.t0)
    keys = {w: ([e.t0 for e in xs], max((e.t1 - e.t0 for e in xs), default=0.0)) for w, xs in evs.items()}
    whole: dict = {}

    def held_whole(e) -> bool:
        if id(e) not in whole:
            i, j = bisect.bisect_left(starts, e.t0 - longest - 1e-3), bisect.bisect_right(starts, e.t1 + 1e-3)
            whole[id(e)] = any(r.f_hi >= e.f_lo and r.f_lo <= e.f_hi and box_support(r, ctx["obs"]).owns(e) for r in regs[i:j])
        return whole[id(e)]
    n, by = Counter(), Counter()
    for b in boxes:
        if b.level < Level.VERIFIED or b.how not in (HOW_OWN, HOW_LINKED) or not b.n_split:
            continue
        n["split"] += 1
        sup, r = box_support(b.region, ctx["obs"]), b.region
        ks, far = keys[b.waveform]
        near = [e for e in evs[b.waveform][bisect.bisect_left(ks, r.t0 - far - 1e-3): bisect.bisect_right(ks, r.t0 + r.dur + 1e-3)] if e.t1 >= r.t0 - 1e-3]
        if any(sup.owns(e) for e in near):
            continue
        pieces = [e for e in near if _piece_of(e, sup.boxes[0], sup.observed)]
        if pieces and all(held_whole(e) for e in pieces):
            n["borrowed"] += 1
            by[f"{b.waveform}:{b.level.name.lower()}"] += 1
    return {**n, "by": dict(by)}


def cmd_look(a) -> int:
    from tools import wideband_looks
    run = cascade.run_capture
    out = Path(a.out)

    def counted(stem, cap, *args, **kw):
        got = run(stem, cap, *args, **kw)
        out.mkdir(parents=True, exist_ok=True)
        (out / "borrowed.json").write_text(json.dumps(borrowed(got[1], cap)))
        return got
    cascade.run_capture = counted
    from nacw.core import backend
    return wideband_looks.main(["one", "--min-rate", "5e6", "--select", a.select, "--out", str(out), "--measure", "batch", "--stages", "device" if backend.default_xp() is not np else "host",
                                *(["--quick"] if a.mode == "quick" else []), *(["--time-budget", str(a.time_budget)] if a.time_budget else [])])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "deaf", "look", "table"))
    ap.add_argument("--select")
    ap.add_argument("--mode", choices=MODES, default="thorough")
    ap.add_argument("--time-budget", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bands", type=float, nargs="*", default=BANDS)
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--sources", choices=("other", "returning", "noise", "library"), default="other")
    ap.add_argument("--root", nargs="*", default=[])
    ap.add_argument("--max-rate", type=float, default=125e6)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "deaf": cmd_deaf, "look": cmd_look, "table": cmd_table}[a.command](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
