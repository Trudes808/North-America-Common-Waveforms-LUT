"""What the boxes without a label are (phase 11A): every open detection of the wide looks, measured and accounted for.

    python -m tools.wideband_looks run --out <runs>                                    # file mode over the recorded looks
    python -m tools.unlabelled_account measure --runs <runs> --out <dir> [--jobs 4]    # per open box: <dir>/<look>.csv
    python -m tools.unlabelled_account report --runs <runs> --measured <dir> --out docs/dev/wideband/unlabelled.md [--csv <rows>]

`measure` reads the recording under every box that `nacw classify` left as an open detection (level `detected`) and writes what
can be measured there (MEASURED below). `report` decides, from those numbers, the band plan and the emitters found in the same
look, which class each box is in. A class is only given on evidence; a box no rule explains is "not identified", counted.

Classes (the brief's five, and two honest leftovers):
    1  a piece of a known emitter that no rule attributed
    2  a burst of a waveform the library has, where a stage failed or never ran
    3  a real emission the library has no waveform for
    4  a detector artefact: a flooded mask, a fragment in a strong signal's skirts, noise
    5  a line of the receiver or of a clock near it: centre leakage, clock lines, the radio's band edge
    0  not identified
A band two services share, whose record guesses at bursts (`band_guess`: 3450-3550 MHz), is left to the pipeline: its open boxes are counted, not measured.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.pipeline import artefacts as af
from nacw.pipeline.leftovers import fits
from tools.wideband_looks import Look, discover
from tools.wideband_scorecard import SITES, TRUTH, expected, superseded

MEASURED = {
    "snr_db": "mean power in the box over the 20th percentile of the spectrum around it, during the box",
    "on_db": "power in the box's band during the box over the same band just before and after it (0: it was there all along)",
    "left_db": "the band below the box (as wide, at least 3 columns), relative to the box", "right_db": "... above it",
    "line_share": "share of the box's power above the floor in its strongest line (3 bins of rbw_hz)",
    "line_hz": "frequency of that line", "rbw_hz": "resolution of the box's transform",
    "obw_hz": "width holding 90 % of the power above the floor", "obw_fc_hz": "centre of that width",
    "mirror_db": "the mirror band (about the capture centre) during the box, relative to the box",
    "around_on_db": "on_db of the 10 MHz on both sides of the box: does what is around it switch on with it",
    "band_db": "power of the whole look during the box over just before and after it (a wideband burst or overload)"}


def recording(look: Look) -> CaptureIQ:
    meta = Path(look.data_root) / f"{look.stem}.sigmf-meta"
    data = meta.with_name(f"{look.stem}.sigmf-data")
    return CaptureIQ(data, json.loads(meta.read_text())["global"].get("core:datatype", "ci16_le"), look.rate, look.fc)


def geometry(look: Look) -> tuple[float, float]:
    """(column Hz, row s) of the look's detector output."""
    if look.set == "OTA":
        z = np.load(Path(look.source) / "masks" / "M12S.npz")
        return look.rate / int(z["cols"]), int(z["frame_samples"]) / int(z["rows"]) / look.rate
    from nacw.core.sigmf_io import NFFT_MODEL, frame_geometry
    g = frame_geometry(look.rate, NFFT_MODEL)
    return g["bin_hz"], g["row_s"]


def read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ["track"]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def left_alone(b: dict) -> bool:
    """Does the box reach into a band that two services share (`band_guess`: record pulses_3450)? Such boxes are counted and not measured."""
    return any(num(b, "f_lo_hz") < y and num(b, "f_hi_hz") > x for e in library()["entries"] if e.get("band_guess") for x, y in e["freq_ranges_hz"])


def _measure_look(args) -> str:
    look, run, out, every = args
    boxes = [b for b in read(run / "lut_boxes.csv") if (every or b["level"] == "detected") and not left_alone(b)]
    if not boxes:
        write(out, [])
        return f"{look.id}: no open box"
    iq, (bin_hz, row_s) = recording(look), geometry(look)
    rows = [{"track": b["track"], "box": b["box"], "t0_s": b["t0_s"], "f_lo_hz": b["f_lo_hz"],
             **af.measure_box(iq, float(b["t0_s"]), float(b["t1_s"]), float(b["f_lo_hz"]), float(b["f_hi_hz"]), bin_hz, row_s)} for b in boxes]
    write(out, rows)
    return f"{look.id}: {len(rows)} boxes"


def cmd_measure(a) -> int:
    looks = {x.id: x for x in discover()}
    jobs = []
    for rj in sorted(Path(a.runs).rglob("run.json")):
        i = json.loads(rj.read_text())["id"]
        out = Path(a.out) / f"{i}.csv"
        if i in looks and (a.redo or not out.exists()) and (not a.select or any(s in i for s in a.select)):
            jobs.append((looks[i], rj.parent, out, a.all))
    with ProcessPoolExecutor(a.jobs) as ex:
        for s in ex.map(_measure_look, jobs):
            print(s, flush=True)
    return 0



# ------------------------------------------------------------------------------------------------ the account
CLASSES = {1: "piece of a known emitter", 2: "known waveform, stage failed or not run", 3: "real emission, no waveform in the library",
           4: "detector artefact", 5: "receiver or clock line", 0: "not identified"}
FLOOD_HZ = 110e6                  # wider than any one carrier below 7.2 GHz (core.tracks.MAX_HOST_HZ)
REAL_DB = 0.5                     # a burst is real when its power step is artefacts.STEADY_SIGMA and at least this many dB
BLANK_S, BLANK_WINDOW_S = (450e-6, 800e-6), 1e-3
IMAGE_DB = 25.0                   # the mirror frequency this much stronger during a burst: its image (the N320 rejects it by 30 to 40 dB)
SKIRT_DB = 6.0                    # a neighbour this much stronger right beside the box
HUMP_DB = 1.0                     # a steady band this far above its surroundings in the average
ATSC_PILOT = 309441.0
# allocations the library has no record for: where a burst lies, not what it is
ALLOCATIONS = [(1390e6, 1435e6, "1390-1435 MHz (government, WMTS)"), (1435e6, 1525e6, "aeronautical telemetry 1435-1525 MHz"),
               (1559e6, 1610e6, "satellite navigation 1559-1610 MHz"), (1626.5e6, 1660.5e6, "mobile satellite uplink 1626-1660 MHz"),
               (1660.5e6, 1695e6, "meteorological satellites, radiosondes 1660-1695 MHz"), (1695e6, 1710e6, "AWS-3 uplink 1695-1710 MHz"),
               (1780e6, 1850e6, "federal fixed / mobile 1780-1850 MHz"), (2020e6, 2110e6, "broadcast auxiliary, space operation 2025-2110 MHz"),
               (2200e6, 2305e6, "space and federal telemetry 2200-2305 MHz"), (2360e6, 2400e6, "aeronautical telemetry, medical BAN 2360-2400 MHz"),
               (3100e6, 3450e6, "federal radar 3100-3450 MHz"), (3980e6, 4200e6, "fixed satellite downlink 3980-4200 MHz"),
               (5000e6, 5150e6, "aeronautical 5000-5150 MHz"), (5350e6, 5470e6, "federal radar, earth exploration 5350-5470 MHz")]


def num(r: dict, k: str, default: float = 0.0) -> float:
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return default


@lru_cache(maxsize=1)
def library() -> dict:
    return load_library()


def account(b: dict, m: dict, c: dict) -> tuple[int, str, str]:
    """(class, what it is, evidence) of one open box `b` (a lut_boxes.csv row) measured as `m`; `c`: the look's context."""
    if left_alone(b):
        return 0, "in 3450-3550 MHz (cellular or radar), not examined", "two services share the band: only an NR block is looked for there"
    lo, hi, t0, t1 = num(b, "f_lo_hz"), num(b, "f_hi_hz"), num(b, "t0_s"), num(b, "t1_s")
    w, dur, f = hi - lo, t1 - t0, 0.5 * (lo + hi)
    col, art = c["column"], c["art"]
    on, snr = num(m, "on_db"), num(m, "snr_db")
    sigma = af.sigma_of(on, w, dur)
    real = sigma >= af.STEADY_SIGMA and on >= REAL_DB
    late = t0 >= c["analysed_s"]
    seen = f"{snr:.1f} dB, {'on for ' + format(dur * 1e6, '.0f') + ' us' if real else 'steady'}, {w / 1e6:.2f} MHz wide"
    # ---- the detector and the radio first: they need no knowledge of the band
    if w > FLOOD_HZ:
        return 4, "flooded mask", f"{w / 1e6:.0f} MHz wide: no single carrier is" + (f"; holds {b['contains']}" if b.get("contains") else "")
    if b.get("how") == "contains":
        return 4, "one box over several emissions (contents listed)", b.get("evidence", "")
    ex = af.explains(art, m, lo, hi, col, dur) if m else None
    if ex is not None:
        what = {"centre": "centre leakage", "own": "line of the receiver", "comb": "1 MHz spur comb", "clock": "clock line"}[ex[0]]
        return 5, what + (f": {ex[1].split(' at ')[0].rsplit(' x ', 1)[0]}" if ex[0] == "clock" else ""), ex[1]
    us = 0.5 * art.grids.usable
    beyond = bool(us) and abs(f - c["fc"]) > us
    if beyond and real:                                       # what lies one rate away folds in here
        g = f - math.copysign(art.av.rate, f - c["fc"])
        there = [e for e in library()["entries"] if e.get("waveforms") and any(min(y, g + 0.5 * w) > max(x, g - 0.5 * w) for x, y in e["freq_ranges_hz"])]
        here = [e for e in library()["entries"] if e.get("waveforms") and any(x <= f <= y for x, y in e["freq_ranges_hz"])]
        if there and not here:
            return 5, "an emission of the other band edge, folded at the converter", f"{seen}; {f / 1e6:.2f} MHz is {g / 1e6:.2f} MHz one rate away ({there[0]['label']})"
    if beyond and not real:
        return 5, "beyond the radio's usable band", f"{(f - c['fc']) / 1e6:+.0f} MHz from the centre, usable +-{us / 1e6:.0f}, nothing switches on; {seen}"
    if c["blanking"] and BLANK_S[0] <= dur <= BLANK_S[1] and (t0 - c["blanking"][1]) % c["blanking"][0] <= BLANK_WINDOW_S:
        return 5, "a display beside the radio, in step with its 60 Hz blanking", f"{seen}, one of the bursts every {c['blanking'][0] * 1e3:.2f} ms"
    if real and num(m, "mirror_db") >= IMAGE_DB:
        return 5, "image of an emission on the other side of the centre", f"{(2 * c['fc'] - f) / 1e6:.2f} MHz is {num(m, 'mirror_db'):.0f} dB stronger at the same time; {seen}"
    # ---- a known emitter's own band
    for e in c["emitters"]:
        ov = min(hi, e["hi"]) - max(lo, e["lo"])
        if ov >= 0.5 * w:
            how = "found in this look" if e["found"] else "known at this site, not found in this look"
            return 1, f"{e['waveform']} ({how})", f"inside {e['waveform']} at {e['fc'] / 1e6:.4f} MHz"
    unknown = [x for x in art.lines if not x.kind and x.narrow and lo <= x.f <= hi]
    if unknown:
        x = max(unknown, key=lambda q: q.db)
        here = abs(num(m, "line_hz") - x.f) <= 2 * num(m, "rbw_hz") + x.width and num(m, "line_share") >= af.LINE_SHARE
        if here or (on <= af.STEADY_ON_DB and art.av.share(lo, hi, [(q.f - q.width, q.f + q.width) for q in unknown]) >= af.LINE_SHARE):
            k = (x.f - ATSC_PILOT) / 6e6
            if 470e6 <= x.f <= 608e6 and abs(k - round(k) - (470 % 6) / 6) * 6e6 < 3e3:
                return 1, "atsc_tv (its pilot; no station found)", f"steady line at {x.f / 1e6:.4f} MHz, where channel {round((x.f - 470e6) / 6e6 - .05) + 14} has its pilot"
            return 0, "steady unmodulated line of unknown source", f"{x.f / 1e6:.4f} MHz, {x.db:.0f} dB in the average, {x.width:.0f} Hz wide"
    side = max(num(m, "left_db", -99), num(m, "right_db", -99))
    if side >= SKIRT_DB:
        return 4, "fragment in the skirts of a stronger neighbour", f"the band beside it is {side:.0f} dB stronger; {seen}"
    recs = [e for e in library()["entries"] if e.get("kind") != "cross_track" and not e.get("relative_to_capture_center")
            and any(x - col <= f <= y + col for x, y in e["freq_ranges_hz"])]
    ours, others = [e for e in recs if e.get("waveforms")], [e for e in recs if not e.get("waveforms")]
    obw = num(m, "obw_hz", w)
    if real:
        why = "after the analysed part" if late else "in the analysed part"
        fit = [e for e in ours if fits(e, w, dur, obw)]
        if fit:
            return 2, f"{fit[0]['label'] if len(fit) == 1 else '2.4 GHz ISM' if 2.4e9 < f < 2.4835e9 else fit[0]['label']}: {why}", f"{seen}; fits " + ", ".join(e["label"] for e in fit)
        fit = [e for e in others if fits(e, w, dur, obw)]
        if ours and num(m, "around_on_db") >= 0.5 * on:
            return 2, f"piece of a wider burst in {ours[0]['label']}'s band: {why}", f"{seen}; the 10 MHz around it switch on with it (+{num(m, 'around_on_db'):.1f} dB)"
        if fit and not ours and pulses_of(b, c, fit[0]):
            return 3, fit[0]["label"], f"{seen}; width and length of " + ", ".join(e["label"] for e in fit) + ", at a constant repetition interval"
        if ours:
            return 0, f"burst in {ours[0]['label']}'s band that fits no record", seen
        al = next((n for x, y, n in ALLOCATIONS if x <= f <= y), others[0]["label"] if others else "no record's band")
        return 0, f"burst, {al}", seen
    # ---- nothing switched on: a steady band, or noise
    a, z = art.av.index(lo), max(art.av.index(hi), art.av.index(lo) + 1)
    s = max(w, 3 * col)
    ref = np.concatenate([art.av.base[art.av.index(lo - 3 * s): art.av.index(lo - col)], art.av.base[art.av.index(hi + col): art.av.index(hi + 3 * s)]])
    hump = 10 * math.log10(float(art.av.P[a:z].mean()) / max(float(np.percentile(ref, 20)) if len(ref) else 1e-20, 1e-20))
    if hump >= HUMP_DB:
        if ours:
            cont = [e for e in ours if e["temporal"] == "continuous" or not e.get("burst_s") or e["burst_s"]["max"] >= 0.2]
            if cont and fits({**cont[0], "burst_s": None}, w, dur, obw):
                return 2, f"{cont[0]['label']}: weak steady carrier not verified", f"{hump:.1f} dB above its surroundings in the average, {w / 1e6:.2f} MHz wide"
        return 0, "steady band of unknown source", f"{hump:.1f} dB above its surroundings in the average, {w / 1e6:.2f} MHz wide"
    return 4, "noise: nothing above the noise in time or in the average", f"{seen}, step {sigma:.1f} sigma, {hump:.1f} dB in the average"


def pulses_of(b: dict, c: dict, e: dict) -> bool:
    """Is the box one of a train: at least four boxes in its place whose starts are whole multiples of one interval the record allows? Width
    and length alone name no service (a noise-like burst of 150 us at 1280 MHz is as long as a radar's pulse and comes at no interval)."""
    pris = ((e.get("descriptor") or {}).get("timing") or {}).get("pri_s") or []
    lo, hi, t = num(b, "f_lo_hz"), num(b, "f_hi_hz"), num(b, "t0_s")
    ts = np.array(sorted(num(x, "t0_s") for x in c["open"] if abs(num(x, "t0_s") - t) < 0.05 and min(hi, num(x, "f_hi_hz")) - max(lo, num(x, "f_lo_hz")) > 0.5 * (hi - lo)))
    if len(ts) < 4 or not pris:
        return False
    for p in pris:
        a, z = (p["min"], p["max"]) if "min" in p else (p["value"] * (1 - p["tol"]), p["value"] * (1 + p["tol"]))
        for x in np.arange(a, z, 2e-6):
            k = (ts - ts[0]) / x
            if np.all(np.abs(k - np.round(k)) * x < 2 * c["row_s"] + 1e-6 * np.round(k)):
                return True
    return False


def blanking(boxes: list[dict]) -> tuple[float, float] | None:
    """(period, phase) of the 60 Hz blanking of a display beside the radio, when the look's bursts of its length keep to it: 1080 lines at
    148.5 MHz blank for 45 lines, 0.67 ms, every 16.67 ms, and its emissions switch then. Needs ten bursts in one 1 ms window of the
    period, four times what chance puts there. None without them."""
    ts = np.array([num(b, "t0_s") for b in boxes if BLANK_S[0] <= num(b, "t1_s") - num(b, "t0_s") <= BLANK_S[1]])
    best = None
    for p in (np.arange(59.90, 60.05, 0.005) ** -1 if len(ts) >= 10 else []):
        ph = np.sort(ts % p)
        n = np.searchsorted(np.concatenate([ph, ph + p]), ph + BLANK_WINDOW_S, side="right") - np.arange(len(ph))
        i = int(n.argmax())
        if best is None or n[i] > best[0]:
            best = (int(n[i]), float(p), float(ph[i]))
    if best is None or best[0] < max(10, 4 * len(ts) * BLANK_WINDOW_S * 60):
        return None
    return best[1], best[2]


def context(look: Look, run: Path) -> dict:
    """The look's lines, known emitters and geometry."""
    iq, (col, row) = recording(look), geometry(look)
    radio = af.radio_of_recording(iq.path)
    art = af.receiver_of(iq, library(), col)
    ems = [{"waveform": e["waveform"], "fc": num(e, "fc_hz"), "lo": num(e, "f_lo_hz"), "hi": num(e, "f_hi_hz"), "found": True} for e in read(run / "lut_emitters.csv")]
    for e in expected(read(TRUTH), SITES.get(look.set, ""), look.rate, look.fc):
        x, w = num(e, "fc_hz"), num(e, "width_hz")
        if e["duty"] == "always" and not any(abs(k["fc"] - x) < 0.5 * w and k["waveform"] == e["waveform"] for k in ems):
            ems.append({"waveform": e["waveform"], "fc": x, "lo": x - 0.5 * w, "hi": x + 0.5 * w, "found": False})
    ems.sort(key=lambda e: (not e["found"], e["hi"] - e["lo"]))
    return {"art": art, "column": col, "row_s": row, "fc": look.fc, "radio": radio, "analysed_s": look.analysed_s, "emitters": ems}


def _account_look(args) -> tuple[str, list[dict], Counter, list]:
    look, run, measured = args
    boxes = read(run / "lut_boxes.csv")
    levels = Counter(b["level"] for b in boxes)
    todo = [b for b in boxes if b["level"] == "detected"]
    if not todo:
        return look.id, [], levels, []
    ms = {(m["track"], m["box"]): m for m in read(measured)}
    c = context(look, run)
    c["open"] = [b for b in todo if not left_alone(b)]
    c["blanking"] = blanking(c["open"])
    info = json.loads((run / "run.json").read_text())
    c["analysed_s"] = float(info.get("analysed_s", look.analysed_s))
    rows = []
    for b in todo:
        k, what, why = account(b, ms.get((b["track"], b["box"]), {}), c)
        rows.append({"look": look.id, "track": b["track"], "box": b["box"], "t0_s": b["t0_s"], "f_lo_hz": b["f_lo_hz"], "f_hi_hz": b["f_hi_hz"],
                     "class": k, "what": what, "why": why})
    lines = [(c["radio"], x.kind, x.name.rsplit(" x ", 1)[0].split(", folded")[0] if x.kind in ("clock", "own") else x.name.split(",")[0], x.f, x.db) for x in c["art"].lines if x.kind]
    return look.id, rows, levels, lines


def cmd_report(a) -> int:
    looks = {x.id: x for x in discover()}
    jobs = []
    for rj in sorted(Path(a.runs).rglob("run.json")):
        i = json.loads(rj.read_text())["id"]
        if i in looks and (not a.select or any(s in i for s in a.select)):
            jobs.append((looks[i], rj.parent, Path(a.measured) / f"{i}.csv"))
    rows, levels, lines = [], {}, []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, rs, lv, ls in ex.map(_account_look, jobs):
            rows += rs
            lines += [(i, *x) for x in ls]
            levels[i] = lv
    text = tables(rows, levels, lines)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    if a.csv:
        write(Path(a.csv), rows)
    return 0


def tables(rows: list[dict], levels: dict, lines: list | None = None) -> str:
    """The table over all looks (each recording once) and one per look, ranked by boxes."""
    twice = superseded(levels)
    once = [r for r in rows if r["look"] not in twice]
    n_all = sum(sum(v.values()) for k, v in levels.items() if k not in twice)
    L = [f"## All looks: {len(once):,} open detections of {n_all:,} boxes, {len(levels) - len(twice)} recordings, each once", "",
         "| class | open detections | share |", "|---|---|---|"]
    c = Counter(r["class"] for r in once)
    L += [f"| {k} {CLASSES[k]} | {c[k]:,} | {c[k] / max(len(once), 1):.1%} |" for k in sorted(CLASSES, key=lambda k: (k == 0, k))]
    L += ["", "### What they are, ranked", "", "| boxes | looks | class | what | example of the evidence |", "|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in once:
        g[(r["class"], r["what"])].append(r)
    for (k, what), rs in sorted(g.items(), key=lambda x: -len(x[1])):
        L.append(f"| {len(rs):,} | {len({r['look'] for r in rs})} | {k} | {what} | {rs[len(rs) // 2]['why']} |")
    if lines:
        L += ["", "### Steady lines of the receiver or of clocks", "", "Steady lines of the averaged spectrum that a rule of nacw/pipeline/artefacts.py names, over the looks.", "",
              "| source | radio | lines | looks | strongest |", "|---|---|---|---|---|"]
        src = defaultdict(list)
        for i, radio, kind, name, f, db in lines:
            if i not in twice:
                src[({"centre": "leakage at the tuned frequency", "comb": "comb of about 1 MHz"}.get(kind, name), radio)].append((db, f, i))
        for (name, radio), v in sorted(src.items(), key=lambda x: (-len({q[2] for q in x[1]}), x[0])):
            db, f, _ = max(v)
            L.append(f"| {name} | {radio} | {len(v)} | {len({q[2] for q in v})} | {db:.0f} dB at {f / 1e6:.4f} MHz |")
    L += ["", "## Look by look", ""]
    for i in levels:
        rs = [r for r in rows if r["look"] == i]
        lv = levels[i]
        L += [f"### {i}{' (superseded: not in the table above)' if i in twice else ''}", "",
              f"{sum(lv.values())} boxes: {lv['detected']} open, {lv['candidate']} best guess, {lv['verified']} verified, {lv['confirmed']} confirmed", ""]
        if rs:
            L += ["| boxes | class | what |", "|---|---|---|"]
            L += [f"| {n} | {k} | {what} |" for (k, what), n in Counter((r["class"], r["what"]) for r in rs).most_common()] + [""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--runs", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--select", nargs="*", default=None)
    m.add_argument("--jobs", type=int, default=4)
    m.add_argument("--redo", action="store_true")
    m.add_argument("--all", action="store_true", help="measure the labelled boxes too")
    m.set_defaults(func=cmd_measure)
    r = sub.add_parser("report")
    r.add_argument("--runs", required=True)
    r.add_argument("--measured", required=True)
    r.add_argument("--out", default=None)
    r.add_argument("--csv", default=None, help="one row per open box")
    r.add_argument("--select", nargs="*", default=None)
    r.add_argument("--jobs", type=int, default=4)
    r.set_defaults(func=cmd_report)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
