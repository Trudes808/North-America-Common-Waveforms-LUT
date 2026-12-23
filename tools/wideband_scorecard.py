"""The wideband scorecard: for every wide look, how far each emitter known to be there got (open detection -> best guess
-> confirmation), what stayed unlabelled, and which labels should not be there.

    python -m tools.wideband_looks run --out <runs>            # file mode over every recorded look at >= 50 MSps
    python -m tools.wideband_scorecard --runs <runs> [--before <older runs>] [--out scorecard.md] [--csv scorecard.csv]

Truth: tests/data/wideband_truth.csv (one row per emitter: waveform, centre, width, where and how it was established) and
tests/data/wideband_ceiling.csv (the level the waveform's own stages reach on each look when they are handed the band:
tools/survey_emitters.py). An emitter is expected in every look of its site whose usable band holds it whole.

Levels, in the owner's words, with the code's level behind them:
    nothing      no detector box covers the emitter
    open         "open detection": a box covers it, no label of its waveform
    guess        "best guess": a label of its waveform's record at candidate, or a merged box labelled with the waveform
                 on the evidence of another emitter of the kind
    verified     "best guess", its signature found (`~label`, stage 2)
    confirmed    "confirmation": an integrity check of this emitter passed (the bare label, stage 3)
A box counts for an emitter when they overlap by half the narrower of the two. A label is this emitter's own when the box
is at most OWN_WIDTH times as wide, or when the row names the emitter's channel (a part of a merged box, lut_emitters.csv;
the channels an ATSC row lists; the carrier a cell's decode names); otherwise the merged box is a guess about it.

Bursty services (Wi-Fi, Bluetooth, uplinks) have no fixed on-air time, so they are scored in boxes: how many boxes in the
service's band carry one of its waveforms, at which level.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from nacw.core.library import load_library

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
TRUTH, CEILING = DATA / "wideband_truth.csv", DATA / "wideband_ceiling.csv"
LEVELS = ("nothing", "open", "guess", "verified", "confirmed")
RANK = {n: i for i, n in enumerate(LEVELS)}
CODE = {"detected": "open", "candidate": "guess", "verified": "verified", "confirmed": "confirmed", "": "open"}
OWN_WIDTH = 2.0
OVERLAP = 0.5
SITES = {"OTA": "n320", "sweep": "n320", "sweep_b": "n320", "x410": "x410", "x410_rt": "x410"}


def read(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def usable(rate: float, fc: float) -> tuple[float, float]:
    """The part of a look's band an emitter must lie in to be expected: 98 % of the rate, or the X410's 400 MHz."""
    w = 400e6 if abs(rate - 491.52e6) < 1 else 0.98 * rate
    return fc - 0.5 * w, fc + 0.5 * w


@lru_cache(maxsize=1)
def record_waveforms() -> dict[str, set]:
    """record id -> the waveforms a candidate label of that record stands for."""
    return {e["id"]: set(e.get("waveforms") or []) for e in load_library()["entries"]}


@lru_cache(maxsize=1)
def label_waveforms() -> dict[str, set]:
    out: dict = defaultdict(set)
    for e in load_library()["entries"]:
        out[e.get("label", "")] |= set(e.get("waveforms") or [])
    return dict(out)


def overlaps(a_lo, a_hi, b_lo, b_hi, frac: float = OVERLAP) -> bool:
    ov = min(a_hi, b_hi) - max(a_lo, b_lo)
    return ov > 0 and ov >= frac * min(a_hi - a_lo, b_hi - b_lo)


def names_channel(row: dict, fc: float, tol: float) -> bool:
    """Does a merged row's own evidence name the emitter's channel? An emitter row (lut_emitters.csv) states its own."""
    if row.get("part") and row.get("fc_hz"):
        return abs(float(row["fc_hz"]) - fc) <= tol
    text = row.get("verified_by", "") + " " + row.get("decode_summary", "")
    for f in re.findall(r"(\d+\.\d+) MHz log10 Pfa", text) + re.findall(r"SSB centre (\d+\.\d+) MHz", text):
        if abs(float(f) * 1e6 - fc) <= tol:
            return True
    try:
        fields = json.loads(row.get("decode_fields") or "{}")
    except json.JSONDecodeError:                  # truncated at 600 characters
        fields = {k: float(v) for k, v in re.findall(r'"(fc_hz|ssb_centre_hz)": ([\d.]+)', row.get("decode_fields", ""))}
    return any(isinstance(fields.get(k), (int, float)) and abs(fields[k] - fc) <= tol for k in ("fc_hz", "ssb_centre_hz"))


def row_claims(row: dict) -> list[tuple[str, str]]:
    """(waveform, level) every claim of a track or part row: its label's, and the coexisting waveforms it lists."""
    lv = CODE.get(row.get("level", ""), "open")
    out = []
    if lv in ("verified", "confirmed"):
        w = row.get("waveform") or row.get("verified_by", "").split(":")[0].strip()
        out.append((w, lv))
        out += [(x, "guess") for x in record_waveforms().get(row.get("entry", ""), ()) if x != w]
    elif lv == "guess":
        labels = [x.split("/")[0] for x in row.get("estimate", "").lstrip("~").split("|")]
        ws = set().union(*(label_waveforms().get(x, set()) for x in labels)) or record_waveforms().get(row.get("entry", ""), set())
        out += [(x, "guess") for x in ws]
    if row.get("coexist"):
        try:
            out += [(c["waveform"], CODE.get(c["level"], "open")) for c in json.loads(row["coexist"]) if c["level"] in ("verified", "confirmed")]
        except json.JSONDecodeError:
            pass
    return out


def expected(truth: list[dict], site: str, rate: float, fc: float) -> list[dict]:
    lo, hi = usable(rate, fc)
    return [e for e in truth if site in e["sites"].split(";") and lo <= float(e["fc_hz"]) - 0.5 * float(e["width_hz"])
            and float(e["fc_hz"]) + 0.5 * float(e["width_hz"]) <= hi]


def score_look(report: Path, truth: list[dict], site: str, rate: float, fc: float, heard: set | None = None) -> dict:
    """{"emitters": [{waveform, fc_hz, level, boxes, by}], "services": [...], "unexpected": [...], counts}. `heard`: the
    (waveform, fc) the survey found in this look: a `traffic` channel is expected only then (None: always)."""
    tracks, boxes, parts = read(report / "lut_regions.csv"), read(report / "lut_boxes.csv"), read(report / "lut_emitters.csv")
    tracks = [r for r in tracks if r.get("f_lo_hz")]
    exp = expected(truth, site, rate, fc)
    ems = []
    for e in (x for x in exp if x["duty"] == "always" or (x["duty"] == "traffic" and (heard is None or (x["waveform"], round(float(x["fc_hz"]))) in heard))):
        f, w = float(e["fc_hz"]), float(e["width_hz"])
        lo, hi = f - 0.5 * w, f + 0.5 * w
        hit = [b for b in boxes if overlaps(float(b["f_lo_hz"]), float(b["f_hi_hz"]), lo, hi)]
        best, by = ("open" if hit else "nothing"), ""
        for r in tracks + parts:
            rlo, rhi = float(r["f_lo_hz"]), float(r["f_hi_hz"])
            if not overlaps(rlo, rhi, lo, hi):
                continue
            own = rhi - rlo <= OWN_WIDTH * max(w, 1.5 * rate / 1024) or names_channel(r, f, max(0.1 * w, 60e3))
            for wf, lv in row_claims(r):
                if wf != e["waveform"]:
                    continue
                if not own and e["waveform"] != "nbiot":
                    lv = min(lv, "guess", key=RANK.get)
                if RANK[lv] > RANK[best]:
                    best, by = lv, f"{'part' if 'part' in r else 'track'} {r.get('part') or r['track']}: {rlo / 1e6:.3f}-{rhi / 1e6:.3f}"
        ems.append({"waveform": e["waveform"], "fc_hz": f, "level": best, "boxes": len(hit), "by": by, "reference": e["reference"]})
    services = []
    for e in (x for x in exp if x["duty"] == "bursty"):
        f, w = float(e["fc_hz"]), float(e["width_hz"])
        ws = set(e["waveform"].split("|"))
        inb = [b for b in boxes if overlaps(float(b["f_lo_hz"]), float(b["f_hi_hz"]), f - 0.5 * w, f + 0.5 * w)]
        c = Counter()
        for b in inb:
            mine = b.get("waveform") in ws or (b.get("level") == "candidate" and record_waveforms().get(b.get("entry", ""), set()) & ws)
            c[CODE[b["level"]] if mine else "open"] += 1
        services.append({"waveform": e["waveform"], "fc_hz": f, "width_hz": w, "boxes": len(inb), **{k: c[k] for k in LEVELS[1:]},
                         "level": max((k for k in c), key=RANK.get, default="nothing"), "reference": e["reference"]})
    # labels that should not be there: a verified or confirmed waveform, or a guess, that no emitter or service of the truth
    # table (or its record's band) explains
    bad = []
    for r in tracks + parts:
        for wf, lv in row_claims(r)[:1]:
            if RANK[lv] < RANK["guess"]:
                continue
            ws = {x for x, _ in row_claims(r)}
            rlo, rhi = float(r["f_lo_hz"]), float(r["f_hi_hz"])
            ok = any((ws & set(e["waveform"].split("|"))) and overlaps(rlo, rhi, float(e["fc_hz"]) - 0.5 * float(e["width_hz"]),
                                                                   float(e["fc_hz"]) + 0.5 * float(e["width_hz"]), 0.25)
                     for e in truth if site in e["sites"].split(";"))
            if not ok:
                bad.append({"track": r.get("part") or r["track"], "f_lo_hz": rlo, "f_hi_hz": rhi, "label": r.get("estimate", ""), "level": lv,
                            "waveform": wf if lv in ("verified", "confirmed") else ""})
    lv = Counter(CODE[b["level"]] for b in boxes)
    return {"emitters": ems, "services": services, "unexpected": bad, "boxes": len(boxes), "artefacts": sum(1 for b in boxes if b.get("how") in ("receiver artefact", "clock interference")), "box_levels": {k: lv[k] for k in LEVELS[1:]},
            "tracks": len(tracks), "tracks_open": sum(1 for r in tracks if r.get("level") == "detected"), "parts": len(parts)}


# ------------------------------------------------------------------------------------------------ the matrix
def score_runs(runs: Path, truth: list[dict], ceiling: dict | None = None) -> dict[str, dict]:
    out = {}
    ceiling = load_ceiling() if ceiling is None else ceiling
    surveyed = {k[0] for k in ceiling}
    for rj in sorted(Path(runs).rglob("run.json")):
        info = json.loads(rj.read_text())
        site = info.get("site") or SITES.get(info["set"], info["set"])
        out[info["id"]] = {**info, **score_look(rj.parent, truth, site, info["rate"], info["fc"],
                                                {(w, f) for lk, w, f in ceiling if lk == info["id"]} if info["id"] in surveyed else set())}
    return out


def matrix(scored: dict[str, dict], ceiling: dict) -> dict:
    """(waveform, rate MSps) -> Counter of levels over the expected emitters of the always-on kind, and of the ceiling."""
    out: dict = {}
    for lid, s in scored.items():
        for e in s["emitters"]:
            c = out.setdefault((e["waveform"], round(s["rate"] / 1e6, 2)), {"n": 0, "levels": Counter(), "ceiling": Counter()})
            c["n"] += 1
            c["levels"][e["level"]] += 1
            c["ceiling"][ceiling.get((lid, e["waveform"], round(e["fc_hz"])), "-")] += 1
    return out


def superseded(scored: dict) -> set:
    """Six recordings of the 2026-11-10 sweep are in the set twice: sweep_b holds byte-identical copies, run through the
    detector again without its occupancy guard, which had discarded every frame of the crowded bands (0 boxes). The
    matrix counts each recording once, with the detector output of sweep_b; look by look both are listed.
    x410_rt repeats the X410 recordings with the detector in the live application's geometry: the matrix counts the native one."""
    return ({k for k in scored if k.startswith("sweep/") and k.replace("sweep/", "sweep_b/", 1) in scored}
            | {k for k in scored if k.startswith("x410_rt/") and k.replace("x410_rt/", "x410/", 1) in scored})


def cell_text(c: dict | None) -> str:
    """'guess+/verified+/confirmed of n (reachable: verified+/confirmed)'."""
    if c is None:
        return ""
    at = lambda k: sum(v for lv, v in c["levels"].items() if RANK[lv] >= RANK[k])  # noqa: E731
    ce = lambda k: sum(v for lv, v in c["ceiling"].items() if lv in RANK and RANK[lv] >= RANK[k])  # noqa: E731
    return f"{at('open')} / {at('guess')} / {at('verified')} / {at('confirmed')} of {c['n']} [{ce('verified')} / {ce('confirmed')}]"


def report(scored: dict, truth: list[dict], ceiling: dict, before: dict | None = None) -> str:
    once = lambda sc: {k: v for k, v in sc.items() if k not in superseded(sc)}  # noqa: E731
    m = matrix(once(scored), ceiling)
    mb = matrix(once(before), ceiling) if before else {}
    rates = sorted({r for _, r in m})
    L = ["## Always-on emitters: waveform x rate", "",
         "Cell: emitters with a box / at best guess or better / verified or better / confirmed, of those expected "
         "[reached when the stages are handed the band: verified / confirmed].", "",
         "| waveform | " + " | ".join(f"{r:g} MSps" for r in rates) + " |", "|---|" + "---|" * len(rates)]
    for w in sorted({w for w, _ in m}):
        L.append(f"| {w} | " + " | ".join(cell_text(m.get((w, r))) for r in rates) + " |")
        if before:
            L.append("| ... before | " + " | ".join(cell_text(mb.get((w, r))) for r in rates) + " |")
    L += ["", "## Bursty services: boxes in the service's band", "",
          "Cell: boxes labelled with one of its waveforms at guess / verified / confirmed, of the boxes in its band.", ""]
    sv: dict = {}
    for scr, tag in ((once(scored), "now"), (once(before or {}), "before")):
        for s in scr.values():
            for e in s["services"]:
                c = sv.setdefault((e["waveform"], round(e["fc_hz"] / 1e6, 1), tag), {}).setdefault(round(s["rate"] / 1e6, 2), Counter())
                c.update({k: e[k] for k in ("boxes", "guess", "verified", "confirmed")})
    srates = sorted({r for v in sv.values() for r in v})
    L += ["| service | band centre MHz | " + " | ".join(f"{r:g}" for r in srates) + " |", "|---|---|" + "---|" * len(srates)]
    for (w, f, tag) in sorted(sv, key=lambda k: (k[1], k[0], k[2] != "before")):
        L.append(f"| {w.replace('|', ', ')}{' (before)' if tag == 'before' else ''} | {f:g} | " + " | ".join(
            (f"{c['guess']} / {c['verified']} / {c['confirmed']} of {c['boxes']}" if (c := sv[(w, f, tag)].get(r)) else "") for r in srates) + " |")
    L += ["", "## Boxes over the recordings, each once", "", "| | open detection | best guess (of them lines of the receiver or of clocks) | verified | confirmed | all |", "|---|---|---|---|---|---|"]
    for scr, tag in ((once(before or {}), "before"), (once(scored), "now")):
        t = Counter()
        for s in scr.values():
            t.update({**s["box_levels"], "artefacts": s["artefacts"], "all": s["boxes"]})
        if scr:
            L.append(f"| {tag} | {t['open']:,} | {t['guess']:,} ({t['artefacts']:,}) | {t['verified']:,} | {t['confirmed']:,} | {t['all']:,} |")
    L += ["", "## Look by look", "", "| look | rate | s analysed | tracks | tracks unlabelled | parts | boxes: open / guess (of them lines of the receiver or of clocks) / verified / confirmed | "
          "emitters confirmed / verified / guess / open / nothing | labels not in the truth table (verified+ / guess) | run s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lid, s in scored.items():
        c = Counter(e["level"] for e in s["emitters"])
        bl = s["box_levels"]
        bad = Counter("v" if RANK[u["level"]] >= RANK["verified"] else "g" for u in s["unexpected"])
        L.append(f"| {lid}{' (superseded)' if lid in superseded(scored) else ''} | {s['rate'] / 1e6:g} | {s['analysed_s']:.2f} | {s['tracks']} | {s['tracks_open']} | {s['parts']} | {bl['open']} / {bl['guess']}{' (' + str(s['artefacts']) + ')' if s.get('artefacts') else ''} / "
                 f"{bl['verified']} / {bl['confirmed']} | {c['confirmed']} / {c['verified']} / {c['guess']} / {c['open']} / {c['nothing']} | {bad['v']} / {bad['g']} | {s['run_seconds']:.0f} |")
    return "\n".join(L) + "\n"


def load_ceiling(path: Path = CEILING) -> dict:
    out = {(r["look"], r["waveform"], round(float(r["fc_hz"]))): r["level"] for r in read(path)}
    out.update({(lk.replace("x410/", "x410_rt/", 1), w, f): lv for (lk, w, f), lv in list(out.items()) if lk.startswith("x410/")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--before", default=None, help="an older runs folder, scored beside")
    ap.add_argument("--truth", default=str(TRUTH))
    ap.add_argument("--out", default=None)
    ap.add_argument("--csv", default=None, help="one row per (look, emitter)")
    ap.add_argument("--unexpected", action="store_true", help="list the labels the truth table does not explain")
    a = ap.parse_args(argv)
    truth, ceiling = read(Path(a.truth)), load_ceiling()
    scored = score_runs(Path(a.runs), truth)
    before = score_runs(Path(a.before), truth) if a.before else None
    if before:
        before = {k: v for k, v in before.items() if k in scored}
    text = report(scored, truth, ceiling, before)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["look", "rate_hz", "waveform", "fc_hz", "level", "ceiling", "reference", "boxes", "by"])
            for lid, s in scored.items():
                for e in s["emitters"] + s["services"]:
                    w.writerow([lid, s["rate"], e["waveform"], e["fc_hz"], e["level"], ceiling.get((lid, e["waveform"], round(e["fc_hz"])), ""),
                                e["reference"], e["boxes"], e.get("by", "")])
    if a.unexpected:
        for lid, s in scored.items():
            for u in s["unexpected"]:
                print(f"{lid}  {u['f_lo_hz'] / 1e6:.3f}-{u['f_hi_hz'] / 1e6:.3f}  {u['label']}  {u['level']} {u['waveform']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
