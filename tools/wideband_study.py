"""Off-centre and other rates: looks derived from the widest recordings, detected, classified and scored (phase 10W, part B).

    python -m tools.wideband_study draw --seed 10 --per-target 4 --out <dir>          # plan.json: what to derive
    python -m tools.wideband_study run --out <dir> [--only <k> ...] [--device cpu] [--stages host] [--keep-iq]
    python -m tools.wideband_study pin --out <scratch>                                        # the regression set of tests/test_wideband_looks.py
    python -m tools.wideband_study report --out <dir> [--before <dir>] [--md study.md]

A target is an emitter of the truth table (tests/data/wideband_truth.csv) or a bursty service, in a recording of 100 MSps or
more that holds it. For each draw the rate comes from the N320's real list at 50 MSps and above (what fits the
recording), and the centre is random, so that the target lies anywhere in the usable 80 % of the look; one draw in three
puts it in the outer fifth of that (0.32 to 0.40 of the rate from the centre). tools/derive_looks.py makes the look
(shift, low-pass, decimate), tools/detect_look.py runs the detector on every frame, `nacw classify` labels it, and every
expected emitter in the look, not only the target, is scored against its own offset from the centre.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from nacw.core.capture import MAX_SAMPLES, CaptureIQ
from tools import derive_looks as dl
from tools import detect_look
from tools.wideband_looks import Look, classify, discover, wait_gpu
from tools.wideband_scorecard import RANK, SITES, TRUTH, load_ceiling, read, score_look

EDGE = 0.40                    # the usable 80 %: offsets up to 0.40 of the rate
SECONDS = 1.0


def targets(truth: list[dict], ceiling: dict, looks: list[Look]) -> dict[str, list[tuple[dict, Look]]]:
    """waveform (or service) -> [(emitter, recording)] where the recording holds it: an always-on emitter the survey
    verified there, a service whose band the recording covers."""
    out: dict = {}
    for x in looks:
        site = SITES[x.set]
        lo, hi = dl.usable_span(x.rate, x.fc)
        for e in truth:
            f, w = float(e["fc_hz"]), float(e["width_hz"])
            if site not in e["sites"].split(";") or f - 0.5 * w < lo or f + 0.5 * w > hi:
                continue
            if e["duty"] != "bursty" and RANK.get(ceiling.get((x.id, e["waveform"], round(f)), "nothing"), 0) < RANK["verified"]:
                continue
            out.setdefault(e["waveform"].split("|")[0] + (f"@{f / 1e9:.1f}G" if e["duty"] == "bursty" else ""), []).append((e, x))
    return out


def draw(seed: int, per_target: int, only: list[str] | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    looks = [x for x in discover(None, 100e6) if x.set in ("OTA", "sweep", "x410")]
    plan = []
    for name, pairs in sorted(targets(read(TRUTH), load_ceiling(), looks).items()):
        if only and name not in only:
            continue
        for k in range(per_target):
            for _ in range(200):
                e, x = pairs[rng.integers(len(pairs))]
                f, w = float(e["fc_hz"]), float(e["width_hz"])
                w = min(w, 20e6)                              # a service: any 20 MHz of its band is the target
                if e["duty"] == "bursty":
                    f += float(rng.uniform(-0.5, 0.5)) * max(float(e["width_hz"]) - w, 0.0)
                lo, hi = dl.usable_span(x.rate, x.fc)
                rates = [r for r in dl.real_rates("n320", 50e6) if r <= hi - lo and r < x.rate - 1]
                rate = float(rates[rng.integers(len(rates))])
                room = EDGE * rate - 0.5 * w
                if room <= 0:
                    continue
                off = float(rng.uniform(0.8, 1.0)) * room if k % 3 == 2 else float(rng.uniform(0.0, 1.0)) * room
                fc = round((f - off * (1 if rng.random() < 0.5 else -1)) / 1e3) * 1e3
                if fc - 0.5 * rate >= lo and fc + 0.5 * rate <= hi:
                    plan.append({"id": f"d{len(plan):03d}", "target": name, "target_hz": round(f, 1), "source": x.id, "site": SITES[x.set],
                                 "fc": fc, "rate": rate, "seconds": min(SECONDS, x.seconds - 0.01, MAX_SAMPLES / rate)})
                    break
            else:
                print(f"no look fits {name}", file=sys.stderr)
    return plan


def run_one(p: dict, out: Path, device: str, measure: str, stages: str, keep_iq: bool, wait: float = 0.0,
            prepare_only: bool = False) -> dict:
    """Derive, detect, classify one planned look into <out>/<id>/ (report files, run.json); the IQ is deleted after."""
    d = out / p["id"]
    d.mkdir(parents=True, exist_ok=True)
    iq = out / "iq" / p["id"]
    metas = list(iq.glob("*/*.sigmf-meta"))
    t0 = time.time()
    if not metas or not (metas[0].parent / "masks" / "M12S.npz").exists():
        meta = derive_planned(p, iq)
        if device.startswith("cuda"):
            wait_gpu(wait)
        det = detect_look.detect(meta, device)
    else:
        meta, det = metas[0], {"reused": True}
    t1 = time.time()
    if prepare_only:
        return {"prepare_seconds": round(t1 - t0, 1), "detector": det}
    look = Look(p["id"], meta.name[: -len(".sigmf-meta")], "derived", p["rate"], p["fc"], p["seconds"], min(p["seconds"], MAX_SAMPLES / p["rate"]),
                str(meta.parent), str(meta.parent))
    look.classify_args = lambda: [look.source, "--masks", "M12S"]            # type: ignore[method-assign]
    if stages == "device":
        wait_gpu(wait)
    info = classify(look, d, measure, stages, ["--quick"])      # what tests/data/wideband_looks pins is quick mode
    info.update({"site": p["site"], "plan": p, "detector": det, "prepare_seconds": round(t1 - t0, 1)})
    (d / "run.json").write_text(json.dumps(info, indent=1))
    if not keep_iq:
        shutil.rmtree(iq, ignore_errors=True)
    return info


PIN_DIR = TRUTH.parent / "wideband_looks"
PIN_TARGETS, PIN_SEED, PIN_SECONDS, PIN_MAX_RATE = ("fm_broadcast", "lte_downlink", "nr_fr1_dl", "p25_phase1"), 101, 0.3, 126e6


def pin_plan() -> list[dict]:
    """The regression looks: one per target, drawn as the study draws (seed PIN_SEED), the first draw at PIN_MAX_RATE or below."""
    out = []
    for w in PIN_TARGETS:
        p = next(p for p in draw(PIN_SEED, 12, [w]) if p["rate"] <= PIN_MAX_RATE)
        out.append({**p, "id": f"pin_{w}", "seconds": PIN_SECONDS})
    return out


def derive_planned(p: dict, folder: Path) -> Path:
    """The planned look as a recording under `folder`; its .sigmf-meta."""
    src = next(x for x in discover(None, 100e6) if x.id == p["source"])
    m = json.loads(next(Path(src.data_root).glob("*.sigmf-meta")).read_text())
    cap = CaptureIQ(Path(src.data_root) / f"{src.stem}.sigmf-data", m["global"]["core:datatype"], src.rate, src.fc)
    return dl.write_look(dl.derive(cap, p["fc"], p["rate"], 0.0, p["seconds"]), p["fc"], p["rate"], folder, dl.name_of(p["fc"], p["rate"], p["id"]), p["source"],
                         dl.radio_extra(cap))


def make_pins(work: Path, device: str) -> None:
    """Write the plan and the detector's masks of the regression looks (the expected levels are pinned by the test itself with
    NACW_PIN_WIDEBAND=1)."""
    PIN_DIR.mkdir(exist_ok=True)
    plan = pin_plan()
    (PIN_DIR / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for p in plan:
        meta = derive_planned(p, work)
        print(p["id"], p["source"][:40], p["rate"] / 1e6, p["fc"] / 1e6, f"{(p['target_hz'] - p['fc']) / p['rate']:+.2f}", detect_look.detect(meta, device))
        shutil.copy(meta.parent / "masks" / "M12S.npz", PIN_DIR / f"{p['id']}.npz")
        shutil.rmtree(meta.parent)


def score(out: Path) -> list[dict]:
    """One row per expected emitter (and service) per look: level, offset from the centre in fractions of the rate."""
    truth, ceiling = read(TRUTH), load_ceiling()
    rows = []
    for rj in sorted(Path(out).glob("d*/run.json")):
        info = json.loads(rj.read_text())
        src = info["plan"]["source"]
        heard = {(w, f) for lk, w, f in ceiling if lk == src}
        s = score_look(rj.parent, truth, info["site"], info["rate"], info["fc"], heard)
        for e in s["emitters"]:
            rows.append({"look": info["id"], "rate": info["rate"], "waveform": e["waveform"], "fc_hz": e["fc_hz"], "level": e["level"],
                         "offset": (e["fc_hz"] - info["fc"]) / info["rate"], "source_level": ceiling.get((src, e["waveform"], round(e["fc_hz"])), "-"),
                         "kind": "emitter", "source": src, "unexpected": 0})
        for e in s["services"]:
            if e["boxes"]:
                rows.append({"look": info["id"], "rate": info["rate"], "waveform": e["waveform"].split("|")[0], "fc_hz": e["fc_hz"], "level": e["level"],
                             "offset": (e["fc_hz"] - info["fc"]) / info["rate"], "source_level": "-", "kind": "service", "source": src,
                             "boxes": e["boxes"], "guess": e["guess"], "verified": e["verified"], "confirmed": e["confirmed"]})
        for u in s["unexpected"]:
            rows.append({"look": info["id"], "rate": info["rate"], "waveform": u["label"], "fc_hz": 0.5 * (u["f_lo_hz"] + u["f_hi_hz"]), "level": u["level"],
                         "offset": 0.0, "source_level": "-", "kind": "unexpected", "source": src})
    return rows


OFFSETS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.32), (0.32, 0.41), (0.41, 0.5)]
RATES = [(50e6, 63e6), (63e6, 84e6), (84e6, 126e6), (126e6, 251e6)]


def _cell(xs: list[dict]) -> str:
    """box / guess / verified / confirmed of n [verified / confirmed on the source recording, band handed over]."""
    if not xs:
        return ""
    at = lambda k, key="level": sum(1 for x in xs if RANK.get(x[key], 0) >= RANK[k])  # noqa: E731
    return (f"{at('open')} / {at('guess')} / {at('verified')} / {at('confirmed')} of {len(xs)} "
            f"[{at('verified', 'source_level')} / {at('confirmed', 'source_level')}]")


def report(rows: list[dict], before: list[dict] | None = None) -> str:
    # only what the source recording holds: the survey reached verified there
    pick = lambda rs: [r for r in rs if r["kind"] == "emitter" and RANK.get(r["source_level"], 0) >= RANK["verified"]]  # noqa: E731
    n_b = {r["look"] for r in before or []}
    if before is not None:                                # like with like: a waveform's two rows count the same looks
        both = [r for r in rows if r["look"] in n_b]
        before = [r for r in before if r["look"] in {x["look"] for x in rows}]
    L = [f"{len({r['look'] for r in rows})} looks. Cell: with a box / best guess or better / verified or better / confirmed, of the emitters in "
         "the look [verified / confirmed on the source recording with the band handed over]."
         + (f" (before) and (now, same looks): the {len({r['look'] for r in both})} looks run on both trees." if before is not None else ""), ""]
    for title, bins, key in (("Offset from the centre (fraction of the rate; 0.40 is the usable edge)", OFFSETS, lambda r: abs(r["offset"])),
                             ("Rate (MSps)", RATES, lambda r: r["rate"])):
        heads = [f"{a / 1e6:g}-{b / 1e6:g}" if bins is RATES else f"{a:g}-{b:g}" for a, b in bins]
        L += [f"### {title}", "", "| waveform | " + " | ".join(heads) + " | all |", "|---|" + "---|" * (len(bins) + 1)]
        for w in sorted({r["waveform"] for r in pick(rows)}):
            for tag, rs in (("", rows), *(((" (now, same looks)", both), (" (before)", before)) if before is not None and len(both) < len(rows) else ((" (before)", before or []),))):
                xs = [r for r in pick(rs) if r["waveform"] == w]
                if xs:
                    L.append(f"| {w}{tag} | " + " | ".join(_cell([r for r in xs if a <= key(r) < b]) for a, b in bins) + f" | {_cell(xs)} |")
        L.append("")
    L += ["### Bursty services (boxes at guess / verified / confirmed of the boxes in the band)", "", "| service | look | MSps | band centre offset | boxes |",
          "|---|---|---|---|---|"]
    for r in (r for r in rows if r["kind"] == "service"):
        L.append(f"| {r['waveform']} {r['fc_hz'] / 1e6:g} | {r['look']} | {r['rate'] / 1e6:.2f} | {r['offset']:+.2f} | {r['guess']} / {r['verified']} / "
                 f"{r['confirmed']} of {r['boxes']} |")
    bad = Counter((r["waveform"], r["level"]) for r in rows if r["kind"] == "unexpected")
    L += ["", "Labels the truth table does not explain: " + (", ".join(f"{k[0]} ({k[1]}) x{n}" for k, n in bad.most_common()) or "none") + "."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("draw", "run", "report", "pin"))
    ap.add_argument("--out", required=True, help="work folder (pin: scratch)")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--per-target", type=int, default=3)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="run: look ids")
    ap.add_argument("--device", default="cpu", help="detector: cpu or cuda")
    ap.add_argument("--measure", default="batch")
    ap.add_argument("--stages", default="host")
    ap.add_argument("--keep-iq", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="derive and detect, do not classify (keeps the IQ)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--wait-gpu", type=float, default=0.0)
    ap.add_argument("--before", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.command == "pin":
        make_pins(out, a.device)
        return 0
    if a.command == "draw":
        plan = draw(a.seed, a.per_target, a.targets)
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
        for p in plan:
            print(f"{p['id']} {p['target']:24s} {p['target_hz'] / 1e6:9.3f} MHz in {p['rate'] / 1e6:7.2f} MSps at {p['fc'] / 1e6:9.3f} "
                  f"(offset {(p['target_hz'] - p['fc']) / p['rate']:+.2f}) from {p['source'][:44]}")
        return 0
    if a.command == "run":
        for p in json.loads((out / "plan.json").read_text()):
            if (a.only and p["id"] not in a.only) or ((out / p["id"] / "run.json").exists() and not a.redo):
                continue
            info = run_one(p, out, a.device, a.measure, a.stages, a.keep_iq, a.wait_gpu, a.prepare_only)
            if a.prepare_only:
                print(p["id"], info, flush=True)
                continue
            print(p["id"], f"prepared in {info['prepare_seconds']:.0f} s, classified in {info['run_seconds']:.0f} s, {info['stage_fallbacks']} fallbacks", flush=True)
        return 0
    text = report(score(out), score(Path(a.before)) if a.before else None)
    Path(a.md).write_text(text) if a.md else print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
