"""Detected boxes and the tight ones that go out, side by side over the spectrogram, with the labels of each stacked by stage underneath (phase 21T).

    python -m tools.plot_tight <report folder> <recording>.sigmf-meta --t0 0.1 --t1 0.12 --f 2400e6 2425e6 --out fig.jpg --title "..."

Reads lut_boxes.csv and lut_tight.csv of a `nacw classify` run: places, labels and levels, nothing that was decoded."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from tools.plot_annotations import INK, INK2, ROWS, SURFACE, TYPES, spectrogram

csv.field_size_limit(sys.maxsize)
KIND = {"detected": "unknown", "confirmed": "hard"}
LEFT, PARENT = "#8a3ffc", "#2a78d6"


def boxes(path: Path, capture: str, t0: float, t1: float, lo: float, hi: float) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            a, b, x, y = (float(r[k]) for k in ("t0_s", "t1_s", "f_lo_hz", "f_hi_hz"))
            if r["capture"] == capture and a < t1 and b > t0 and x < hi and y > lo:
                out.append({"t0": a, "t1": b, "lo": x, "hi": y, "label": r["label"], "level": r["level"], "kind": r.get("kind", "box")})
    return out


def colour(b: dict) -> tuple:
    if b["kind"] == "remainder":
        return LEFT, 1.4, "-"
    if b["kind"] == "parent":
        return PARENT, 1.4, (0, (4, 2))
    c, lw = TYPES[KIND.get(b["level"], "soft")]
    return c, lw + 0.4, "-"


def draw(before: list, after: list, meta: dict, data: Path, a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    g = meta["global"]
    rate, fc = float(g["core:sample_rate"]), float(meta["captures"][0]["core:frequency"])
    lo, hi = a.f or (fc - rate / 2, fc + rate / 2)
    P = spectrogram(data, g["core:datatype"], rate, a.t0, a.t1, cols=a.cols, rows=a.rows)
    f = fc - rate / 2 + (np.arange(a.cols) + 0.5) * rate / a.cols
    P = P[:, (f >= lo) & (f <= hi)]
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.5), height_ratios=[1.6, 1], sharex=True, facecolor=SURFACE, layout="constrained")
    for col, (name, items) in enumerate((("Detected", before), ("Going out", after))):
        ax, lx = axs[0][col], axs[1][col]
        ax.imshow(P, aspect="auto", origin="lower", cmap="gray_r", extent=(lo / 1e6, hi / 1e6, a.t0 * 1e3, a.t1 * 1e3), vmin=np.percentile(P, 10), vmax=np.percentile(P, 99.8), interpolation="nearest")
        for b in sorted(items, key=lambda b: (b["kind"] != "parent", b["level"] == "confirmed")):
            c, lw, ls = colour(b)
            ax.add_patch(Rectangle((b["lo"] / 1e6, b["t0"] * 1e3), (b["hi"] - b["lo"]) / 1e6, (b["t1"] - b["t0"]) * 1e3, fill=False, edgecolor=c, linewidth=lw, linestyle=ls, zorder=3))
        n = Counter(b["kind"] for b in items)
        said = f"{len(items)} boxes" if not col else ", ".join(f"{n[k]} {w}" for k, w in (("box", "untouched"), ("tightened", "tight"), ("remainder", "left over"), ("parent", "kept as parents")) if n[k])
        ax.set_title(f"{name}: {said}", loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_ylim(a.t0 * 1e3, a.t1 * 1e3)
        ax.set_yticks(ax.get_yticks(), [""] * len(ax.get_yticks()) if col else None)
        ax.set_ylim(a.t0 * 1e3, a.t1 * 1e3)
        lanes_at, ticks = 0.0, []
        for level, stage in ROWS:
            here = [b for b in items if b["level"] == level]
            bars = []
            for lab in sorted({b["label"] for b in here}):
                run = None
                for x, y in sorted((max(b["lo"], lo), min(b["hi"], hi)) for b in here if b["label"] == lab):
                    if run is not None and x <= run[1]:
                        run[1] = max(run[1], y)
                    else:
                        run = [x, y, "" if lab == "signal" else lab]
                        bars.append(run)
            lanes: list[list] = []
            for x, y, text in sorted(bars, key=lambda b: b[0] - b[1]):
                need = max(y, x + 0.0125 * (hi - lo) * len(text) + 0.01 * (hi - lo))
                i = next((i for i, lane in enumerate(lanes) if all(need < p or x > q for p, q in lane)), len(lanes))
                if i == len(lanes):
                    lanes.append([])
                lanes[i].append((x, need))
                lx.add_patch(Rectangle((x / 1e6, lanes_at + 0.3 + i), max(y - x, 0.002 * (hi - lo)) / 1e6, 0.5, facecolor=TYPES[KIND.get(level, "soft")][0]))
                if text:
                    wide = y - x > 0.0125 * (hi - lo) * len(text)
                    left = not wide and y + 0.0125 * (hi - lo) * len(text) > hi      # no room to its right
                    lx.text(((x if wide or left else y) + (-1 if left else 1) * 0.004 * (hi - lo)) / 1e6, lanes_at + 0.55 + i, text, fontsize=7, va="center", ha="right" if left else "left",
                            color=INK, clip_on=True)
            k = max(len(lanes), 1) + 0.3
            lx.axhspan(lanes_at, lanes_at + max(k, 2.6), color="#f1f0ec" if len(ticks) % 2 else SURFACE, zorder=0, linewidth=0)
            ticks.append((lanes_at + 0.5 * max(k, 2.6), stage))
            lanes_at += max(k, 2.6)
            lx.text(hi / 1e6, lanes_at - 0.45, f"{len(here)} ", ha="right", va="center", fontsize=9, color=INK2)
        lx.set_ylim(0, lanes_at)
        lx.set_yticks([p for p, _ in ticks], [s for _, s in ticks], color=INK2)
        lx.set_xlim(lo / 1e6, hi / 1e6)
        lx.set_xlabel("frequency (MHz)", color=INK2)
        for x in (ax, lx):
            x.tick_params(length=0, colors=INK2)
            for s in x.spines.values():
                s.set_color("#d8d7d2")
    axs[0][0].set_ylabel("time (ms)", color=INK2)
    fig.suptitle(a.title, color=INK, fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.legend(handles=[Patch(facecolor="none", edgecolor=TYPES[k][0], linewidth=1.8, label=w) for k, w in (("hard", "confirmed"), ("soft", "verified or best guess"), ("unknown", "open"))]
               + [Patch(facecolor="none", edgecolor=LEFT, linewidth=1.8, label="left over, holds energy"), Patch(facecolor="none", edgecolor=PARENT, linestyle=(0, (4, 2)), linewidth=1.8, label="kept as an open parent")],
               loc="outside lower center", fontsize=9, frameon=False, labelcolor=INK, ncols=5)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor=SURFACE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("meta", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=0.02)
    ap.add_argument("--f", type=float, nargs=2, default=None, help="Hz (default: the whole band)")
    ap.add_argument("--cols", type=int, default=1024, help="columns of the whole band")
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--title", default="Detected boxes and what goes out")
    a = ap.parse_args(argv)
    meta = json.loads(a.meta.read_text())
    fc, rate = float(meta["captures"][0]["core:frequency"]), float(meta["global"]["core:sample_rate"])
    lo, hi = a.f or (fc - rate / 2, fc + rate / 2)
    stem = a.meta.name[: -len(".sigmf-meta")]
    draw(*(boxes(a.report / n, stem, a.t0, a.t1, lo, hi) for n in ("lut_boxes.csv", "lut_tight.csv")), meta, a.meta.with_name(stem + ".sigmf-data"), a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
