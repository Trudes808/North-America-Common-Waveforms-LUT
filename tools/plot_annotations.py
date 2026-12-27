"""Draw a labelled SigMF metadata file (docs/ANNOTATIONS.md): nothing but the annotation file and the samples is read, no report.

    python -m tools.plot_annotations <annotated/<recording>.sigmf-meta> --data <recording>.sigmf-data --out figure.jpg [--t0 0 --t1 0.1] [--f 88e6 108e6]

Above, the spectrogram of a stretch: the detector's boxes coloured by nacw:label_type (unknown, soft, hard), the regions the tool added
(nacw:source other than `detector`) as dashed frames. Below, the labels of that stretch in a row per nacw:level, each at its own frequencies,
the detector's boxes and the added regions apart."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from nacw.core.annotation import TIGHT, has_edges
from nacw.core.annotation import is_added as added_by_the_tool
from nacw.core.capture import read_iq

INK, INK2, SURFACE = "#1d1c1a", "#5b5a56", "#fcfcfb"
TYPES = {"unknown": ("#8a8984", 0.7), "soft": ("#f2c200", 0.9), "hard": ("#e8401c", 1.1)}      # unlabelled, best guess and confirmed in the stage figures
ADDED = "#2a78d6"
ROWS = (("detected", "open"), ("candidate", "best guess"), ("verified", "verified"), ("confirmed", "confirmed"))


def is_added(a: dict) -> bool:
    """An added region beside the boxes; a tight box stands in the place of a detected one and is drawn as one."""
    return added_by_the_tool(a) and a.get("nacw:source") not in TIGHT


def spectrogram(data: Path, dtype: str, rate: float, t0: float, t1: float, cols: int = 2048, rows: int = 700) -> np.ndarray:
    """Mean power (dB) in `rows` slices of [t0, t1] and `cols` columns of the band."""
    n = int((t1 - t0) * rate) // rows
    k = max(1, min(n // cols, 24))
    out = np.empty((rows, cols), dtype=np.float32)
    w = np.hanning(cols).astype(np.float32)
    for r in range(rows):
        x = read_iq(data, dtype, int(t0 * rate) + r * n, k * cols)
        x = np.pad(x, (0, k * cols - len(x))).reshape(k, cols) * w
        out[r] = np.fft.fftshift((np.abs(np.fft.fft(x, axis=1)) ** 2).mean(axis=0))
    return 10 * np.log10(np.maximum(out, 1e-20))


def stacked(items: list[dict], gap: float) -> list[tuple[str, float, float, bool]]:
    """One bar per label and run of overlapping (or nearly) frequencies: (label, lower, upper, added)."""
    out = []
    for key in sorted({(a["core:label"], is_added(a)) for a in items}):
        run = None
        for lo, hi in sorted((a["core:freq_lower_edge"], a["core:freq_upper_edge"]) for a in items if (a["core:label"], is_added(a)) == key):
            if run is not None and lo <= run[1] + gap and not key[1]:
                run[1] = max(run[1], hi)
            else:
                run = [lo, hi]
                out.append((key, run))
    return [(k[0], r[0], r[1], k[1]) for k, r in out]


def draw(meta: dict, data: Path, out: Path, t0: float, t1: float, span: tuple[float, float] | None, title: str, dpi: int = 170) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    g = meta["global"]
    rate, fc = float(g["core:sample_rate"]), float(meta["captures"][0]["core:frequency"])
    lo, hi = span or (fc - rate / 2, fc + rate / 2)
    anns = [a for a in meta["annotations"] if has_edges(a) and a["core:sample_start"] < t1 * rate and a["core:sample_start"] + a["core:sample_count"] > t0 * rate
            and a["core:freq_upper_edge"] > lo and a["core:freq_lower_edge"] < hi]
    P = spectrogram(data, g["core:datatype"], rate, t0, t1)
    fig, (ax, lx) = plt.subplots(2, 1, figsize=(13, 9), height_ratios=[1.25, 1], sharex=True, facecolor=SURFACE, layout="constrained")
    ax.imshow(P, aspect="auto", origin="lower", cmap="gray_r", extent=((fc - rate / 2) / 1e6, (fc + rate / 2) / 1e6, t0 * 1e3, t1 * 1e3),
              vmin=np.percentile(P, 5), vmax=np.percentile(P, 99.7), interpolation="nearest")
    for a in sorted(anns, key=lambda a: (is_added(a), a["nacw:label_type"] == "hard")):
        x, w = a["core:freq_lower_edge"] / 1e6, (a["core:freq_upper_edge"] - a["core:freq_lower_edge"]) / 1e6
        y, h = a["core:sample_start"] / rate * 1e3, a["core:sample_count"] / rate * 1e3
        y0, y1 = max(y, t0 * 1e3), min(y + h, t1 * 1e3)
        colour, lw = (ADDED, 1.3) if is_added(a) else TYPES[a["nacw:label_type"]]
        ax.add_patch(Rectangle((x, y0), w, y1 - y0, fill=False, edgecolor=colour, linewidth=lw, linestyle=(0, (4, 2)) if is_added(a) else "-", zorder=4 if is_added(a) else 3))
    ax.set_ylabel("time (ms)", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    n = Counter("added" if is_added(a) else a["nacw:label_type"] for a in anns)
    ax.legend(handles=[Patch(facecolor="none", edgecolor=c, linewidth=1.8, label=f"{k} ({n[k]} boxes)") for k, (c, _) in TYPES.items()]
              + [Patch(facecolor="none", edgecolor=ADDED, linestyle=(0, (4, 2)), linewidth=1.5, label=f"added by the tool ({n['added']} regions)")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=9, frameon=False, labelcolor=INK, ncols=4)
    y, ticks, least = 0.0, [], 0.0012 * (hi - lo)
    for level, name in ROWS:
        here = [a for a in anns if a["nacw:level"] == level]
        lanes: list[list[tuple]] = []
        for b in sorted(stacked(here, 0.004 * (hi - lo)), key=lambda b: (b[3], -(b[2] - b[1]))):        # first fit: a bar and its text beside the bars before it
            text = "" if b[0] == "signal" else b[0].lstrip("~")
            b1, b2 = max(b[1], lo), max(min(b[2], hi), max(b[1], lo) + least)
            need = max(b2, b1 + 0.0062 * (hi - lo) * len(text) + 0.006 * (hi - lo))
            for i, lane in enumerate(lanes):
                if all(need < p or b1 > q for p, q, *_ in lane):
                    break
            else:
                lanes.append([])
                i = len(lanes) - 1
            lanes[i].append((b1, need, b2, text, b[3]))
        k = max(len(lanes), 1)
        lx.axhspan(y, y + k + 0.5, color="#f1f0ec" if len(ticks) % 2 else SURFACE, zorder=0, linewidth=0)
        ticks.append((y + 0.5 * (k + 0.5), f"{name}\n{sum(not is_added(a) for a in here)} boxes"))
        kind = {"detected": "unknown", "confirmed": "hard"}.get(level, "soft")
        for i, lane in enumerate(lanes):
            for b1, _, b2, text, mine in lane:
                lx.add_patch(Rectangle((b1 / 1e6, y + 0.35 + i), (b2 - b1) / 1e6, 0.55, facecolor="none" if mine else TYPES[kind][0], edgecolor=ADDED if mine else "none",
                                       linestyle=(0, (3, 1.5)) if mine else "-", linewidth=1.2 if mine else 0))
                if text:
                    lx.text(b1 / 1e6 + (0.002 * (hi - lo) / 1e6 if b2 - b1 > 0.05 * (hi - lo) else (b2 - b1) / 1e6 + 0.0015 * (hi - lo) / 1e6), y + 0.62 + i, text,
                            fontsize=6.5, va="center", color=INK, clip_on=True)
        y += k + 0.5
    lx.set_ylim(0, y)
    lx.set_yticks([p for p, _ in ticks], [s for _, s in ticks], color=INK2)
    lx.set_xlim(lo / 1e6, hi / 1e6)
    lx.set_xlabel("frequency (MHz)", color=INK2)
    for x in (ax, lx):
        x.tick_params(length=0, colors=INK2)
        for s in x.spines.values():
            s.set_color("#d8d7d2")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    return dict(n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta")
    ap.add_argument("--data", default=None, help="the samples (default: beside the metadata)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=0.1)
    ap.add_argument("--f", type=float, nargs=2, default=None, help="Hz (default: the whole band)")
    ap.add_argument("--title", default="The labels as written in the annotation file")
    a = ap.parse_args(argv)
    p = Path(a.meta)
    print(draw(json.loads(p.read_text()), Path(a.data) if a.data else p.with_suffix(".sigmf-data"), Path(a.out), a.t0, a.t1, tuple(a.f) if a.f else None, a.title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
