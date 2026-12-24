"""The figure of wave 3D: two bands of stored wide looks with what each box and each emitter reached, before and after, and the DME pulse pairs behind the new labels.

    python -m tools.wave3d_figure --before <runs> --after <runs> --out docs/figures/wave3d_aviation.jpg

<runs>: folders as tools/wideband_looks.py writes them (<set>/<look>/lut_boxes.csv, lut_emitters.csv). Nothing above 1215 MHz is drawn, and nothing read off the air but levels, channels
and the shape of the pulses.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from nacw.core.channelizer import Channelizer
from nacw.core.dsp import pulse_pairs as pp
from tools import plot_overlays as plo
from tools import plot_spectrograms as ps
from tools.wideband_looks import discover

PANELS = [("x410_rt/x410_atsc_tv_vhf_high_4.24-495.76MHz_c250M_r491p52M_g40_ch0", (118e6, 137e6), "118-137 MHz, X410 look of 4-496 MHz"),
          ("x410/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0", (1000e6, 1145e6), "1000-1145 MHz, X410 look of 654-1146 MHz (native detector boxes)")]
CEILING_HZ = 1215e6


def rows(runs: Path, look: str, name: str) -> list[dict]:
    p = runs / look / name
    return list(csv.DictReader(open(p, newline=""))) if p.exists() else []


def draw_look(ax, lx, look, span, title, before: Path, after: Path) -> None:
    assert span[1] <= CEILING_HZ
    cap = next(c for s, c in plo.collect_inputs([look.source], None, None) if s == look.stem)
    boxes = {t: rows(r, look.id, "lut_boxes.csv") for t, r in (("before", before), ("after", after))}
    here = [b for b in boxes["after"] if float(b["f_hi_hz"]) > span[0] and float(b["f_lo_hz"]) < span[1]]
    fs = cap["geometry"]["frame_s"]
    seen = sorted({int(float(b["t0_s"]) / fs + 1e-6) for b in here})
    wf = plo.draw_waterfall(ax, cap, plo._pick_frames([f for f in cap["frames"] if f in seen], 14), 900, span)
    for b in here:
        f = int(float(b["t0_s"]) / fs + 1e-6)
        if f not in wf["y_top"]:
            continue
        lv = ps.box_level(b)
        st = ps.ARTEFACT_STYLE if b["how"] in ps.ARTEFACTS else ps.STYLE[lv]
        y0 = wf["y_top"][f] + (float(b["t0_s"]) - f * fs) / fs * wf["strip_rows"]
        plo.draw_box(ax, (float(b["f_lo_hz"]) / 1e6, y0, (float(b["f_hi_hz"]) - float(b["f_lo_hz"])) / 1e6, max((float(b["t1_s"]) - float(b["t0_s"])) / fs * wf["strip_rows"], 0.6)),
                     st["colour"], st["lw"] * 0.8, ls=st["ls"])
    plo.axes_chrome(ax, wf, True, xlabels=False)
    n = [sum(1 for b in boxes[t] if b["level"] == "detected" and float(b["f_hi_hz"]) > span[0] and float(b["f_lo_hz"]) < span[1]) for t in ("before", "after")]
    ax.set_title(f"{title}: {len(here)} boxes reach into it, {n[0]} without a label before, {n[1]} after (brown, dotted: clocks and the receiver's own lines)", fontsize=7.5, loc="left", color=plo.INK)
    names = ["boxes, before", "boxes, after", "verified emitters, before", "verified emitters, after"]
    ps.lane_axes_chrome(lx, names, True, xlabel=False)
    lx.set_xlim(*ax.get_xlim())
    w = (span[1] - span[0]) / 1e6 / 250
    for k, t in enumerate(("before", "after")):
        for b in boxes[t]:
            lo, hi = max(float(b["f_lo_hz"]), span[0]), min(float(b["f_hi_hz"]), span[1])
            if hi > lo:
                lv = ps.box_level(b)
                st = ps.ARTEFACT_STYLE if b["how"] in ps.ARTEFACTS else ps.STYLE[lv]
                y = k + (0.12 if b["how"] in ps.ARTEFACTS else 0.52)
                ps._bar(lx, lo / 1e6, hi / 1e6, y, 0.3, st["colour"], w)
        for e in rows(before if t == "before" else after, look.id, "lut_emitters.csv"):
            f = float(e["fc_hz"])
            if span[0] <= f <= span[1] and e["level"] in ("verified", "confirmed"):
                ps._bar(lx, f / 1e6 - w, f / 1e6 + w, 2 + k + 0.15, 0.7, ps.STYLE[e["level"]]["colour"], w)
                lx.text(f / 1e6 + 1.6 * w, 2 + k + 0.5, f"{e['estimate'].lstrip('~')}, {f / 1e6:.0f} MHz", fontsize=6.5, va="center", color=plo.INK)


def draw_pairs(axs, looks: dict, channels: list) -> None:
    """The power behind the matched filter around every pair of a channel, over the noise, the first pulse at 0."""
    for ax, (lid, f) in zip(axs, channels):
        look = looks[lid]
        ch = Channelizer.from_sigmf(next(Path(look.data_root).rglob(look.stem + ".sigmf-meta")), max_samples=1 << 30, xp=np)
        y, fs, _ = ch.extract(f, 1.2e6, 2.5)
        p = pp.shaped_pulses(y[None], fs)[0]
        q = pp.pairs(p, (12.0,))[12.0]
        g = pp.template(fs)
        r = np.abs(np.convolve(y, g, mode="same")) ** 2 / p.noise
        for i in q.i:
            k = int(round(p.t[i] * fs)) + np.arange(-int(14e-6 * fs), int(28e-6 * fs))
            ax.plot((k / fs - p.t[i]) * 1e6, 10 * np.log10(np.maximum(r[k], 0.05)), lw=1.0, color=ps.STYLE["verified"]["colour"], alpha=0.9)
        for x in (0, 12):
            ax.axvline(x, color=plo.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.axhline(0, color=plo.AXIS, lw=0.6)
        ax.set_ylim(-9, 20)
        ax.set_xlim(-14, 28)
        ax.set_title(f"{f / 1e6:.0f} MHz, {look.set} look of {look.span[0] / 1e6:.0f}-{look.span[1] / 1e6:.0f} MHz: {len(q.i)} pairs", fontsize=7, loc="left", color=plo.INK)
        ax.set_xlabel("time from the first pulse (us)", fontsize=6.5, color=plo.INK2)
        ax.tick_params(labelsize=6, colors=plo.MUTED, length=2.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("power over the noise (dB)", fontsize=6.5, color=plo.INK2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    looks = {x.id: x for x in discover(None, 0.0)}
    ota = next(x for x in looks if x.startswith("OTA/n320_adsb"))
    ssr = next(x for x in looks if x.startswith("sweep/n320_ssr_adsb"))
    fig = plt.figure(figsize=(11, 12.2), facecolor=plo.SURFACE)
    gs = fig.add_gridspec(5, 1, height_ratios=(3.0, 1.25, 3.0, 1.25, 1.7), hspace=0.2, left=0.115, right=0.985, top=0.957, bottom=0.045)
    for i, (lid, span, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[2 * i])
        draw_look(ax, fig.add_subplot(gs[2 * i + 1]), looks[lid], span, title, a.before, a.after)
    sub = gs[4].subgridspec(1, 3, wspace=0.12)
    draw_pairs([fig.add_subplot(sub[0, k]) for k in range(3)], looks, [(ota, 1096e6), (ssr, 1102e6), (PANELS[1][0], 1060e6)])
    fig.text(0.115, 0.982, "Air band and navigation band on stored recordings, before and after wave 3D", fontsize=10, color=plo.INK, weight="bold")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor=plo.SURFACE, pil_kwargs={"quality": 85})
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
