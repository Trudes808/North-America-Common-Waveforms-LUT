"""The figure of wave 3E: a stretch of 851-869 MHz and of 148-174 MHz of stored wide looks with what each box and emitter reached, before and after, and what tells the two modulations of P25
phase 1 apart.

    python -m tools.wave3e_figure --before <runs> --after <runs> --out docs/figures/wave3e_vhf_uhf.jpg

<runs>: folders as tools/wideband_looks.py writes them (<set>/<look>/lut_boxes.csv, lut_emitters.csv). Nothing read off the air is drawn but levels, channels, the modulation and the
shape of the envelope.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from nacw.core import registry
from nacw.core.channelizer import Channelizer
from tools import plot_overlays as plo
from tools import plot_spectrograms as ps
from tools.wave3d_figure import draw_look, rows
from tools.wideband_looks import discover

LMR = "sweep/n320_cell_850_ul_wide_ul_dl_814.28-875.72MHz_c845M_r61p44M_g50_ch1"
VHF = "x410_rt/x410_atsc_tv_vhf_high_4.24-495.76MHz_c250M_r491p52M_g40_ch0"
UHF = "sweep/n320_lmr_uhf_450_447.5-472.5MHz_c460M_r25M_g45_ch1"
PANELS = [(LMR, (851.2e6, 853.8e6), "851.2-853.8 MHz, N320 look of 814-876 MHz"), (VHF, (148e6, 174e6), "148-174 MHz, X410 look of 4-496 MHz")]


def name_modulations(lx, look: str, span, runs: tuple[Path, Path]) -> None:
    """The emitter lanes again with short names: the modulation of a P25 carrier, or the record."""
    for t in list(lx.texts):
        t.remove()
    few = span[1] - span[0] > 10e6
    for k, r in enumerate(runs):
        for e in rows(r, look, "lut_emitters.csv"):
            f = float(e["fc_hz"])
            if span[0] <= f <= span[1] and e["level"] in ("verified", "confirmed"):
                s = "LSM" if "LSM" in e["estimate"] else "C4FM" if "C4FM" in e["estimate"] else e["estimate"].lstrip("~")
                lx.text(f / 1e6 + (span[1] - span[0]) / 1e6 / (180 if few else 1e9), 2 + k + 0.5, s, fontsize=6 if few else 5, rotation=0 if few else 90, ha="left" if few else "center",
                        va="center", color=plo.INK if few else "white", weight="normal" if few else "bold")


def envelope(look, f: float) -> tuple[str, np.ndarray] | None:
    """(the waveform that verifies, the mean power through a symbol of its frame syncs, over the power at the symbols)."""
    ch = Channelizer.from_sigmf(next(Path(look.data_root).rglob(look.stem + ".sigmf-meta")), max_samples=1 << 30, xp=np)
    y, fs, _ = ch.extract(f, 15e3, 3.0)
    for w in ("p25_phase1", "p25_phase1_lsm"):
        v = registry.verifier(w).verify_iq(y, fs, f)
        if v.verified:
            p = np.abs(np.asarray(v.handoff["_front_end"].y)) ** 2
            q = sum(p[h["sample"]: h["sample"] + 240].reshape(24, 10).sum(axis=0) for h in v.handoff["hits"])
            return w, q / q.max()
    return None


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
    os.environ.setdefault("NACW_DATA", os.pathsep.join(sorted({looks[x].data_root for x in (LMR, VHF, UHF)})))      # where the snippets' recordings lie
    fig = plt.figure(figsize=(11, 12.2), facecolor=plo.SURFACE)
    gs = fig.add_gridspec(5, 1, height_ratios=(3.0, 1.25, 3.0, 1.25, 1.7), hspace=0.2, left=0.115, right=0.985, top=0.957, bottom=0.045)
    for i, (lid, span, title) in enumerate(PANELS):
        lx = fig.add_subplot(gs[2 * i + 1])
        draw_look(fig.add_subplot(gs[2 * i]), lx, looks[lid], span, title, a.before, a.after)
        name_modulations(lx, lid, span, (a.before, a.after))
    ax = fig.add_subplot(gs[4])
    colour = {"p25_phase1": plo.INK, "p25_phase1_lsm": ps.STYLE["confirmed"]["colour"]}
    shown = dict.fromkeys(colour, 0)
    x = np.arange(21) / 10
    cs = [(UHF, 464.55e6)] + [(LMR, float(e["fc_hz"])) for e in rows(a.after, LMR, "lut_emitters.csv") if e["level"] == "confirmed" and 851e6 <= float(e["fc_hz"]) <= 869e6]
    for lid, f in cs:
        r = envelope(looks[lid], f)
        if r is not None:
            w, q = r
            name = {"p25_phase1": "C4FM (464.55 MHz)", "p25_phase1_lsm": "CQPSK, simulcast (851-869 MHz)"}[w]
            ax.plot(x, np.tile(q, 3)[:21], lw=1.1, color=colour[w], alpha=0.9, label=name if not shown[w] else None)
            shown[w] += 1
    ax.set_ylim(0, 1.08)
    ax.set_xlim(0, 2)
    ax.set_xlabel("symbols (a frame sync's symbols lie at 0, 1, 2)", fontsize=6.5, color=plo.INK2)
    ax.set_ylabel("power / its maximum", fontsize=6.5, color=plo.INK2)
    ax.set_title(f"Envelope through the frame syncs of {shown['p25_phase1']} C4FM and {shown['p25_phase1_lsm']} CQPSK carriers: a linear modulation falls between two symbols 135 degrees apart, a frequency modulation does not",
                 fontsize=7.5, loc="left", color=plo.INK)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.05))
    ax.tick_params(labelsize=6, colors=plo.MUTED, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.115, 0.982, "Land-mobile bands on stored recordings, before and after wave 3E", fontsize=10, color=plo.INK, weight="bold")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor=plo.SURFACE, pil_kwargs={"quality": 85})
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
