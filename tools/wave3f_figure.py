"""The figure of wave 3F: the television band around the ATSC 3.0 station of a stored X410 look with what each box and emitter reached, before and after, and the bootstrap correlation over a
second of the two stations' channels.

    python -m tools.wave3f_figure --before <runs> --after <runs> --out docs/figures/wave3f_atsc3.jpg

<runs>: folders as tools/wideband_looks.py writes them (<set>/<look>/lut_boxes.csv, lut_emitters.csv).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import scipy.fft as sf

from nacw.core.atsc3 import bootstrap as boot
from nacw.core.atsc3.tables import min_time_ms
from nacw.core.channelizer import Channelizer
from tools import plot_overlays as plo
from tools import plot_spectrograms as ps
from tools.wave3d_figure import draw_look
from tools.wideband_looks import discover

LOOK, SPAN = "x410_rt/x410_atsc_tv_uhf_354.24-845.76MHz_c600M_r491p52M_g40_ch0", (461e6, 485e6)
TRACES = [(LOOK, 473e6, "473 MHz, X410 look of 354-846 MHz"), ("OTA/n320_hdtv_uhf_565-585MHz_c575M_r20M_g55_ch1", 575e6, "575 MHz, N320 look of 565-585 MHz (no detector box shows this station)")]


def draw_correlation(ax, look, f: float, title: str) -> None:
    ch = Channelizer.from_sigmf(next(Path(look.data_root).rglob(look.stem + ".sigmf-meta")), max_samples=1 << 30, xp=np)
    y, fs, _ = ch.extract(f, 6e6, 1.1)
    r = boot.search(y[None], fs)[0]
    w, rate = boot.whitened(y[None], fs, boot.BAND_HZ, boot.FS_BOOT)
    e, _ = boot._first(w, np, sf)
    k = 512
    e = e[0, : e.shape[1] // k * k].reshape(-1, k).max(axis=1)
    t = np.arange(len(e)) * k / rate
    ax.vlines(t, 0, e, color=plo.INK2, lw=0.5)
    for u in r["found"]:
        ax.plot([u.t], [u.e[0]], "o", ms=3.5, color=ps.STYLE["confirmed"]["colour"])
    p = boot.period_of(r["found"])
    ax.set_ylim(0, 1.15 * e.max())
    ax.set_xlim(0, 1.0)
    ax.set_title(f"{title}: {len(r['found'])} bootstraps, one every {p['period_s'] * 1e3:.3f} ms, signalled at least {min_time_ms(r["found"][0].fields["min_time_to_next"])[0]:g} ms", fontsize=7.5, loc="left", color=plo.INK)
    ax.set_ylabel("-ln chance of symbol 0", fontsize=6.5, color=plo.INK2)
    ax.tick_params(labelsize=6, colors=plo.MUTED, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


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
    os.environ.setdefault("NACW_DATA", str(looks[LOOK].data_root))                 # where the snippets' recording lies
    fig = plt.figure(figsize=(11, 9.4), facecolor=plo.SURFACE)
    gs = fig.add_gridspec(4, 1, height_ratios=(3.4, 1.35, 1.2, 1.2), hspace=0.3, left=0.115, right=0.985, top=0.94, bottom=0.055)
    draw_look(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), looks[LOOK], SPAN, "461-485 MHz, X410 look of 354-846 MHz", a.before, a.after)
    for i, (lid, f, title) in enumerate(TRACES):
        ax = fig.add_subplot(gs[2 + i])
        draw_correlation(ax, looks[lid], f, title)
    ax.set_xlabel("time in the recording (s)", fontsize=6.5, color=plo.INK2)
    fig.text(0.115, 0.972, "ATSC 3.0 on stored recordings, before and after wave 3F", fontsize=10, color=plo.INK, weight="bold")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor=plo.SURFACE, pil_kwargs={"quality": 85})
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
