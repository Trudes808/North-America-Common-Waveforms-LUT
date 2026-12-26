"""Figures of the truth run (phase 22T) from the tables of tools/truth_run.py.

    python -m tools.truth_figures levels      --out <score folder> --direct <direct scene csv> [--direct-lte <csv>] --png docs/figures/phase22t_levels_snr.jpg
    python -m tools.truth_figures calibration --out <score folder> --png docs/figures/phase22t_calibration.jpg
    python -m tools.truth_figures scene       --out <score folder> --case capture_snr_p24dB --fc 5250e6 --t0 1.33 --t1 1.90 --png docs/figures/phase22t_scene.jpg
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# right labels: one hue by level; wrong names: orange; nothing said: grey
FILL = {"hard right": "#0f4a96", "soft right": "#257de0", "guess right": "#84b9f3", "wrong": "#f47230", "open": "#d9d9d9"}
NAMES = {"hard right": "right, confirmed", "soft right": "right, verified", "guess right": "right, best guess", "wrong": "wrong name (all best guesses unless noted)", "open": "no name"}


def rows(p) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titlelocation": "left", "figure.facecolor": "white"})
    return plt


def bars(ax, by: dict) -> None:
    """Stacked shares at each SNR: {snr: Counter of FILL's keys}."""
    for snr, c in sorted(by.items()):
        n, at = sum(c.values()), 0.0
        for k, col in FILL.items():
            h = c[k] / n
            if h:
                ax.bar(snr, h, 3.6, bottom=at, color=col, edgecolor="white", linewidth=0.8)
            at += h
    ax.set_xlim(-34, 57)
    ax.set_ylim(0, 1)
    ax.set_xticks([-30, -15, 0, 15, 30, 45])
    ax.set_yticks([0, 0.5, 1], ["0", "50", "100 %"])


def word(o: str) -> str:
    return o if o in FILL else "open" if o in ("missed", "band") else "wrong"


def levels(a) -> None:
    plt = style()
    d = rows(a.direct) + (rows(a.direct_lte) if a.direct_lte else [])
    e = [r for r in rows(Path(a.out) / "emissions.csv") if r["boxes"] == "truth"]
    lv = {"confirmed": "hard right", "verified": "soft right", "candidate": "open", "detected": "open"}

    def direct(cond):
        by = defaultdict(Counter)
        for r in d:
            if cond(r):
                by[float(r["snr"])][lv[r["level"]]] += 1
        return by

    def pipe(cond):
        by = defaultdict(Counter)
        for r in e:
            if cond(r):
                by[float(r["snr"])][word(r["outcome"])] += 1
        return by
    long = 0.9e-3
    fig, ax = plt.subplots(3, 4, figsize=(12.5, 7.6), sharex=True, sharey=True)
    top = [("802.11ax, 1 ms or longer", lambda r: r["cls"] == "802_11ax" and float(r["dur"]) > long), ("Bluetooth BR / EDR, 1 ms or longer", lambda r: r["waveform"] == "bluetooth_classic" and float(r["dur"]) > long),
           ("LTE downlink, 20 ms", lambda r: r["cls"] == "LTE" and float(r["dur"]) > 0.015), ("5G downlink without SS/PBCH, 10 and 20 ms", lambda r: r["cls"] == "5G_Downlink" and float(r["dur"]) > 0.009)]
    mid = [("802.11ax on the raster, at 5250 MHz", lambda r: r["cls"] == "802_11ax" and r["fc_mhz"] == "5250.0" and r["ceiling"] in ("verified", "confirmed")),
           ("Bluetooth BR / EDR in band, at 2440 MHz", lambda r: r["cls"] == "Bluetooth" and "_le" not in r["var"] and r["known"] == "1"),
           ("LTE downlink 20 ms, at 2593 MHz", lambda r: r["cls"] == "LTE" and r["fc_mhz"] == "2593.0" and float(r["dur"]) > 0.015),
           ("5G downlink, at 2593 MHz", lambda r: r["cls"] == "5G_Downlink" and r["fc_mhz"] == "2593.0")]
    four = ("BPSK", "QPSK", "16QAM", "OFDM")
    low = [(f"BPSK, QPSK, 16QAM, OFDM, at {n}", lambda r, f=f: r["cls"] in four and r["fc_mhz"] == f) for n, f in (("5250 MHz", "5250.0"), ("2440 MHz", "2440.0"), ("2593 MHz", "2593.0"), ("2000 MHz", "2000.0"))]
    for row, (cells, fn) in enumerate(((top, direct), (mid, pipe), (low, pipe))):
        for i, (t, cond) in enumerate(cells):
            bars(ax[row][i], fn(cond))
            ax[row][i].set_title(t)
    for i, t in enumerate(("Stages 2 and 3 alone\nshare of emissions", "Whole pipeline, true boxes\nshare of emissions", "Whole pipeline, signals\nwithout an id")):
        ax[i][0].set_ylabel(t)
    for x in ax[2]:
        x.set_xlabel("SNR of the capture, dB")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in FILL.values()], ["right, confirmed", "right, verified", "right, best guess", "wrong name", "no name"], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Level reached against SNR on the composed 200 MHz scene", x=0.5, y=0.985, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.png, dpi=130)


def calibration(a) -> None:
    plt = style()
    b = rows(Path(a.out) / "boxes.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    edges = [0, .5, .6, .7, .8, .9, .9501]
    g = [(float(r["confidence"]), "right" in r["outcome"]) for r in b if r["level"] == "candidate" and r["outcome"] != "band" and r["confidence"]]
    x, y, n = [], [], []
    for lo, hi in zip(edges, edges[1:]):
        s = [v for v in g if lo < v[0] <= hi]
        if len(s) >= 20:
            x.append(np.mean([v[0] for v in s]))
            y.append(np.mean([v[1] for v in s]))
            n.append(len(s))
    ax[0].plot([0, 1], [0, 1], color=BASE, lw=1)
    ax[0].text(0.52, 0.56, "stated = observed", color=INK2, rotation=39, ha="center", fontsize=8)
    ax[0].plot(x, y, color="#257de0", lw=2, marker="o", ms=8, mec="white")
    for p, q, k in zip(x, y, n):
        ax[0].annotate(f"{k:,}", (p, q), (0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence written on the best guess", ylabel="share that is right", title="Best guesses (number of boxes beside each point)")
    bins = [0, -5, -6, -8, -12, -20, -50, -1e9]
    v = [(float(r["log10_pfa"]), "right" in r["outcome"]) for r in b if r["level"] in ("verified", "confirmed") and r["log10_pfa"]]
    names, k = [], 0
    for hi, lo in zip(bins, bins[1:]):
        s = [r for p, r in v if lo < p <= hi]
        if not s:
            continue
        w = len(s) - sum(s)
        rate, upper = w / len(s), 1 - 0.05 ** (1 / len(s)) if w == 0 else None
        if w:
            ax[1].plot(k, rate, "o", ms=8, color="#f47230", mec="white")
        else:
            ax[1].plot(k, upper, "v", ms=8, color="#257de0", mec="white")
        ax[1].annotate(f"{w} of {len(s):,}", (k, rate if w else upper), (0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK2)
        names.append(f"{'-4' if hi == 0 else hi:} to\n{lo:g}" if lo > -1e8 else f"below\n{hi:g}")
        k += 1
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-4, 2)
    ax[1].set_xticks(range(k), names)
    ax[1].set(xlabel="log10 of the stated bound", ylabel="share of labels that are wrong", title="Verified and confirmed labels")
    ax[1].legend([plt.Line2D([], [], marker="o", ls="", color="#f47230", ms=8), plt.Line2D([], [], marker="v", ls="", color="#257de0", ms=8)],
                 ["observed error", "no error: 95 % upper limit"], frameon=False, loc="upper right", fontsize=8)
    for z in ax:
        z.grid(color=GRID, lw=0.6)
        z.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(a.png, dpi=130)


def scene(a) -> None:
    from matplotlib.patches import Rectangle

    from tools.truth_sets import SETS
    plt = style()
    c = next(SETS[a.set](fc=a.fc, select=[a.case]))
    n0, n1, F, cols = int(a.t0 * c.rate), int(a.t1 * c.rate), 1024, 1400
    x = np.memmap(c.data, np.complex64, "r")
    step, S = (n1 - n0) / cols, []
    for k in range(cols):
        s = n0 + int(k * step)
        y = np.asarray(x[s: s + 8 * F]).reshape(8, F) * np.hanning(F)
        S.append((np.abs(np.fft.fftshift(np.fft.fft(y, axis=1), axes=1)) ** 2).mean(0))
    S = 10 * np.log10(np.array(S).T + 1e-12)
    lo = np.percentile(S, 20)
    f0, f1 = (c.fc - c.rate / 2) / 1e6, (c.fc + c.rate / 2) / 1e6
    fig, ax = plt.subplots(4, 1, figsize=(13, 10.5), sharex=True, gridspec_kw={"height_ratios": [2.3, 1, 1, 1]})
    ax[0].imshow(S, aspect="auto", origin="lower", extent=[a.t0, a.t1, f0, f1], cmap="gray_r", vmin=lo, vmax=lo + 45, interpolation="nearest")

    def draw(z, t0, t1, a0, a1, col, text, up=True):
        z.add_patch(Rectangle((t0, a0), t1 - t0, a1 - a0, fill=False, ec=col, lw=1.1))
        if text and t1 > a.t0 and t0 < a.t1:
            z.text(max(t0, a.t0), a1 + 1, text, fontsize=5.6, color=INK, va="bottom", clip_on=True)
    for e in c.emissions():
        if e["t1"] > a.t0 and e["t0"] < a.t1 and e["cls"] not in ("ZC", "METADATA"):
            draw(ax[0], e["t0"], e["t1"], e["f_lo"] / 1e6, e["f_hi"] / 1e6, "#257de0", e["cls"].replace("_Downlink", "").replace("802_11", "").replace("Broadband", "BB").replace("Narrowband", "NB"))
    bx = [r for r in rows(Path(a.out) / "boxes.csv") if r["case"] == c.name and r["boxes"] == a.boxes and float(r["fc_mhz"]) == a.fc / 1e6 and float(r["t1"]) > a.t0 and float(r["t0"]) < a.t1]
    for z, lv, t in ((ax[1], "candidate", "Best guess"), (ax[2], "verified", "Verified"), (ax[3], "confirmed", "Confirmed")):
        z.set_title(f"{t}: blue is right, orange is wrong by the truth")
        z.set_ylim(f0, f1)
        z.set_ylabel("MHz")
        for r in bx:
            if r["level"] == lv and r["cls"] not in ("ZC", "METADATA"):
                draw(z, float(r["t0"]), float(r["t1"]), float(r["f_lo"]) / 1e6, float(r["f_hi"]) / 1e6, "#257de0" if "right" in r["outcome"] else "#f47230", r["label"].replace("_5GHz", "5").replace("cellular_", "cell_"))
    ax[0].set_title(f"Composed scene, SNR {c.snr:+.0f} dB, presented at {a.fc / 1e6:g} MHz: spectrogram with the true emissions")
    ax[0].set_ylabel("MHz")
    ax[3].set_xlabel("s")
    ax[3].set_xlim(a.t0, a.t1)
    fig.tight_layout()
    fig.savefig(a.png, dpi=130)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("levels", "calibration", "scene"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", required=True)
    ap.add_argument("--direct")
    ap.add_argument("--direct-lte")
    ap.add_argument("--set", default="scene")
    ap.add_argument("--case", default="capture_snr_p24dB")
    ap.add_argument("--boxes", default="truth")
    ap.add_argument("--fc", type=float, default=5250e6)
    ap.add_argument("--t0", type=float, default=1.33)
    ap.add_argument("--t1", type=float, default=1.95)
    a = ap.parse_args(argv)
    {"levels": levels, "calibration": calibration, "scene": scene}[a.what](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
