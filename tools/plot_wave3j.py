"""Figures of wave 3J: a stretch of a DroneDetect V2 recording with the labels stacked under it by stage, before (`main`) and after. Waveform names and levels only; nothing decoded is read or drawn.

    python -m tools.plot_wave3j --look <folder with <name>.sigmf-data> --before <run> --after <run> --t 0.50 0.56 --title "..." --out docs/figures/wave3j_<aircraft>.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FS, FC = 60e6, 2437.5
LANES = (("candidate", "stage 1: best guess"), ("verified", "stage 2: verified"), ("confirmed", "stage 3: confirmed"))
COLOUR = {"uplink": "#e8590c", "downlink": "#1971c2", "DroneID": "#2f9e44", "drone Wi-Fi": "#9c36b5", "Wi-Fi": "#868e96", "Bluetooth": "#0c8599", "drone, family only": "#fab005", "other": "#495057"}


def kind(label: str) -> str | None:
    if label in ("", "signal"):
        return None
    for key, k in (("DroneID", "DroneID"), ("uplink", "uplink"), ("downlink", "downlink"), ("DJI_5MHz", "drone Wi-Fi"), ("Drone_control", "drone, family only"), ("WiFi", "Wi-Fi"), ("Bluetooth", "Bluetooth")):
        if key in label:
            return k
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("look", "before", "after", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--t", nargs=2, type=float, required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    x = np.memmap(next(a.look.glob("*.sigmf-data")), dtype=np.complex64, mode="r")
    n = 1024
    at = np.linspace(a.t[0] * FS, a.t[1] * FS - 4 * n, 1500).astype(int)
    w = np.hanning(n)
    P = np.array([np.mean([np.abs(np.fft.fftshift(np.fft.fft(x[s + q * n: s + (q + 1) * n] * w))) ** 2 for q in range(3)], axis=0) for s in at])
    D = 10 * np.log10(P / np.median(P) + 1e-9)
    f = (FC - 30, FC + 30)
    fig, (top, low) = plt.subplots(2, 1, figsize=(16, 9.5), gridspec_kw={"height_ratios": [2.2, 1.5], "hspace": 0.05, "top": 0.92, "bottom": 0.12, "left": 0.15, "right": 0.98})
    top.imshow(D.T, aspect="auto", origin="lower", extent=[*a.t, *f], vmin=-2, vmax=30, cmap="magma", interpolation="nearest")
    top.set(ylabel="MHz", xticklabels=[])
    ticks, texts, seen = [], [], set()
    for g, (which, run) in enumerate((("before", a.before), ("after", a.after))):
        rows = [r for r in csv.DictReader(open(run / "lut_boxes.csv")) if float(r["t1_s"]) > a.t[0] and float(r["t0_s"]) < a.t[1]]
        for k, (level, lane) in enumerate(LANES):
            y = -(g * 3.6 + k)
            ticks.append(y)
            texts.append(f"{which}, {lane}")
            low.axhspan(y - 0.42, y + 0.42, color="#f1f3f5", lw=0)
            here = [r for r in rows if r["level"] == level and kind(r["label"])]
            names = sorted({kind(r["label"]) for r in here}, key=list(COLOUR).index)
            for r in here:                                         # one strip for each kind, so that emissions at the same time do not hide each other
                c = kind(r["label"])
                seen.add(c)
                h = 0.8 / len(names)
                x0, x1 = max(float(r["t0_s"]), a.t[0]), min(float(r["t1_s"]), a.t[1])
                low.add_patch(plt.Rectangle((x0, y + 0.4 - h * (names.index(c) + 1)), max(x1 - x0, 1e-5), 0.92 * h, color=COLOUR[c], lw=0))
    low.set(xlim=a.t, ylim=(min(ticks) - 0.6, 0.6), yticks=ticks, xlabel="seconds")
    low.set_yticklabels(texts, fontsize=10)
    names = [k for k in COLOUR if k in seen]
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOUR[k]) for k in names], labels=names, loc="lower center", ncol=8, frameon=False)
    fig.suptitle(a.title, x=0.15, ha="left", fontsize=14)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=85, pil_kwargs={"quality": 88})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
