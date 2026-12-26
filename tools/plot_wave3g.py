"""Figure of wave 3G: a stretch of two stored 900 MHz recordings with the labels stacked under it by stage, before (`main`) and after. No identity is read or drawn.

    python -m tools.plot_wave3g --before <runs> --after <runs> --data <folder of the recordings> --out docs/figures/wave3g_gridstream.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# (look, folder of the recording, seconds, MHz, the frame found: seconds, MHz)
VIEWS = [("OTA/n320_ism900_914-926MHz_narrow_c920M_r12p5M_g60_ch1", "OTA", (0.59, 0.80), (914.8, 916.6), (0.7337, 0.7750, 915.5)),
         ("sweep/n320_ism_900_generic_899.64-930.36MHz_c915M_r30p72M_g60_ch1", "lut_sweep_2026-11-10", (0.70, 0.84), (923.0, 924.6), (0.7665, 0.8070, 923.8))]
LANES = ("stage 1: best guess", "stage 2: verified", "stage 3: confirmed")
COLOUR = {"line": "#8a8f98", "beacon": "#3b7dd8", "gridstream": "#d9480f", "device": "#c9a227"}


def kind(label: str) -> str | None:
    if "comb" in label or "clock" in label:
        return "line"
    if "FHSS" in label:
        return "beacon"
    return "gridstream" if "Gridstream" in label else "device" if label not in ("", "signal") else None


def spectrogram(stem: Path, t: tuple, f: tuple) -> np.ndarray:
    m = json.loads(Path(str(stem) + ".sigmf-meta").read_text())
    fs, fc = m["global"]["core:sample_rate"], m["captures"][0]["core:frequency"]
    x = np.memmap(str(stem) + ".sigmf-data", dtype=np.int16 if "i16" in m["global"]["core:datatype"] else np.float32, mode="r").reshape(-1, 2)
    n = int(2 ** round(np.log2(fs / 5e3)))
    at = np.linspace(t[0] * fs, t[1] * fs - n, 900).astype(int)
    fr = (fc + (np.arange(n) - n / 2) * fs / n) / 1e6
    keep = (fr >= f[0]) & (fr <= f[1])
    w = np.hanning(n)
    P = np.array([np.abs(np.fft.fftshift(np.fft.fft((x[a: a + n, 0].astype(np.float32) + 1j * x[a: a + n, 1]) * w)))[keep] ** 2 for a in at])
    return 10 * np.log10(P / np.median(P) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("before", "after", "data", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(17, 9.5), gridspec_kw={"height_ratios": [2.6, 1.5], "hspace": 0.06, "wspace": 0.3, "top": 0.88, "bottom": 0.12, "left": 0.12, "right": 0.985})
    for j, (look, folder, t, f, frame) in enumerate(VIEWS):
        name = look.split("/")[1]
        top, low = axes[0, j], axes[1, j]
        top.imshow(spectrogram(a.data / folder / name / name, t, f).T, aspect="auto", origin="lower", extent=[*t, *f], vmin=2, vmax=24, cmap="magma")
        top.add_patch(plt.Rectangle((frame[0], frame[2] - 0.03), frame[1] - frame[0], 0.06, fill=False, ec=COLOUR["gridstream"], lw=2))
        top.annotate("Gridstream frame", (frame[0], frame[2] + 0.035), color="white", fontsize=11, va="bottom")
        top.set(title=("2026-11-03, 12.5 MSps" if j == 0 else "2026-11-10, 30.72 MSps") + f", {f[0]:g} to {f[1]:g} MHz", ylabel="MHz", xticklabels=[])
        ticks, texts = [], []
        for g, (which, runs) in enumerate((("before", a.before), ("after", a.after))):
            for k, lane in enumerate(LANES):
                y = -(g * 3.6 + k)
                ticks.append(y)
                texts.append(f"{which}, {lane}")
                low.axhspan(y - 0.42, y + 0.42, color="#f1f3f5", lw=0)
                for r in csv.DictReader(open(runs / look / "lut_boxes.csv")):
                    c = kind(r["label"])
                    if c and {"candidate": 0, "verified": 1, "confirmed": 2}.get(r["level"]) == k and float(r["f_hi_hz"]) > f[0] * 1e6 and float(r["f_lo_hz"]) < f[1] * 1e6:
                        x0, x1 = max(float(r["t0_s"]), t[0]), min(float(r["t1_s"]), t[1])
                        if x1 > x0:
                            low.add_patch(plt.Rectangle((x0, y - 0.32), x1 - x0, 0.64, color=COLOUR[c], lw=0, alpha=0.45 if c == "line" else 1.0))
                p = runs / look / "lut_emitters.csv"
                for r in csv.DictReader(open(p)) if p.exists() else ():
                    if "Gridstream" in r["estimate"] and abs(float(r["fc_hz"]) / 1e6 - frame[2]) < 0.05 and {"verified": 1, "confirmed": 2}[r["level"]] == k:
                        low.add_patch(plt.Rectangle((frame[0], y - 0.32), frame[1] - frame[0], 0.64, color=COLOUR["gridstream"], lw=0))
        low.set(xlim=t, ylim=(min(ticks) - 0.6, 0.6), yticks=ticks, xlabel="seconds")
        low.set_yticklabels(texts, fontsize=9)
    names = {"gridstream": "Gridstream (channel search)", "beacon": "FHSS beacon A", "line": "clock or comb line", "device": "ISM 900 device"}
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOUR[k]) for k in names], labels=list(names.values()), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Wave 3G: two Gridstream frames verified; no detector box was drawn on the first", x=0.12, ha="left", fontsize=14)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=85, pil_kwargs={"quality": 88})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
