"""Figure of wave 3H: two stretches of stored 2.4 GHz recordings with the labels stacked under them by stage, before (`main`) and after. No identity is read or drawn.

    python -m tools.plot_wave3h --before <runs> --after <runs> --data <folder of the recordings> --out docs/figures/wave3h_ism2g4.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .plot_wave3g import LANES, spectrogram  # noqa: E402

# (look, folder of the recording, title, seconds, MHz shown, MHz whose labels are stacked)
VIEWS = [("OTA/n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0", "OTA", "2026-11-03, 100 MSps: a link at 2417 MHz, a report every 8 ms and its acknowledgement", (0.296, 0.386), (2413.5, 2420.5), (2416.2, 2417.9)),
         ("sweep/n320_wifi_2g4_2387-2487MHz_c2437M_r100M_g50_ch0", "lut_sweep_2026-11-10", "2026-11-10, 100 MSps: extended advertising at 2406 MHz", (0.762, 0.776), (2402.5, 2409.5), (2405.2, 2406.9))]
COLOUR = {"esb": "#d9480f", "ext": "#2b8a3e", "le": "#74b816", "br": "#3b7dd8", "wifi": "#8a5cd6", "other": "#8a8f98"}
NAMES = {"esb": "Enhanced ShockBurst", "ext": "Bluetooth LE, extended advertising", "le": "Bluetooth LE", "br": "Bluetooth BR/EDR", "wifi": "Wi-Fi", "other": "other"}


def kind(label: str) -> str | None:
    return next((k for t, k in (("ESB", "esb"), ("ext adv", "ext"), ("Bluetooth_LE", "le"), ("Bluetooth_BR", "br"), ("WiFi", "wifi")) if t in label), None if label in ("", "signal") else "other")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("before", "after", "data", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(18, 9.5), gridspec_kw={"height_ratios": [2.4, 1.6], "hspace": 0.06, "wspace": 0.34, "top": 0.89, "bottom": 0.12, "left": 0.12, "right": 0.985})
    for j, (look, folder, title, t, f, band) in enumerate(VIEWS):
        name = look.split("/")[1]
        top, low = axes[0, j], axes[1, j]
        top.imshow(spectrogram(a.data / folder / name / name, t, f).T, aspect="auto", origin="lower", extent=[*t, *f], vmin=0, vmax=26, cmap="magma", interpolation="nearest")
        top.set(title=title, ylabel="MHz", xticklabels=[])
        for y in band:
            top.axhline(y, color="white", lw=0.6, ls=":")
        ticks, texts = [], []
        for g, (which, runs) in enumerate((("before", a.before), ("after", a.after))):
            for k, lane in enumerate(LANES):
                y = -(g * 3.6 + k)
                ticks.append(y)
                texts.append(f"{which}, {lane}")
                low.axhspan(y - 0.42, y + 0.42, color="#f1f3f5", lw=0)
                for r in csv.DictReader(open(runs / look / "lut_boxes.csv")):
                    c, mid = kind(r["label"]), 0.5e-6 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"]))
                    if c and {"candidate": 0, "verified": 1, "confirmed": 2}.get(r["level"]) == k and band[0] <= mid <= band[1]:
                        x0, x1 = max(float(r["t0_s"]), t[0]), min(float(r["t1_s"]), t[1])
                        if x1 > x0:
                            low.add_patch(plt.Rectangle((x0, y - 0.32), x1 - x0, 0.64, color=COLOUR[c], lw=0))
        low.set(xlim=t, ylim=(min(ticks) - 0.6, 0.6), yticks=ticks, xlabel="seconds")
        low.set_yticklabels(texts, fontsize=9)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOUR[k]) for k in NAMES], labels=list(NAMES.values()), loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Wave 3H: detector boxes between the dotted lines, by stage, before and after", x=0.12, ha="left", fontsize=14)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=85, pil_kwargs={"quality": 88})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
