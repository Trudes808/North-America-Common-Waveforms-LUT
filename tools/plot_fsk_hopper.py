#!/usr/bin/env python3
"""Figure of the unidentified 9.6 kBd FSK hopper in ISM 900: packet overlays on two looks, hop order and field timing
across every look, and the anatomy of one packet.

    python tools/survey_fsk_hopper.py <meta> --json <dir>/<stem>.json     # once per look (stem = meta file stem)
    python tools/plot_fsk_hopper.py --survey-dir <dir> --out docs/figures/ism900_fsk_hopper.jpg

The X410 look is read from <dir>/x410.json (the survey of its 902-928 MHz cut); its IQ is not drawn.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import signal as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nacw.core.capture import CaptureIQ  # noqa: E402
from tools import survey_fsk_hopper as sv  # noqa: E402

D = Path("/srv/shared/Datasets/ARGUS/OOD_captures")
META = {"n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1": D / "OTA",
        "n320_ism900_914-926MHz_narrow_c920M_r12p5M_g60_ch1": D / "OTA",
        "n320_ism_900_generic_899.64-930.36MHz_c915M_r30p72M_g60_ch1": D / "lut_sweep_2026-11-10",
        "n320_ism_900_generic_narrow_913.75-926.25MHz_c920M_r12p5M_g60_ch1": D / "lut_sweep_2026-11-10"}


def open_cap(stem):
    meta = META[stem] / stem / f"{stem}.sigmf-meta"
    m = json.loads(meta.read_text())
    g = m["global"]
    return CaptureIQ(meta.with_suffix(".sigmf-data"), g.get("core:datatype", "cf32_le"), float(g["core:sample_rate"]),
                     float(m["captures"][0]["core:frequency"]), max_samples=10 ** 10, backend="numpy")


ap = argparse.ArgumentParser()
ap.add_argument("--survey-dir", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
O = str(args.survey_dir) + "/"
LOOKS = [("n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1", "OTA 2026-11-03, N320, 900-930 MHz"),
         ("n320_ism900_914-926MHz_narrow_c920M_r12p5M_g60_ch1", "OTA 2026-11-03 (+25 s), N320, 914-926 MHz"),
         ("n320_ism_900_generic_899.64-930.36MHz_c915M_r30p72M_g60_ch1", "sweep 2026-11-10, N320, 900-930 MHz"),
         ("n320_ism_900_generic_narrow_913.75-926.25MHz_c920M_r12p5M_g60_ch1", "sweep 2026-11-10 (+24 s), N320, 914-926 MHz"),
         ("x410", "X410 2026-11-16, 902-928 MHz cut of the 654-1146 MHz look")]
C_OK, C_BAD, C_LORA, C_OTHER = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#0b0b0b", "#6b6b6b"

def spec(cap, f_lo, f_hi, nfft):
    n = int(cap.duration * cap.rate) // nfft
    w = np.hanning(nfft).astype(np.float32)
    f = cap.fc + (np.arange(nfft) - nfft // 2) * cap.rate / nfft
    sel = (f >= f_lo) & (f <= f_hi)
    S = np.empty((n, sel.sum()), np.float32)
    for r0 in range(0, n, 512):
        r1 = min(n, r0 + 512)
        x = cap.read(r0 * nfft, (r1 - r0) * nfft).reshape(r1 - r0, nfft)
        S[r0:r1] = (np.abs(np.fft.fftshift(np.fft.fft(x * w, axis=1), axes=1)) ** 2)[:, sel]
    S = 10 * np.log10(S / np.median(S, axis=0, keepdims=True) + 1e-12)
    return S, f[sel], nfft / cap.rate

def overlay(ax, P, lora=None):
    for p in P:
        f0 = (p["fc"] - 45e3) / 1e6
        ax.add_patch(Rectangle((p["t"] - 0.0011, f0), 0.0125, 0.09, fill=False, lw=1.0,
                               ec=C_OK if p["ok"] else C_BAD, ls="-" if p["ok"] else "--"))
        ax.add_patch(Rectangle((p["t"] - 0.0011, f0), 0.0125, 0.09, fill=False, lw=0.0))
    if lora:
        for t0, t1 in lora:
            ax.add_patch(Rectangle((t0, 910.5375 - 0.035), t1 - t0, 0.07, fill=False, lw=1.2, ec=C_LORA, ls=":"))

fig = plt.figure(figsize=(16, 19))
gs = fig.add_gridspec(4, 2, height_ratios=[1.25, 1.25, 0.9, 0.9], hspace=0.42, wspace=0.12)
data = {nm: json.load(open(O + nm + ".json")) for nm, _ in LOOKS}

# (a) OTA wide, (b) OTA narrow
for i, (nm, title, flo, fhi, nfft) in enumerate([(LOOKS[0][0], LOOKS[0][1], 902e6, 928e6, 2048),
                                                   (LOOKS[1][0], LOOKS[1][1], 913.75e6, 926.25e6, 1024)]):
    ax = fig.add_subplot(gs[i, :])
    cap = open_cap(nm)
    S, f, dt = spec(cap, flo, fhi, nfft)
    ax.imshow(S.T, origin="lower", aspect="auto", cmap="Greys", vmin=4, vmax=24,
              extent=[0, S.shape[0] * dt, f[0] / 1e6, f[-1] / 1e6], interpolation="nearest")
    P = data[nm]["packets"]
    overlay(ax, P, lora=[(0.0, 0.142)] if i == 0 else None)
    s = data[nm]["summary"]
    ax.set_title(f"{title}: {s['packets']} hopper packets found on the 53-channel grid, check holds on {s['check_ok']}",
                 loc="left", fontsize=11, color=INK)
    ax.set_ylabel("MHz", color=MUTED); ax.set_xlabel("s", color=MUTED)
    for k in (15, 67):
        if flo < sv.GRID_F0 + k * sv.GRID_STEP < fhi:
            ax.axhline((sv.GRID_F0 + k * sv.GRID_STEP) / 1e6, color=MUTED, lw=0.4, ls=":")
    ax.set_ylim(flo / 1e6, fhi / 1e6)
    ax.tick_params(colors=MUTED)
    if i == 0:
        ax.text(0.15, 910.75, "LoRa (confirmed, wave 3A)", fontsize=8, color=INK)
        ax.text(0.002, (sv.GRID_F0 + 67 * sv.GRID_STEP) / 1e6 + 0.15, "hop set k = 15..67 (905.58-924.40 MHz)", fontsize=8, color=MUTED)
    leg = [Line2D([], [], color=C_OK, lw=1.5, label="hopper packet: sync found, CRC-16 holds"),
           Line2D([], [], color=C_BAD, lw=1.5, ls="--", label="hopper packet: sync found, CRC-16 fails (bit errors)")]
    if i == 0:
        leg.append(Line2D([], [], color=C_LORA, lw=1.5, ls=":", label="LoRa packet"))
    ax.legend(handles=leg, loc="lower right", fontsize=8, framealpha=0.9)

# (c) hop order: channel against position in the 53-hop cycle, every look
def slots(P):
    return [int(round((q["t"] - P[0]["t"]) / sv.SLOT_S)) for q in P]
ref = {}
order = [1, 0, 2, 3, 4]
aligned = {}
for i in order:
    nm = LOOKS[i][0]
    P = [q for q in data[nm]["packets"] if q["ok"]]
    if not P: continue
    sl = slots(P)
    off = 0 if not ref else max(range(53), key=lambda o: sum(ref.get((s + o) % 53) == q["k"] for s, q in zip(sl, P)))
    pos = [(s + off) % 53 for s in sl]
    known = [(ps, q["k"]) for ps, q in zip(pos, P) if ps in ref]
    conflicts = sum(ref[ps] != k for ps, k in known)
    aligned[nm] = (pos, P, len(known), conflicts)
    for ps, q in zip(pos, P):
        ref.setdefault(ps, q["k"])
ax = fig.add_subplot(gs[2, 0])
marks = ["o", "s", "^", "D", "v"]
tot_known = tot_conf = 0
for (nm, title), mk in zip(LOOKS, marks):
    if nm not in aligned: continue
    pos, P, nk, nc = aligned[nm]
    tot_known += nk; tot_conf += nc
    ax.scatter(pos, [(sv.GRID_F0 + q["k"] * sv.GRID_STEP) / 1e6 for q in P], marker=mk, s=40, facecolors="none",
               edgecolors=INK, lw=0.9, label=f"{title.split(',')[0]} {title.split(',')[1].strip()}: {len(P)} packets, {nc} conflicts")
ax.set_xlabel("position in the 53-hop cycle (one hop per 31.25 ms slot; cycle 1.656 s)", color=MUTED)
ax.set_ylabel("MHz", color=MUTED); ax.tick_params(colors=MUTED)
ax.set_title(f"Hop order: one permutation of the 53 channels ({len(ref)} positions seen; {tot_conf} conflicts in {tot_known} repeats)",
             loc="left", fontsize=9, color=INK)
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2, framealpha=0.9)
ax.grid(color="#e7e7e7", lw=0.5)
print("hop positions seen", len(ref), "repeats", tot_known, "conflicts", tot_conf, "channels", sorted(set(ref.values())))

# (d) field against time: one down-count per slot
ax = fig.add_subplot(gs[2, 1])
for (nm, title), mk in zip(LOOKS, marks):
    P = [p for p in data[nm]["packets"] if p["ok"]]
    if not P: continue
    s = data[nm]["summary"]
    ax.scatter([p["t"] - P[0]["t"] for p in P], [p["field"] - P[0]["field"] for p in P], marker=mk, s=30,
               facecolors="none", edgecolors=INK, lw=0.9, label=f"{title.split(',')[0]}: {s['field_per_s']:.2f} / s")
ax.set_xlabel("s after the look's first checked packet", color=MUTED)
ax.set_ylabel("16-bit field, change", color=MUTED); ax.tick_params(colors=MUTED)
ax.set_title("16-bit field: counts down one per slot (32.00 per s)", loc="left", fontsize=9, color=INK)
ax.legend(fontsize=7, framealpha=0.9); ax.grid(color="#e7e7e7", lw=0.5)

# (e) anatomy of one packet (strongest check-ok packet of the sweep wide look)
nm = LOOKS[2][0]
P = sorted([p for p in data[nm]["packets"] if p["ok"]], key=lambda p: -p["q"])
p = P[1]
cap = open_cap(nm)
y, fs, ts = cap.extract(p["fc"], 200e3, 2.0, p["t"] - 0.002, p["t"] + 0.0125)
y = np.asarray(y)
yf = np.convolve(y, sps.firwin(63, 60e3, fs=fs), "same")
d = np.angle(yf[1:] * np.conj(yf[:-1])) * fs / (2 * np.pi)
t = (np.arange(len(d)) / fs + ts - p["t"]) * 1e3
ax = fig.add_subplot(gs[3, :])
ax.plot(t, d / 1e3, color=INK, lw=0.6)
Tb = 1e3 / sv.RATE
spans = [(-0.95, 0 - 0.5 * Tb, "carrier 0.95 ms"), (-0.5 * Tb, 31.5 * Tb, "preamble 1010..., 32 bits"),
         (31.5 * Tb, 62.5 * Tb, "sync, 31 bits"), (62.5 * Tb, 78.5 * Tb, "16-bit field (slot count)"),
         (78.5 * Tb, 94.5 * Tb, "CRC-16 over the field"), (94.5 * Tb, 104 * Tb, "zeros (stuffed)")]
for i, (a, b, lab) in enumerate(spans):
    ax.axvspan(a, b, color="#e7e7e7" if i % 2 else "#f6f6f6", zorder=0)
    ax.text(0.5 * (a + b), 52, lab, ha="center", fontsize=8, color=INK)
ax.set_ylim(-60, 60); ax.set_xlim(-1.75, 11.5)
ax.set_xlabel("ms from the first preamble bit (bits as sent; a complement bit follows any 8 identical bits)", color=MUTED)
ax.set_ylabel("kHz (discriminator)", color=MUTED); ax.tick_params(colors=MUTED)
ax.set_title(f"One packet: 2-FSK, 9595.9 Bd, +-20 kHz, abrupt transitions (no Gaussian shaping); channel k = {p['k']}",
             loc="left", fontsize=10, color=INK)
fig.suptitle("ISM 900: the 9.6 kBd FSK hopper in every look (unidentified protocol, measured signature; not a pipeline label)",
             x=0.01, y=0.905, ha="left", fontsize=13, color=INK)
fig.savefig(args.out, dpi=80, bbox_inches="tight", pil_kwargs={"quality": 85})
print("saved", args.out)
