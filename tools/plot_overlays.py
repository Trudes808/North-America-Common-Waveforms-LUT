"""Draw each capture as a waterfall with the detector's boxes and the look-up's "~labels" on top.

    python -m tools.plot_overlays <dir>_preprocessed                       # preprocess_dataset.py output
    python -m tools.plot_overlays <capture>.sigmf-meta [...]               # any annotated SigMF (soft_label.py output)
    python -m tools.plot_overlays <capture folder | folder of captures> --masks M12S
    python -m tools.plot_overlays <root> --masks M12S --select fm_broadcast_88 hdtv_uhf_499 ism2g4_2387 \
            --montage bands.png --ncols 3

One PNG per capture (`<out>/<capture>__<source>.png`) and, with --montage, one figure that tiles the selected
captures so the bands can be compared side by side. In every panel frequency runs across the page and the
detector's frames are stacked down it (only the frames the detector ran: the mask arrays of
run_ota_detections.py sample 12 frames of a capture, preprocess_dataset.py covers them all). The waterfall is a
single-hue ramp (darker = stronger), every detected region is a thin box, and the estimated label is written
once per tracked emission. Unlabelled detections keep a gray box and no text: they are "signal".

The labels come from the band-only look-up (nacw.pipeline.lookup, formerly common_waveforms_look_up.py), run here on
the same regions (so the figure always reflects the current band plan), or with --written-labels from the `core:label` already stored in the annotations.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from nacw.core.capture import _DTYPES, read_iq
from nacw.core.library import load_manifest
from nacw.core.sigmf_io import ESTIMATE_PREFIX, regions_from_masks, regions_from_preprocessed, regions_from_sigmf
from nacw.core.tracks import Track, build_tracks
from nacw.pipeline.lookup import run_capture

# ------------------------------------------------------------------------------------------------ palette
# Light chart surface and ink; the waterfall is the one-hue blue ramp (near-surface -> dark = weak -> strong), and
# the boxes of labelled emissions take the remaining categorical slots in fixed order (blue is reserved for the
# waterfall), assigned per panel by label frequency: every panel carries its own legend. Palette and ordering follow
# the dataviz reference instance; identity is also carried by the text label, never by colour alone.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
SIGNAL_BOX = "#898781"                   # unlabelled detections ("signal")
OTHER_BOX = "#0b0b0b"                    # labelled emissions beyond the seven coloured slots
LABEL_SLOTS = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
RAMP = ["#fcfcfb", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
        "#1c5cab", "#184f95", "#104281", "#0d366b"]

_SUFFIX = re.compile(r"_c\d+p?\d*M_r\d+p?\d*M_g\d+_ch\d+$")


# ------------------------------------------------------------------------------------------------ inputs
def _meta_for(stem: str, cap: dict) -> dict:
    d = cap.get("dir")
    if not d:
        return {}
    for cand in (Path(d) / f"{stem}.sigmf-meta", Path(d) / f"{stem}.source.sigmf-meta"):
        if cand.exists():
            try:
                return json.loads(cand.read_text())
            except json.JSONDecodeError:
                return {}
    return {}


def _frames_all(cap: dict) -> list[int]:
    FS = cap["geometry"]["frame_samples"]
    n = cap["n_frames"]
    if cap.get("data_path"):
        bps = _DTYPES.get(cap["dtype"], _DTYPES["cf32_le"])[2]
        n_data = int(np.ceil(cap["data_path"].stat().st_size / bps / FS))
        n = min(max(n, 1), n_data) if n_data else n
    return list(range(n))


def collect_inputs(paths: list[str], masks: str | None, cols: int | None) -> list[tuple[str, dict]]:
    """-> [(stem, cap)] with cap["frames"] (frames the detector ran) and cap["source"] (text for the panel)."""
    out: list[tuple[str, dict]] = []

    def add_masks(d: Path):
        caps = regions_from_masks(d, masks)
        z = np.load(d / "masks" / f"{masks}.npz")
        for stem, cap in caps.items():
            cap["frames"] = [int(i) for i in z["frame_index"]]
            cap["source"] = f"masks {masks}"
            out.append((stem, cap))

    for p in paths:
        p = Path(p).expanduser()
        preprocessed = p.is_dir() and (p / "preprocess_summary.json").exists()       # read as such even with --masks
        if masks and not preprocessed:
            if (p / "masks" / f"{masks}.npz").exists():
                add_masks(p)
            elif p.is_dir():
                subs = sorted(q for q in p.iterdir() if q.is_dir() and (q / "masks" / f"{masks}.npz").exists())
                if not subs:
                    print(f"   skip {p}: no masks/{masks}.npz here or in a sub-folder", file=sys.stderr)
                for q in subs:
                    add_masks(q)
            else:
                print(f"   skip {p}: not a folder", file=sys.stderr)
        elif p.is_file() and p.name.endswith(".sigmf-meta"):
            for stem, cap in regions_from_sigmf(p, cols).items():
                cap["frames"] = _frames_all(cap)
                cap["source"] = "annotations"
                out.append((stem, cap))
        elif p.is_dir():
            if (p / "preprocess_summary.json").exists() or any((q / "snippets").is_dir() for q in p.iterdir() if q.is_dir()):
                det = ""
                try:
                    det = json.loads((p / "preprocess_summary.json").read_text()).get("detector", "")
                except (OSError, json.JSONDecodeError):
                    pass
                for stem, cap in regions_from_preprocessed(p, cols).items():
                    cap["frames"] = _frames_all(cap)
                    cap["source"] = f"preprocess {det}".strip()
                    out.append((stem, cap))
            else:
                metas = sorted(q for q in p.glob("*.sigmf-meta") if not q.name.endswith(".source.sigmf-meta"))
                if not metas:
                    print(f"   skip {p}: no *.sigmf-meta", file=sys.stderr)
                for mp in metas:
                    for stem, cap in regions_from_sigmf(mp, cols).items():
                        cap["frames"] = _frames_all(cap)
                        cap["source"] = "annotations"
                        out.append((stem, cap))
        else:
            print(f"   skip {p}: not found", file=sys.stderr)
    return out


# ------------------------------------------------------------------------------------------------ labels
def label_tracks(stem: str, cap: dict, manifest: dict, use_iq: bool, margin: float, written: bool) -> list[tuple[Track, str, float]]:
    """-> [(track, label or 'signal', confidence)]"""
    if written:
        tracks = build_tracks(cap["regions"], cap["n_frames"])
        res = []
        for t in tracks:
            c = Counter(r.det_label for r in t.regions if r.det_label.startswith(ESTIMATE_PREFIX))
            res.append((t, c.most_common(1)[0][0] if c else "signal", float("nan")))
        return res
    _, rows = run_capture(stem, cap, manifest, use_iq, margin)
    return [(r["_track"], r["estimate"], float(r["confidence"]) if r["confidence"] != "" else float("nan")) for r in rows]


# ------------------------------------------------------------------------------------------------ waterfall
def span_bins(cap: dict, span: tuple[float, float] | None, cols_out: int) -> tuple[int, int, int]:
    """(FFT length, first bin, end bin) of the waterfall: the detector rows' FFT over the whole band, or for a window
    `span` (absolute Hz) an FFT long enough to give it about cols_out bins (at least 16 rows per frame)."""
    FS = int(cap["geometry"]["frame_samples"])
    nfft = FS // int(cap["geometry"].get("rows", 512))
    if span is None:
        return nfft, 0, nfft
    rate, fc = cap["rate"], cap["fc"]
    frac = max((span[1] - span[0]) / rate, 1e-9)
    while nfft * frac < cols_out and nfft * 2 <= FS // 16:
        nfft *= 2
    b0 = int(np.clip(np.floor((span[0] - (fc - rate / 2)) / rate * nfft), 0, nfft - 1))
    b1 = int(np.clip(np.ceil((span[1] - (fc - rate / 2)) / rate * nfft), b0 + 1, nfft))
    return nfft, b0, b1


def waterfall_strips(cap: dict, frames: list[int], strip_rows: int, cols_out: int,
                     span: tuple[float, float] | None = None) -> tuple[list[np.ndarray], int]:
    """One (strip_rows, cols) dB array per frame: Hann FFT of every detector row, rows averaged, bins max-pooled.
    span (absolute Hz): only that window of the band, with a longer FFT (fewer, longer rows) when the detector rows'
    bins would give it fewer than cols_out columns."""
    FS = int(cap["geometry"]["frame_samples"])
    nfft, b0, b1 = span_bins(cap, span, cols_out)
    rows = FS // nfft
    width = b1 - b0
    q = max(1, width // cols_out)
    cols = width // q
    p = max(1, rows // strip_rows)
    win = np.hanning(nfft).astype(np.float32)
    strips = []
    for f in frames:
        x = read_iq(cap["data_path"], cap["dtype"], f * FS, FS)
        n = min(len(x) // nfft, rows)
        P = np.full((rows, width), np.nan, dtype=np.float32)
        if n:
            X = np.fft.fft(x[: n * nfft].reshape(n, nfft) * win, axis=1)
            P[:n] = np.fft.fftshift((X.real ** 2 + X.imag ** 2).astype(np.float32), axes=1)[:, b0:b1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            P = np.nanmean(P[: (rows // p) * p].reshape(rows // p, p, width), axis=1)          # time: mean
            if q > 1:
                P = np.nanmax(P[:, : cols * q].reshape(P.shape[0], cols, q), axis=2)          # frequency: max
        if P.shape[0] != strip_rows:                     # a long FFT left fewer rows than a strip has: repeat them
            P = P[(np.arange(strip_rows) * P.shape[0]) // strip_rows]
        strips.append(10 * np.log10(P + 1e-12))
    return strips, cols


def _pick_frames(frames: list[int], max_frames: int) -> list[int]:
    if len(frames) <= max_frames:
        return list(frames)
    idx = np.unique(np.round(np.linspace(0, len(frames) - 1, max_frames)).astype(int))
    return [frames[i] for i in idx]


def _strip_rows_for(n_strips: int, target_rows: int = 768) -> int:
    for sr in (512, 256, 128, 64, 32, 16):
        if sr * n_strips <= target_rows:
            return sr
    return 16


# ------------------------------------------------------------------------------------------------ drawing
def band_title(stem: str, cap: dict) -> str:
    g = _meta_for(stem, cap).get("global", {})
    return str(g.get("argus:band_label") or _SUFFIX.sub("", stem))


def colours_for(labelled: list[tuple[Track, str, float]]) -> dict:
    """Label -> box colour for one panel: the seven slots in fixed order, most frequent label first; the rest black."""
    counts = Counter(lab for _, lab, _ in labelled if lab != "signal")
    order = sorted(counts, key=lambda k: (-counts[k], k))
    return {lab: LABEL_SLOTS[i] for i, lab in enumerate(order[: len(LABEL_SLOTS)])}


FONTS_SMALL = (6, 6.5, 5.5, 6)          # tick, axis label, track text, legend: montage panels
FONTS_LARGE = (7, 7.5, 6.5, 7)          # single-capture figures


def draw_waterfall(ax, cap: dict, frames: list[int], cols_out: int, span: tuple[float, float] | None = None) -> dict:
    """Draw the stacked one-hue waterfall of `frames` into `ax` (only the window `span`, absolute Hz, when given);
    -> the geometry the boxes are placed with (y_top: frame -> first image row, strip_rows, frame_s, n_rows,
    f_lo_m / f_hi_m in MHz, im)."""
    from matplotlib.colors import LinearSegmentedColormap

    frame_s = cap["geometry"]["frame_s"]
    strip_rows = _strip_rows_for(len(frames))
    strips, cols = waterfall_strips(cap, frames, strip_rows, cols_out, span)
    # stack with a two-row surface gap wherever consecutive strips are not consecutive frames
    blocks, y_top, y = [], {}, 0
    for k, (f, s) in enumerate(zip(frames, strips)):
        if k and f != frames[k - 1] + 1:
            blocks.append(np.full((2, cols), np.nan, dtype=np.float32))
            y += 2
        y_top[f] = y
        blocks.append(s)
        y += strip_rows
    img = np.vstack(blocks)
    finite = img[np.isfinite(img)]
    vmin, vmax = (np.percentile(finite, 2.0), np.percentile(finite, 99.8)) if finite.size else (0, 1)
    cmap = LinearSegmentedColormap.from_list("argus_blue", RAMP)
    cmap.set_bad(SURFACE)
    rate, fc = cap["rate"], cap["fc"]
    f_lo_m, f_hi_m = (fc - rate / 2) / 1e6, (fc + rate / 2) / 1e6
    if span is not None:                                   # the columns cover whole FFT bins: the edges of those bins
        nf, b0, b1 = span_bins(cap, span, cols_out)
        q = max(1, (b1 - b0) // cols_out)
        f_lo_m = (fc - rate / 2 + b0 * rate / nf) / 1e6
        f_hi_m = (fc - rate / 2 + (b0 + cols * q) * rate / nf) / 1e6
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="antialiased",
                   extent=[f_lo_m, f_hi_m, img.shape[0], 0], origin="upper")
    ax.set_facecolor(SURFACE)
    if span is not None:
        f_lo_m, f_hi_m = span[0] / 1e6, span[1] / 1e6
    return {"y_top": y_top, "strip_rows": strip_rows, "frame_s": frame_s, "n_rows": img.shape[0], "f_lo_m": f_lo_m, "f_hi_m": f_hi_m,
            "im": im, "frames": frames}


def region_rect(r, wf: dict, f_lo: float | None = None, f_hi: float | None = None) -> tuple[float, float, float, float] | None:
    """(x MHz, y0 row, width MHz, height rows) of a detector region on the waterfall, or None when its frame is not
    shown. f_lo / f_hi (Hz) replace the region's frequency extent (a sub-channel drawn over its parent's time)."""
    frame_s, strip_rows = wf["frame_s"], wf["strip_rows"]
    f = int(np.floor(r.t0 / frame_s + 1e-9))
    if f not in wf["y_top"]:
        return None
    y0 = wf["y_top"][f] + (r.t0 - f * frame_s) / frame_s * strip_rows
    h = max(r.dur / frame_s * strip_rows, 0.6)
    lo = r.f_lo if f_lo is None else f_lo
    hi = r.f_hi if f_hi is None else f_hi
    return lo / 1e6, y0, (hi - lo) / 1e6, h


def draw_box(ax, rect, colour: str, lw: float, alpha: float = 0.95, ls="-", zorder: float = 3):
    import matplotlib.patches as mpatches
    x, y0, w, h = rect
    ax.add_patch(mpatches.Rectangle((x, y0), w, h, fill=False, edgecolor=colour, linewidth=lw, alpha=alpha, linestyle=ls, zorder=zorder))


def write_track_texts(ax, anchors: list, texts_per_label: int, fontsize: float, chip=None, min_dx: float = 0.0):
    """Text on at most `texts_per_label` tracks of each label (the most visible ones); the colour and the legend
    identify the rest. Neighbours alternate between the bottom and the top of the track. anchors: (x MHz, y top,
    y bottom, label text, regions shown, key); chip(key) -> (face, edge) of the text's box (default: surface, none).
    min_dx (MHz, 0 = off): a text closer than this to the previous text on the same side is left out (no overlap)."""
    keep = []
    for lab in {a[3] for a in anchors}:
        keep += sorted((a for a in anchors if a[3] == lab), key=lambda a: -a[4])[: max(0, texts_per_label)]
    keep = sorted(keep, key=lambda a: a[:5])
    if min_dx > 0:                       # alternate sides; drop a text that would overlap the last one on its side
        placed, last = [], [-np.inf, -np.inf]
        for a in keep:
            side = len(placed) % 2
            if a[0] - last[side] < min_dx:
                side = 1 - side
                if a[0] - last[side] < min_dx:
                    continue
            last[side] = a[0]
            placed.append((side, a))
        keep = [a for _, a in placed]
        sides = [s for s, _ in placed]
    else:
        sides = [i % 2 for i in range(len(keep))]
    for i, a in zip(sides, keep):
        x, ya, yb, lab = a[:4]
        fc_, ec_ = chip(a[5]) if chip is not None else (SURFACE, "none")
        box = dict(boxstyle="round,pad=0.15", fc=fc_, ec=ec_, alpha=0.8 if chip is None else 0.88, linewidth=0.6)
        if i % 2 == 0:
            ax.text(x, yb, lab, rotation=90, ha="center", va="bottom", fontsize=fontsize, color=INK, clip_on=True, zorder=5, bbox=box)
        else:
            ax.text(x, ya, lab, rotation=90, ha="center", va="top", fontsize=fontsize, color=INK, clip_on=True, zorder=5, bbox=box)


def axes_chrome(ax, wf: dict, small: bool, xlabels: bool = True):
    """Limits, frame-start ticks, axis labels and recessive spines of a waterfall axes."""
    fs_tick, fs_lab = (FONTS_SMALL if small else FONTS_LARGE)[:2]
    frames, y_top, strip_rows, frame_s = wf["frames"], wf["y_top"], wf["strip_rows"], wf["frame_s"]
    ax.set_xlim(wf["f_lo_m"], wf["f_hi_m"])
    ax.set_ylim(wf["n_rows"], 0)
    ticks = [y_top[f] + strip_rows / 2 for f in frames]
    step = max(1, int(np.ceil(len(frames) / (6 if small else 12))))
    ax.set_yticks(ticks[::step])
    ax.set_yticklabels([f"{f * frame_s * 1e3:.0f}" for f in frames[::step]])
    ax.set_ylabel("frame start (ms)", fontsize=fs_lab, color=INK2)
    if xlabels:
        ax.set_xlabel("frequency (MHz)", fontsize=fs_lab, color=INK2)
    else:
        ax.tick_params(labelbottom=False)
    ax.tick_params(labelsize=fs_tick, colors=MUTED, length=2.5, width=0.6)
    for sp in ax.spines.values():
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)


def draw_colorbar(ax, cax, im, small: bool):
    fs_tick, fs_lab = (FONTS_SMALL if small else FONTS_LARGE)[:2]
    cb = ax.figure.colorbar(im, cax=cax)
    cb.set_label("dB (relative)", fontsize=fs_lab, color=INK2)
    cb.ax.tick_params(labelsize=fs_tick, colors=MUTED, length=2.5, width=0.6)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.6)


def draw_panel(ax, lax, stem: str, cap: dict, labelled: list[tuple[Track, str, float]], max_frames: int,
               cols_out: int, small: bool, cax=None, texts_per_label: int = 6):
    import matplotlib.patches as mpatches

    fs_tick, fs_lab, fs_txt, fs_leg = FONTS_SMALL if small else FONTS_LARGE
    frames = _pick_frames(cap["frames"], max_frames)
    wf = draw_waterfall(ax, cap, frames, cols_out)
    im = wf["im"]
    colour_of = colours_for(labelled)
    rate, fc = cap["rate"], cap["fc"]
    # boxes
    counts: Counter = Counter()
    anchors = []
    for t, lab, conf in labelled:
        colour = SIGNAL_BOX if lab == "signal" else colour_of.get(lab, OTHER_BOX)
        lw = 0.6 if lab == "signal" else 1.1
        counts[lab] += 1
        ys = []
        for r in t.regions:
            rect = region_rect(r, wf)
            if rect is None:
                continue
            draw_box(ax, rect, colour, lw, alpha=0.95 if lab != "signal" else 0.8)
            ys.append((rect[1], rect[1] + rect[3]))
        if lab != "signal" and ys:
            anchors.append((t.fc / 1e6, min(a for a, _ in ys), max(b for _, b in ys), lab, len(ys), lab))
    write_track_texts(ax, anchors, texts_per_label, fs_txt)
    axes_chrome(ax, wf, small)
    n_lab = sum(v for k, v in counts.items() if k != "signal")
    ax.set_title(band_title(stem, cap), fontsize=fs_lab + 1.5, color=INK, loc="left", pad=14 if small else 16, fontweight=600)
    ax.text(0, 1.012, f"{fc / 1e6:.3f} MHz centre · {rate / 1e6:g} MSps · {cap['source']} · {len(frames)} of {len(cap['frames'])} frames shown · "
            f"{len(labelled)} tracks, {n_lab} labelled", transform=ax.transAxes, fontsize=fs_tick, color=INK2, va="bottom", ha="left")
    # legend (in its own axes below the plot)
    lax.axis("off")
    handles, texts = [], []
    for lab in sorted((k for k in counts if k != "signal"), key=lambda k: (-counts[k], k)):
        handles.append(mpatches.Rectangle((0, 0), 1, 1, fill=False, edgecolor=colour_of.get(lab, OTHER_BOX), linewidth=1.4))
        texts.append(f"{lab} ({counts[lab]})")
    if counts.get("signal"):
        handles.append(mpatches.Rectangle((0, 0), 1, 1, fill=False, edgecolor=SIGNAL_BOX, linewidth=1.0))
        texts.append(f"signal, unlabelled ({counts['signal']})")
    if not handles:
        texts = ["no detections"]
        handles = [mpatches.Rectangle((0, 0), 1, 1, fill=False, edgecolor="none")]
    lax.legend(handles, texts, loc="upper left", ncol=3 if small else 4, fontsize=fs_leg, frameon=False, handlelength=1.3,
               handleheight=0.9, columnspacing=1.2, borderaxespad=0, labelcolor=INK2)
    if cax is not None:
        draw_colorbar(ax, cax, im, small)
    return counts


def grid_layout(fig, ncols: int, nrows: int, panel_w: float, panel_h: float, colorbar: bool, top: float = 0.3,
                lanes_h=0.0, legend_h=0.62, title_h: float = 0.45, left: float = 0.75, gap_x: float = 0.75,
                fit_legend: bool = False) -> list[dict]:
    """Manual grid: per cell a plot axes ("ax"), optionally a strip of lanes under it sharing its frequency axis
    ("lanes"; the x tick labels then move below the lanes), a legend axes below ("legend"), optionally a colour-bar
    axes to the right ("cax"). lanes_h and legend_h are inches, one value for all rows or a list with one per row.
    fit_legend: the cell holds the x labels and the whole legend (legends filled top-down to their height); without
    it the x labels take the top of the gap between rows, as in the original layout."""
    right, bottom = 0.25 + (0.55 if colorbar else 0.0), 0.2
    gap_y, lane_gap, xlab_h = 0.45, 0.05, 0.38
    lanes_r = list(lanes_h) if isinstance(lanes_h, (list, tuple)) else [float(lanes_h)] * nrows
    legend_r = list(legend_h) if isinstance(legend_h, (list, tuple)) else [float(legend_h)] * nrows
    cell_w = panel_w + gap_x
    if fit_legend:
        gap_y = xlab_h + 0.3
    cell_h = [panel_h + (lanes_r[r] + lane_gap if lanes_r[r] else 0.0) + legend_r[r] + title_h + gap_y for r in range(nrows)]
    W = left + ncols * cell_w - gap_x + right
    H = top + sum(cell_h) - (gap_y - (xlab_h if fit_legend else 0.0)) + bottom
    fig.set_size_inches(W, H)
    cells = []
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        x0 = left + c * cell_w
        y_cell_top = H - top - sum(cell_h[:r])
        y_plot_bottom = y_cell_top - title_h - panel_h
        ax = fig.add_axes([x0 / W, y_plot_bottom / H, panel_w / W, panel_h / H])
        y = y_plot_bottom
        lanes = None
        if lanes_r[r]:
            y -= lane_gap + lanes_r[r]
            lanes = fig.add_axes([x0 / W, y / H, panel_w / W, lanes_r[r] / H], sharex=ax)
        lax = fig.add_axes([x0 / W, (y - xlab_h - legend_r[r]) / H, panel_w / W, max(legend_r[r], 0.01) / H])
        cax = fig.add_axes([(x0 + panel_w + 0.08) / W, y_plot_bottom / H, 0.12 / W, panel_h / H]) if colorbar else None
        cells.append({"ax": ax, "lanes": lanes, "legend": lax, "cax": cax})
    return cells


def _layout(fig, ncols: int, nrows: int, panel_w: float, panel_h: float, colorbar: bool, top: float = 0.3):
    """Manual grid: per cell a plot axes, a legend axes below it, optionally a colour-bar axes to the right."""
    return [(c["ax"], c["legend"], c["cax"]) for c in grid_layout(fig, ncols, nrows, panel_w, panel_h, colorbar, top)]


def _quantize(path: Path, colours: int = 256):
    """Palette PNG (no dither): a fraction of the size of the full-colour file, no visible change on these figures."""
    try:
        from PIL import Image
    except ImportError:
        return
    im = Image.open(path).convert("RGB").quantize(colors=max(8, min(colours, 256)), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    im.save(path, optimize=True)


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="<dir>_preprocessed | <capture>.sigmf-meta | folder(s) of SigMF | capture folder(s) with --masks")
    ap.add_argument("--manifest", default=None, help="band plan: a waveforms folder or a manifest YAML (default: the band-plan view of the packaged library)")
    ap.add_argument("--masks", default=None, help="model name: read masks/<model>.npz (run_ota_detections.py layout)")
    ap.add_argument("--cols", type=int, default=None, help="detector mask columns for annotation inputs (see nacw lookup)")
    ap.add_argument("--out", default=None, help="output folder (default: lookup_overlays/ next to the first input)")
    ap.add_argument("--select", nargs="*", default=None, help="only captures whose name matches one of these patterns (regex); panels follow this order")
    ap.add_argument("--written-labels", action="store_true", help="use the core:label already written by the look-up instead of re-running it")
    ap.add_argument("--no-iq", action="store_true", help="look-up without IQ spectral features")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--max-frames", type=int, default=16, help="frames per panel (evenly subsampled when the detector ran more)")
    ap.add_argument("--texts-per-label", type=int, default=6, help="write the label text on at most this many tracks per label; the rest are identified by colour and legend")
    ap.add_argument("--render-cols", type=int, default=1024, help="waterfall columns")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-single", action="store_true", help="skip the per-capture figures (montage only)")
    ap.add_argument("--montage", default=None, help="write one tiled figure of all selected captures to this file (.png, or .jpg for a much smaller file)")
    ap.add_argument("--ncols", type=int, default=3, help="montage columns")
    ap.add_argument("--montage-dpi", type=int, default=110)
    ap.add_argument("--no-quantize", action="store_true", help="keep the montage as a full-colour PNG (larger file)")
    ap.add_argument("--quantize-colours", type=int, default=256, help="palette size of the quantised PNG montage")
    ap.add_argument("--jpeg-quality", type=int, default=88, help="quality when the montage path ends in .jpg")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"], "savefig.facecolor": SURFACE,
                         "figure.facecolor": SURFACE})

    manifest = load_manifest(a.manifest)
    caps = collect_inputs(a.inputs, a.masks, a.cols)
    # the same capture may appear in several inputs (a re-run of the detector): keep the one with the most regions
    best = {}
    for stem, cap in caps:
        if stem not in best or len(cap["regions"]) > len(best[stem]["regions"]):
            best[stem] = cap
    caps = [(stem, cap) for stem, cap in caps if best[stem] is cap]
    if a.select:                      # keep only matching captures, in the order of the patterns
        pats = [re.compile(s) for s in a.select]
        ranked = [(next((i for i, p in enumerate(pats) if p.search(s)), None), s, c) for s, c in caps]
        caps = [(s, c) for i, s, c in sorted((r for r in ranked if r[0] is not None), key=lambda r: r[0])]
    caps = [(s, c) for s, c in caps if c.get("data_path")] or caps
    missing = [s for s, c in caps if not c.get("data_path")]
    for s in missing:
        print(f"   skip {s}: the recording (.sigmf-data) was not found, nothing to draw", file=sys.stderr)
    caps = [(s, c) for s, c in caps if c.get("data_path")]
    if not caps:
        print("nothing to plot", file=sys.stderr)
        return 1
    first = Path(a.inputs[0]).expanduser()
    out = Path(a.out).expanduser() if a.out else (first.parent if first.is_file() else first) / "lookup_overlays"
    out.mkdir(parents=True, exist_ok=True)

    labelled: dict[str, list] = {}
    for stem, cap in caps:
        labelled[stem] = label_tracks(stem, cap, manifest, not a.no_iq, a.margin, a.written_labels)
        c = Counter(lab for _, lab, _ in labelled[stem] if lab != "signal")
        print(f"{stem}: {len(cap['regions'])} regions -> {len(labelled[stem])} tracks; " + (", ".join(f"{k} {v}" for k, v in c.most_common()) or "nothing labelled"),
              flush=True)
        if len(c) > len(LABEL_SLOTS):
            print(f"   {len(c) - len(LABEL_SLOTS)} labels beyond the seven coloured slots are drawn in black: {sorted(c, key=lambda k: -c[k])[len(LABEL_SLOTS):]}")

    src_tag = re.sub(r"[^A-Za-z0-9]+", "_", caps[0][1]["source"]).strip("_")
    if not a.no_single:
        for stem, cap in caps:
            fig = plt.figure()
            (ax, lax, cax), = _layout(fig, 1, 1, 7.0, 4.4, colorbar=True)
            draw_panel(ax, lax, stem, cap, labelled[stem], a.max_frames, a.render_cols, small=False, cax=cax, texts_per_label=a.texts_per_label)
            path = out / f"{stem}__{src_tag}.png"
            fig.savefig(path, dpi=a.dpi)
            plt.close(fig)
            print(f"  wrote {path}")
    if a.montage:
        n = len(caps)
        ncols = max(1, min(a.ncols, n))
        nrows = int(np.ceil(n / ncols))
        fig = plt.figure()
        cells = _layout(fig, ncols, nrows, 5.6, 3.9, colorbar=False, top=0.7)
        for (stem, cap), (ax, lax, _) in zip(caps, cells):
            draw_panel(ax, lax, stem, cap, labelled[stem], a.max_frames, min(a.render_cols, 768), small=True, texts_per_label=a.texts_per_label)
        for ax, lax, _ in cells[n:]:
            ax.axis("off")
            lax.axis("off")
        fig.text(0.5, 1 - 0.22 / fig.get_size_inches()[1], f"Detector boxes and look-up labels across bands ({caps[0][1]['source']})",
                 ha="center", va="top", fontsize=10, color=INK, fontweight=600)
        mpath = Path(a.montage).expanduser()
        if not mpath.is_absolute() and mpath.parent == Path("."):
            mpath = out / mpath
        mpath.parent.mkdir(parents=True, exist_ok=True)
        if mpath.suffix.lower() in (".jpg", ".jpeg"):      # the waterfalls are noise-like: JPEG is several times smaller than PNG
            fig.savefig(mpath, dpi=a.montage_dpi, pil_kwargs={"quality": a.jpeg_quality, "optimize": True})
            plt.close(fig)
        else:
            fig.savefig(mpath, dpi=a.montage_dpi)
            plt.close(fig)
            if not a.no_quantize:
                _quantize(mpath, a.quantize_colours)
        print(f"  wrote {mpath} ({mpath.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
