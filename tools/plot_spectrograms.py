"""Spectrograms of the test captures with the detector's boxes, the classifier's labels and how far each detection got.

    python -m tools.plot_spectrograms --report <dir with lut_regions.csv> <capture source> [...] [--select ...]
            [--out tests/results/spectrograms] [--montage synth.jpg --ncols 3] [--colour-by label] [--span PATTERN=LO:HI]
    python -m tools.plot_spectrograms --ledger <ledger.json | replay.json> [...] <capture source> [...]

--max-frames sets the frames per panel (evenly subsampled); --span PATTERN=LO:HI draws only that window (MHz) of the
matching captures, with a finer FFT, and counts the tracks in view (a 12.5 kHz channel in a 491 MSps look).

The capture sources are what `nacw classify` read (a <dir>_preprocessed folder, a folder of SigMF captures, or a
capture folder with --masks M12S); the report is the lut_regions.csv that run produced. Tracks are rebuilt exactly as
the classifier built them and joined to the report rows by track id (sub-channel rows of --split-wide, "<track>.<k>",
are drawn over their parent's time).

Default (`--colour-by level`): every box takes the colour of the evidence level its track reached (the `level` column:
confirmed, verified, candidate, a stage-1 tie "~A|B", or unlabelled), the label is written along the track, and under
the waterfall a strip of lanes shares its frequency axis: "detected" (every track), "stage 1 look-up", "stage 2
verified", "stage 3 confirmed", "in band only" (the `in_band` column: a waveform the band holds outside the track's own
support) and "also present" (the `coexist` column: HD Radio on an FM station, LTE-M on an LTE cell). A bar spans the
track's frequency extent in every lane it reached, in its level's colour, so an eye run down one frequency sees where it
stops. The legend under the lanes groups the labels by level with counts; the subtitle carries the tally.
`--colour-by label` draws the earlier figure (one colour per label, "[decoded x]").
`--box-levels` (phase 6B): every box takes the colour of its OWN level (lut_boxes.csv, written next to lut_regions.csv by
`nacw classify`): the label is written per track and box label, the first four lanes show each box extent at its own
level, the subtitle carries the tally in boxes and in tracks, and the legend counts boxes per label and how they were
labelled (own events, identity-linked, always-on track, track estimate). A box that holds narrower verified events of
another waveform without being that waveform (lut_boxes.csv how = contains) is drawn dashed in their level's colour. A box on
a line of the receiver or of a clock of unknown source (how = receiver artefact, clock interference) is dotted brown, without a chip or a lane, and counted apart.

Live mode (`--ledger`): the snapshot `nacw live` or tools/evaluate_live_replay.py writes (ledger.json, or replay.json
holding it). Instead of the lanes, the stack per spot: every ledger entry of the panel's band as a bar at its channel,
entries sharing a spot stacked in rows, coloured by level, the short label written in the bar where it fits and a
marker for its kind (own detection, coexisting waveform, sub-channel of a split box, parked unknown). The waterfall
boxes say what the ledger makes of each detection: explained by a settled entry (that entry's level colour), by a
parked one (gray), pending (dotted), or new (dashed).

No identity read off the air is drawn (call signs, cell or network identities, SSIDs, device names, addresses): labels,
levels, waveform ids and counts only. The rendering (one-hue waterfall, layout) is tools/plot_overlays.py's.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nacw.core.sigmf_io import ALTERNATIVES_SEP, ESTIMATE_PREFIX
from nacw.core.tracks import Track, build_tracks
from tools import plot_overlays as plo

RESULTS = Path(__file__).resolve().parents[1] / "tests" / "results"      # report outputs (git-ignored)

# ------------------------------------------------------------------------------------------------ levels
# Five box colours: none from the blue waterfall ramp; every pair at least 9 OKLab x100 apart under protan, deutan and
# tritan simulation (Machado 2009) and 13 apart for normal vision; confirmed the most salient (vermilion, thickest
# line), a tie also dashed (purple sits nearest the ramp under tritanopia), unlabelled a quiet dark gray, thinnest.
LEVELS = ("confirmed", "verified", "tie", "candidate", "detected")          # most to least
RANK = {"detected": 0, "candidate": 1, "tie": 1, "verified": 2, "confirmed": 3}
STYLE = {
    "confirmed": {"colour": "#e8401c", "lw": 1.5, "ls": "-", "name": "confirmed (stage 3)"},
    "verified": {"colour": "#00b894", "lw": 1.2, "ls": "-", "name": "verified (stage 2)"},
    "candidate": {"colour": "#f2c200", "lw": 1.0, "ls": "-", "name": "candidate (stage 1)"},
    "tie": {"colour": "#b04fc8", "lw": 1.0, "ls": (0, (3, 1.5)), "name": "tie (stage 1, A|B)"},
    "detected": {"colour": "#6b6a66", "lw": 0.5, "ls": "-", "name": "unlabelled"},
}
ARTEFACTS = ("receiver artefact", "clock interference")   # --box-levels, lut_boxes.csv how: best guesses, but at no communications waveform: a quiet style, no
ARTEFACT_STYLE = {"colour": "#8c5a3c", "lw": 0.7, "ls": (0, (1, 1.5))}     # chip, no lane, and counted apart from the other candidates
LANES = ("detected", "stage 1 look-up", "stage 2 verified", "stage 3 confirmed", "in band only", "also present")
LANE_MIN_PX = 2.0                   # a bar narrower than this many pixels is widened to it (around its centre)


def tint(hex_colour: str, keep: float) -> str:
    """The colour mixed with the chart surface (keep = share of the colour)."""
    c = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    s = np.array([int(plo.SURFACE[i:i + 2], 16) for i in (1, 3, 5)], float)
    m = np.round(keep * c + (1 - keep) * s).astype(int)
    return "#" + "".join(f"{v:02x}" for v in m)


def _ink_on(hex_colour: str) -> str:
    """Text ink for a filled bar: dark ink on light fills, the surface colour on dark ones."""
    c = np.array([int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return plo.INK if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.25 else plo.SURFACE


def level_of(row: dict | None) -> str:
    """confirmed | verified | candidate | tie | detected, from a report row (`level`, and a tie's "|" in `estimate`)."""
    if row is None:
        return "detected"
    est = row.get("estimate") or "signal"
    if est == "signal":
        return "detected"
    lv = (row.get("level") or "").strip().lower() or "candidate"      # reports older than the stages: a label is a candidate
    if lv not in RANK:
        lv = "candidate"
    if RANK[lv] <= 1 and ALTERNATIVES_SEP in est:
        return "tie"
    return lv if lv != "detected" else "candidate"


def parse_in_band(text: str | None) -> list[tuple[str, str]]:
    """`in_band` column "waveform:level;..." -> [(waveform, level)]."""
    out = []
    for part in (text or "").split(";"):
        if ":" in part:
            w, lv = part.split(":", 1)
            out.append((w.strip(), lv.strip().lower()))
    return out


def parse_coexist(text: str | None) -> list[tuple[str, str]]:
    """`coexist` column (JSON list of {waveform, level, identity}) -> [(waveform, level)]; identities are dropped."""
    if not text:
        return []
    try:
        return [(str(d.get("waveform", "")), str(d.get("level", "")).lower()) for d in json.loads(text) if isinstance(d, dict)]
    except (json.JSONDecodeError, TypeError):
        return []


def best_level(pairs: list[tuple[str, str]]) -> str:
    return max((lv for _, lv in pairs if lv in RANK), key=lambda v: RANK[v], default="detected")


def bare(label: str) -> str:
    return label[len(ESTIMATE_PREFIX):] if label.startswith(ESTIMATE_PREFIX) else label


# ------------------------------------------------------------------------------------------------ report rows
def load_rows(report_dirs: list[str]) -> dict[str, dict[str, dict]]:
    """capture -> track id as written ("12", or "12.3" for a sub-channel of --split-wide) -> row."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for rd in report_dirs:
        with open(Path(rd).expanduser() / "lut_regions.csv", newline="") as f:
            for r in csv.DictReader(f):
                out[r["capture"]][str(r["track"]).strip()] = r
    return out


def labelled_tracks(cap: dict, rows: dict[str, dict]) -> list[tuple[Track, str, float]]:
    """The earlier figure's join (--colour-by label): [(track, label "[decoded x]", confidence)]."""
    tracks = build_tracks(cap["regions"], cap["n_frames"])
    out = []
    for t in tracks:
        r = rows.get(str(t.tid))
        if r is None:
            out.append((t, "signal", float("nan")))
            continue
        lab = r["estimate"]
        if r.get("decoded"):
            lab = f"{lab} [decoded {r['decoded']}]"
        conf = float(r["confidence"]) if r.get("confidence") not in (None, "") else float("nan")
        out.append((t, lab, conf))
    return out


@dataclass
class Item:
    """One track of a panel (or one sub-channel row), with what its report row says."""

    key: str
    track: Track | None                  # the detector track (None for a sub-channel row)
    parent: Track | None                 # a sub-channel's split track
    label: str                           # as written: "~A", "~A|B", "A" (confirmed), "signal"
    level: str                           # LEVELS
    f_lo: float
    f_hi: float
    in_band: list = field(default_factory=list)
    coexist: list = field(default_factory=list)
    boxes: list | None = None            # --box-levels: [(region, level, label, how)] of the track's own boxes
    contains: dict = field(default_factory=dict)   # id(region) -> best level of the box's contents (how = contains)

    @property
    def child(self) -> bool:
        return self.track is None

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)


def load_boxes(report_dirs: list[str]) -> dict[str, dict[tuple, dict]]:
    """capture -> (track, box) -> lut_boxes.csv row (phase 6B: one row per detector box; `box` is the region's place in
    its track ordered by start time, then lower edge, as pipeline.boxes numbers them)."""
    out: dict[str, dict[tuple, dict]] = defaultdict(dict)
    for rd in report_dirs:
        path = Path(rd).expanduser() / "lut_boxes.csv"
        if not path.is_file():
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out[r["capture"]][(int(r["track"]), int(r["box"]))] = r
    return out


def box_of(rows: dict[tuple, dict], track: int, k: int, region) -> dict | None:
    """The lut_boxes.csv row of a track's k-th region, checked against the region's start (within 1 us)."""
    r = rows.get((int(track), int(k)))
    if r is not None and abs(float(r["t0_s"]) - region.t0) <= 1e-6 and abs(float(r["f_lo_hz"]) - region.f_lo) <= 1.0:
        return r
    return None


def box_level(row: dict | None) -> str:
    """A lut_boxes.csv row's level (a tie when its label names alternatives below verified)."""
    if row is None:
        return "detected"
    return level_of({"estimate": row.get("label") or "signal", "level": row.get("level", "")})


def stage_items(cap: dict, rows: dict[str, dict], box_rows: dict[tuple, dict] | None = None) -> list[Item]:
    """One Item per track (and per sub-channel row); with `box_rows` (--box-levels) each track's boxes carry their
    own level and label from lut_boxes.csv (a box missing there is drawn unlabelled)."""
    tracks = build_tracks(cap["regions"], cap["n_frames"])
    by_tid = {str(t.tid): t for t in tracks}
    out = []
    for t in tracks:
        r = rows.get(str(t.tid))
        lv = level_of(r)
        it = Item(str(t.tid), t, None, (r or {}).get("estimate") or "signal" if lv != "detected" else "signal", lv, t.f_lo, t.f_hi,
                  parse_in_band((r or {}).get("in_band")), parse_coexist((r or {}).get("coexist")))
        if box_rows is not None:
            it.boxes = []
            for k, reg in enumerate(sorted(t.regions, key=lambda x: (x.t0, x.f_lo))):
                b = box_of(box_rows, t.tid, k, reg)
                blv = box_level(b)
                it.boxes.append((reg, blv, (b or {}).get("label") or "signal" if blv != "detected" else "signal", (b or {}).get("how", "")))
                if (b or {}).get("how") == "contains":
                    it.contains[id(reg)] = contents_level((b or {}).get("contains", ""))
        out.append(it)
    for key, r in rows.items():
        if "." not in key:
            continue
        parent = by_tid.get(key.split(".")[0])
        try:
            lo, hi = float(r["f_lo_hz"]), float(r["f_hi_hz"])
        except (KeyError, TypeError, ValueError):
            continue
        lv = level_of(r)
        out.append(Item(key, None, parent, r.get("estimate") or "signal" if lv != "detected" else "signal", lv, lo, hi,
                        parse_in_band(r.get("in_band")), parse_coexist(r.get("coexist"))))
    return out


def tally(items: list[Item]) -> dict:
    tr = [it for it in items if not it.child]
    ch = [it for it in items if it.child]

    def cnt(xs):
        c = Counter(it.level for it in xs)
        return {"confirmed": c["confirmed"], "verified": c["verified"], "candidate_or_tie": c["candidate"] + c["tie"], "tie": c["tie"],
                "unlabelled": c["detected"], "n": len(xs)}
    return {"tracks": cnt(tr), "children": cnt(ch)}


def contents_level(text: str) -> str:
    """The best level in a lut_boxes.csv `contains` cell ("waveform:level:events;...", best first)."""
    for part in (text or "").split(";"):
        bits = part.split(":")
        if len(bits) >= 2 and bits[1] in RANK:
            return bits[1]
    return "detected"


def box_tally(items: list[Item]) -> dict:
    c = Counter(lv for it in items for _, lv, _, _ in (it.boxes or []))
    k = sum(1 for it in items for _, _, _, h in (it.boxes or []) if h == "contains")
    art = sum(1 for it in items for _, _, _, h in (it.boxes or []) if h in ARTEFACTS)
    return {"confirmed": c["confirmed"], "verified": c["verified"], "candidate_or_tie": c["candidate"] + c["tie"] - art, "tie": c["tie"],
            "unlabelled": c["detected"] - k, "contains": k, "artefact": art, "n": sum(c.values())}


def box_tally_text(items: list[Item]) -> str:
    a = box_tally(items)
    return (f"{a['n']} box{'es' if a['n'] != 1 else ''}: {a['confirmed']} confirmed · {a['verified']} verified · {a['candidate_or_tie']} "
            f"candidate or tie" + (f" ({a['tie']} tie)" if a["tie"] else "") + (f" · {a['contains']} contain verified events" if a["contains"] else "")
            + (f" · {a['artefact']} receiver or clock line" if a["artefact"] else "") + f" · {a['unlabelled']} unlabelled")


def tally_text(items: list[Item]) -> str:
    t = tally(items)
    a = t["tracks"]
    s = (f"{a['n']} track{'s' if a['n'] != 1 else ''}: {a['confirmed']} confirmed · {a['verified']} verified · {a['candidate_or_tie']} candidate or tie"
         + (f" ({a['tie']} tie)" if a["tie"] else "") + f" · {a['unlabelled']} unlabelled")
    c = t["children"]
    if c["n"]:
        s += f"  |  {c['n']} sub-channels: {c['confirmed']} / {c['verified']} / {c['candidate_or_tie']} / {c['unlabelled']}"
    return s


# ------------------------------------------------------------------------------------------------ legend text
def _counted(labels: Counter, kids: Counter) -> str:
    keys = sorted(set(labels) | set(kids), key=lambda k: (-(labels[k] + kids[k]), k))
    parts = []
    for k in keys:
        n, m = labels[k], kids[k]
        parts.append(f"{k} ({n})" if not m else (f"{k} ({m} sub-ch.)" if not n else f"{k} ({n} + {m} sub-ch.)"))
    return ", ".join(parts)


def box_legend(items: list[Item]) -> list[tuple[str | None, str]]:
    """--box-levels: the box labels that reached each level with box counts, unlabelled boxes, how the boxes were
    labelled, then the two extra lanes (track columns)."""
    lines = []
    for lv in ("confirmed", "verified", "tie", "candidate"):
        lab = Counter(bare(l_) for it in items for _, x, l_, h in (it.boxes or []) if x == lv and h not in ARTEFACTS)
        if lab:
            lines.append((lv, f"{lv}: " + ", ".join(f"{k} ({n})" for k, n in sorted(lab.items(), key=lambda kv: (-kv[1], kv[0])))))
    n_un = sum(1 for it in items for _, x, _, h in (it.boxes or []) if x == "detected" and h != "contains")
    kc = Counter(lv for it in items for lv in it.contains.values())
    if kc:
        lines.append((max(kc, key=lambda x: RANK[x]), "contains (dashed: the box holds a narrower waveform's events, it is not that waveform): "
                      + ", ".join(f"{lv} ({n})" for lv, n in sorted(kc.items(), key=lambda kv: -RANK[kv[0]]))))
    if n_un:
        lines.append(("detected", f"unlabelled: {n_un} box{'es' if n_un != 1 else ''}"))
    for kind, means in zip(ARTEFACTS, ("the receiver's own line", "a clock's line, source unknown")):
        art = Counter(bare(l_) for it in items for _, _, l_, h in (it.boxes or []) if h == kind)
        if art:
            lines.append((None, f"{kind} (dotted brown; a best guess at {means}): " + ", ".join(f"{k} ({n})" for k, n in art.most_common())))
    how = Counter(h for it in items for _, x, _, h in (it.boxes or []) if x != "detected" and h and h not in ARTEFACTS)
    if how:
        lines.append((None, "boxes labelled by: " + ", ".join(f"{h} ({n})" for h, n in how.most_common())))
    lines += [x for x in stage_legend(items) if x[0] is None]
    return lines or [("detected", "no detections")]


def stage_legend(items: list[Item]) -> list[tuple[str | None, str]]:
    """[(level or None, text)]: the labels that reached each level with counts, unlabelled, then the two extra lanes."""
    lines = []
    for lv in ("confirmed", "verified", "tie", "candidate"):
        xs = [it for it in items if it.level == lv]
        if not xs:
            continue
        lab = Counter(bare(it.label) for it in xs if not it.child)
        kid = Counter(bare(it.label) for it in xs if it.child)
        lines.append((lv, f"{lv}: " + _counted(lab, kid)))
    n_un = sum(1 for it in items if it.level == "detected" and not it.child)
    k_un = sum(1 for it in items if it.level == "detected" and it.child)
    if n_un or k_un:
        lines.append(("detected", f"unlabelled: {n_un} track{'s' if n_un != 1 else ''}" + (f", {k_un} sub-channel{'s' if k_un != 1 else ''}" if k_un else "")))
    ib = Counter((w, lv) for it in items for w, lv in it.in_band)
    if ib:
        lines.append((None, "in band only (the band holds it, the track does not): "
                      + ", ".join(f"{w} {lv} ({n})" for (w, lv), n in sorted(ib.items(), key=lambda x: (-RANK.get(x[0][1], 0), -x[1], x[0])))))
    co = Counter((w, lv) for it in items for w, lv in it.coexist)
    if co:
        by_w: dict[str, list] = defaultdict(list)
        for (w, lv), n in co.items():
            by_w[w].append((lv, n))
        lines.append((None, "also present on the track: " + "; ".join(
            f"{w} " + ", ".join(f"{lv} ({n})" for lv, n in sorted(v, key=lambda x: -RANK.get(x[0], 0)))
            for w, v in sorted(by_w.items(), key=lambda x: (-max(RANK.get(lv, 0) for lv, _ in x[1]), x[0])))))
    if not lines:
        lines.append(("detected", "no detections"))
    return lines


def wrap_legend(lines: list[tuple[str | None, str]], width_in: float, fontsize: float) -> list[tuple[str | None, str, bool]]:
    """Wrapped lines [(level or None, text, first line of its entry)] for a legend `width_in` wide (no truncation)."""
    chars = max(30, int((width_in * 72 - (fontsize * 1.25 + 7)) / (fontsize * 0.57)))
    out = []
    for lv, text in lines:
        for i, w in enumerate(textwrap.wrap(text, chars, break_long_words=True, break_on_hyphens=False) or [""]):
            out.append((lv, w, i == 0))
    return out


def legend_height(wrapped: list, fontsize: float) -> float:
    return len(wrapped) * fontsize * 1.42 / 72 + 0.04


def points_from_top_left(ax):
    """A display transform for (x, y) in points measured right and up from the top-left corner of `ax` (follows the
    figure's dpi at save time)."""
    import matplotlib.transforms as mtrans
    return mtrans.Affine2D().scale(1 / 72.0) + ax.figure.dpi_scale_trans + mtrans.ScaledTranslation(0, 1, ax.transAxes)


def legend_swatch(ax, x_pt: float, y_pt: float, fontsize: float, lv: str | None):
    """A box outline in a level's colour and line style (lv None: a short gray bar for the lane notes), its top at y_pt."""
    from matplotlib.lines import Line2D
    tr = points_from_top_left(ax)
    w, h = fontsize * 1.25, fontsize * 0.72
    y0 = y_pt - fontsize * 0.2 - h
    if lv is None:
        ax.add_line(Line2D([x_pt, x_pt + w], [y0 + h / 2] * 2, color=plo.MUTED, linewidth=2.0, transform=tr, clip_on=False))
        return
    st = STYLE[lv]
    ax.add_line(Line2D([x_pt, x_pt + w, x_pt + w, x_pt, x_pt], [y0, y0, y0 + h, y0 + h, y0], color=st["colour"],
                       linewidth=max(st["lw"], 0.9) + 0.4, linestyle=st["ls"], transform=tr, clip_on=False, solid_joinstyle="miter"))


def draw_legend(lax, wrapped: list, fontsize: float):
    """Wrapped legend lines top-down in `lax`; a swatch before each entry's first line."""
    lax.axis("off")
    tr = points_from_top_left(lax)
    step = fontsize * 1.42
    for i, (lv, text, first) in enumerate(wrapped):
        y = -i * step
        if first:
            legend_swatch(lax, 1.0, y, fontsize, lv)
        lax.text(fontsize * 1.25 + 5, y, text, transform=tr, fontsize=fontsize, color=plo.INK2, va="top", ha="left", clip_on=False)


# ------------------------------------------------------------------------------------------------ panel parts
def subtitle(cap: dict, frames: list[int], span: tuple[float, float] | None) -> str:
    rate, fc = cap["rate"], cap["fc"]
    where = (f"{fc / 1e6:.3f} MHz centre" if span is None else
             f"view {span[0] / 1e6:.3f}-{span[1] / 1e6:.3f} MHz of {(fc - rate / 2) / 1e6:.2f}-{(fc + rate / 2) / 1e6:.2f}")
    return f"{where} · {rate / 1e6:g} MSps · {cap['source']} · {len(frames)} of {len(cap['frames'])} frames shown"


def panel_header(ax, title: str, lines: list[str], small: bool):
    """Bold band title, then the subtitle lines (the last one the tally), stacked above the plot."""
    fs_tick, fs_lab = (plo.FONTS_SMALL if small else plo.FONTS_LARGE)[:2]
    tr = points_from_top_left(ax)
    y = 3.0
    for s in reversed(lines):
        ax.text(0, y, s, transform=tr, fontsize=fs_tick, color=plo.INK2, va="bottom", ha="left", clip_on=False)
        y += fs_tick * 1.38
    ax.text(0, y + 1.0, title, transform=tr, fontsize=fs_lab + 1.5, color=plo.INK, va="bottom", ha="left", fontweight=600, clip_on=False)


def header_height(n_lines: int, small: bool) -> float:
    fs_tick, fs_lab = (plo.FONTS_SMALL if small else plo.FONTS_LARGE)[:2]
    return (3.0 + n_lines * fs_tick * 1.38 + 1.0 + (fs_lab + 1.5) * 1.3) / 72 + 0.06


def min_width_mhz(ax, dpi: float, px: float = LANE_MIN_PX) -> float:
    lo, hi = ax.get_xlim()
    w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    return abs(hi - lo) * px / max(w_in * dpi, 1.0)


def _bar(ax, lo_m: float, hi_m: float, y0: float, h: float, colour: str, min_w: float, zorder: float = 2, **kw):
    import matplotlib.patches as mpatches
    w = hi_m - lo_m
    if w < min_w:
        lo_m, w = 0.5 * (lo_m + hi_m) - 0.5 * min_w, min_w
    p = mpatches.Rectangle((lo_m, y0), w, h, facecolor=colour, edgecolor=kw.pop("edgecolor", "none"), linewidth=kw.pop("linewidth", 0.0),
                           zorder=zorder, **kw)
    ax.add_patch(p)
    return p


def lane_axes_chrome(lx, names: list[str], small: bool, xlabel: bool = True):
    fs_tick, fs_lab = (plo.FONTS_SMALL if small else plo.FONTS_LARGE)[:2]
    n = len(names)
    lx.set_ylim(n, 0)
    lx.set_yticks([i + 0.5 for i in range(n)])
    lx.set_yticklabels(names)
    lx.tick_params(axis="y", length=0, labelsize=fs_tick, colors=plo.INK2, pad=3)
    lx.tick_params(axis="x", labelsize=fs_tick, colors=plo.MUTED, length=2.5, width=0.6)
    for i in range(n):
        if i % 2 == 0:
            lx.axhspan(i, i + 1, color="#f1f0ec", zorder=0, linewidth=0)
    for sp in lx.spines.values():
        sp.set_color(plo.AXIS)
        sp.set_linewidth(0.6)
    if xlabel:
        lx.set_xlabel("frequency (MHz)", fontsize=fs_lab, color=plo.INK2)


def draw_stage_lanes(lx, items: list[Item], small: bool, dpi: float):
    """One row per lane (LANES); a bar over each track's frequency extent in every lane it reached, in its level colour.
    --box-levels: the first four lanes get a bar per distinct box extent at the box's own level (the in-band and
    also-present lanes stay the track's columns)."""
    lane_axes_chrome(lx, list(LANES), small)
    min_w = min_width_mhz(lx, dpi)
    order = sorted(items, key=lambda it: (RANK[it.level], it.level == "tie", -(it.f_hi - it.f_lo)))   # higher levels, then narrower, on top
    bars = []                                          # (lo, hi, lane, level) in drawing order
    if any(it.boxes is not None for it in items):
        ext = {(round(r.f_lo / 1e6, 4), round(r.f_hi / 1e6, 4), "detected" if h in ARTEFACTS else lv) for it in items for r, lv, _, h in (it.boxes or [])}
        for f0, f1, lv in sorted(ext, key=lambda x: (RANK[x[2]], x[2] == "tie", -(x[1] - x[0]))):
            bars += [(f0, f1, 0, "detected")] + [(f0, f1, k, lv) for k, need in ((1, 1), (2, 2), (3, 3)) if RANK[lv] >= need]
        for it in order:
            lo, hi = it.f_lo / 1e6, it.f_hi / 1e6
            if it.in_band:
                bars.append((lo, hi, 4, best_level(it.in_band)))
            if it.coexist:
                bars.append((lo, hi, 5, best_level(it.coexist)))
    else:
        for it in order:
            lo, hi = it.f_lo / 1e6, it.f_hi / 1e6
            rows = [(0, "detected")]
            for k, need in ((1, 1), (2, 2), (3, 3)):
                if RANK[it.level] >= need:
                    rows.append((k, it.level))
            if it.in_band:
                rows.append((4, best_level(it.in_band)))
            if it.coexist:
                rows.append((5, best_level(it.coexist)))
            bars += [(lo, hi, k, lv) for k, lv in rows]
    for lo, hi, k, lv in bars:
        wide = (hi - lo) >= 3 * min_w                  # a surface edge keeps neighbouring and stacked bars apart
        _bar(lx, lo, hi, k + 0.16, 0.68, STYLE[lv]["colour"], min_w, zorder=2 + RANK[lv] * 0.1, alpha=0.95 if lv != "detected" else 0.75,
             edgecolor=plo.SURFACE if wide else "none", linewidth=0.35 if wide else 0.0)


def draw_stage_panel(cell: dict, stem: str, cap: dict, items: list[Item], max_frames: int, cols_out: int, small: bool, texts_per_label: int,
                     dpi: float, wrapped: list, span: tuple[float, float] | None = None):
    ax, lx, lax, cax = cell["ax"], cell["lanes"], cell["legend"], cell.get("cax")
    fs_tick, fs_lab, fs_txt, fs_leg = plo.FONTS_SMALL if small else plo.FONTS_LARGE
    frames = plo._pick_frames(cap["frames"], max_frames)
    wf = plo.draw_waterfall(ax, cap, frames, cols_out, span)
    anchors = []
    boxed = [(it, r, lv, lab) for it in items for r, lv, lab, _ in (it.boxes or [])]
    artefacts = {id(r) for it in items for r, _, _, h in (it.boxes or []) if h in ARTEFACTS}
    if boxed:                                          # --box-levels: every box in its own level's colour
        groups: dict = defaultdict(list)
        for it, r, lv, lab in sorted(boxed, key=lambda x: (RANK[x[2]], x[2] == "tie")):
            rect = plo.region_rect(r, wf)
            if rect is None:
                continue
            st = STYLE[lv]
            if id(r) in it.contains:                   # a box holding narrower events: dashed, in their best level's colour
                cs = STYLE[it.contains[id(r)]]
                plo.draw_box(ax, rect, cs["colour"], max(cs["lw"] - 0.3, 0.6), alpha=0.9, ls=(0, (2.5, 1.5)), zorder=3.05)
                continue
            if id(r) in artefacts:
                plo.draw_box(ax, rect, ARTEFACT_STYLE["colour"], ARTEFACT_STYLE["lw"], alpha=0.8, ls=ARTEFACT_STYLE["ls"], zorder=3.02)
                continue
            plo.draw_box(ax, rect, st["colour"], st["lw"], alpha=0.95 if lv != "detected" else 0.65, ls=st["ls"], zorder=3 + RANK[lv] * 0.1)
            if lv != "detected":
                groups[(it.key, lab, lv)].append((r, rect))
        for (_, lab, lv), rs in groups.items():
            anchors.append((float(np.mean([0.5 * (r.f_lo + r.f_hi) for r, _ in rs])) / 1e6, min(x[1] for _, x in rs),
                            max(x[1] + x[3] for _, x in rs), lab, len(rs), lv))
    for it in sorted(items, key=lambda it: RANK[it.level]):
        st = STYLE[it.level]
        z = 3 + RANK[it.level] * 0.1
        ys = []
        if it.boxes is not None:
            continue
        if not it.child:
            for r in it.track.regions:
                rect = plo.region_rect(r, wf)
                if rect is None:
                    continue
                plo.draw_box(ax, rect, st["colour"], st["lw"], alpha=0.95 if it.level != "detected" else 0.65, ls=st["ls"], zorder=z)
                ys.append((rect[1], rect[1] + rect[3]))
        elif it.parent is not None:
            for r in it.parent.regions:
                rect = plo.region_rect(r, wf, it.f_lo, it.f_hi)
                if rect is None:
                    continue
                plo.draw_box(ax, rect, st["colour"], max(st["lw"] - 0.3, 0.5), alpha=0.9, ls=st["ls"], zorder=z + 0.05)
                ys.append((rect[1], rect[1] + rect[3]))
        if it.level != "detected" and ys:
            anchors.append((it.fc / 1e6, min(a for a, _ in ys), max(b for _, b in ys), it.label, len(ys), it.level))
    w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    min_dx = fs_txt * 1.55 / 72 * (wf["f_hi_m"] - wf["f_lo_m"]) / max(w_in, 1e-6)      # one text chip wide: no overlap
    plo.write_track_texts(ax, anchors, texts_per_label, fs_txt, chip=lambda lv: (tint(STYLE[lv]["colour"], 0.28), STYLE[lv]["colour"]),
                          min_dx=min_dx)
    plo.axes_chrome(ax, wf, small, xlabels=lx is None)
    heads = [subtitle(cap, frames, span)] + ([box_tally_text(items)] if boxed or any(it.boxes is not None for it in items) else []) + [tally_text(items)]
    panel_header(ax, plo.band_title(stem, cap), heads, small)
    if lx is not None:
        draw_stage_lanes(lx, items, small, dpi)
    draw_legend(lax, wrapped, fs_leg)
    if cax is not None:
        plo.draw_colorbar(ax, cax, wf["im"], small)


# ------------------------------------------------------------------------------------------------ live mode
KIND_MARK = {"detection": None, "sibling": "D", "child": "v", "parked": "X"}
KIND_NAME = {"detection": "own detection", "sibling": "coexisting waveform", "child": "sub-channel of a split box", "parked": "parked (attempts failed)"}


MERGED: dict = {}                       # box edges -> (what it was explained by, those entries): merged boxes (Ledger.merged)


def load_ledger(paths: list[str]):
    """Entries of one or more snapshots (ledger.json, replay.json holding {"snapshot": {"ledger": ...}}, or a snapshot)."""
    from nacw.pipeline.ledger import Ledger
    entries, tol = [], None
    for p in paths:
        d = json.loads(Path(p).expanduser().read_text())
        if "entries" not in d:
            d = (d.get("snapshot") or d).get("ledger") or d.get("ledger") or {}
        led = Ledger.from_json(d)
        tol = tol or led.tol
        entries += list(led.entries.values())
        MERGED.update({k: (m, [led.entries[i] for i in m["entries"] if i in led.entries]) for k, m in led.merged.items()})
    return entries, tol


def entry_level(e) -> str:
    lv = e.level.name.lower()
    if e.label == "signal" or lv == "detected":
        return "detected"
    if RANK[lv] <= 1 and ALTERNATIVES_SEP in e.label:
        return "tie"
    return lv


def entry_span(e) -> tuple[float, float]:
    """Where the entry is drawn: its channel (where a stage placed it) joined with the box it was first seen with (an
    LTE cell's channel is its 1.08 MHz sync block, its box the carrier; later footprints may be fragments or merges) and,
    for a verified licensed carrier, its occupied band (Entry.carrier, phase 7S: the boxes inside it are its own)."""
    lo, hi = [], []
    if e.footprints:
        lo.append(e.footprints[0].f_lo)
        hi.append(e.footprints[0].f_hi)
    for c in (e.channel, getattr(e, "carrier", None)):
        if c:
            lo.append(c[0] - 0.5 * c[1])
            hi.append(c[0] + 0.5 * c[1])
    return (min(lo), max(hi)) if lo else (e.params.fc_hz - 0.5 * e.params.bw_hz, e.params.fc_hz + 0.5 * e.params.bw_hz)


def entry_kind(e) -> str:
    if e.state == "parked":
        return "parked"
    return e.kind if e.kind in KIND_MARK else "detection"


def entries_for(entries: list, stem: str, cap: dict) -> list:
    lo, hi = cap["fc"] - cap["rate"] / 2, cap["fc"] + cap["rate"] / 2
    mine = [e for e in entries if e.look == stem]
    if not mine:                         # a snapshot without look names: by frequency
        mine = [e for e in entries if entry_span(e)[0] < hi and entry_span(e)[1] > lo]
    return mine


def stack_rows(entries: list, pad: float) -> dict:
    """eid -> row: entries whose spans overlap (with `pad` Hz of air between bars) share a spot and are stacked, best
    level on the top row."""
    order = sorted(entries, key=lambda e: (-RANK[entry_level(e)], entry_kind(e) == "parked", entry_span(e)[0]))
    rows: list[list[tuple[float, float]]] = []
    out = {}
    for e in order:
        lo, hi = entry_span(e)
        for k, spans in enumerate(rows):
            if all(hi + pad <= a or lo - pad >= b for a, b in spans):
                spans.append((lo, hi))
                out[e.eid] = k
                break
        else:
            rows.append([(lo, hi)])
            out[e.eid] = len(rows) - 1
    return out


def box_status(r, entries: list, tol) -> tuple[str, object]:
    """What the ledger makes of one detector box: ("settled" | "parked" | "pending" | "new", the entry)."""
    best = None
    for e in entries:
        lo, hi = entry_span(e)
        if lo >= r.f_hi or hi <= r.f_lo:
            continue
        if e.relation(r.f_lo, r.f_hi, r.bin_hz, None, tol) is None:
            continue
        key = ({"settled": 3, "parked": 2, "pending": 1}.get(e.state, 0), RANK[entry_level(e)], e.detections)
        if best is None or key > best[0]:
            best = (key, e)
    m = MERGED.get((round(r.f_lo), round(r.f_hi)))
    if m is not None and m[1] and (best is None or best[0][0] < 3):        # several emitters of one record hold it: an entry at the level they share
        return "settled", next((e for e in m[1] if e.level.name.lower() == m[0]["level"]), m[1][0])
    if best is None:
        return "new", None
    return best[1].state if best[1].state in ("settled", "parked", "pending") else "pending", best[1]


BOX_STATUS_STYLE = {"parked": {"colour": STYLE["detected"]["colour"], "lw": 0.6, "ls": "-"},
                    "pending": {"colour": plo.INK, "lw": 0.8, "ls": (0, (1, 1.2))},
                    "new": {"colour": plo.INK, "lw": 1.0, "ls": (0, (3, 1.5))}}


def short_label(label: str) -> list[str]:
    """Texts to try in a bar, longest first: the label, its record name, its variant."""
    b = bare(label)
    out = [b]
    if "/" in b:
        rec, var = b.split("/", 1)
        out += [rec, var]
    return out


def ledger_tally(es: list, status: Counter) -> list[str]:
    """Two subtitle lines: the entries by level and state; what the ledger makes of the boxes shown."""
    c = Counter(entry_level(e) for e in es)
    st = Counter(e.state for e in es)
    nb = sum(status.values())
    return [f"{len(es)} entries: {c['confirmed']} confirmed · {c['verified']} verified · {c['candidate'] + c['tie']} candidate or tie · "
            f"{c['detected']} unlabelled  |  {st['settled']} settled, {st['parked']} parked, {st['pending']} pending",
            f"{nb} boxes shown: {status['settled']} explained by a settled entry · {status['parked']} by a parked one · "
            f"{status['pending']} pending · {status['new']} new"]


def ledger_legend(es: list) -> list[tuple[str | None, str]]:
    lines = []
    for lv in ("confirmed", "verified", "tie", "candidate"):
        xs = [e for e in es if entry_level(e) == lv]
        if xs:
            lab = Counter(bare(e.label) + ("" if entry_kind(e) == "detection" else {"sibling": " [coexisting]", "child": " [sub-ch.]",
                                                                                     "parked": " [parked]"}[entry_kind(e)]) for e in xs)
            lines.append((lv, f"{lv}: " + ", ".join(f"{k} ({n})" for k, n in sorted(lab.items(), key=lambda x: (-x[1], x[0])))))
    un = [e for e in es if entry_level(e) == "detected"]
    if un:
        st = Counter(e.state for e in un)
        lines.append(("detected", f"unlabelled: {len(un)} entries (" + ", ".join(f"{n} {k}" for k, n in st.most_common()) + ")"))
    if not lines:
        lines.append(("detected", "no entries"))
    return lines


def draw_ledger_stack(lx, es: list, rows: dict, n_rows: int, small: bool, dpi: float):
    fs_tick, fs_lab, fs_txt, _ = plo.FONTS_SMALL if small else plo.FONTS_LARGE
    lx.set_ylim(n_rows, 0)
    lx.set_yticks([])
    lx.set_ylabel("stack", fontsize=fs_lab, color=plo.INK2)
    lx.tick_params(axis="x", labelsize=fs_tick, colors=plo.MUTED, length=2.5, width=0.6)
    for i in range(n_rows):
        if i % 2 == 0:
            lx.axhspan(i, i + 1, color="#f1f0ec", zorder=0, linewidth=0)
    for sp in lx.spines.values():
        sp.set_color(plo.AXIS)
        sp.set_linewidth(0.6)
    lx.set_xlabel("frequency (MHz)", fontsize=fs_lab, color=plo.INK2)
    min_w = min_width_mhz(lx, dpi)
    lo_ax, hi_ax = lx.get_xlim()
    w_in = lx.get_position().width * lx.figure.get_size_inches()[0]
    mhz_per_pt = (hi_ax - lo_ax) / (w_in * 72)
    for e in es:
        lv = entry_level(e)
        k = rows[e.eid]
        lo, hi = (x / 1e6 for x in entry_span(e))
        kind = entry_kind(e)
        col = STYLE[lv]["colour"]
        if kind == "parked":
            p = _bar(lx, lo, hi, k + 0.12, 0.76, tint(col, 0.35), min_w, zorder=2, edgecolor=col, linewidth=0.5, hatch="////")
        elif e.state == "pending":
            p = _bar(lx, lo, hi, k + 0.12, 0.76, "none", min_w, zorder=2, edgecolor=col, linewidth=0.8)
        else:
            p = _bar(lx, lo, hi, k + 0.12, 0.76, col, min_w, zorder=2 + RANK[lv] * 0.1)
        x0, w = p.get_x(), p.get_width()
        mark = KIND_MARK.get(kind)
        mark_pt = 7.0 if mark else 0.0                          # room the marker takes at the bar's left end
        # the short label inside the bar where it fits (the marker then moves to the bar's left end)
        text = None
        if lv != "detected":
            text = next((s for s in short_label(e.label) if (len(s) * fs_txt * 0.56 + 4 + mark_pt) * mhz_per_pt <= w), None)
        if text is not None:
            lx.text(x0 + (mark_pt * mhz_per_pt + w) / 2, k + 0.5, text, ha="center", va="center", fontsize=fs_txt,
                    color=_ink_on(col), zorder=5, clip_on=True)
        if mark:
            xm = x0 + 4.0 * mhz_per_pt if text is not None else x0 + w / 2
            lx.plot([xm], [k + 0.5], marker=mark, markersize=3.0 if small else 3.8, color=plo.INK, markeredgecolor=plo.SURFACE,
                    markeredgewidth=0.4, zorder=6, linestyle="none")


def draw_ledger_panel(cell: dict, stem: str, cap: dict, es: list, tol, max_frames: int, cols_out: int, small: bool, dpi: float,
                      wrapped: list, rows: dict, n_rows: int, span: tuple[float, float] | None = None):
    ax, lx, lax, cax = cell["ax"], cell["lanes"], cell["legend"], cell.get("cax")
    fs_tick, fs_lab, fs_txt, fs_leg = plo.FONTS_SMALL if small else plo.FONTS_LARGE
    frames = plo._pick_frames(cap["frames"], max_frames)
    wf = plo.draw_waterfall(ax, cap, frames, cols_out, span)
    status: Counter = Counter()
    lo_v, hi_v = wf["f_lo_m"] * 1e6, wf["f_hi_m"] * 1e6
    shown = [r for r in cap["regions"] if plo.region_rect(r, wf) is not None and r.f_hi > lo_v and r.f_lo < hi_v]
    for r in shown:
        s, e = box_status(r, es, tol)
        status[s] += 1
        rect = plo.region_rect(r, wf)
        if s == "settled":
            st = STYLE[entry_level(e)]
            plo.draw_box(ax, rect, st["colour"], st["lw"], alpha=0.95, ls=st["ls"] if entry_level(e) == "tie" else "-",
                         zorder=3 + RANK[entry_level(e)] * 0.1)
        else:
            st = BOX_STATUS_STYLE[s]
            plo.draw_box(ax, rect, st["colour"], st["lw"], alpha=0.85, ls=st["ls"], zorder=3.5 if s != "parked" else 3)
    plo.axes_chrome(ax, wf, small, xlabels=False)
    panel_header(ax, plo.band_title(stem, cap), [subtitle(cap, frames, span) + " · live ledger"] + ledger_tally(es, status), small)
    draw_ledger_stack(lx, es, rows, n_rows, small, dpi)
    draw_legend(lax, wrapped, fs_leg)
    if cax is not None:
        plo.draw_colorbar(ax, cax, wf["im"], small)
    return status


def ledger_key_lines() -> list[tuple[str | None, str]]:
    return [(None, "stack: one bar per entry at its channel, coloured by level; ◆ coexisting waveform, ▼ sub-channel of a split box, "
                   "✕ + hatch parked, outline only pending, plain own detection.  Boxes: level colour = explained by a settled entry, "
                   "gray = parked entry, dotted = pending, dashed = new.")]


# ------------------------------------------------------------------------------------------------ main
def _save(fig, path: Path, dpi: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        fig.savefig(path, dpi=dpi, pil_kwargs={"quality": 88, "optimize": True})
    else:
        fig.savefig(path, dpi=dpi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="capture sources (see nacw classify)")
    ap.add_argument("--report", nargs="+", default=None, help="report dir(s) holding lut_regions.csv (file mode)")
    ap.add_argument("--ledger", nargs="+", default=None, help="live mode: ledger snapshot(s) (ledger.json, or replay.json of "
                                                                 "tools/evaluate_live_replay.py); entries are matched to captures by look, else by frequency")
    ap.add_argument("--colour-by", choices=("level", "label"), default="level",
                    help="level (default): boxes by evidence level, stage lanes, legend by level; label: the earlier figure")
    ap.add_argument("--box-levels", action="store_true",
                    help="file mode, phase 6B: colour every box by its OWN level (lut_boxes.csv beside each report's lut_regions.csv) "
                         "instead of its track's, and write the tally in boxes as well as tracks")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--select", nargs="*", default=None, help="capture name patterns (regex); panel order follows the patterns")
    ap.add_argument("--out", default=str(RESULTS / "spectrograms"))
    ap.add_argument("--max-frames", type=int, default=16, help="frames per panel (evenly subsampled when the detector ran more)")
    ap.add_argument("--render-cols", type=int, default=1024)
    ap.add_argument("--texts-per-label", type=int, default=6)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--no-single", action="store_true")
    ap.add_argument("--montage", default=None, help="tile the selected captures into this file (.jpg recommended)")
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--montage-dpi", type=int, default=110)
    ap.add_argument("--title", default=None)
    ap.add_argument("--only-labelled", action="store_true", help="skip captures with no labelled track")
    ap.add_argument("--span", nargs="+", default=[], metavar="PATTERN=LO:HI",
                    help="draw only this window (MHz) of the captures whose name matches PATTERN (regex), with a finer FFT; "
                         "the lanes, legend and tally then count the tracks in view")
    ap.add_argument("--zoom", nargs="+", default=[], metavar="PATTERN=LO:HI",
                    help="as --span, but as an extra panel after the capture's full one")
    a = ap.parse_args(argv)
    if not a.report and not a.ledger:
        ap.error("give --report (file mode) or --ledger (live mode)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"], "savefig.facecolor": plo.SURFACE,
                         "figure.facecolor": plo.SURFACE})
    rows = load_rows(a.report) if a.report else {}
    box_rows = load_boxes(a.report) if (a.report and a.box_levels) else None
    led_entries, tol = load_ledger(a.ledger) if a.ledger else ([], None)
    caps = plo.collect_inputs(a.inputs, a.masks, a.cols)
    best = {}
    for stem, cap in caps:
        if stem not in best or len(cap["regions"]) > len(best[stem]["regions"]):
            best[stem] = cap
    caps = [(s, c) for s, c in caps if best[s] is c and c.get("data_path") and (s in rows or (a.ledger and not a.report))]
    if a.select:
        pats = [re.compile(s) for s in a.select]
        ranked = [(next((i for i, p in enumerate(pats) if p.search(s)), None), s, c) for s, c in caps]
        caps = [(s, c) for i, s, c in sorted((r for r in ranked if r[0] is not None), key=lambda r: r[0])]
    if not caps:
        print("nothing to plot (no capture of the inputs appears in the report)", file=sys.stderr)
        return 1
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mode = "ledger" if a.ledger else a.colour_by
    if mode == "label":
        return _main_by_label(a, caps, rows, out, plt)

    def windows(specs):
        out_ = []
        for spec in specs:
            pat, rng = spec.rsplit("=", 1)
            lo, hi = (float(x) * 1e6 for x in rng.split(":"))
            out_.append((re.compile(pat), (min(lo, hi), max(lo, hi))))
        return out_
    span_of, zooms = windows(a.span), windows(a.zoom)
    # panels: (key, stem, cap, window or None); --span replaces a capture's panel, --zoom adds one after it
    panels = []
    for stem, cap in caps:
        sp = next((w for pat, w in span_of if pat.search(stem)), None)
        panels.append((stem, stem, cap, sp))
        for pat, w in zooms:
            if pat.search(stem):
                panels.append((f"{stem}__{w[0] / 1e6:g}-{w[1] / 1e6:g}MHz", stem, cap, w))
    data = {}
    for key, stem, cap, sp in panels:
        if mode == "ledger":
            es = entries_for(led_entries, stem, cap)
            if sp:
                es = [e for e in es if entry_span(e)[1] > sp[0] and entry_span(e)[0] < sp[1]]
            data[key] = es
            c = Counter(entry_level(e) for e in es)
            print(f"{key}: {len(es)} ledger entries; " + ", ".join(f"{k} {c[k]}" for k in LEVELS if c[k]), flush=True)
        else:
            its = stage_items(cap, rows[stem], box_rows.get(stem, {}) if box_rows is not None else None)
            if sp:
                its = [it for it in its if it.f_hi > sp[0] and it.f_lo < sp[1]]
            data[key] = its
            print(f"{key}: {len(cap['regions'])} regions -> {tally_text(its)}" + (f"; {box_tally_text(its)}" if box_rows is not None else ""), flush=True)
    if a.only_labelled and mode != "ledger":
        panels = [p_ for p_ in panels if any(it.level != "detected" for it in data[p_[0]])]

    def legend_lines(key):
        if mode == "ledger":
            return ledger_legend(data[key]) + ledger_key_lines()
        return box_legend(data[key]) if box_rows is not None else stage_legend(data[key])

    def stack_of(key, cap, sp, panel_w):
        width = (sp[1] - sp[0]) if sp else cap["rate"]
        pad = width * 6.0 / (panel_w * 110)                  # about six pixels of air between neighbouring bars
        rws = stack_rows(data[key], pad)
        return rws, (max(rws.values()) + 1 if rws else 1)

    def lanes_h_for(n_rows, small):
        return n_rows * (0.11 if small else 0.13) if mode == "ledger" else len(LANES) * (0.11 if small else 0.13)

    def render(cells, pans, small, dpi, cols_out, n_show=None):
        for (key, stem, cap, sp), cell in zip(pans, cells):
            w_in = cell["legend"].get_position().width * cell["legend"].figure.get_size_inches()[0]
            fs_leg = (plo.FONTS_SMALL if small else plo.FONTS_LARGE)[3]
            wrapped = wrap_legend(legend_lines(key), w_in, fs_leg)
            if mode == "ledger":
                rws, n = stacks[key]
                draw_ledger_panel(cell, stem, cap, data[key], tol, a.max_frames, cols_out, small, dpi, wrapped, rws,
                                  max(n, (n_show or {}).get(key, n)), sp)
            else:
                draw_stage_panel(cell, stem, cap, data[key], a.max_frames, cols_out, small, a.texts_per_label, dpi, wrapped, sp)

    stacks = {}
    n_head = 3 if (mode == "ledger" or box_rows is not None) else 2      # subtitle lines above each panel
    if not a.no_single:
        for pan in panels:
            key, stem, cap, sp = pan
            fig = plt.figure()
            pw = 7.0
            if mode == "ledger":
                stacks[key] = stack_of(key, cap, sp, pw)
            n_lanes = stacks[key][1] if mode == "ledger" else None
            fs_leg = plo.FONTS_LARGE[3]
            wrapped = wrap_legend(legend_lines(key), pw, fs_leg)
            cell, = plo.grid_layout(fig, 1, 1, pw, 4.4, colorbar=True, lanes_h=lanes_h_for(n_lanes, False), legend_h=legend_height(wrapped, fs_leg),
                                    title_h=header_height(n_head, False), left=1.05, gap_x=1.05, fit_legend=True)
            render([cell], [pan], False, a.dpi, a.render_cols)
            path = out / f"{key}.png"
            _save(fig, path, a.dpi)
            plt.close(fig)
            print(f"  wrote {path}")
    if a.montage:
        n = len(panels)
        ncols = max(1, min(a.ncols, n))
        nrows = int(np.ceil(n / ncols))
        pw, ph = 5.6, 3.9
        fs_leg = plo.FONTS_SMALL[3]
        leg_h, lane_h, n_show = [], [], {}
        for r in range(nrows):
            row = panels[r * ncols:(r + 1) * ncols]
            leg_h.append(max(legend_height(wrap_legend(legend_lines(p_[0]), pw, fs_leg), fs_leg) for p_ in row))
            if mode == "ledger":
                for key, stem, cap, sp in row:
                    stacks[key] = stack_of(key, cap, sp, pw)
                deepest = max(stacks[p_[0]][1] for p_ in row)
                n_show.update({p_[0]: deepest for p_ in row})        # one row height across a montage row
                lane_h.append(lanes_h_for(deepest, True))
            else:
                lane_h.append(lanes_h_for(None, True))
        fig = plt.figure()
        cells = plo.grid_layout(fig, ncols, nrows, pw, ph, colorbar=False, top=0.7, lanes_h=lane_h, legend_h=leg_h,
                                title_h=header_height(n_head, True), left=1.05, gap_x=1.05, fit_legend=True)
        render(cells[:n], panels, True, a.montage_dpi, min(a.render_cols, 768), n_show)
        for cell in cells[n:]:
            for k in ("ax", "lanes", "legend"):
                if cell[k] is not None:
                    cell[k].axis("off")
        if mode == "ledger":
            title = a.title or "Live ledger: what each spot holds after the replay (stack per spot under each waterfall)"
        elif box_rows is not None:
            title = a.title or f"How far each detection got: every box by its own evidence level, stage lanes under each panel ({caps[0][1]['source']})"
        else:
            title = a.title or f"How far each detection got: boxes by evidence level, stage lanes under each panel ({caps[0][1]['source']})"
        fig.text(0.5, 1 - 0.22 / fig.get_size_inches()[1], title, ha="center", va="top", fontsize=10, color=plo.INK, fontweight=600)
        mpath = Path(a.montage).expanduser()
        if not mpath.is_absolute() and mpath.parent == Path("."):
            mpath = out / mpath
        _save(fig, mpath, a.montage_dpi)
        plt.close(fig)
        print(f"  wrote {mpath} ({mpath.stat().st_size / 1e6:.2f} MB)")
    return 0


def _main_by_label(a, caps, rows, out: Path, plt) -> int:
    """--colour-by label: the earlier figure (tools/plot_overlays.py's panel: one colour per label, "[decoded x]")."""
    labelled = {}
    for stem, cap in caps:
        labelled[stem] = labelled_tracks(cap, rows[stem])
        c = Counter(lab for _, lab, _ in labelled[stem] if lab != "signal")
        print(f"{stem}: {len(cap['regions'])} regions -> {len(labelled[stem])} tracks; " + (", ".join(f"{k} {v}" for k, v in c.most_common()) or "nothing labelled"), flush=True)
    if a.only_labelled:
        caps = [(s, c) for s, c in caps if any(lab != "signal" for _, lab, _ in labelled[s])]
    if not a.no_single:
        for stem, cap in caps:
            fig = plt.figure()
            (ax, lax, cax), = plo._layout(fig, 1, 1, 7.0, 4.4, colorbar=True)
            plo.draw_panel(ax, lax, stem, cap, labelled[stem], a.max_frames, a.render_cols, small=False, cax=cax, texts_per_label=a.texts_per_label)
            path = out / f"{stem}.png"
            fig.savefig(path, dpi=a.dpi)
            plt.close(fig)
            print(f"  wrote {path}")
    if a.montage:
        n = len(caps)
        ncols = max(1, min(a.ncols, n))
        nrows = int(np.ceil(n / ncols))
        fig = plt.figure()
        cells = plo._layout(fig, ncols, nrows, 5.6, 3.9, colorbar=False, top=0.7)
        for (stem, cap), (ax, lax, _) in zip(caps, cells):
            plo.draw_panel(ax, lax, stem, cap, labelled[stem], a.max_frames, min(a.render_cols, 768), small=True, texts_per_label=a.texts_per_label)
        for ax, lax, _ in cells[n:]:
            ax.axis("off")
            lax.axis("off")
        title = a.title or f"Detector boxes, LUT labels and decodes ({caps[0][1]['source']})"
        fig.text(0.5, 1 - 0.22 / fig.get_size_inches()[1], title, ha="center", va="top", fontsize=10, color=plo.INK, fontweight=600)
        mpath = Path(a.montage).expanduser()
        if not mpath.is_absolute() and mpath.parent == Path("."):
            mpath = out / mpath
        _save(fig, mpath, a.montage_dpi)
        plt.close(fig)
        print(f"  wrote {mpath} ({mpath.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
