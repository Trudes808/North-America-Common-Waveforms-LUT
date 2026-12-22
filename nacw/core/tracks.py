"""Detector regions and the tracks they form: one emission followed across frames.

Region is one detector box in one frame; build_tracks() groups regions by frequency overlap and derives the band,
duty, persistence, burst length and temporal class of each track; comb_pass() names a regular comb of receiver spurs
across the tracks of a capture. Moved unchanged from common_waveforms_look_up.py.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# =========================================================================================== regions
@dataclass
class Region:
    capture: str
    f_lo: float                 # absolute Hz
    f_hi: float
    t0: float                   # s from the start of the capture
    dur: float                  # s
    frame: int                  # frame number in the capture (512-row frames)
    rate: float                 # capture sample rate
    fc_cap: float               # capture centre frequency
    bin_hz: float               # detector frequency resolution
    row_s: float                # detector time resolution
    frame_s: float
    meta_path: Path | None = None
    ann_index: int | None = None
    det_label: str = ""
    track: int = -1

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def bw(self) -> float:
        return self.f_hi - self.f_lo


@dataclass
class Track:
    tid: int
    regions: list[Region]                 # every member region (incl. absorbed edge-flicker fragments)
    core: list[Region] = field(default_factory=list)   # the regions that define the band (before absorption)
    fc: float = 0.0
    bw: float = 0.0
    f_lo: float = 0.0
    f_hi: float = 0.0
    duty: float = 0.0            # median per-frame fraction of the frame rows covered
    persistence: float = 0.0     # fraction of analysed frames in which the track appears
    burst_s: float = 0.0         # median single-region duration
    bursts_per_frame: float = 0.0
    n_frames_total: int = 1
    temporal: str = "unknown"    # continuous | tdd | intermittent | bursty
    cut: str = ""                # "lo" / "hi" when the box touches the capture edge (bandwidth is a lower bound)
    forced_label: str = ""       # set by cross-track passes (spur comb)
    forced_evidence: str = ""
    iq: dict = field(default_factory=dict)

    @property
    def rate(self):
        return self.regions[0].rate

    @property
    def bin_hz(self):
        return self.regions[0].bin_hz

    @property
    def row_s(self):
        return self.regions[0].row_s

    @property
    def fc_cap(self):
        return self.regions[0].fc_cap


def _track_stats(t: Track, n_frames_total: int):
    # band edges: medians for a few regions; for many (a carrier whose box flickers at the edges, or a host that
    # absorbed its fragments) the 15th / 85th percentiles of the member edges, i.e. close to the union
    core = t.core or t.regions
    los = np.array([x.f_lo for x in core])
    his = np.array([x.f_hi for x in core])
    if len(los) >= 5:
        t.f_lo, t.f_hi = float(np.percentile(los, 15)), float(np.percentile(his, 85))
    else:
        t.f_lo, t.f_hi = float(np.median(los)), float(np.median(his))
    t.fc = 0.5 * (t.f_lo + t.f_hi)
    t.bw = t.f_hi - t.f_lo
    frames = defaultdict(float)
    counts = Counter()
    for r in t.regions:
        frames[r.frame] += r.dur
        counts[r.frame] += 1
    frame_s = t.regions[0].frame_s
    duties = [min(1.0, d / frame_s) for d in frames.values()]
    t.duty = float(np.median(duties))
    t.n_frames_total = max(n_frames_total, len(frames))
    t.persistence = len(frames) / t.n_frames_total
    t.burst_s = float(np.median([r.dur for r in t.regions]))
    t.bursts_per_frame = float(np.mean(list(counts.values())))
    if t.duty >= 0.85 and t.persistence >= 0.75:
        t.temporal = "continuous"
    elif t.duty >= 0.55 and t.persistence >= 0.75:
        t.temporal = "tdd"
    elif t.duty >= 0.9 and len(frames) >= 2:
        t.temporal = "sporadic_full"      # fills every frame it is seen in, but a weak carrier the detector drops in other frames
    elif t.duty < 0.55 or t.persistence < 0.5:
        t.temporal = "bursty"
    else:
        t.temporal = "intermittent"
    r0 = t.regions[0]
    cap_lo, cap_hi = r0.fc_cap - r0.rate / 2, r0.fc_cap + r0.rate / 2
    t.cut = "lo" if t.f_lo <= cap_lo + 1.01 * r0.bin_hz else ("hi" if t.f_hi >= cap_hi - 1.01 * r0.bin_hz else "")


MAX_HOST_HZ = 110e6      # no emitter below 7.2 GHz is wider than an NR carrier of 100 MHz: a wider continuous track is several
                         # emitters the detector merged, and a box inside it is a detection of its own, not its edge flicker
                         # (at 491.52 MSps one 298 MHz box over 2398-2696 MHz absorbed 1195 Bluetooth and Wi-Fi boxes)


def build_tracks(regions: list[Region], n_frames_total: int, iou_min: float = 0.5) -> list[Track]:
    """Group regions across frames by frequency overlap (IoU of the band edges), then absorb edge-flicker
    fragments (short-lived slivers touching a continuous carrier) into their host track (at most MAX_HOST_HZ wide)."""
    tracks: list[Track] = []
    for r in sorted(regions, key=lambda x: (x.fc, x.frame)):
        best, best_iou = None, 0.0
        for t in tracks:
            inter = min(t.f_hi, r.f_hi) - max(t.f_lo, r.f_lo)
            if inter <= 0:
                continue
            union = max(t.f_hi, r.f_hi) - min(t.f_lo, r.f_lo)
            iou = inter / union
            if iou > best_iou:
                best, best_iou = t, iou
        if best is not None and best_iou >= iou_min:
            best.regions.append(r)
            best.f_lo = float(np.median([x.f_lo for x in best.regions]))
            best.f_hi = float(np.median([x.f_hi for x in best.regions]))
        else:
            tracks.append(Track(len(tracks), [r], f_lo=r.f_lo, f_hi=r.f_hi))
    for t in tracks:
        t.core = list(t.regions)
        _track_stats(t, n_frames_total)
    # second pass: fragments -> continuous hosts (they join the host's regions for duty / persistence but
    # not its core, so the host's band stays that of the carrier, not of the slivers)
    hosts = [t for t in tracks if t.temporal == "continuous"]
    if hosts:
        keep = []
        for t in tracks:
            if t.temporal == "continuous":
                keep.append(t)
                continue
            bin_hz = t.bin_hz
            host = None
            for h in hosts:
                if h.bw > MAX_HOST_HZ:
                    continue
                overlap = min(h.f_hi, t.f_hi) - max(h.f_lo, t.f_lo)
                gap = -overlap
                if overlap >= 0.5 * min(h.bw, t.bw) or (gap <= 1.0 * bin_hz and t.bw <= 4 * bin_hz):
                    if t.persistence < 0.75 or t.bw <= 4 * bin_hz:
                        host = h
                        break
            if host is not None:
                host.regions.extend(t.regions)
            else:
                keep.append(t)
        tracks = keep
        for t in hosts:
            _track_stats(t, n_frames_total)
    for i, t in enumerate(tracks):
        t.tid = i
        for r in t.regions:
            r.track = i
    return tracks


def comb_pass(tracks: list[Track], manifest: dict, explained: set | None = None):
    """Cross-track: a regular comb of >= min_lines narrow persistent lines on one spacing -> spur_comb.

    `explained` holds the ids of tracks a manifest entry already explains on physical-layer evidence (an FM station
    with its pilot, a decoded carrier); they are never comb candidates. A band label alone does not protect a
    track: the bench comb runs through the 850 MHz uplink, LMR 800 and paging bands as much as through ISM 900.
    A candidate line is narrow in the mask (<= max(max_width_bins bins, max_width_hz): the detector paints a line
    6-10 bins wide), present in at least min_persistence of the frames (a weak tooth flickers in the mask) and not a
    genuinely wide emission at good SNR. The grid tolerance is at most 5 % of the spacing, the members must occupy
    at least half of the grid points they span (80 % for a comb of fewer than 2 x min_lines teeth; counted as
    distinct grid points: two tracks on one tooth are one line), and the comb must stand out against the
    background: among the lines about as persistent as its teeth (>= background_persistence_ratio x the members'
    median persistence), the densest off-grid residue window of the same width holds fewer than 1 /
    second_best_factor as many distinct lines. That last test is what a dense uplink band (a hundred narrow bursty
    tracks landing on any grid by chance) and a crowded FM band (stations on a 200 kHz raster fall into five residue
    classes of a 1 MHz grid) fail, whatever the spacing tried, while a comb whose teeth are there in every frame
    still stands out from a band full of weak detections that flicker in half the frames."""
    entries = [e for e in manifest["entries"] if e.get("kind") == "cross_track" and e.get("comb")]
    if not entries or not tracks:
        return
    e = entries[0]
    c = e["comb"]
    bin_hz = tracks[0].bin_hz
    explained = explained or set()
    w_max = max(c["max_width_bins"] * bin_hz, float(c.get("max_width_hz", 0.0)))
    min_pers = float(c.get("min_persistence", 0.5))
    sb_factor = float(c.get("second_best_factor", 2.0))
    bg_ratio = float(c.get("background_persistence_ratio", 0.8))
    min_lines = int(c["min_lines"])

    def is_narrow(t: Track) -> bool:
        if t.tid in explained or t.bw > w_max + 1e-6:
            return False
        if t.iq.get("snr_db", 0.0) >= 10.0 and t.iq.get("obw99_hz") and not t.iq.get("line") and t.iq["obw99_hz"] > w_max:
            return False          # a strong, genuinely wide emission (below 10 dB the occupied bandwidth is noise-inflated)
        return True

    def distinct(f: np.ndarray, tol: float) -> np.ndarray:
        # emission frequencies: tracks closer than tol to each other count once (two tracks on one emission)
        o = np.sort(f)
        keep = [o[0]]
        for x in o[1:]:
            if x - keep[-1] > tol:
                keep.append(x)
        return np.array(keep)

    def densest_off_grid(resid_signed: np.ndarray, tol: float) -> int:
        # the most lines any residue window of width 2 tol holds, at least 2 tol away from the grid
        o = np.sort(resid_signed[np.abs(resid_signed) > 2 * tol])
        n, j = 0, 0
        for i in range(len(o)):
            while o[i] - o[j] > 2 * tol:
                j += 1
            n = max(n, i - j + 1)
        return n

    narrow = [t for t in tracks if is_narrow(t)]
    lines = [t for t in narrow if t.persistence >= min_pers]
    if len(lines) < min_lines:
        return
    fcs = np.array([t.fc for t in lines])
    pers = np.array([t.persistence for t in lines])
    best = None
    for s0 in sorted(c["spacings_hz"], reverse=True):     # coarsest grid first: a 0.5 MHz grid trivially holds a 1 MHz comb
        if s0 < 3 * bin_hz:
            continue
        tol = min(c["tolerance_bins"] * bin_hz, 0.05 * s0)
        for i in range(len(fcs)):
            s, f0 = float(s0), float(fcs[i])
            members = np.array([], dtype=int)
            # the real spacing is rarely the nominal value (a 1.003 MHz comb drifts off a 1.000 MHz grid after
            # a dozen lines): refine spacing and origin by least squares on the members, twice
            for _ in range(3):
                k = np.round((fcs - f0) / s)
                resid = np.abs(fcs - f0 - k * s)
                members = np.where(resid <= tol)[0]
                if len(members) < 3:
                    break
                km = k[members]
                if np.ptp(km) == 0:
                    break
                A = np.vstack([np.ones(len(km)), km]).T
                f0, s = np.linalg.lstsq(A, fcs[members], rcond=None)[0]
                if abs(s - s0) > 0.02 * s0:          # refuse to wander to a different grid
                    s, f0 = float(s0), float(fcs[i])
                    break
            if len(members) < min_lines:
                continue
            k = np.round((fcs - f0) / s)
            resid = np.abs(fcs - f0 - k * s)
            points = len(set(k[members].astype(int).tolist()))
            # the background a comb must stand out from: lines about as persistent as its teeth (a busy uplink band
            # is full of weak detections that flicker in half the frames; the comb's teeth are there in every frame)
            pers_m = float(np.median([lines[j].persistence for j in members]))
            fcs_u = distinct(fcs[pers >= bg_ratio * pers_m], tol)
            ku = np.round((fcs_u - f0) / s)
            n_second = densest_off_grid(fcs_u - f0 - ku * s, tol)
            if points < min_lines or points < sb_factor * n_second + 1:
                continue          # no more lines on the grid than on the densest off-grid residue: background, not a comb
            span_steps = int(np.ptp(k[members])) + 1
            fill_min = c.get("min_fill_small", 0.8) if points < 2 * min_lines else c.get("min_fill", 0.5)
            if points / span_steps < fill_min:
                continue          # a few lines far apart on a flexible grid are not a comb (a short comb must be nearly gap-free)
            # a finer grid trivially holds every coarser comb plus any stray line: it replaces a coarser candidate
            # only when it explains clearly more lines (the 1 MHz comb with one extra line at a half step stays 1 MHz)
            if best is None or (points > best[1] if s0 == best[5] else points >= 1.5 * best[1]):
                best = (s, points, members, float(np.median(resid[members])), f0, s0, tol, n_second)
    if best is None:
        return
    s, points, members, res, f0, s0, tol, n_second = best
    n = len(members)
    tag = f"{s0 / 1e6:g}MHz" if abs(s - s0) <= 0.005 * s0 else f"{s / 1e6:.4g}MHz"
    for j in members:
        t = lines[j]
        t.forced_label = f"{e['label']}_{tag}"
        t.forced_evidence = (f"{n} persistent lines <= {w_max / 1e3:.0f} kHz wide on {points} points of a {s / 1e6:.4f} MHz grid "
                             f"(nominal {s0 / 1e6:g} MHz; median residual {res / 1e3:.1f} kHz; densest off-grid residue holds {n_second})")
    # the same lines flicker in and out of the mask in other frames: narrow tracks on the grid that recur in
    # at least a quarter of the frames are the comb too (a hopper revisits one channel far less often)
    for t in narrow:
        if t.forced_label or t.persistence < 0.5 * min_pers:
            continue
        k = round((t.fc - f0) / s)
        if abs(t.fc - f0 - k * s) <= tol:
            t.forced_label = f"{e['label']}_{tag}"
            t.forced_evidence = f"intermittent narrow line on the {s / 1e6:.4f} MHz comb grid ({n} persistent lines), persistence {t.persistence:.2f}"
