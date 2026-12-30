"""Stage 1, band score (the v1 look-up): how well a track's band, width, raster, timing and PSD shape fit one entry.

score_entry() runs the band gate, bandwidth, temporal class, burst length, channel raster / plan and spectral-shape
tests of one library entry against one track and returns a Match (confidence, verified features, evidence);
decide() picks the label of the band-only look-up, or names the tie (Decision.alternatives, at most MAX_ALTERNATIVES)
when it cannot separate two or three labels. iq_features() measures the in-band PSD shape, 99 % width, centroid and
grid pilots the tests use. Moved unchanged from common_waveforms_look_up.py; the tie set is phase 2C.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.capture import Piece
from ..core.tracks import Track


def pilot_grids_from_manifest(manifest: dict) -> list[dict]:
    out = []
    for e in manifest["entries"]:
        for g in e.get("pilot_grids", []) or []:
            out.append({"tag": e["id"], "grid_offset": float(g["grid_offset_hz"]), "spacing": float(g["spacing_hz"]),
                        "pilot_offset": float(g["pilot_offset_hz"]), "band": (float(g["band_hz"][0]), float(g["band_hz"][1]))})
    return out


DEVICE_SAMPLES = 1 << 16           # a piece of a recording shorter than this is measured faster on the host


def _on_device(count: int) -> bool:
    """The band score's spectra are made where the rest of stage 1 runs (measure_batch.extract_backend: CuPy or NumPy; the legacy engine: NumPy)."""
    from .measure_batch import extract_backend
    return count >= DEVICE_SAMPLES and extract_backend() == "cupy"


def iq_features(track: Track, data_path: Path, dtype: str, pilot_grids: list[dict] | None = None) -> dict:
    """In-band spectral shape of a track from the capture IQ: flatness, crest, pilot spike, 99 % OBW, SNR,
    and pilot carriers found at the positions a channel grid prescribes (ATSC)."""
    r0 = min(track.regions, key=lambda r: r.frame)
    rate = track.rate
    span = max(min(r0.dur, 0.02), 64 / rate)
    start = int(r0.t0 * rate)
    count = int(span * rate)
    if count < 256:
        # tiny burst: widen to its 512-row frame neighbourhood around the burst
        start = max(0, start - 256)
        count = max(count + 512, 2048)
    x = Piece(data_path, dtype, start, count, rate, track.fc_cap, _on_device(count))
    if x.n < 256:
        return {}
    want_bin = max(track.bw / 48.0, rate / 2 ** 20)
    nfft = int(2 ** math.ceil(math.log2(rate / want_bin)))
    nfft = int(min(max(nfft, 256), 2 ** 20, 1 << int(math.floor(math.log2(x.n)))))
    p = x.psd(nfft)
    bin_hz = rate / nfft
    f = p.f
    i0, i1 = p.between(track.f_lo, track.f_hi)
    if i1 - i0 < 8:
        return {}
    floor = p.floor()
    pin = p.values(i0, i1)
    n_in = len(pin)
    central = pin[int(0.1 * n_in): max(int(0.9 * n_in), int(0.1 * n_in) + 4)]
    med = float(np.median(pin))
    feats = {"psd_nfft": nfft, "psd_bin_hz": bin_hz, "snr_db": round(med - floor, 1),
             "flatness_db": round(float(np.std(central)), 2), "crest_db": round(float(np.max(pin) - med), 1)}
    # ATSC 8-VSB pilot: spike near the lower channel edge. The detector box of a channel cut by the capture
    # edge may start below the channel, so search the lower half of such a box (else the lowest 15 %).
    frac = 0.5 if track.cut == "hi" else 0.15
    low = pin[: max(3, int(frac * n_in))]
    k = int(np.argmax(low))
    neigh = np.concatenate([low[max(0, k - 6): max(0, k - 2)], low[k + 3: k + 7]])
    pilot_rel = float(low[k] - (np.median(neigh) if len(neigh) else med))
    feats["pilot_db"] = round(pilot_rel, 1)
    feats["pilot_offset_hz"] = round(float(f[i0 + k] - track.f_lo), 0)
    above = pin[k + 4:]
    flat_above = float(np.std(above[int(0.1 * len(above)): max(int(0.9 * len(above)), int(0.1 * len(above)) + 4)])) if len(above) >= 12 else feats["flatness_db"]
    feats["flatness_above_pilot_db"] = round(flat_above, 2)
    # 99 % occupied bandwidth and power centroid of the emission that contains the box: look at the band
    # plus a margin, keep the contiguous run of bins above the floor that overlaps the box, then integrate.
    # The box edges from a mask are quantised and flicker; the PSD gives the centre to a few kHz.
    margin = max(0.25 * track.bw, 2 * track.bin_hz)
    s0, s1 = p.between(track.f_lo - margin, track.f_hi + margin)
    if s1 - s0 >= 8:
        ps, fsel = p.values(s0, s1), f[s0:s1]
        thr = floor + max(3.0, 0.3 * max(feats["snr_db"], 0.0))
        above = ps > thr
        box = (fsel >= track.f_lo) & (fsel <= track.f_hi)
        if above.any() and box.any():
            # start from the strongest bin inside the box and grow while above threshold
            k0 = int(np.argmax(np.where(box, ps, -np.inf)))
            if above[k0]:
                # grow from the peak while above threshold, but stop at a valley: once the PSD has dropped
                # >= 6 dB from its running minimum and rises again, the next bin belongs to a neighbour
                # (adjacent FM stations 200 kHz apart are contiguous above the floor but have a valley between)
                a, vmin = k0, ps[k0]
                while a > 0 and above[a - 1]:
                    if ps[a - 1] > vmin + 6.0:
                        break
                    a -= 1
                    vmin = min(vmin, ps[a])
                b, vmin = k0, ps[k0]
                while b < len(ps) - 1 and above[b + 1]:
                    if ps[b + 1] > vmin + 6.0:
                        break
                    b += 1
                    vmin = min(vmin, ps[b])
                run = slice(a, b + 1)
                lin = np.clip(10 ** (ps[run] / 10) - 10 ** (floor / 10), 0, None)
                if lin.sum() > 0:
                    fs = fsel[run]
                    c = np.cumsum(lin) / lin.sum()
                    lo = fs[int(np.searchsorted(c, 0.005))]
                    hi = fs[min(int(np.searchsorted(c, 0.995)), len(fs) - 1)]
                    feats["obw99_hz"] = round(float(hi - lo), 0)
                    feats["fc_iq_hz"] = round(float(np.sum(fs * lin) / lin.sum()), 1)
                    feats["line"] = bool(hi - lo <= 4 * bin_hz)     # a carrier / spur: a few PSD bins wide
                    feats["obw_reliable"] = bool(a > 0 and b < len(ps) - 1)   # the run ended inside the window
    # pilot carriers on a known channel grid (ATSC 8-VSB: lower channel edge + 309.441 kHz), resolved at <= 6 kHz
    hits = []
    for g in pilot_grids or []:
        if not (g["band"][0] <= track.fc <= g["band"][1]) and not (g["band"][0] <= track.f_lo <= g["band"][1] or g["band"][0] <= track.f_hi <= g["band"][1]):
            continue
        nfft_p = int(min(2 ** 20, 2 ** math.ceil(math.log2(rate / 6.0e3))))
        if nfft_p > x.n:
            nfft_p = 1 << int(math.floor(math.log2(x.n)))
        pp = p if nfft_p == nfft else x.psd(nfft_p)
        k0 = math.ceil((track.f_lo - g["grid_offset"] - g["pilot_offset"]) / g["spacing"])
        k1 = math.floor((track.f_hi - g["grid_offset"] - g["pilot_offset"]) / g["spacing"])
        for k in range(k0, k1 + 1):
            f_p = g["grid_offset"] + k * g["spacing"] + g["pilot_offset"]
            win, ref = pp.between(f_p - 15e3, f_p + 15e3), pp.between(f_p + 80e3, f_p + 500e3)           # flat in-band data just above the pilot
            if win[1] > win[0] and ref[1] - ref[0] >= 4 and pp.values(*win).max() - np.median(pp.values(*ref)) >= 8.0:
                hits.append((g["tag"], round(f_p / 1e6, 4)))
    if pilot_grids:
        feats["pilots"] = hits
    # spectral shape verdict
    if feats["snr_db"] < 3:
        shape = "weak"
    elif feats["pilot_db"] >= 8 and min(feats["flatness_db"], feats["flatness_above_pilot_db"]) <= 4.5:
        shape = "flat_top_pilot"
    elif feats["flatness_db"] <= 3.0:
        shape = "flat_top"
    elif feats["crest_db"] >= 6 or feats["flatness_db"] >= 5:
        shape = "peaked"
    else:
        shape = "flat_top"
    feats["shape"] = shape
    return feats


# =========================================================================================== scoring
@dataclass
class Match:
    entry: dict
    conf: float
    verified: set
    evidence: list
    requires_ok: bool
    eligible: bool | None = None        # could this record be labelled alone (set by decide)
    free: float | None = None           # a record with `grid: preferred`, off its raster: the confidence it would have on it (decide.asked_at)

    @property
    def label(self) -> str:
        return self.entry["label"]


class Decision(tuple):
    """What a stage-1 decision returns: the tuple (best, matches, why) the callers unpack, as before, plus
    `alternatives`: when the rule could not separate two or three records, best is None and `alternatives` holds them
    (the best eligible record and every record that blocks it, in confidence order); otherwise it is empty."""

    def __new__(cls, best, matches, why, alternatives=()):
        self = super().__new__(cls, (best, matches, why))
        self.alternatives = list(alternatives)
        return self

    @property
    def best(self):
        return self[0]

    @property
    def matches(self):
        return self[1]

    @property
    def why(self) -> str:
        return self[2]


def _gauss(d: float, s: float, floor: float = 0.0) -> float:
    return max(floor, math.exp(-(d / max(s, 1e-9)) ** 2))


def score_entry(t: Track, e: dict) -> Match | None:
    ev: list[str] = []
    verified: set = set()
    conf = 1.0
    merged_n = 0
    grid = 1.0                          # what the raster and the channel list took from the confidence
    pilots = [f for tag, f in t.iq.get("pilots", []) if tag == e["id"]] if e.get("pilot_grids") else []
    # ---- 1. band gate -----------------------------------------------------------------------
    if e.get("relative_to_capture_center"):
        off = t.fc - t.fc_cap
        if abs(off) > 1.5 * t.bin_hz:
            return None
        ev.append(f"offset from capture centre {off / 1e3:+.1f} kHz")
        bins = t.bw / t.bin_hz
        bb = e.get("bandwidth_bins", {"min": 1, "max": 4})
        if bins > bb["max"] + 0.5:
            return None
        verified.add("bandwidth")
        ev.append(f"width {bins:.1f} bins")
    else:
        if e.get("kind") == "cross_track":
            return None
        bw = e["bandwidth_hz"]
        # a box cut by the capture edge: its width is a lower bound and its centre is unknown; estimate
        # the centre from the visible edge and the entry's nominal width
        fc_eval = t.fc
        bw_eval = t.bw
        bw_from_iq = False
        if t.cut == "hi":
            fc_eval = t.f_lo + 0.5 * bw["nominal"]
        elif t.cut == "lo":
            fc_eval = t.f_hi - 0.5 * bw["nominal"]
        elif t.iq.get("fc_iq_hz") and t.iq.get("snr_db", 0.0) >= 6.0 and t.iq.get("obw_reliable"):
            # the PSD centroid / 99 % width of the emission are far more precise than quantised mask edges;
            # an emission much narrower than its box (a spur line inside a 3-bin box) is judged by its true width.
            # (not used when the PSD run reached the edge of the analysis window: it then includes a neighbour)
            if t.iq.get("obw99_hz", t.bw) <= 2.5 * t.bw:
                bw_eval = float(t.iq["obw99_hz"])
                fc_eval = float(t.iq["fc_iq_hz"])
                bw_from_iq = True
                ev.append(f"IQ centroid {fc_eval / 1e6:.4f} MHz, OBW99 {bw_eval / 1e3:.0f} kHz" + (" (line, far narrower than its box)" if bw_eval < 0.25 * t.bw else ""))
        if bw["nominal"] < t.bin_hz and not t.cut and not e.get("band_exclusive"):
            # a sub-bin box cannot be told from other narrow emitters by its width; in an exclusive band the
            # allocation itself identifies the service, elsewhere the estimate is weaker
            conf *= 0.85
            ev.append("below the frequency resolution of this capture")
        tol = max(t.bin_hz, 0.02 * t.bw)
        if t.cut:
            inside = any(lo - tol <= fc_eval <= hi + tol for lo, hi in e["freq_ranges_hz"])
            partial = inside
        else:
            inside = any(lo - tol <= t.f_lo and t.f_hi <= hi + tol for lo, hi in e["freq_ranges_hz"])
            partial = any(lo <= t.fc <= hi for lo, hi in e["freq_ranges_hz"])
        if not inside and not partial:
            return None
        if not inside:
            conf *= 0.8
            ev.append("band edge crosses the allocation")
        # ---- 2. bandwidth ---------------------------------------------------------------------
        slack = max(2.0 * t.bin_hz, 0.10 * bw["nominal"])
        ras = e.get("raster")
        merged_n = 0
        # A box running edge to edge of the capture is a detector fill, not a channel, and so is a box that the
        # pilot rule below would otherwise rescue although it is many times the widest box the service can
        # produce. Only a narrow look that lies entirely inside the allocation may be filled edge to edge by a
        # real emission (2026-11-16: the native-geometry M12-S painted 490 MHz of the 4-496 MHz look in every
        # frame and two real TV pilots inside that fill made it an ATSC_TV label). Quantised narrow boxes (a
        # 12.5 kHz channel spanning several coarse bins) are not touched: the width rule below handles them.
        cap_lo, cap_hi = t.fc_cap - t.rate / 2, t.fc_cap + t.rate / 2
        whole_capture_inside = any(lo - tol <= cap_lo and cap_hi <= hi + tol for lo, hi in e["freq_ranges_hz"])
        widest = bw["max"] * max(1, int(e.get("raster_multiples") or 1))
        edge_to_edge = t.f_lo <= cap_lo + 1.01 * t.bin_hz and t.f_hi >= cap_hi - 1.01 * t.bin_hz
        if not whole_capture_inside and (edge_to_edge or (pilots and t.bw > 4.0 * widest)):
            return None
        if ras and e.get("raster_multiples") and not t.cut and t.bw > bw["max"]:
            # adjacent channels merged into one box (e.g. three 6 MHz TV channels): accept n x spacing when the
            # lower edge sits on a channel edge of the grid (box width, not the PSD width, which may run on
            # into contiguous neighbours)
            sp = ras["spacing_hz"]
            n_ch = int(round(t.bw / sp))
            edge0 = ras["offset_hz"] - 0.5 * sp
            d_edge = abs((t.f_lo - edge0) - round((t.f_lo - edge0) / sp) * sp)
            if 2 <= n_ch <= int(e["raster_multiples"]) and abs(t.bw - n_ch * sp) <= max(2.5 * t.bin_hz, 0.08 * sp) and d_edge <= max(1.5 * t.bin_hz, 0.03 * sp):
                merged_n = n_ch
                bw_eval, bw_from_iq = t.bw, False
        if pilots:
            # pilot carriers at grid positions identify the waveform regardless of how the box came out
            # (merged channels, overshooting edges, cut by the capture edge); bandwidth is verified in step 6
            ev.append(f"box {t.bw / 1e6:.2f} MHz spans {max(1, int(round(t.bw / (e['pilot_grids'][0]['spacing_hz']))))} channel(s)")
        elif t.cut:
            if t.bw > bw["max"] + slack and not (merged_n or whole_capture_inside):
                return None
            conf *= 0.9
            ev.append(f"cut at the capture {t.cut} edge: visible {t.bw / 1e3:.0f} kHz, centre assumed {fc_eval / 1e6:.4g} MHz")
            if whole_capture_inside and e.get("band_exclusive"):
                verified.add("bandwidth")   # everything the receiver sees lies inside this exclusive allocation
                ev.append("the whole capture span lies inside the allocation")
        elif merged_n:
            verified.add("bandwidth")
            fc_eval = t.f_lo + 0.5 * merged_n * ras["spacing_hz"]   # not a channel centre; skip the raster test below
            ev.append(f"{merged_n} adjacent {ras['spacing_hz'] / 1e6:g} MHz channels merged into one box ({bw_eval / 1e6:.2f} MHz), lower edge on the channel grid")
        else:
            # the TRUE width is an interval: a mask box is quantised to bins and each edge may be one bin
            # generous (a 12 kHz NBFM channel at 24 kHz bins shows as a 1-3 bin box); a PSD width is +-10 %
            if bw_from_iq and t.iq.get("line"):
                w_lo, w_hi = 0.9 * bw_eval, 1.1 * bw_eval                       # a spectral line: its width is known
            elif bw_from_iq:
                # the 99 % power width depends on modulation depth (an FM station can measure 80 kHz in a quiet
                # passage): the true width lies between the OBW and the detector box
                w_lo, w_hi = 0.9 * bw_eval, max(1.1 * bw_eval, t.bw + 0.5 * t.bin_hz)
            elif bw_eval <= 3.0 * t.bin_hz:
                w_lo, w_hi = 0.0, bw_eval + 0.5 * t.bin_hz          # a 1-3 bin box: anything up to its width
            else:
                w_lo, w_hi = bw_eval - 2.5 * t.bin_hz, bw_eval + 0.5 * t.bin_hz
            if w_lo <= bw["max"] and w_hi >= bw["min"]:
                verified.add("bandwidth")
            else:
                d = (bw["min"] - w_hi) if w_hi < bw["min"] else (w_lo - bw["max"])
                f = _gauss(d, slack)
                if f < 0.25:
                    return None
                conf *= f
        if not t.cut:
            ev.append(f"bw {bw_eval / 1e3:.0f} kHz vs {bw['min'] / 1e3:.0f}-{bw['max'] / 1e3:.0f}")
        sets = e.get("bandwidth_sets_hz")
        if sets and not t.cut:
            ok = any(lo <= w_hi + slack and hi >= w_lo - slack for lo, hi in sets)
            if ok:
                ev.append("bw in an allowed channel-width set")
            else:
                conf *= 0.35
                verified.discard("bandwidth")
                ev.append("bw outside every channel-width set")
    # ---- 3. temporal ----------------------------------------------------------------------------
    cls = t.temporal
    want = e["temporal"]
    table = {
        "continuous": {"continuous": 1.0, "sporadic_full": 0.8, "tdd": 0.7, "intermittent": 0.45, "bursty": 0.15},
        "bursty": {"bursty": 1.0, "intermittent": 0.85, "sporadic_full": 0.5, "tdd": 0.4, "continuous": 0.15},
        "tdd": {"tdd": 1.0, "continuous": 0.85, "sporadic_full": 0.8, "intermittent": 0.7, "bursty": 0.3},
        "either": {"bursty": 1.0, "intermittent": 1.0, "sporadic_full": 1.0, "tdd": 1.0, "continuous": 1.0},
    }[want]
    f = table.get(cls, 0.5)
    conf *= f
    if (want == "continuous" and cls in ("continuous", "sporadic_full")) or (want == "bursty" and cls in ("bursty", "intermittent")) \
            or (want == "tdd" and cls in ("tdd", "continuous", "sporadic_full")) or want == "either":
        verified.add("temporal")
    ev.append(f"{cls} (duty {t.duty:.2f}, persistence {t.persistence:.2f})")
    # ---- 4. burst duration ------------------------------------------------------------------------
    b = e.get("burst_s")
    frame_s = t.regions[0].frame_s
    if b and cls != "continuous" and want != "tdd":
        if t.row_s > 2 * b["max"]:
            ev.append("burst length below the time resolution")
        elif t.burst_s >= 0.9 * frame_s:
            # a transmission longer than the 21 ms frame shows as whole-frame regions: its true length is unknown
            if b["max"] >= 0.9 * frame_s:
                verified.add("burst")
                ev.append("bursts span whole frames (length >= frame)")
            else:
                conf *= _gauss(frame_s - b["max"], 2 * max(2.0 * t.row_s, 0.25 * b["max"]), 0.3)
                ev.append(f"bursts span whole frames but the entry's bursts are <= {b['max'] * 1e3:.2f} ms")
        else:
            tol_lo = max(2.0 * t.row_s, 0.25 * b["min"])
            tol_hi = max(2.0 * t.row_s, 0.25 * b["max"])
            if b["min"] - tol_lo <= t.burst_s <= b["max"] + tol_hi:
                verified.add("burst")
                ev.append(f"burst {t.burst_s * 1e3:.2f} ms ok")
            else:
                d, tol = ((b["min"] - t.burst_s), tol_lo) if t.burst_s < b["min"] else ((t.burst_s - b["max"]), tol_hi)
                conf *= _gauss(d, 2 * tol, 0.3)
                ev.append(f"burst {t.burst_s * 1e3:.2f} ms vs {b['min'] * 1e3:.2f}-{b['max'] * 1e3:.2f} ms")
    # ---- 5. channel raster / channel plan -----------------------------------------------------------
    ras = e.get("raster")
    chans = e.get("channel_centers_hz")
    fc_grid = fc_eval if not e.get("relative_to_capture_center") else t.fc
    grid_checked = False
    if merged_n or pilots:
        verified.add("raster")          # merged box: lower edge already on the grid; pilots: grid positions verified
        ras = None
        chans = None if pilots else chans
    if ras:
        spacing, off = ras["spacing_hz"], ras["offset_hz"]
        if t.bin_hz <= spacing / 3.0:
            grid_checked = True
            if ras.get("more_offsets_hz"):          # one service on several plans of the same spacing (TV below and above 88, 216 MHz)
                off = min([off, *map(float, ras["more_offsets_hz"])], key=lambda o: abs(fc_grid - o - round((fc_grid - o) / spacing) * spacing))
            k = round((fc_grid - off) / spacing)
            d = abs(fc_grid - (off + k * spacing))
            tol = max(1.5 * t.bin_hz, spacing / 20.0)
            if d <= tol:
                verified.add("raster")
                ev.append(f"on the {spacing / 1e3:g} kHz raster ({d / 1e3:.1f} kHz off)")
            else:
                grid *= _gauss(d - tol, 2 * tol, 0.15)
                ev.append(f"off raster by {d / 1e3:.1f} kHz")
    if chans:
        chans_arr = np.asarray(chans, dtype=float)
        sep = float(np.min(np.diff(np.sort(chans_arr)))) if len(chans_arr) > 1 else 10 * t.bin_hz
        if t.bin_hz <= sep / 3.0 or len(chans_arr) == 1:
            j = int(np.argmin(np.abs(chans_arr - fc_grid)))
            d = abs(fc_grid - chans_arr[j])
            tol = e.get("channel_tolerance_hz") or max(1.5 * t.bin_hz, 0.03 * max(bw_eval, e["bandwidth_hz"]["nominal"]))
            if d <= tol:
                verified.add("channels")
                if not grid_checked:
                    grid_checked = True
                ev.append(f"channel {chans_arr[j] / 1e6:.4g} MHz ({d / 1e3:.1f} kHz off)")
            elif not ("raster" in verified):
                grid *= _gauss(d - tol, 2 * tol, 0.15)
                ev.append(f"nearest channel {chans_arr[j] / 1e6:.4g} MHz is {d / 1e3:.0f} kHz away")
    if "raster" in verified and "channels" not in verified and chans:
        # LoRa-style: raster OR channel list satisfies the grid requirement
        verified.add("channels")
    if "channels" in verified and ras and "raster" not in verified:
        verified.add("raster")
    conf *= grid
    # ---- 6. spectral shape (IQ) -----------------------------------------------------------------------
    sig = e.get("iq_signature", "any")
    if pilots:
        # pilot carriers exactly where the channel plan puts them: decisive for the waveform AND the grid,
        # whatever the box looks like (merged channels, box cut by the capture edge, overshooting edges)
        verified.update({"iq", "bandwidth", "raster", "channels"})
        ev.append(f"{len(pilots)} pilot carrier(s) on the channel grid at {', '.join(f'{p:.3f}' for p in pilots[:6])} MHz")
        sig = "any"
    elif e.get("pilot_grids") and t.iq.get("snr_db", 0.0) >= 8.0 and "pilots" in t.iq and not t.cut:
        conf *= 0.9                      # strong, resolved, yet no pilot: ATSC 3.0 (no pilot) or something else
        ev.append("no pilot carrier found on the channel grid")
    if t.iq and t.iq.get("shape") not in (None, "weak") and sig not in ("any", "pulsed", "chirp"):
        shape = t.iq["shape"]
        # OFDM / VSB carriers really are flat-topped, so "peaked" contradicts them; analog shapes vary
        # with modulation depth (a 20 ms WFM average can look flat), so a flat reading only mildly
        # contradicts a "peaked" expectation
        if sig == "flat_top":
            f = {"flat_top": 1.0, "flat_top_pilot": 0.9, "peaked": 0.6}.get(shape, 0.8)
        elif sig == "flat_top_pilot":
            f = {"flat_top_pilot": 1.0, "flat_top": 0.9, "peaked": 0.6}.get(shape, 0.8)
        else:  # peaked
            f = {"peaked": 1.0, "flat_top": 0.8, "flat_top_pilot": 0.7}.get(shape, 0.8)
        conf *= f
        if f >= 0.9:
            verified.add("iq")
            if t.cut and (sig == "flat_top_pilot" and shape == "flat_top_pilot" or e.get("band_exclusive")):
                verified.add("bandwidth")   # the pilot (or the exclusive band + matching shape) identifies the waveform although the box is cut
        ev.append(f"PSD {shape} (flatness {t.iq['flatness_db']} dB, crest {t.iq['crest_db']} dB"
                  + (f", pilot {t.iq['pilot_db']} dB at +{t.iq['pilot_offset_hz'] / 1e3:.0f} kHz" if shape == "flat_top_pilot" else "") + ")")
    # ---- 7. priors ------------------------------------------------------------------------------------
    if not e.get("band_exclusive"):
        conf *= 0.92
    if e.get("tier") == "B":
        conf *= 0.97
    req_ok = all(r in verified for r in e.get("requires", []))
    return Match(e, conf, verified, ev, req_ok, free=conf / grid if grid < 1.0 and e.get("grid") == "preferred" else None)


THRESH = {"A": 0.75, "B": 0.85}
MAX_ALTERNATIVES = 3    # a tie among more records than this stays unlabelled ("ambiguous among N"); decide_v2 too


def decide(t: Track, manifest: dict, margin: float = 0.10) -> Decision:
    """The band-only rule: (best or None, matches, why), plus `.alternatives` when the best eligible record cannot be
    separated from records of other labels within the margin (best is then None, as before): the best and one record
    per blocking label (its highest scoring), at most MAX_ALTERNATIVES, in confidence order."""
    if t.forced_label:
        e = next(x for x in manifest["entries"] if x.get("kind") == "cross_track")
        fake = dict(e)
        fake["label"] = t.forced_label
        return Decision(Match(fake, 0.95, {"comb"}, [t.forced_evidence], True, eligible=True), [], "ok")
    matches = [m for m in (score_entry(t, e) for e in manifest["entries"]) if m is not None]
    matches.sort(key=lambda m: -m.conf)
    eligible = [m for m in matches if m.requires_ok and m.entry["tier"] in THRESH and m.conf >= THRESH[m.entry["tier"]]]
    for m in matches:
        m.eligible = any(m is x for x in eligible)
    if not eligible:
        why = "no entry passes" if not matches else f"best {matches[0].label} {matches[0].conf:.2f}" + ("" if matches[0].requires_ok else " (required features unverified)")
        return Decision(None, matches, why)
    # specific entries beat catch-alls
    eligible.sort(key=lambda m: (m.entry.get("catch_all", False), -m.conf))
    best = eligible[0]

    def blocks(m) -> bool:
        if m.label == best.label or m is best:
            return False
        return (best.entry.get("catch_all") or not m.entry.get("catch_all")) and m.conf >= best.conf - margin and m.entry["tier"] in THRESH

    if not any(blocks(m) for m in matches):
        return Decision(best, matches, "ok")
    alts = [best]
    for m in matches:                                   # confidence order: the first record of each label is its best
        if blocks(m) and all(m.label != a.label for a in alts):
            alts.append(m)
    alts.sort(key=lambda m: -m.conf)
    names = " vs ".join(f"{m.label} {m.conf:.2f}" for m in alts)
    if len(alts) > MAX_ALTERNATIVES:
        return Decision(None, matches, f"ambiguous among {len(alts)}: {names}")
    return Decision(None, matches, f"ambiguous: {names}", alts)
