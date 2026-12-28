"""Splitting a wide detection into possible sub-channels (PLAN 3.6), in the background of the live loop and as an
option of the file pipeline (`nacw classify --split-wide`). Since phase 11L the live loop searches the channels under always-on and
merged boxes itself where the band's records allow it (pipeline.live_emitters); what is split here are boxes that are on only now and
then, bands with a raster record that is not searched there (ISM), and snippets.

When: a box with no stage-1 candidate, a box whose attempts all failed (parked), or a box several times wider than
the widest channel of the records whose band holds it (LiveClassifier._wants_split; `split_ratio`).

How (`split_box`), on one high-resolution spectrogram of the box:
  1. the time-averaged spectrum, its floor (the quietest bins of the box or the band beside it) and the occupied
     runs (floor + occ_db), each cut at the valleys between its peaks (a dip of valley_db below the lower of two
     neighbouring peaks);
  2. raster-guided: for every library record whose band covers the box and whose channels are much narrower than it
     (a channel raster, `core.channels.centres_for` rules), a run of about one channel's width becomes that channel
     (snapped to the raster); inside a wider run only channels that stand out from both neighbours (prominence) are
     kept, so a flat wide signal (a 20 MHz Wi-Fi burst, an LTE carrier, an ATSC channel) gives none;
  3. blind: occupied runs no raster channel explains become children with their own edges;
  4. on and off times per child from the spectrogram rows: a child's window runs from its first to its last row
     above its own band's floor + on_db.
A run that covers most of the box with no valley inside is one signal: no blind child is cut from it.

Limits: at most `max_children` per split (the strongest first). In the live loop the children go through the same gate,
ledger and backlog as any detection, behind the ordinary work, with at most `max_child_work_s` of stage 1 + 2 + 3
spent on one parent's children; a child that verifies nothing leaves the ledger (the parent keeps the count in
`children`), so a wide signal never becomes a comb of unknown entries and never loses its own label.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.backend import to_host

SPLIT_WINDOW_S = 0.1          # signal looked at for one split (recordings): the last 0.1 s up to the time reached


def records_over(library: dict, f_lo: float, f_hi: float, min_ratio: float = 4.0) -> list[dict]:
    """Records whose band overlaps the box, with a channel raster and channels at least min_ratio times narrower
    than the box: [{id, spacing, offset, width}]."""
    out = []
    bw = f_hi - f_lo
    for e in library.get("entries", []):
        ras, b = e.get("raster"), e.get("bandwidth_hz")
        if not ras or not b or e.get("kind") == "cross_track":
            continue
        if not any(lo < f_hi and hi > f_lo for lo, hi in e.get("freq_ranges_hz", [])):
            continue
        width = float(b.get("nominal", b.get("max", 0.0)))
        if width <= 0 or bw < min_ratio * width:
            continue
        out.append({"id": e["id"], "spacing": float(ras["spacing_hz"]), "offset": float(ras["offset_hz"]), "width": width})
    return out


def _runs(mask: np.ndarray, close: int = 1) -> list[tuple[int, int]]:
    """[start, stop) runs of True; runs separated by at most `close` False bins are joined."""
    runs: list[list[int]] = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if runs and i - runs[-1][1] <= close:
                runs[-1][1] = j
            else:
                runs.append([i, j])
            i = j
        else:
            i += 1
    return [(a, b) for a, b in runs]


def _split_at_valleys(P: np.ndarray, a: int, b: int, valley_db: float) -> list[tuple[int, int]]:
    """Cut the run [a, b) of the spectrum P (dB) at valleys at least valley_db below both neighbouring peaks."""
    from scipy.signal import find_peaks
    seg = P[a:b]
    if len(seg) < 5:
        return [(a, b)]
    pk, _ = find_peaks(seg, prominence=valley_db)
    if len(pk) < 2:
        return [(a, b)]
    cuts = []
    for p, q in zip(pk[:-1], pk[1:]):
        v = p + int(np.argmin(seg[p:q]))
        if min(seg[p], seg[q]) - seg[v] >= valley_db:
            cuts.append(v)
    edges = [a] + [a + c for c in cuts] + [b]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def split_box(source, f_lo: float, f_hi: float, t0: float = 0.0, t1: float | None = None, library: dict | None = None,
              max_children: int = 24, occ_db: float = 6.0, valley_db: float = 6.0, on_db: float = 6.0, one_signal_frac: float = 0.7,
              min_ratio: float = 4.0, max_bins: int = 1 << 15, width_hz: float | None = None) -> tuple[list[dict], dict]:
    """Sub-channels of the box [f_lo, f_hi] over [t0, t1) of `source` (source time). Returns (children, summary);
    a child is {f_lo, f_hi, t0, dur, method, energy_db}. `width_hz` (phase 23E): the width of what is looked for, where no record's raster says it."""
    bw = f_hi - f_lo
    fc = 0.5 * (f_lo + f_hi)
    recs = records_over(library or {"entries": []}, f_lo, f_hi, min_ratio)
    res = min([r["spacing"] for r in recs] + [r["width"] for r in recs] + ([width_hz] if width_hz else []), default=bw / 128.0) / 4.0
    y, fs, ts = source.extract(fc, 1.1 * bw, 1.25, t0, t1)
    y = to_host(y)
    nfft = int(2 ** math.ceil(math.log2(max(fs / max(res, 1.0), 16))))
    nfft = int(min(nfft, max_bins, 2 ** int(math.floor(math.log2(max(len(y) // 8, 16))))))
    n_rows = len(y) // nfft
    summary = {"method": "", "res_hz": round(fs / nfft, 1), "rows": n_rows, "records": [r["id"] for r in recs]}
    if n_rows < 4:
        summary["why"] = "too little signal for a spectrogram"
        return [], summary
    X = np.fft.fftshift(np.fft.fft(y[: n_rows * nfft].reshape(n_rows, nfft) * np.hanning(nfft).astype(np.float32)[None, :], axis=1), axes=1)
    S = (np.abs(X) ** 2).astype(np.float64)
    f = fc + (np.arange(nfft) - nfft // 2) * fs / nfft
    inb = (f >= f_lo) & (f <= f_hi)
    out_b = (np.abs(f - fc) > 0.5 * bw) & (np.abs(f - fc) < 0.45 * fs)
    P = 10 * np.log10(S.mean(axis=0) + 1e-30)
    floor = float(np.percentile(P[inb], 10))
    if out_b.sum() >= 8:
        floor = min(floor, float(np.median(P[out_b])))
    idx = np.where(inb)[0]
    Pb = P[idx]
    # valleys are looked for on a spectrum smoothed to half the narrowest channel of the records (1 / 64 of the box
    # blind): a null narrower than a channel (OFDM's DC sub-carrier) is not a gap between two signals
    w_s = max(1, int(round(0.5 * min([r["width"] for r in recs] + ([width_hz] if width_hz else []), default=bw / 32.0) / (fs / nfft))))
    Ps = 10 * np.log10(np.convolve(10 ** (Pb / 10), np.ones(w_s) / w_s, mode="same") + 1e-30) if w_s > 1 else Pb
    occ = Pb > floor + occ_db
    runs = []
    for a, b in _runs(occ, close=max(1, w_s)):
        runs += _split_at_valleys(Ps, a, b, valley_db)
    df = fs / nfft
    summary.update({"floor_db": round(floor, 1), "runs": len(runs)})
    one_signal = len(runs) == 1 and (runs[0][1] - runs[0][0]) >= one_signal_frac * len(idx)
    summary["one_signal"] = bool(one_signal)
    kids: list[dict] = []
    used = np.zeros(len(idx), dtype=bool)
    # 2. raster-guided
    for r in recs:
        half = 0.5 * r["width"]
        for a, b in runs:
            lo, hi = f[idx[a]], f[idx[b - 1]] + df
            w = hi - lo
            if w <= 2.5 * r["width"]:
                lin = 10 ** (Pb[a:b] / 10)
                cen = float(np.sum(f[idx[a:b]] * lin) / np.sum(lin))
                c = r["offset"] + round((cen - r["offset"]) / r["spacing"]) * r["spacing"]
                if abs(c - cen) <= 0.5 * r["spacing"] and f_lo <= c <= f_hi:
                    kids.append({"f_lo": c - half, "f_hi": c + half, "method": f"raster:{r['id']}", "energy_db": float(Pb[a:b].max() - floor)})
                    used[a:b] = True
                continue
            if one_signal:
                continue
            k0 = math.ceil((lo + half - r["offset"]) / r["spacing"])
            k1 = math.floor((hi - half - r["offset"]) / r["spacing"])
            cs = [r["offset"] + k * r["spacing"] for k in range(k0, k1 + 1)]
            if len(cs) < 3:
                continue
            E = []
            for c in cs:
                m = (f[idx] >= c - half) & (f[idx] <= c + half)
                E.append(10 * math.log10(float(np.mean(10 ** (Pb[m] / 10)))) if m.any() else -300.0)
            for i, c in enumerate(cs):
                left = E[i - 1] if i > 0 else -300.0
                right = E[i + 1] if i + 1 < len(cs) else -300.0
                if E[i] >= floor + occ_db and E[i] - max(left, right) >= 0.5 * valley_db:
                    kids.append({"f_lo": c - half, "f_hi": c + half, "method": f"raster:{r['id']}", "energy_db": float(E[i] - floor)})
                    m = (f[idx] >= c - half) & (f[idx] <= c + half)
                    used[m] = True
    # 3. blind: runs no raster channel explains (never the single run of one wide signal)
    if not one_signal:
        for a, b in runs:
            if used[a:b].any():
                continue
            kids.append({"f_lo": float(f[idx[a]]), "f_hi": float(f[idx[b - 1]] + df), "method": "blind", "energy_db": float(Pb[a:b].max() - floor)})
    # 4. on / off times per child, from the rows of its own band
    row_s = nfft / fs
    out = []
    for k in sorted(kids, key=lambda k: (k["method"] == "blind", -k["energy_db"])):
        if any(abs(0.5 * (k["f_lo"] + k["f_hi"]) - 0.5 * (o["f_lo"] + o["f_hi"])) < 0.25 * (k["f_hi"] - k["f_lo"]) for o in out):
            continue                                     # two records on one raster point: one child
        m = (f >= k["f_lo"]) & (f <= k["f_hi"])
        if not m.any():
            continue
        rows = 10 * np.log10(S[:, m].mean(axis=1) + 1e-30)
        on = rows > np.percentile(rows, 10) + on_db if np.ptp(rows) > on_db else rows > floor + occ_db
        if not on.any():
            on = np.ones(n_rows, dtype=bool) if k["energy_db"] >= occ_db else on
        if not on.any():
            continue
        i0, i1 = int(np.argmax(on)), int(n_rows - np.argmax(on[::-1]))
        k.update({"t0": ts + i0 * row_s, "dur": (i1 - i0) * row_s, "on_frac": round(float(on.mean()), 3)})
        out.append(k)
        if len(out) >= max_children:
            break
    summary["method"] = "+".join(sorted({k["method"].split(":")[0] for k in out})) or "none"
    summary["children"] = len(out)
    return out, summary


def split_entry(live, e) -> tuple[list, dict]:
    """The live loop's splitter (LiveClassifier.splitter): cut the newest detection of entry `e` that still has IQ
    into child detections (parent = e)."""
    from .scheduler import Detection
    d = live._last_det.get(e.eid)
    if d is None or d.source is None:
        return [], {"method": "none", "why": "no IQ"}
    src = d.source
    if d.kind == "snippet":
        w0, w1 = 0.0, src.duration
    else:
        w1 = min(src.duration, max(d.end, live.now) - d.src_t0)
        w0 = max(0.0, min(d.t0 - d.src_t0, w1 - SPLIT_WINDOW_S))
    if live.cfg.iq_horizon_s is not None:
        w0 = max(w0, live.now - live.cfg.iq_horizon_s - d.src_t0)
    if w1 - w0 <= 0:
        return [], {"method": "none", "why": "IQ gone"}
    kids, summ = split_box(src, e.f_lo, e.f_hi, w0, w1, live.library, live.cfg.max_children, min_ratio=live.cfg.split_ratio)
    dets = []
    for k in kids:
        dets.append(Detection(k["f_lo"], k["f_hi"], d.src_t0 + k["t0"], max(k["dur"], 1e-4), src, d.src_t0, d.kind, d.frame,
                              max(summ["res_hz"], 1.0), d.row_s, d.frame_s, d.look, d.rate, d.fc_cap, d.data_path, d.dtype, parent=e.eid,
                              meta={"split": k["method"], "on_frac": k.get("on_frac"), "energy_db": k.get("energy_db"),
                                    "look_frame": d.meta.get("look_frame", d.frame)}))
    return dets, summ


def wants_split(row: dict, library: dict, split_ratio: float = 4.0) -> bool:
    """File pipeline: split a track that no stage labelled (`signal`, or a candidate whose stages all failed), or one
    several times wider than the widest channel of the records whose band holds it."""
    if row.get("level") in ("detected", "") or (row.get("level") == "candidate" and row.get("decode_attempts") and ":verified" not in row["decode_attempts"]
                                                and ":confirmed" not in row["decode_attempts"]):
        return True
    widest = 0.0
    for x in library["entries"]:
        if x.get("kind") != "cross_track" and "bandwidth_hz" in x and any(lo <= row["fc_hz"] <= hi for lo, hi in x.get("freq_ranges_hz", [])):
            widest = max(widest, float(x["bandwidth_hz"]["max"]) * max(1, int(x.get("raster_multiples") or 1)))
    return widest > 0 and row["bw_hz"] >= split_ratio * widest


def split_capture(stem: str, cap: dict, tracks: list, rows: list[dict], library: dict, margin: float = 0.10, attempt_decode: bool = True,
                  window_s: float = 0.5, max_children: int = 24, split_ratio: float = 4.0, pool=None) -> list[dict]:
    """`nacw classify --split-wide`: cut every qualifying track into sub-channels (split_box over the first window_s of
    its recording span) and classify each child on its own (stage 1, and the ladder with attempt_decode) over its own
    on-time. Returns extra rows (track "<parent>.<k>", the split method in `evidence`); the parent rows are untouched.
    `pool` (phase 6B round 2, pipeline.boxes.ResultPool): every child's stage results are added to it, so the parent's
    boxes can be labelled from the sub-channel events inside them (cascade.relabel_boxes)."""
    from ..core.capture import CaptureIQ
    from ..core.tracks import Region, Track, _track_stats
    from ..stage1_lut.decide import decide_v2
    from ..stage1_lut.measure import measure_track
    from . import cascade
    if not cap.get("data_path"):
        return []
    capiq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"])
    by_tid = {t.tid: t for t in tracks}
    out = []
    dec_cache: dict = {}            # fixed-channel results per (waveform, channel), shared by the children as in the cascade
    for r in rows:
        t = by_tid.get(r["track"])
        if t is None or t.forced_label or not wants_split(r, library, split_ratio):
            continue
        t0 = min(x.t0 for x in t.regions)
        kids, summ = split_box(capiq, t.f_lo, t.f_hi, t0, min(capiq.duration, t0 + window_s), library, max_children, min_ratio=split_ratio)
        r0 = t.regions[0]
        for k, c in enumerate(kids):
            reg = Region(stem, c["f_lo"], c["f_hi"], c["t0"], max(c["dur"], r0.row_s), r0.frame, r0.rate, r0.fc_cap, max(summ["res_hz"], 1.0),
                         r0.row_s, r0.frame_s)
            ct = Track(0, [reg])
            ct.core = [reg]
            _track_stats(ct, 1)
            ct.tid = f"{t.tid}.{k}"
            try:
                s = measure_track(ct, capiq)
            except Exception as ex:  # noqa: BLE001
                s = {"measured": False, "error": str(ex)[:80]}
            dn = decide_v2(ct, s, {}, library, margin)
            best, cl = cascade.apply_ladder(ct, s, dn[0], dn[1], capiq if attempt_decode else None, cache=dec_cache,
                                            alternatives=dn.alternatives, pool=pool)
            lab = cascade.label_text(cl) if (best is not None or cl.alternatives) else "signal"
            out.append({"capture": stem, "track": ct.tid, "n_regions": 1, "fc_hz": round(ct.fc, 1), "bw_hz": round(ct.bw, 1), "f_lo_hz": round(ct.f_lo, 1),
                        "f_hi_hz": round(ct.f_hi, 1), "estimate": lab, "entry": cl.entry_id if lab != "signal" else "",
                        "confidence": round(cl.confidence, 3) if lab != "signal" else "", "level": cl.level.name.lower() if lab != "signal" else "detected",
                        "integrity_bits": round(cl.integrity_bits, 1) if cl.level >= 2 else "", "verified_by": cl.verified_by[:300] if cl.level >= 2 else "",
                        "decode_attempts": ";".join(f"{w}:{lv.name.lower()}" for w, lv in cl.attempts),
                        "evidence": f"sub-channel {k} of track {t.tid} ({c['method']}, on {c.get('on_frac', '')})", "sdw_measured": bool(s.get("measured")),
                        "_region": reg, "_class": cl})
    return out
