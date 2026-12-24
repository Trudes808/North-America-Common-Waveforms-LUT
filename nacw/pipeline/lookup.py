"""The band-only look-up (v1): label detector tracks from their band, width, raster, timing and PSD shape alone.

run_capture() builds the tracks of one capture, measures their in-band PSD when the recording is at hand, decides
every track against the band-plan view of the library (core.library.load_manifest), runs the spur-comb pass and
returns one row per track (lookup_regions.csv); annotate_v1() writes a row's estimate into a SigMF annotation. CLI:
`nacw lookup`. Moved unchanged from common_waveforms_look_up.py. Since phase 2C a track whose look-up ties two or three
labels is labelled with all of them, "~A|B" (entry and confidence of the first, `alternatives` column, nacw:alternatives).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from ..core.annotation import DETECTIONS, label_fields
from ..core.sigmf_io import ALTERNATIVES_SEP, ESTIMATE_PREFIX
from ..core.tracks import Track, build_tracks, comb_pass
from ..stage1_lut.band_score import decide, iq_features, pilot_grids_from_manifest

VERSION = "common_waveforms_look_up.py 1.0 (ARGUS-RFAI-Dataset)"


def run_capture(stem: str, cap: dict, manifest: dict, use_iq: bool, margin: float, max_iq_tracks: int = 400) -> tuple[list[Track], list[dict]]:
    tracks = build_tracks(cap["regions"], cap["n_frames"])
    if use_iq and cap.get("data_path") and len(tracks) <= max_iq_tracks:
        grids = pilot_grids_from_manifest(manifest)
        for t in tracks:
            try:
                t.iq = iq_features(t, cap["data_path"], cap["dtype"], grids)
            except Exception as ex:  # noqa: BLE001
                t.iq = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
    # tracks that a manifest entry already explains with high confidence are not comb candidates
    explained = set()
    for t in tracks:
        best, _, _ = decide(t, manifest, margin)
        if best and best.conf >= 0.9:
            explained.add(t.tid)
    comb_pass(tracks, manifest, explained)
    rows = []
    for t in tracks:
        dn = decide(t, manifest, margin)
        best, matches, why = dn
        alts = dn.alternatives
        lead = best or (alts[0] if alts else None)                      # a tie: entry and confidence of its first record
        est = (ESTIMATE_PREFIX + best.label) if best else (ESTIMATE_PREFIX + ALTERNATIVES_SEP.join(m.label for m in alts) if alts else "signal")
        top = matches[0] if matches else None
        row = {"capture": stem, "track": t.tid, "n_regions": len(t.regions), "frames_present": len({r.frame for r in t.regions}),
               "frames_total": t.n_frames_total, "fc_hz": round(t.fc, 1), "bw_hz": round(t.bw, 1), "f_lo_hz": round(t.f_lo, 1), "f_hi_hz": round(t.f_hi, 1),
               "offset_from_center_hz": round(t.fc - t.fc_cap, 1), "duty": round(t.duty, 3), "persistence": round(t.persistence, 3),
               "burst_s": round(t.burst_s, 6), "temporal": t.temporal, "cut": t.cut, "bin_hz": round(t.bin_hz, 1), "row_s": round(t.row_s, 7),
               "iq_shape": t.iq.get("shape", ""), "iq_error": t.iq.get("error", ""), "iq_snr_db": t.iq.get("snr_db", ""), "iq_flatness_db": t.iq.get("flatness_db", ""),
               "iq_crest_db": t.iq.get("crest_db", ""), "iq_pilot_db": t.iq.get("pilot_db", ""), "iq_obw99_hz": t.iq.get("obw99_hz", ""),
               "estimate": est, "entry": lead.entry["id"] if lead else "", "confidence": round(lead.conf, 3) if lead else "",
               "evidence": "; ".join(best.evidence) if best else why,
               "runner_up": (f"{top.label} {top.conf:.2f}" if (top and (not best or top.label != best.label)) else
                             (f"{matches[1].label} {matches[1].conf:.2f}" if best and len(matches) > 1 else "")),
               "alternatives": json.dumps([{"entry": m.entry["id"], "label": m.label, "confidence": round(m.conf, 3), "eligible": bool(m.eligible),
                                            "verified": ";".join(sorted(m.verified))} for m in alts], separators=(",", ":")) if alts else "",
               "_best": best, "_alternatives": alts, "_track": t}
        rows.append(row)
    return tracks, rows


def annotate_v1(a: dict, row: dict) -> None:
    """The estimate fields of the band-only look-up in one SigMF annotation (common_waveforms_look_up.write_labels)."""
    best = row["_best"]
    alts = row.get("_alternatives") or []
    for k in [k for k in a if k.startswith("nacw:") and k != DETECTIONS]:          # an earlier run's, the classifier's included
        del a[k]
    if best:
        a["core:label"] = ESTIMATE_PREFIX + best.label
        a["argus:estimate_entry"] = best.entry["id"]
        a["argus:estimate_confidence"] = round(best.conf, 3)
        a["argus:estimate_evidence"] = "; ".join(best.evidence)[:400]
    elif alts:                                                          # a tie: "~A|B", the first record's entry and confidence
        a["core:label"] = row["estimate"]
        a["argus:estimate_entry"] = alts[0].entry["id"]
        a["argus:estimate_confidence"] = round(alts[0].conf, 3)
        a["argus:estimate_evidence"] = row["evidence"][:400]
        a["nacw:alternatives"] = [{"entry": m.entry["id"], "label": m.label, "confidence": round(m.conf, 3)} for m in alts]
    else:
        a["core:label"] = "signal"
        for k in ("argus:estimate_entry", "argus:estimate_confidence", "argus:estimate_evidence"):
            a.pop(k, None)
    a["argus:estimate_source"] = VERSION
    lead = best or (alts[0] if alts else None)
    a.update(label_fields(a["core:label"], "candidate", "parameter_match", confidence=round(min(lead.conf, 0.95), 3), entry=lead.entry["id"],
                          evidence="band-only look-up") if lead else label_fields("signal", "detected", "none"))


def summarize(rows: list[dict]) -> dict:
    per_cap: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        per_cap[r["capture"]][r["estimate"]] += 1
    tot = Counter(r["estimate"] for r in rows)
    return {"tracks": len(rows), "labelled": sum(v for k, v in tot.items() if k != "signal"),
            "tied": sum(v for k, v in tot.items() if ALTERNATIVES_SEP in k), "labels": dict(tot.most_common()),
            "per_capture": {c: dict(v.most_common()) for c, v in per_cap.items()}}
