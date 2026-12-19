"""The classification cascade of one capture: tracks -> SDW -> stage-1 decision -> spur comb -> stage-3 decode.

run_capture() is lut_classify.py's: build the tracks, measure their PSD shape and signal descriptor words, decide
every track against the library (stage1_lut.decide), name the receiver spur comb, then (attempt_decode) try the
stage-3 demodulators of the plausible entries; a passing decode settles the label. One row per track
(lut_regions.csv) with the SDW summary. annotate() writes a row into a SigMF annotation. CLI: `nacw classify`.
Moved from lut_classify.py; decoders are reached through nacw.core.registry by the `waveforms:` ids of the entries.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..core import registry
from ..core.capture import CaptureIQ
from ..core.channels import centres_for
from ..core.sigmf_io import ESTIMATE_PREFIX
from ..core.tracks import Track, build_tracks, comb_pass
from ..core.types import Emission
from ..stage1_lut.band_score import Match, iq_features, pilot_grids_from_manifest
from ..stage1_lut.decide import Match2, decide_v2
from ..stage1_lut.descriptor_score import WEAK_FIELDS, FieldResult
from ..stage1_lut.measure import measure_band, measure_track
from .confidence import DECODE_CONF, DECODE_WEAK_CONF

VERSION = "lut_classify.py 0.2 (lut_classification_experiment)"
PREFIX = ESTIMATE_PREFIX


def protocols_for_entry(entry_id: str, entry: dict | None = None) -> list[str]:
    """The stage-3 waveform ids an entry may try, in its `waveforms:` order (decode_waveforms.protocols_for_entry)."""
    return [w for w in (entry or {}).get("waveforms", []) if registry.demodulator(w) is not None]


def centre_for(waveform_id: str, fc_box: float, bw_box: float, rate: float) -> list[float]:
    """Candidate carrier centres of a waveform's demodulator for a detector box (decode_waveforms.centre_for)."""
    return centres_for(registry.demodulator(waveform_id).centre_rule, fc_box, bw_box, rate)


# =========================================================================================== decode
def apply_decode(t: Track, s: dict, best, matches: list, capiq, max_protocols: int = 4, cache: dict | None = None) -> tuple:
    """Try the protocol decoders of the plausible entries: the chosen one first, then the runners-up, then any
    entry whose decodable channel the track sits on (a BLE advertising channel, 1090 MHz, a DECT carrier) whatever
    its band score. A passing decode settles the label (confidence 0.97; 0.86 for a sync-only result) and names the
    variant. Results are cached per (protocol, channel) within a capture: neighbouring tracks of one emitter share them."""
    if t.forced_label or capiq is None or not s.get("measured"):
        return best, []
    mm = s.get("mod", {})
    snr = max(mm.get("snr_db", 0.0) or 0.0, mm.get("snr_tight_db", 0.0) or 0.0)
    order = ([best.entry] if best else []) + [m.entry for m in matches if m.conf >= 0.2 and (not best or m.entry["id"] != best.entry["id"])]
    for m in matches:
        if m.entry not in order and m.entry.get("waveforms") and any(
                registry.demodulator(pr).centre_rule.split(":")[0] in ("fixed", "set", "raster") and centre_for(pr, t.fc, t.bw, capiq.rate) for pr in protocols_for_entry(m.entry["id"], m.entry)):
            order.append(m.entry)
    protos = []
    for e in order:
        for pr in protocols_for_entry(e["id"], e):
            if all(pr != q for q, _ in protos):
                protos.append((pr, e))
    decodes = []
    for pr, e in protos[:max_protocols]:
        key = None
        if cache is not None and registry.demodulator(pr).centre_rule.split(":")[0] in ("fixed", "set", "raster"):
            cands = centre_for(pr, t.fc, t.bw, capiq.rate)
            key = (pr, cands[0]) if cands else None
        if key is not None and key in cache:
            d = cache[key]
        else:
            d = registry.demodulator(pr).demod(Emission(source=capiq, f_lo=t.f_lo, f_hi=t.f_hi, snr_db=snr, track_id=t.tid))
            if key is not None and (d.ok or "skipped" not in d.evidence):
                cache[key] = d
        decodes.append(d)
        if not d.ok:
            continue
        m = next((x for x in matches if x.entry["id"] == e["id"]), None)
        if m is None:
            m = Match2(e, Match(e, 0.5, set(), [], True), 0.5, 1.0, 0.0, [], [])
            matches.append(m)
        m.verified.append(FieldResult("decode", 3.0, 1.0, True, "DECODED " + d.evidence))
        m.conf = max(m.conf, DECODE_WEAK_CONF if d.weak else DECODE_CONF)
        m.decode = d
        if d.variant:
            m.variant, m.variant_evidence = d.variant, d.evidence
        best = m
        if not d.weak:
            break
    return best, decodes


# =========================================================================================== per capture
def sdw_summary(s: dict) -> dict:
    if not s.get("measured"):
        return {"sdw_measured": False}
    m, o, L, f, c = s["mod"], s["ofdm"], s["lines"], s["fine"], s["coarse"]
    return {"sdw_measured": True, "sdw_class": m.get("class"), "sdw_class_conf": m.get("class_conf"), "sdw_snr_db": m.get("snr_db"),
            "sdw_env_cv": m.get("env_cv_corr", m.get("env_cv")), "sdw_dev_hz": m.get("dev_est_hz"), "sdw_levels": m.get("n_levels"),
            "sdw_carrier_db": m.get("carrier_line_db"), "sdw_edge_db": m.get("edge_drop_db"), "sdw_obw99_hz": m.get("obw99_hz"),
            "sdw_chirp_hz_s": m.get("chirp_rate_hz_s") if m.get("chirp_consistency", 0) >= 0.6 else "",
            "sdw_ofdm_scs_hz": (round(o["scs_hz"], 1) if o.get("scs_hz") and o.get("peaks") and o["peaks"][0].get("ratio", 0) >= 6 else ""),
            "sdw_ofdm_cp_us": (round(o["cp_s"] * 1e6, 3) if o.get("cp_s") else ""),
            "sdw_abs2_line": (round(L["abs2"][0][0], 1) if L.get("abs2") else ""), "sdw_finst_line": (round(L["finst"][0][0], 1) if L.get("finst") else ""),
            "sdw_sq_spacing": L.get("sq_spacing_hz", ""),
            "sdw_pulsed": f.get("is_pulse_structure", False), "sdw_pulse_us": (round(f["dur_p50"] * 1e6, 3) if f.get("is_pulse_structure") and f.get("dur_p50") else ""),
            "sdw_fine_pri_us": (round(f["pri"][0]["value"] * 1e6, 3) if f.get("pri") else ""),
            "sdw_bursts": c.get("n", 0), "sdw_burst_ms": (round(c["dur_p50"] * 1e3, 4) if c.get("dur_p50") else ""), "sdw_duty": c.get("duty"),
            "sdw_pri_ms": (round(c["pri"][0]["value"] * 1e3, 4) if c.get("pri") else ""), "sdw_gap_us": (round(c["gap"][0]["value"] * 1e6, 2) if c.get("gap") else ""),
            "sdw_period_ms": (round(s["periods"][0][0] * 1e3, 3) if s.get("periods") else ""),
            "sdw_fm_lines": ";".join(f"{x[0]:.0f}" for x in s.get("fm", {}).get("lines", [])[:4]),
            "sdw_hd_db": s.get("hd", {}).get("sideband_db", ""), "sdw_seconds": s.get("seconds")}


def run_capture(stem: str, cap: dict, library: dict, margin: float, measure: bool = True, max_tracks: int = 600, quiet: bool = False,
                attempt_decode: bool = False, max_decode_tracks: int = 400):
    t0 = time.time()
    tracks = build_tracks(cap["regions"], cap["n_frames"])
    capiq = None
    if cap.get("data_path"):
        capiq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"])
        grids = pilot_grids_from_manifest(library)
        for t in tracks[:max_tracks]:
            try:
                t.iq = iq_features(t, cap["data_path"], cap["dtype"], grids)
            except Exception as ex:  # noqa: BLE001
                t.iq = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
    sdws: dict[int, dict] = {}
    if measure and capiq is not None:
        for i, t in enumerate(tracks[:max_tracks]):
            try:
                sdws[t.tid] = measure_track(t, capiq)
            except Exception as ex:  # noqa: BLE001
                sdws[t.tid] = {"measured": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            if not quiet and (i + 1) % 50 == 0:
                print(f"   {stem}: measured {i + 1}/{min(len(tracks), max_tracks)} tracks ({time.time() - t0:.0f} s)", flush=True)
    band = measure_band([(t, sdws[t.tid]) for t in tracks if t.tid in sdws], capiq.n / capiq.rate if capiq else 1.0) if sdws else {}
    empty = {"measured": False}
    # first pass: which tracks are explained on physical-layer evidence (never comb candidates). A band label alone
    # does not protect a track: the bench comb runs through the 850 MHz uplink and paging bands, whose catch-all
    # entries label every narrow persistent tooth at 1.0, as much as through ISM 900
    explained = set()
    for t in tracks:
        best, _, _ = decide_v2(t, sdws.get(t.tid, empty), band, library, margin)
        if best and best.conf >= 0.9 and any(r.name not in WEAK_FIELDS for r in best.verified):
            explained.add(t.tid)
    comb_pass(tracks, library, explained)
    rows = []
    n_dec = 0
    t_dec = 0.0
    dec_cache: dict = {}
    for t in tracks:
        s = sdws.get(t.tid, empty)
        best, matches, why = decide_v2(t, s, band, library, margin)
        decodes = []
        if attempt_decode and n_dec < max_decode_tracks:
            t1 = time.time()
            best, decodes = apply_decode(t, s, best, matches, capiq, cache=dec_cache)
            t_dec += time.time() - t1
            n_dec += 1 if decodes else 0
            if best is not None and best.decode is not None:
                why = "ok"
                matches.sort(key=lambda m: -m.conf)
        top = matches[0] if matches else None
        row = {"capture": stem, "track": t.tid, "n_regions": len(t.regions), "frames_present": len({r.frame for r in t.regions}), "frames_total": t.n_frames_total,
               "fc_hz": round(t.fc, 1), "bw_hz": round(t.bw, 1), "f_lo_hz": round(t.f_lo, 1), "f_hi_hz": round(t.f_hi, 1), "duty_mask": round(t.duty, 3),
               "persistence": round(t.persistence, 3), "temporal": t.temporal, "cut": t.cut, **sdw_summary(s),
               "estimate": (PREFIX + best.label) if best else "signal", "entry": best.entry["id"] if best else "", "variant": best.variant if best else "",
               "confidence": round(best.conf, 3) if best else "", "v1_confidence": round(best.v1.conf, 3) if best else (round(top.v1.conf, 3) if top else ""),
               "descriptor_factor": round(best.factor, 3) if best else (round(top.factor, 3) if top else ""),
               "support": round(best.support, 3) if best else "", "verified": ";".join(r.name for r in best.verified) if best else "",
               "contradictions": ";".join(f"{r.name}({r.membership:.2f})" for r in best.contradictions) if best else "",
               "evidence": ("; ".join(best.v1.evidence) + " | SDW: " + "; ".join(r.evidence for r in best.verified + best.contradictions if r.evidence)
                            + (f" | variant: {best.variant_evidence}" if best.variant else "")) if best else why,
               "decoded": (best.decode.waveform_id if (best and best.decode is not None) else ""),
               "decode_summary": (best.decode.evidence if (best and best.decode is not None) else ""),
               "decode_fields": (json.dumps(best.decode.fields, default=_json_default)[:600] if (best and best.decode is not None) else ""),
               "decode_attempts": ";".join(f"{d.waveform_id}:{'ok' if d.ok else 'no'}" for d in decodes),
               "runner_up": (f"{top.label} {top.conf:.2f}" if (top and (not best or top.entry['id'] != best.entry['id'])) else
                             (f"{matches[1].label} {matches[1].conf:.2f}" if best and len(matches) > 1 else "")),
               "_best": best, "_track": t, "_sdw": s}
        rows.append(row)
    if attempt_decode and not quiet and n_dec:
        print(f"   {stem}: decode attempted on {n_dec} tracks ({t_dec:.0f} s), {sum(1 for r in rows if r['decoded'])} decoded", flush=True)
    return tracks, rows, sdws, band


def annotate(a: dict, row: dict) -> None:
    """The estimate, decode and SDW fields of one classified track in one SigMF annotation (lut_classify.write_labels)."""
    best = row["_best"]
    for k in list(a.keys()):
        if k.startswith("argus:estimate_") or k in ("argus:sdw", "argus:decode"):
            del a[k]
    if best:
        a["core:label"] = PREFIX + best.label
        a["argus:estimate_entry"] = best.entry["id"]
        if best.variant:
            a["argus:estimate_variant"] = best.variant
        a["argus:estimate_confidence"] = round(best.conf, 3)
        a["argus:estimate_verified"] = [r.name for r in best.verified]
        a["argus:estimate_evidence"] = row["evidence"][:600]
        if best.decode is not None:
            a["argus:decode"] = {"protocol": best.decode.waveform_id, "evidence": best.decode.evidence[:400],
                                 "fields": json.loads(json.dumps(best.decode.fields, default=_json_default))}
    else:
        a["core:label"] = "signal"
    s = row["_sdw"]
    if s.get("measured"):
        summ = {k[4:]: v for k, v in sdw_summary(s).items() if v not in ("", None, False) and k not in ("sdw_measured", "sdw_seconds")}
        a["argus:sdw"] = summ
    a["argus:estimate_source"] = VERSION


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
