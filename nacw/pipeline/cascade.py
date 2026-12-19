"""The classification cascade of one capture: tracks -> SDW -> stage-1 decision -> spur comb -> the evidence ladder.

run_capture() is lut_classify.py's: build the tracks, measure their PSD shape and signal descriptor words, decide
every track against the library (stage1_lut.decide), name the receiver spur comb, then (attempt_decode) climb the
evidence ladder of pipeline.confidence for the plausible entries: the stage-2 verifier of each candidate waveform,
and the stage-3 demodulator of each verified one. A track ends CANDIDATE (stage 1 only, confidence capped at 0.95),
VERIFIED (a signature found: confidence from its false-alarm bound, at most 0.99) or CONFIRMED (an integrity check
of >= 24 bits net of the search passed: 1.0, label written without "~"). One row per track (lut_regions.csv) with
the SDW summary and the ladder columns (level, integrity_bits, payload, encryption, verified_by). annotate() writes
a row into a SigMF annotation (argus:* keys as before, plus nacw:level / confidence / waveform / payload).
CLI: `nacw classify`. Moved from lut_classify.py; stage modules are reached through nacw.core.registry by the
`waveforms:` ids of the entries.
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
from ..core.types import Candidate, Classification, Emission, Level, Payload
from ..stage1_lut.band_score import Match, iq_features, pilot_grids_from_manifest
from ..stage1_lut.decide import Match2, decide_v2
from ..stage1_lut.descriptor_score import WEAK_FIELDS
from ..stage1_lut.measure import measure_band, measure_track
from .confidence import CANDIDATE_CONF_CAP, candidate_confidence, ladder

VERSION = "nacw classify 0.3 (phase 2A evidence ladder)"
PREFIX = ESTIMATE_PREFIX


def _stage(waveform_id: str):
    """The verifier, else the demodulator, of a waveform: whichever defines its carrier rule."""
    return registry.verifier(waveform_id) or registry.demodulator(waveform_id)


def protocols_for_entry(entry_id: str, entry: dict | None = None) -> list[str]:
    """The waveform ids an entry may try (a verifier or a demodulator exists), in its `waveforms:` order."""
    return [w for w in (entry or {}).get("waveforms", []) if registry.verifier(w) is not None or registry.demodulator(w) is not None]


def centre_for(waveform_id: str, fc_box: float, bw_box: float, rate: float) -> list[float]:
    """Candidate carrier centres of a waveform for a detector box (decode_waveforms.centre_for)."""
    return centres_for(_stage(waveform_id).centre_rule, fc_box, bw_box, rate)


def _fixed_channel(waveform_id: str) -> bool:
    return _stage(waveform_id).centre_rule.split(":")[0] in ("fixed", "set", "raster")


def run_stages(waveform_id: str, em: Emission, cand: Candidate | None = None):
    """Stage 2 then stage 3 of one waveform on one emission: (VerifyResult | None, DemodResult | None). The
    demodulator runs on a verified result (with its handoff), or alone when the waveform has no verifier yet. The
    in-process handoff entries (keys starting with "_": front-end arrays) are dropped afterwards."""
    ver_obj, dem_obj = registry.verifier(waveform_id), registry.demodulator(waveform_id)
    v = ver_obj.verify(em, cand) if ver_obj is not None else None
    d = None
    if dem_obj is not None and (v is None or v.verified):
        d = dem_obj.demod(em, v)
    if v is not None:
        for k in [k for k in v.handoff if k.startswith("_")]:
            del v.handoff[k]
    return v, d


def _rank(level: Level, conf: float) -> tuple:
    return (int(level), conf)


def apply_ladder(t: Track, s: dict, best, matches: list, capiq, max_protocols: int = 4, cache: dict | None = None) -> tuple:
    """Climb the evidence ladder for one track. The candidate waveforms are those of the chosen entry, then of the
    runners-up (confidence >= 0.2), then of any entry whose fixed channel the track sits on (a BLE advertising
    channel, 1090 MHz, a DECT carrier) whatever its band score; at most `max_protocols`. For each: its verifier, and
    its demodulator when the signature verified (or when it has no verifier). The best level wins (CONFIRMED stops
    the search); a VERIFIED or CONFIRMED waveform settles the entry that listed it. Results are cached per
    (waveform, channel) within a capture: neighbouring tracks of one emitter share them.
    Returns (best match, Classification) where the Classification holds every stage result tried."""
    cl = Classification()
    if best is not None:
        cl.label, cl.entry_id, cl.variant = best.label, best.entry["id"], best.variant
        cl.level, cl.confidence = Level.CANDIDATE, candidate_confidence(best.conf)
    if t.forced_label or capiq is None or not s.get("measured"):
        return best, cl
    mm = s.get("mod", {})
    snr = max(mm.get("snr_db", 0.0) or 0.0, mm.get("snr_tight_db", 0.0) or 0.0)
    order = ([best.entry] if best else []) + [m.entry for m in matches if m.conf >= 0.2 and (not best or m.entry["id"] != best.entry["id"])]
    for m in matches:
        if m.entry not in order and m.entry.get("waveforms") and any(
                _fixed_channel(pr) and centre_for(pr, t.fc, t.bw, capiq.rate) for pr in protocols_for_entry(m.entry["id"], m.entry)):
            order.append(m.entry)
    protos = []
    for e in order:
        for pr in protocols_for_entry(e["id"], e):
            if all(pr != q for q, _ in protos):
                protos.append((pr, e))
    chosen = None                                       # (rank, waveform, entry, v, d, level, conf, why)
    for pr, e in protos[:max_protocols]:
        m = next((x for x in matches if x.entry["id"] == e["id"]), None)
        key = None
        if cache is not None and _fixed_channel(pr):
            cands = centre_for(pr, t.fc, t.bw, capiq.rate)
            key = (pr, cands[0]) if cands else None
        if key is not None and key in cache:
            v, d = cache[key]
        else:
            em = Emission(source=capiq, f_lo=t.f_lo, f_hi=t.f_hi, snr_db=snr, track_id=t.tid)
            cand = Candidate(e["id"], e.get("label", ""), float(m.conf) if m else 0.0, waveforms=[pr])
            v, d = run_stages(pr, em, cand)
            if key is not None and ((v is not None and v.attempted) or (d is not None and (d.ok or "skipped" not in d.evidence))):
                cache[key] = (v, d)
        if v is not None:
            cl.verify.append(v)
        if d is not None:
            cl.demod.append(d)
        level, conf, why = ladder(m.conf if m else 0.0, v, d)
        cl.attempts.append((pr, level))
        if level >= Level.VERIFIED and (chosen is None or _rank(level, conf) > chosen[0]):
            chosen = (_rank(level, conf), pr, e, v, d, level, conf, why)
        if level == Level.CONFIRMED:
            break
    if chosen is None:
        return best, cl
    _, pr, e, v, d, level, conf, why = chosen
    m = next((x for x in matches if x.entry["id"] == e["id"]), None)
    if m is None:
        m = Match2(e, Match(e, 0.5, set(), [], True), 0.5, 1.0, 0.0, [], [])
        matches.append(m)
    m.conf = conf
    if d is not None and d.ok:
        m.decode = d
    if d is not None and d.variant:
        m.variant, m.variant_evidence = d.variant, d.evidence
    cl.label, cl.entry_id, cl.variant, cl.waveform_id = m.label, e["id"], m.variant, pr
    cl.level, cl.confidence = level, conf
    cl.evidence = why
    if v is not None:
        cl.verified_by = f"{pr}: {v.evidence}"
    elif d is not None:
        cl.verified_by = f"{pr}: {d.evidence}"
    if d is not None:
        cl.payload, cl.encryption, cl.integrity_bits = d.payload, d.encryption, d.integrity_bits
    return m, cl


def apply_decode(t: Track, s: dict, best, matches: list, capiq, max_protocols: int = 4, cache: dict | None = None) -> tuple:
    """The phase-0 name: (best match, the demodulator results tried). See apply_ladder."""
    best, cl = apply_ladder(t, s, best, matches, capiq, max_protocols, cache)
    return best, cl.demod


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
        if attempt_decode and n_dec < max_decode_tracks:
            t1 = time.time()
            best, cl = apply_ladder(t, s, best, matches, capiq, cache=dec_cache)
            t_dec += time.time() - t1
            n_dec += 1 if cl.attempts else 0
        else:
            best, cl = apply_ladder(t, s, best, matches, None)          # no IQ given: the stage-1 candidate
        if cl.level >= Level.VERIFIED:
            why = "ok"
        for m in matches:                                               # every stage-1 candidate is capped
            if m is not best or cl.level < Level.VERIFIED:
                m.conf = min(m.conf, CANDIDATE_CONF_CAP)
        matches.sort(key=lambda m: -m.conf)
        top = matches[0] if matches else None
        dec = best.decode if (best is not None and cl.level >= Level.VERIFIED) else None
        row = {"capture": stem, "track": t.tid, "n_regions": len(t.regions), "frames_present": len({r.frame for r in t.regions}), "frames_total": t.n_frames_total,
               "fc_hz": round(t.fc, 1), "bw_hz": round(t.bw, 1), "f_lo_hz": round(t.f_lo, 1), "f_hi_hz": round(t.f_hi, 1), "duty_mask": round(t.duty, 3),
               "persistence": round(t.persistence, 3), "temporal": t.temporal, "cut": t.cut, **sdw_summary(s),
               "estimate": label_text(cl) if best else "signal", "entry": best.entry["id"] if best else "", "variant": best.variant if best else "",
               "confidence": round(cl.confidence, 3) if best else "", "v1_confidence": round(best.v1.conf, 3) if best else (round(top.v1.conf, 3) if top else ""),
               "descriptor_factor": round(best.factor, 3) if best else (round(top.factor, 3) if top else ""),
               "support": round(best.support, 3) if best else "", "verified": ";".join(r.name for r in best.verified) if best else "",
               "contradictions": ";".join(f"{r.name}({r.membership:.2f})" for r in best.contradictions) if best else "",
               "evidence": ("; ".join(best.v1.evidence) + " | SDW: " + "; ".join(r.evidence for r in best.verified + best.contradictions if r.evidence)
                            + (f" | variant: {best.variant_evidence}" if best.variant else "")) if best else why,
               "level": cl.level.name.lower() if best else "detected",
               "integrity_bits": round(cl.integrity_bits, 1) if cl.level >= Level.VERIFIED else "",
               "payload": cl.payload.value if cl.level >= Level.VERIFIED else Payload.NOT_ATTEMPTED.value,
               "encryption": cl.encryption if cl.level >= Level.VERIFIED else "",
               "verified_by": cl.verified_by[:300] if cl.level >= Level.VERIFIED else "",
               "decoded": (dec.waveform_id if dec is not None else ""),
               "decode_summary": (dec.evidence if dec is not None else ""),
               "decode_fields": (json.dumps(dec.fields, default=_json_default)[:600] if dec is not None else ""),
               "decode_attempts": ";".join(f"{w}:{lv.name.lower()}" for w, lv in cl.attempts),
               "runner_up": (f"{top.label} {top.conf:.2f}" if (top and (not best or top.entry['id'] != best.entry['id'])) else
                             (f"{matches[1].label} {matches[1].conf:.2f}" if best and len(matches) > 1 else "")),
               "_best": best, "_class": cl, "_track": t, "_sdw": s}
        rows.append(row)
    if attempt_decode and not quiet and n_dec:
        n_c = sum(1 for r in rows if r["level"] == "confirmed")
        n_v = sum(1 for r in rows if r["level"] == "verified")
        print(f"   {stem}: stages 2 / 3 attempted on {n_dec} tracks ({t_dec:.0f} s): {n_c} confirmed, {n_v} verified", flush=True)
    return tracks, rows, sdws, band


def label_text(cl: Classification) -> str:
    """The label as written: bare when CONFIRMED, "~label" for every lower level."""
    return cl.label if cl.level == Level.CONFIRMED else PREFIX + cl.label


def annotate(a: dict, row: dict) -> None:
    """The estimate, ladder, decode and SDW fields of one classified track in one SigMF annotation
    (lut_classify.write_labels): the argus:* keys other tools read, as before, plus nacw:level, nacw:confidence,
    nacw:waveform, nacw:payload (and nacw:verified_by / integrity_bits / encryption when they apply)."""
    best = row["_best"]
    cl = row.get("_class")
    for k in list(a.keys()):
        if k.startswith("argus:estimate_") or k in ("argus:sdw", "argus:decode") or k.startswith("nacw:"):
            del a[k]
    if best:
        a["core:label"] = row["estimate"]
        a["argus:estimate_entry"] = best.entry["id"]
        if best.variant:
            a["argus:estimate_variant"] = best.variant
        a["argus:estimate_confidence"] = row["confidence"]
        a["argus:estimate_verified"] = [r.name for r in best.verified]
        a["argus:estimate_evidence"] = row["evidence"][:600]
        if row.get("decoded"):
            a["argus:decode"] = {"protocol": best.decode.waveform_id, "evidence": best.decode.evidence[:400],
                                 "fields": json.loads(json.dumps(best.decode.fields, default=_json_default))}
        if cl is not None:
            for k, v in cl.as_annotation().items():
                if k.startswith("nacw:"):
                    a[k] = v
    else:
        a["core:label"] = "signal"
        a["nacw:level"] = "detected"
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
