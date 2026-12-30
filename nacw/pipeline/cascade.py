"""The classification cascade of one capture: tracks -> SDW -> stage-1 decision -> spur comb -> the evidence ladder.

run_capture() is lut_classify.py's: build the tracks, measure their PSD shape and signal descriptor words, decide
every track against the library (stage1_lut.decide), name the receiver spur comb, then (attempt_decode) climb the
evidence ladder of pipeline.confidence for the plausible entries: the stage-2 verifier of each candidate waveform,
and the stage-3 demodulator of each verified one. A track ends CANDIDATE (stage 1 only, confidence capped at 0.95),
VERIFIED (a signature found: confidence from its false-alarm bound, at most 0.99) or CONFIRMED (an integrity check
of >= 24 bits net of the search passed: 1.0, label written without "~"). One row per track (lut_regions.csv) with
the SDW summary and the ladder columns (level, integrity_bits, payload, encryption, verified_by). annotate() writes
a row into a SigMF annotation (argus:* keys as before, plus nacw:level / confidence / waveform / payload).
Ties are named, not dropped (phase 2C): when stage 1 cannot separate two or three records the track is labelled with
all of them, "~A|B" (CANDIDATE, the best alternative's confidence, entry = the first alternative), and the ladder tries
to break the tie (apply_ladder); the rows gain `alternatives` (JSON, one object per record) and `resolved_by`, the
annotations nacw:alternatives / nacw:resolved_by.
Own evidence (phase 5F): stage 2 / 3 search a channel of the whole recording once (cached per waveform and channel)
and list what they found as events placed in time and frequency; each track is labelled only from the events inside its
own detector regions (pipeline.attribution: the bound and the integrity bits of that subset recomputed by the
waveform's own code, with the penalty of the whole search). What the band holds outside the track's regions is
reported in the `in_band` column (nacw:in_band), never in the label or level; a track that fills at least half of the
analysed time (an FM station, an LTE or ATSC carrier) owns its whole band. A waveform that skips no longer uses one of
the four tries; a settled track also tries its record's `coexist:` waveforms (`coexist` column, nacw:coexist); a track
whose boxes hold two emitters takes the waveform that explains most of them. `--band-evidence` restores the ladder
before phase 5F. The live loop (pipeline.scheduler) keeps the channel-level ladder.
Every detection box (phase 6B): the whole-band results of the ladder are kept in a pool (pipeline.boxes.ResultPool) and
each detector region is labelled from the events inside it (pipeline.boxes.label_boxes: Bluetooth BR/EDR and LE data
re-score a lone packet against the identities confirmed elsewhere in the recording; a box of an always-on track takes
the track's label; a box of a bursty track without evidence of its own takes the track's label as a candidate
estimate). The track row keeps the label 5F computes and gains its box counts (boxes_confirmed / _verified /
_candidate / _detected, box_labels); the boxes go to lut_boxes.csv and each region's SigMF annotation carries its own
box label (annotate(..., region=)).
CLI: `nacw classify`. Moved from lut_classify.py; stage modules are reached through nacw.core.registry by the
`waveforms:` ids of the entries.
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..core import registry, stage_engine
from ..core.annotation import DETECTIONS, box_fields, result_figures
from ..core.blas import blas_threads
from ..core.capture import CaptureIQ
from ..core.channels import centres_for
from ..core.sigmf_io import ALTERNATIVES_SEP, ESTIMATE_PREFIX
from ..core.tracks import Track, build_tracks, comb_pass
from ..core.types import Candidate, Classification, Emission, Evidence, Level, Payload
from ..stage1_lut.band_score import Match, iq_features, pilot_grids_from_manifest
from ..stage1_lut.decide import Match2, decide_v2
from ..core.library import DESCRIPTOR_WEIGHTS, descriptor_fields, shown_as
from ..stage1_lut.descriptor_score import WEAK_FIELDS, FieldResult, combine
from ..stage1_lut.measure import measure_band
from ..stage1_lut.measure_batch import extract_backend, measure_all
from . import asks, limits
from .asks import note_result
from .thorough import comb as go_through, say_what_was_asked
from .confidence import CANDIDATE_CONF_CAP, candidate_confidence, ladder
from .windows import choose, observed_in, pay, plan, to_recording, tracks_in
from .grouped import run_ladders  # noqa: E402,F401  (phase 8P: the grouped ladder; timed by name in tests and tools)

VERSION = "nacw classify 0.6 (phase 6B: each detection box labelled from its own evidence)"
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
    in-process handoff entries (keys starting with "_": front-end arrays) are dropped afterwards.

    Both stages run with one BLAS thread (phase 7S, core/blas.py): their linear algebra is small (an equaliser's
    solve, a Viterbi's branch metrics per step) and OpenBLAS's 20 threads spin against each other and the machine's
    load on it (a (512 x 2) @ (2 x 128) product: 19 us on one thread, 2.9 ms on 20 at load 46).

    Phase 8P: both run inside core.stage_engine.stage_scope(): on the device engine (the default with the CuPy backend,
    `--stages`, NACW_STAGES) every band they cut from the recording is a CuPy array. Failures are counted
    (core.stage_engine.FALLBACKS): an exception in a verify_iq / demod_iq where it is raised, an "error ..." result made
    elsewhere here; on the device engine such a result is replaced by the host engine's for this emission."""
    n_failed = stage_engine.fallback_count()
    v, d = _stages_once(waveform_id, em, cand)
    bad = next((r for r in (v, d) if stage_engine.is_error(r)), None)
    if bad is not None and stage_engine.fallback_count() == n_failed:
        # an "error ..." result a waveform's own loop made outside verify_iq / demod_iq (those are counted where they
        # raise): counted here; on the device engine the waveform runs again on host arrays for this emission
        if stage_engine.strict_mode():
            raise stage_engine.StageFailure(f"{waveform_id}: {bad.evidence[:200]}")
        rerun = ""
        if stage_engine.current_engine() == "device":
            with stage_engine.engine("host"):
                v, d = _stages_once(waveform_id, em, cand)
            again = next((r for r in (v, d) if stage_engine.is_error(r)), None)
            rerun = "host ok" if again is None else f"host failed: {again.evidence[:120]}"
        stage_engine.record("error result", waveform_id, 1, bad.evidence[:200], rerun=rerun)
    note_result(waveform_id, em, v, d)
    if v is not None:
        for k in [k for k in v.handoff if k.startswith("_")]:
            del v.handoff[k]
    return v, d


def _stages_once(waveform_id: str, em: Emission, cand: Candidate | None = None):
    """run_stages without the failure check and the handoff clean-up."""
    ver_obj, dem_obj = registry.verifier(waveform_id), registry.demodulator(waveform_id)
    with blas_threads(1), stage_engine.stage_scope():
        v = ver_obj.verify(em, cand) if ver_obj is not None else None
        d = None
        if dem_obj is not None and (v is None or v.verified):
            d = dem_obj.demod(em, v)
    return v, d


def _rank(level: Level, conf: float) -> tuple:
    return (int(level), conf)


def _candidate(m) -> Candidate:
    """A stage-1 match as the contract's Candidate (one alternative of a tie): entry, label (with its stage-1
    variant), confidence under the candidate cap, the entry's waveforms, verified and contradicting fields."""
    return Candidate(m.entry["id"], m.label, candidate_confidence(m.conf), waveforms=list(m.entry.get("waveforms", [])), variant=m.variant,
                     verified=[Evidence(r.name, r.weight, r.membership, True, r.evidence) for r in m.verified],
                     contradictions=[Evidence(r.name, r.weight, r.membership, False, r.evidence) for r in m.contradictions],
                     hints={"eligible": bool(m.eligible)})


def _set_tie(cl: Classification, alts: list[Candidate], level: Level, conf: float) -> None:
    """An open tie: the label names every alternative still standing ("A|B", written "~A|B"), entry_id the first."""
    cl.label = ALTERNATIVES_SEP.join(c.label for c in alts)
    cl.entry_id, cl.variant, cl.level, cl.confidence = alts[0].entry_id, "", level, conf


def _stage_of(level: Level, v) -> str:
    """The stage whose result set a level: a CONFIRMED decode or a check-only verification is stage 3."""
    return "stage2" if level == Level.VERIFIED and v is not None and v.verified else "stage3"


def apply_ladder(t: Track, s: dict, best, matches: list, capiq, max_protocols: int = 4, cache: dict | None = None,
                 alternatives: list | None = None, support=None, skips_use_tries: bool = True, coexist: bool = False,
                 pool=None, boxes=None) -> tuple:
    """Climb the evidence ladder for one track. The candidate waveforms are those of the chosen entry, then of the
    runners-up (confidence >= 0.2), then of any entry whose fixed channel the track sits on (a BLE advertising
    channel, 1090 MHz, a DECT carrier) whatever its band score; at most `max_protocols`. For each: its verifier, and
    its demodulator when the signature verified (or when it has no verifier). The best level wins (CONFIRMED stops
    the search); a VERIFIED or CONFIRMED waveform settles the entry that listed it. Results are cached per
    (waveform, channel) within a capture: neighbouring tracks of one emitter share them.

    A stage-1 tie (best None, `alternatives` = decide_v2's tie set, phase 2C) starts as a CANDIDATE labelled with every
    alternative ("A|B"). Every alternative stands above the runner-up floor (it is within the margin of an eligible
    record), so its waveforms are tried in the same order and budget as before. Then:
      * a CONFIRMED result wins (stage 3; a waveform two alternatives list settles the first in that order, as before);
      * exactly one alternative VERIFIED: it takes the label alone at VERIFIED (stage 2, or 3 for a check-only result);
      * more than one VERIFIED and none confirmed: the tie stays, at VERIFIED, restricted to the verified ones (a
        waveform that two alternatives list runs once and counts for both);
      * none verified: the tie stays a CANDIDATE with all alternatives; a failed verification removes nothing
        (verifiers miss at low SNR) and the evidence says which waveforms were tried and failed, or not tried;
      * a waveform of another entry (runner-up, fixed channel) that verifies or confirms best settles the entry, as
        before.
    `Classification.alternatives` keeps the tie set (hints["stage2"] = what each alternative's waveforms gave) and
    `resolved_by` the stage and waveform that settled it. Returns (best match, Classification) where the
    Classification holds every stage result tried; the best match is None while a tie is open.

    File mode (phase 5F; run_capture turns these on, the live loop and the splitter keep the defaults):
      * `support` (pipeline.attribution.Support of the track): every cached whole-band result is restricted to the
        track's own events before the ladder reads it (attribute: bound and integrity bits recomputed by the
        waveform's own code with the whole search's penalty); what the rest of the band reaches is listed in
        `Classification.in_band`, never in the label or level;
      * `skips_use_tries=False`: a waveform that skips (no channel for the box, a cut that cannot hold it, below its
        SNR) does not use one of the `max_protocols` tries, which count the waveforms actually run (nor, in any mode, does
        one whose verifier declares `extra_try`: uses_try);
      * `coexist=True`: once the track is VERIFIED or CONFIRMED as one record, that record's `coexist:` waveforms are
        tried too (own evidence, outside the budget) and listed in `Classification.coexist`, the label unchanged;
      * with a support no stage is skipped on the stage-1 SNR (phase 6G; _stages_cached);
      * `pool` (phase 6B, pipeline.boxes.ResultPool): every whole-band result tried is added to it (before any
        restriction), so that each detector box can be labelled from its own events afterwards (label_boxes);
      * `boxes` (phase 6B round 2, file mode): the capture's detector boxes, padded, (t0, t1, f_lo, f_hi), handed to every
        stage in Emission.meta["boxes"]: the Wi-Fi searches decode every PSDU inside them (the cap applies elsewhere).

    Phase 8P: the ladder itself is the generator ladder_steps, which yields each stage request (StageRequest: the
    arguments of one _stages_cached call) and is sent its (v, d, ran); apply_ladder serves the requests one at a time
    with _stages_cached, the file pipeline's grouped ladder (pipeline.grouped) serves the requests of every track
    together, a round per waveform. The decisions are the same code either way."""
    return drive(ladder_steps(t, s, best, matches, capiq, max_protocols, cache, alternatives, support, skips_use_tries, coexist,
                              pool, boxes))


def apply_ladders(calls: list) -> list:
    """apply_ladder on many tracks at once (phase 8P: the live loop's attempts of one step): `calls` holds the positional
    argument tuples of apply_ladder; every ladder runs in lockstep (pipeline.grouped.run_ladders: one batched stage call
    per waveform and round). Returns apply_ladder's result for each call, in call order."""
    from .grouped import possible_keys
    out: list = [None] * len(calls)
    jobs = []
    for i, args in enumerate(calls):
        steps = ladder_steps(*args)
        try:
            req = next(steps)
        except StopIteration as stop:
            out[i] = stop.value
            continue
        t, best, matches, capiq = args[0], args[2], args[3], args[4]
        cache = args[6] if len(args) > 6 else None
        alts = args[7] if len(args) > 7 else None
        jobs.append((i, steps, possible_keys(t, capiq, matches, best, alts) if cache is not None else set(), req))
    for i, r in run_ladders(jobs).items():
        out[i] = r
    return out


class StageRequest(tuple):
    """What a ladder asks for: the arguments of one _stages_cached call, (pr, e, m, t, snr, capiq, cache, support, pool,
    role, boxes)."""

    __slots__ = ()

    @property
    def waveform(self) -> str:
        return self[0]


def drive(steps):
    """Run a ladder generator (ladder_steps), serving every request with _stages_cached; its return value."""
    try:
        req = next(steps)
        while True:
            req = steps.send(_stages_cached(*req))
    except StopIteration as stop:
        return stop.value


def _supported(best, cl: Classification) -> None:
    """What a verifier measured and did not prove (measurements["supports"]: a name, a weight, the evidence) counts for the best guess as one more field of the record that agrees: listed among
    its verified fields, the confidence lifted by the look-up's own formula (descriptor_score.combine). In a tie it is said in the evidence: it speaks for no one of the alternatives. The level stays candidate."""
    for v in cl.verify:
        h = v.measurements.get("supports")
        if h and best is None:
            cl.evidence += f"; {v.waveform_id}: {h['evidence']}" if cl.alternatives else ""
        elif h and v.waveform_id in (best.entry.get("waveforms") or []) and h["name"] not in [r.name for r in best.verified]:
            rest = sum(DESCRIPTOR_WEIGHTS.get(f, 1.0) for f in descriptor_fields(best.entry))
            best.verified.append(FieldResult(h["name"], h["weight"], 1.0, True, h["evidence"]))
            best.conf = combine(best.conf, 1.0, h["weight"] / (rest + h["weight"]))
            cl.confidence = candidate_confidence(best.conf)


def ladder_steps(t: Track, s: dict, best, matches: list, capiq, max_protocols: int = 4, cache: dict | None = None,
                 alternatives: list | None = None, support=None, skips_use_tries: bool = True, coexist: bool = False,
                 pool=None, boxes=None):
    """apply_ladder as a generator (see there): yields StageRequest, is sent (v, d, ran), returns (best, Classification)."""
    cl = Classification()
    alts = list(alternatives or []) if best is None else []
    if best is not None:
        cl.label, cl.entry_id, cl.variant = best.label, best.entry["id"], best.variant
        cl.level, cl.confidence = Level.CANDIDATE, candidate_confidence(best.conf)
    elif alts:
        cl.alternatives = [_candidate(m) for m in alts]
        _set_tie(cl, cl.alternatives, Level.CANDIDATE, candidate_confidence(alts[0].conf))
        cl.evidence = "stage-1 tie: " + "; ".join(f"{c.label} {c.score:.2f}" for c in cl.alternatives)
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
    results = {}                                        # waveform -> (entry id, v, level, conf): what each tried waveform gave
    in_band = {}                                        # waveform -> level its evidence outside the track's support reaches
    n_run = 0
    for pr, e in protos:
        if n_run >= max_protocols:
            break
        m = next((x for x in matches if x.entry["id"] == e["id"]), None)
        v, d, ran = yield StageRequest((pr, e, m, t, snr, capiq, cache, support, pool, "ladder", boxes))
        n_run += 1 if (ran or skips_use_tries) and uses_try(pr) else 0
        v, d, level, conf, why = _own_level(pr, v, d, m.conf if m else 0.0, support, in_band)
        if v is not None:
            cl.verify.append(v)
        if d is not None:
            cl.demod.append(d)
        cl.attempts.append((pr, level))
        results[pr] = (e["id"], v, d, level, conf)
        # file mode: a track groups boxes by frequency, so it can hold two emitters (an advertiser and a hopper crossing
        # its channel); among the waveforms at the best level, the one whose own events lie in most of its boxes wins,
        # and a CONFIRMED waveform ends the search only when it explains at least half of them. An always-on track (a
        # station, a carrier: it owns its whole band) is labelled as before, by the first waveform to confirm
        share = (support.share(_events(v) + _events(d)) if (support is not None and level >= Level.VERIFIED and not support.always_on)
                 else 1.0)
        rank = _rank(level, conf) if support is None else (int(level), round(share, 6), conf)
        # wave 3B round 3, as the boxes' rule (boxes.MIN_TRACK_SHARE): a waveform whose own events lie in less than that
        # share of the track's airtime x bandwidth does not settle the track (decode_attempts keeps the level it reached)
        if (level >= Level.VERIFIED and support is not None and not support.always_on
                and support.area_share(_events(v) + _events(d)) < MIN_TRACK_SHARE):
            continue
        if level >= Level.VERIFIED and (chosen is None or rank > chosen[0]):
            chosen = (rank, pr, e, v, d, level, conf, why)
        if level == Level.CONFIRMED and share >= MAJORITY:
            break
    cl.in_band = sorted(((w, lv) for w, lv in in_band.items() if lv > (results[w][3] if w in results else Level.DETECTED)),
                        key=lambda x: (-int(x[1]), x[0]))
    if alts:
        tried = _tie_outcomes(cl.alternatives, results)
    if chosen is None:
        if alts:
            cl.evidence += "; stages 2 / 3: " + tried
        _supported(best, cl)
        return best, cl
    _, pr, e, v, d, level, conf, why = chosen
    if alts and level < Level.CONFIRMED and any(c.entry_id == e["id"] for c in cl.alternatives):
        # alternative entry id -> its best (conf, waveform, v); a waveform two alternatives list verifies both
        verified = {}
        for c in cl.alternatives:
            for w in _alt_waveforms(c):
                if w in results and results[w][3] >= Level.VERIFIED and results[w][4] > verified.get(c.entry_id, (-1.0,))[0]:
                    verified[c.entry_id] = (results[w][4], w, results[w][1])
        if len(verified) > 1:                           # more than one alternative verified, none confirmed: the tie narrows
            still = sorted((c for c in cl.alternatives if c.entry_id in verified), key=lambda c: -verified[c.entry_id][0])
            _set_tie(cl, still, Level.VERIFIED, conf)
            cl.verified_by = "; ".join(dict.fromkeys(f"{verified[c.entry_id][1]}: {verified[c.entry_id][2].evidence if verified[c.entry_id][2] is not None else ''}"
                                                     for c in still))
            cl.evidence = (f"stage-1 tie narrowed to the {len(still)} verified alternatives: " + "; ".join(f"{c.label} {verified[c.entry_id][0]:.3f}" for c in still)
                           + "; stages 2 / 3: " + tried)
            return None, cl
    m = next((x for x in matches if x.entry["id"] == e["id"]), None)
    if m is None:
        m = Match2(e, Match(e, 0.5, set(), [], True), 0.5, 1.0, 0.0, [], [])
        matches.append(m)
    if alts:
        # a tie settled by a later stage reads as a runner-up settled before phase 2C did: the stage-1 variant picked
        # for an alternative stays in the tie set (cl.alternatives), the label takes only the demodulator's variant
        m.variant, m.variant_evidence = "", ""
        cl.resolved_by = f"{_stage_of(level, v)}:{pr}"
    m.conf = conf
    if d is not None and d.ok:
        m.decode = d
    if d is not None and d.variant:
        m.variant, m.variant_evidence = d.variant, d.evidence
    cl.label, cl.entry_id, cl.variant, cl.waveform_id = shown_as(e, pr, m.variant), e["id"], m.variant, pr
    cl.level, cl.confidence = level, conf
    cl.evidence = why
    if v is not None:
        cl.verified_by = f"{pr}: {v.evidence}"
    elif d is not None:
        cl.verified_by = f"{pr}: {d.evidence}"
    if d is not None:
        cl.payload, cl.encryption, cl.integrity_bits = d.payload, d.encryption, d.integrity_bits
        if support is not None and d.ok:                  # a result merged over channels: the track's own channel's state
            from .attribution import own_channel_payload
            pe = own_channel_payload(d, list(d.events or []))
            if pe is not None:
                cl.payload, cl.encryption = pe
    if coexist:
        yield from _coexisting(cl, t, e, results, snr, capiq, cache, support, pool, boxes)
    return m, cl


from .boxes import MIN_TRACK_SHARE  # noqa: E402  (wave 3B round 3: the track share, see boxes.py)
MAJORITY = 0.5            # file mode: a CONFIRMED waveform whose own events lie in fewer of the track's boxes does not end the search


def _events(r) -> list:
    return list(r.events or []) if r is not None else []


def _stages_cached(pr: str, e: dict, m, t: Track, snr: float, capiq, cache: dict | None, support=None, pool=None, role: str = "ladder",
                   boxes=None):
    """(v, d, ran) of one waveform for one track: the per-capture cache keyed by (waveform, channel) for the
    fixed-channel waveforms (as before), else run_stages on the track's box. `ran`: the waveform did not skip. With a
    support (file mode) the Emission carries the track's own time in meta["spans"] (read only by box-rule verifiers
    that choose segments of their record, the uplinks; never by a cached fixed-channel waveform), and no SNR: a stage
    is not skipped on the stage-1 SNR in file mode (phase 6G). That SNR takes its noise floor beside the box, which in
    a busy band is another emitter (2.4 GHz Bluetooth packets 9-23 dB over the band's floor next to a Wi-Fi network
    measured 0 dB or less, and BR/EDR's 3 dB gate skipped them); a file has no time budget, and each stage's own
    search and bound decide. The live loop and --band-evidence (support None) keep the gate."""
    key = cache_key(pr, t, capiq) if cache is not None else None
    if key is not None and key in cache:
        v, d = cache[key]
    else:
        em, cand = stage_emission(pr, e, m, t, snr, capiq, support, boxes)
        v, d = run_stages(pr, em, cand)
        if key is not None and cacheable(v, d):
            cache[key] = (v, d)
    ran = (v is not None and v.attempted) or (d is not None and d.attempted)
    if pool is not None:
        pool.add(pr, e, v, d, role)
    return v, d, ran


def uses_try(pr: str) -> bool:
    """Does this waveform use one of the ladder's tries (max_protocols)? A verifier that says `extra_try` does not (wave 3C: the land-mobile
    waveforms that share a record with P25 and DMR but are rarer): it is tried where its record lists it, and what came
    after it in the ladder is tried as before it existed."""
    return not getattr(registry.verifier(pr), "extra_try", False)


def cache_key(pr: str, t: Track, capiq) -> tuple | None:
    """The per-capture cache key of a fixed-channel waveform on a track's box (_stages_cached): (waveform, its first
    channel or, all_channels, every channel the box covers, the stage engine); None for a box-rule waveform."""
    if not _fixed_channel(pr):
        return None
    st = _stage(pr)
    if getattr(st, "all_channels", False):              # every channel the box covers (phase 6G): keyed by all of them
        cands = st.centres(Emission(source=capiq, f_lo=t.f_lo, f_hi=t.f_hi))
        return (pr, tuple(cands), stage_engine.array_kind()) if cands else None
    cands = centre_for(pr, t.fc, t.bw, capiq.rate)
    return (pr, cands[0], stage_engine.array_kind()) if cands else None


def cacheable(v, d) -> bool:
    """A result the per-capture cache keeps: the verifier ran, or the demodulator decoded or did not skip."""
    return (v is not None and v.attempted) or (d is not None and (d.ok or "skipped" not in d.evidence))


def stage_emission(pr: str, e: dict, m, t: Track, snr: float, capiq, support=None, boxes=None) -> tuple:
    """(Emission, Candidate) _stages_cached hands run_stages for one waveform on one track."""
    meta = {"spans": support.spans()} if support is not None else {}
    if boxes is not None:
        meta["boxes"] = boxes
    em = Emission(source=capiq, f_lo=t.f_lo, f_hi=t.f_hi, snr_db=snr if support is None else None, track_id=t.tid, meta=meta)
    return em, Candidate(e["id"], e.get("label", ""), float(m.conf) if m else 0.0, waveforms=[pr])


def _own_level(pr: str, v, d, cand_conf: float, support, in_band: dict):
    """(v, d, level, conf, why) the ladder reads for one waveform: the cached results themselves, or (file mode, a
    support given) their restriction to the track's own events; the level of the in-band rest goes to `in_band`."""
    if support is not None and (v is not None or d is not None):
        from .attribution import attribute
        a = attribute(support, v, d)
        v, d = a.v, a.d
        if a.band_level >= Level.VERIFIED and a.band_level > in_band.get(pr, Level.DETECTED):
            in_band[pr] = a.band_level
        v, d = pay(v, d, support.looks)
    level, conf, why = ladder(cand_conf, v, d)
    return v, d, level, conf, why


def _coexisting(cl: Classification, t: Track, e: dict, results: dict, snr: float, capiq, cache: dict | None, support, pool=None,
                boxes=None) -> None:
    """File mode: a track settled at VERIFIED or CONFIRMED as record `e` also tries the record's `coexist:` waveforms
    (an FM station's HD Radio sidebands and SAME, LTE-M on an LTE cell, HT / Wi-Fi Direct / AWDL on a Wi-Fi channel)
    on its own evidence, outside the budget; each is listed with the level it reached and the network / station
    identity its own events carried. The label, level and confidence stay those of the ladder. A generator (part of
    ladder_steps): it yields its stage requests."""
    if cl.level < Level.VERIFIED or capiq is None:
        return
    from .ledger import keep_identity
    out = []
    for w in protocols_for_entry(e["id"], {"waveforms": list(e.get("coexist") or [])}):
        if w == cl.waveform_id:
            continue
        if w in results:
            _, v, d, level, _ = results[w]
        else:
            v, d, _ = yield StageRequest((w, e, None, t, snr, capiq, cache, support, pool, "coexist", boxes))
            v, d, level, _, _ = _own_level(w, v, d, 0.0, support, {})
            if v is not None:
                cl.verify.append(v)
            if d is not None:
                cl.demod.append(d)
        idn = {}
        for x in ((v.events or []) if v is not None else []) + ((d.events or []) if d is not None else []):
            idn.update(x.identity or {})
        if d is not None and d.ok and not idn and not str(d.evidence).startswith(("own regions:", "in band:")):
            idn = keep_identity(d.fields)
        out.append((w, level, idn if level >= Level.VERIFIED else {}))
    cl.coexist = out


def _alt_waveforms(c: Candidate) -> list[str]:
    """The waveforms of an alternative that have a verifier or a demodulator (protocols_for_entry of its entry)."""
    return protocols_for_entry(c.entry_id, {"waveforms": c.waveforms})


def _tie_outcomes(alts: list[Candidate], results: dict) -> str:
    """Set hints["stage2"] of every alternative (what its waveforms gave: "<waveform> verified", "... not verified",
    "... not tried" when the budget ran out first, "no verifier") and return them as one evidence string. A waveform
    two alternatives list ran once (under the first in the ladder's order) and counts for both."""
    parts = []
    for c in alts:
        mine = _alt_waveforms(c)
        if not mine:
            c.hints["stage2"] = "no verifier"
        else:
            c.hints["stage2"] = ", ".join(f"{pr} {results[pr][3].name.lower() if results[pr][3] >= Level.VERIFIED else 'not verified'}" if pr in results
                                          else f"{pr} not tried" for pr in mine)
        parts.append(f"{c.label}: {c.hints['stage2']}")
    return "; ".join(parts)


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


def observed_time(cap: dict, tracks: list) -> list[tuple[float, float]] | None:
    """The time the detector analysed, as (t0, t1) intervals: `cap["observed"]` from the loader (a mask detector looks at
    one frame in two to four; a preprocessed folder lists its frames; SigMF annotations cover the whole recording),
    else the frames that hold a detection (a lower bound)."""
    if cap.get("observed"):
        return [(float(a), float(b)) for a, b in cap["observed"]]
    frs = [r for t in tracks for r in t.regions]
    if not frs:
        return None
    fs_ = float(frs[0].frame_s)
    return [(f * fs_, (f + 1) * fs_) for f in sorted({r.frame for r in frs})]


def run_capture(stem: str, cap: dict, library: dict, margin: float, measure: bool = True, max_tracks: int = 600, quiet: bool = False,
                attempt_decode: bool = False, max_decode_tracks: int = 400, band_evidence: bool = False, box_estimates: bool = True,
                emitters: bool = True, whole: bool = True, artefacts: bool = True, receiver_profile: str | None = None, thorough=None):
    """Classify one capture (module docstring). Phase 5F: the ladder labels each track from its own evidence (the
    events inside its detector regions, pipeline.attribution), a skipped waveform does not use one of the four tries,
    and a settled track tries its record's coexisting waveforms; `band_evidence=True` turns the three off (a track takes
    whatever its verifiers find in its band over the whole recording, the behaviour before phase 5F). Phase 6B: then
    every box gets its own label (add_box_labels; `box_estimates=False`: a box of a bursty track without own evidence
    stays `signal` instead of taking the track's label as a candidate estimate). Phase 11A: a recording longer than one pass
    analyses (CaptureIQ.max_samples) is gone through in windows (pipeline.windows; `whole=False`: the first pass only), and boxes left
    open that a receiver artefact explains take its label as a best guess (pipeline.artefacts; `receiver_profile`: the file or folder of the
    receiver's profile, "none", or None: the one kept for the serial in the recording's metadata, pipeline.receiver_profile). Phase 23E: `thorough`, a
    pipeline.thorough.Budget (what `nacw classify` passes; None, the default here, is its `--quick`): no caps on tracks (but in the bands of pipeline.limits), and after the ladder and the emitter search every other waveform a box could be is asked (thorough.comb)"""
    t0 = time.time()
    free = None if thorough is None else lambda t: not limits.touches(t.f_lo, t.f_hi)      # the tracks no cap holds back
    tracks = build_tracks(cap["regions"], cap["n_frames"])
    capiq = None
    if cap.get("data_path"):
        capiq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"], backend=extract_backend())
        grids = pilot_grids_from_manifest(library)
        for t in limits.within(tracks, max_tracks, free):
            try:
                t.iq = iq_features(t, cap["data_path"], cap["dtype"], grids)
            except Exception as ex:  # noqa: BLE001
                t.iq = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
    sdws: dict[int, dict] = {}
    if measure and capiq is not None:
        # NACW_MEASURE / --measure: legacy (measure_track per track) or batch (measure_tracks, NumPy or CuPy)
        sdws = measure_all(limits.within(tracks, max_tracks, free), capiq, quiet=quiet, stem=stem, t_start=t0)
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
    obs = None if band_evidence else observed_time(cap, tracks)
    from .boxes import ResultPool
    parts = []                                         # phase 11A: the windows after the first pass
    if whole and measure and attempt_decode and capiq is not None and not band_evidence:
        parts = plan(cap["regions"], obs, capiq.rate, capiq.n_total, capiq.n, capiq.max_samples)
    looks = 1 + len(parts)
    comb = thorough is not None and attempt_decode and capiq is not None and not band_evidence
    notes = asks.Notes(looks) if comb else None
    pool = None if band_evidence else ResultPool(looks)     # phase 6B: every whole-band result, for the box labels
    file_boxes = None if band_evidence else capture_boxes(tracks)
    t1 = time.time()
    # (track, sdw, decision, best, matches, why, Classification) of every track; its stage-1 record's candidate confidence
    with asks.noting(notes):
        per_track, s1_conf, n_dec = climb(tracks, sdws, band, library, margin, capiq, obs, pool, file_boxes, attempt_decode, max_decode_tracks,
                                          band_evidence, looks, free)
        if parts:
            per_track = later_windows(parts, per_track, s1_conf, sdws, tracks, capiq, cap, library, margin, obs, pool, file_boxes, max_tracks,
                                      max_decode_tracks, looks, quiet, stem, free)
            cap["windows"] = looks
    t_dec = time.time() - t1
    for t, s, dn, best, matches, why, cl in per_track:
        if cl.level >= Level.VERIFIED:
            why = "ok"
        for m in matches:                                               # every stage-1 candidate is capped
            if m is not best or cl.level < Level.VERIFIED:
                m.conf = min(m.conf, CANDIDATE_CONF_CAP)
        matches.sort(key=lambda m: -m.conf)
        top = matches[0] if matches else None
        dec = best.decode if (best is not None and cl.level >= Level.VERIFIED) else None
        # an open stage-1 tie (no single best): labelled "~A|B" at CANDIDATE (or VERIFIED once narrowed), entry = the first
        # alternative; its stage-1 columns (verified, contradictions) stay empty, each alternative's are in `alternatives`
        tie = best is None and bool(cl.alternatives)
        first = next((m for m in matches if m.entry["id"] == cl.entry_id), None) if tie else None
        lead = best if best is not None else first
        row = {"capture": stem, "track": t.tid, "n_regions": len(t.regions), "frames_present": len({r.frame for r in t.regions}), "frames_total": t.n_frames_total,
               "fc_hz": round(t.fc, 1), "bw_hz": round(t.bw, 1), "f_lo_hz": round(t.f_lo, 1), "f_hi_hz": round(t.f_hi, 1), "duty_mask": round(t.duty, 3),
               "persistence": round(t.persistence, 3), "temporal": t.temporal, "cut": t.cut, **sdw_summary(s),
               "estimate": label_text(cl) if (best or tie) else "signal", "entry": best.entry["id"] if best else cl.entry_id if tie else "",
               "variant": best.variant if best else "",
               "confidence": round(cl.confidence, 3) if (best or tie) else "",
               "v1_confidence": round(lead.v1.conf, 3) if lead else (round(top.v1.conf, 3) if top else ""),
               "descriptor_factor": round(lead.factor, 3) if lead else (round(top.factor, 3) if top else ""),
               "support": round(lead.support, 3) if lead else "", "verified": ";".join(r.name for r in best.verified) if best else "",
               "contradictions": ";".join(f"{r.name}({r.membership:.2f})" for r in best.contradictions) if best else "",
               "evidence": ("; ".join(best.v1.evidence) + " | SDW: " + "; ".join(r.evidence for r in best.verified + best.contradictions if r.evidence)
                            + (f" | variant: {best.variant_evidence}" if best.variant else "")) if best else cl.evidence if tie else why,
               "level": cl.level.name.lower() if (best or tie) else "detected",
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
               "alternatives": alternatives_text(cl.alternatives), "resolved_by": cl.resolved_by or "",
               "in_band": in_band_text(cl.in_band), "coexist": coexist_text(cl.coexist),
               "_best": best, "_class": cl, "_track": t, "_sdw": s}
        rows.append(row)
    if attempt_decode and not quiet and n_dec:
        n_c = sum(1 for r in rows if r["level"] == "confirmed")
        n_v = sum(1 for r in rows if r["level"] == "verified")
        print(f"   {stem}: stages 2 / 3 attempted on {n_dec} tracks ({t_dec:.0f} s): {n_c} confirmed, {n_v} verified", flush=True)
    # phase 10W: the channels merged or coarse boxes cover, searched with the waveforms' own stages (pipeline.emitters)
    found, spectrum, copies, combed = [], None, None, None
    if emitters and attempt_decode and capiq is not None and not band_evidence:
        from .emitters import drop_mixed_variants, find_emitters, label_tracks
        t1 = time.time()
        with asks.noting(notes):
            found, spectrum = find_emitters(capiq, tracks, rows, library, obs, pool)
        if comb:
            combed = go_through(capiq, tracks, rows, library, obs, pool, found, spectrum, notes, thorough, quiet)
            spectrum = combed.spectrum
        t2 = time.time()
        # phase 17A: what the receiver shows a second time at the mirrored frequency is no emitter (pipeline.images)
        copies = copies_in(capiq, pool, found)
        if copies:
            found = copies.settle_found(found)
            copies.note(found)
            copies.settle_again(tracks, rows, copies.clean(pool), obs)
        cap["copies_seconds"] = round(time.time() - t2, 3)
        n_lab = label_tracks(tracks, rows, found, spectrum, obs)
        drop_mixed_variants(tracks, rows, found)
        cap["emitters_seconds"] = round(time.time() - t1, 3)
        if not quiet and found:
            print(f"   {stem}: {len(found)} emitters ({how_found(found)}, "
                  f"{cap['emitters_seconds']:.1f} s), {n_lab} tracks labelled from them", flush=True)
    elif attempt_decode and capiq is not None and not band_evidence:
        if comb:
            combed = go_through(capiq, tracks, rows, library, obs, pool, found, spectrum, notes, thorough, quiet)
            spectrum = combed.spectrum
        t2 = time.time()
        copies = copies_in(capiq, pool, [])
        copies.settle_again(tracks, rows, copies.clean(pool), obs)
        cap["copies_seconds"] = round(time.time() - t2, 3)
    cap["emitters"], cap["receiver_profile"], cap["copies"] = found, receiver_profile, copies
    if comb:
        cap["combed"], cap["notes"] = combed, notes
    if capiq is not None:
        cap["source"] = capiq
        cap["n_total"], cap["analysed_s"] = int(capiq.n_total), capiq.n / capiq.rate
    cap["box_stats"] = add_box_labels(stem, tracks, rows, pool, obs, s1_conf, band_evidence, quiet, box_estimates, found, spectrum,
                                      capiq if (attempt_decode and artefacts and not band_evidence) else None, library, cap)
    if combed is not None:                              # what the comb found on channels of their own: listed, and no box is labelled from the list
        cap["emitters"] = [*found, *(e for e in combed.emitters if all(e is not x for x in found) and (not copies or not copies.is_copy(e)))]
    return tracks, rows, sdws, band


def let_go(cap: dict) -> None:
    """Drop from a capture that is done what only its own labelling needed: the recording's samples and every array made of them, the pool of stage results, the receiver's copies, the comb's asks.
    What the writers of a run read stays: the loader's fields, `tracks_`, `emitters`, `n_total`, `analysed_s`, `box_stats` without its context, and of the comb its figures (`combed.stats`)."""
    source, stats, combed = cap.pop("source", None), cap.get("box_stats"), cap.get("combed")
    if source is not None:
        source.free()
    if stats is not None:
        cap["box_stats"] = {k: v for k, v in stats.items() if not k.startswith("_")}
    for k in ("copies", "notes", "artefacts"):
        cap.pop(k, None)
    if combed is not None:
        cap["combed"] = SimpleNamespace(stats=combed.stats)
    del source, stats, combed
    gc.collect()                                        # results and labels point at one another: left alone, their arrays wait for a collection that may not come before the next capture


def copies_in(capiq, pool, found: list):
    """The receiver's copies among the results of a recording: the pool's, and those of the emitters found on channels of their own."""
    from .images import Copies, find_images
    if pool is None:
        return Copies([])
    return Copies(find_images(capiq, [(it.waveform, it.v, it.d) for it in pool.items] + [(e.waveform, e.v, e.d) for e in found]
                              + [(w, replace(v, events=None), None) for w, v in pool.places]))


def how_found(found: list) -> str:
    """Of the emitters of a recording: how many the searches inside the boxes found, on a tenth of a second and by averaging over the recording (the rest are
    the tracks' own)."""
    from .emitters import HOW_AVERAGED
    n, k = (sum(1 for e in found if e.source == s) for s in ("search", HOW_AVERAGED))
    return f"{n} found inside the boxes" + (f", {k} more by averaging over the recording" if k else "")


def climb(tracks: list, sdws: dict, band: dict, library: dict, margin: float, capiq, obs, pool, file_boxes, attempt_decode: bool,
          max_decode_tracks: int, band_evidence: bool = False, looks: int = 1, free=None) -> tuple[list, dict, int]:
    """Stage 1's decision and the evidence ladder of every track (grouped or per track, pipeline.grouped): ([(track, sdw, decision, best,
    matches, why, Classification)], {track: candidate confidence of its stage-1 record}, tracks that tried a waveform)."""
    from .attribution import Support
    from .grouped import current_ladder, possible_keys
    grouped = current_ladder() == "grouped"
    empty = {"measured": False}
    dec_cache: dict = {}
    s1_conf: dict = {}
    per_track: list = []
    jobs = []                                          # the grouped ladder (phase 8P): (index, steps, possible keys, first request)
    n_dec = 0
    for t in tracks:
        s = sdws.get(t.tid, empty)
        dn = decide_v2(t, s, band, library, margin)
        best, matches, why = dn
        lead0 = best if best is not None else (dn.alternatives[0] if dn.alternatives else None)
        s1_conf[t.tid] = candidate_confidence(lead0.conf) if lead0 is not None else 0.0
        cl = None
        if attempt_decode and (n_dec < max_decode_tracks or free is not None and free(t)):
            if band_evidence:
                args = dict(cache=dec_cache, alternatives=dn.alternatives)
            else:
                sup = Support.of(t, obs)
                sup.looks = looks
                args = dict(cache=dec_cache, alternatives=dn.alternatives, support=sup, skips_use_tries=False, coexist=True,
                            pool=pool, boxes=file_boxes)
            if grouped:                                # started here, its stage requests served in rounds below
                steps = ladder_steps(t, s, best, matches, capiq, **args)
                try:
                    req = next(steps)
                    jobs.append((len(per_track), steps, possible_keys(t, capiq, matches, best, dn.alternatives), req))
                    n_dec += 1                         # a ladder that asks for a stage tries a waveform (cl.attempts)
                except StopIteration as stop:
                    best, cl = stop.value
            else:
                best, cl = apply_ladder(t, s, best, matches, capiq, **args)
                n_dec += 1 if cl.attempts else 0
        else:
            best, cl = apply_ladder(t, s, best, matches, None, alternatives=dn.alternatives)   # no IQ given: the stage-1 candidate
        per_track.append((t, s, dn, best, matches, why, cl))
    if jobs:
        for i, (best, cl) in run_ladders(jobs).items():
            t, s, dn, _, matches, why, _ = per_track[i]
            per_track[i] = (t, s, dn, best, matches, why, cl)
    return per_track, s1_conf, n_dec


def later_windows(parts: list, per_track: list, s1_conf: dict, sdws: dict, tracks: list, capiq, cap: dict, library: dict, margin: float, obs,
                  pool, file_boxes, max_tracks: int, max_decode_tracks: int, looks: int, quiet: bool, stem: str, free=None) -> list:
    """The recording after the first pass (phase 11A, pipeline.windows): stage 1 and the ladder in every window, its results in `pool` at
    the recording's times, and for each track the pass that speaks for it. Returns per_track with those; `sdws` and `s1_conf` follow."""
    from .attribution import Support
    from .boxes import ResultPool
    rate = capiq.rate
    grids = pilot_grids_from_manifest(library)
    first_end = min(capiq.n / rate, parts[0].core_t0)

    def seen(regs) -> float:
        return sum(float(r.dur) for r in regs)
    passes = {t.tid: [(p, s1_conf.get(t.tid, 0.0), seen([r for r in t.regions if r.t0 + 0.5 * r.dur < first_end]))]
              for t, p in zip(tracks, per_track)}
    # an always-on emitter the first pass confirmed: its boxes are slices of it, nothing is gained by decoding it again
    settled = {p[0].tid for p in per_track if p[6].level == Level.CONFIRMED and p[3] is not None and p[3].entry.get("temporal") != "bursty"
               and Support.of(p[0], obs).always_on}
    capiq.free()
    for k, w in enumerate(parts):
        t0 = time.time()
        off = w.start / rate
        here = limits.within(tracks_in([t for t in tracks if t.tid not in settled], w, rate), max_tracks, None if free is None else lambda x: free(x[0]))
        if not here:
            continue
        win = capiq.window(w.start, w.count)
        for _, at, moved in here:
            try:
                moved.iq = iq_features(at, cap["data_path"], cap["dtype"], grids)
            except Exception as ex:  # noqa: BLE001
                moved.iq = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
        subs = [m for _, _, m in here]
        found = measure_all(subs, win, quiet=True, stem=stem)
        band = measure_band([(t, found[t.tid]) for t in subs if t.tid in found], win.n / rate)
        lo, hi = w.start / rate, (w.start + w.count) / rate
        near = [(a - off, b - off, x, y) for a, b, x, y in file_boxes if b > lo and a < hi]
        mine = ResultPool(looks)
        got, conf1, n_dec = climb(subs, found, band, library, margin, win, observed_in(obs, w, rate), mine, near, True, max_decode_tracks, False, looks, free)
        for it in mine.items:
            pool.add(it.waveform, it.entry, to_recording(it.v, off), to_recording(it.d, off), it.role)
        pool.places += [(w, to_recording(v, off)) for w, v in mine.places]
        for (t, at, _), p in zip(here, got):
            passes[t.tid].append(((t, *p[1:]), conf1.get(t.tid, 0.0), seen(at.regions)))
        win.free()
        if not quiet:
            print(f"   {stem}: window {k + 2}/{looks} ({w.core_t0:.3f}-{w.core_t1:.3f} s): {len(here)} tracks, {n_dec} tried, {time.time() - t0:.0f} s", flush=True)
    out = []
    for t in tracks:
        ps = passes[t.tid]
        i = choose([(p[6].level, p[6].confidence, p[6].label, sec, p[1].get("measured", False)) for p, _, sec in ps])
        p, conf, _ = ps[i]
        s1_conf[t.tid] = conf
        if p[1].get("measured"):
            sdws[t.tid] = p[1]
        out.append(p)
    return out


def capture_boxes(tracks: list) -> list[tuple[float, float, float, float]]:
    """Every detector region of the capture, padded by the attribution padding (rows, bins): (t0, t1, f_lo, f_hi). File
    mode hands them to the stages (Emission.meta["boxes"]) so a search can spend its effort inside the boxes."""
    from .attribution import PAD_BINS, PAD_ROWS
    return [(r.t0 - PAD_ROWS * r.row_s, r.t0 + r.dur + PAD_ROWS * r.row_s, r.f_lo - PAD_BINS * r.bin_hz, r.f_hi + PAD_BINS * r.bin_hz)
            for t in tracks for r in t.regions]


def add_box_labels(stem: str, tracks: list, rows: list[dict], pool, obs, s1_conf: dict, band_evidence: bool = False,
                   quiet: bool = True, estimates: bool = True, emitters: list | None = None, spectrum=None, iq=None, library: dict | None = None,
                   cap: dict | None = None) -> dict:
    """Phase 6B: a label and a level for every box (pipeline.boxes.label_boxes); each row gains the per-track counts
    (boxes_confirmed / _verified / _candidate / _detected, box_labels), `_boxes` (its BoxLabels in time order, for
    lut_boxes.csv) and `_box_of` (region id -> BoxLabel, for annotate). With band_evidence every box takes its track's
    label and level (the behaviour before phase 6B, how = "track label"). Returns the capture's box statistics: the
    seconds the box labels took, and where the pooled events lie (boxes.event_coverage: in boxes, split over boxes, in
    no box, in frames the detector did not analyse, and what those would reach as boxes of their own)."""
    from .boxes import HOW_INHERIT, BoxLabel, event_coverage, label_boxes, track_counts, written
    t0 = time.time()
    cap_ctx = {"pool": pool, "obs": obs, "s1_conf": s1_conf, "band_evidence": band_evidence, "estimates": estimates,
               "emitters": emitters, "spectrum": spectrum, "iq": iq, "library": library, "source": (cap or {}).get("source")}
    copies = (cap or {}).get("copies")
    if copies:
        pool = copies.clean(pool)
    if band_evidence:
        by_tid = {}
        for t, r in zip(tracks, rows):
            lv = Level[r["level"].upper()] if r.get("level") else Level.DETECTED
            lab = r["estimate"][len(PREFIX):] if r["estimate"].startswith(PREFIX) else r["estimate"]
            by_tid[t.tid] = [BoxLabel(reg, t.tid, k, written(lab, lv), lv, float(r["confidence"] or 0.0) if lv > Level.DETECTED else 0.0,
                                      r["_class"].waveform_id if r.get("_class") is not None else "", r.get("entry", ""), HOW_INHERIT)
                             for k, reg in enumerate(sorted(t.regions, key=lambda x: (x.t0, x.f_lo)))]
    else:
        by_tid = label_boxes(tracks, rows, pool, obs, s1_conf, estimate=estimates)
    from .attribution import Support
    from .boxes import MIN_TRACK_SHARE, from_boxes, minority_text, share_text, track_contents
    moved_of = {}
    for t, r in zip(tracks, rows):
        bs = by_tid.get(t.tid, [])
        res = None if band_evidence else from_boxes(bs, r["_class"].waveform_id if r.get("_class") is not None else "")
        candidate = res is not None and bool(t.regions) and not Support.of(t, obs).always_on
        # wave 3B round 3: the boxes relabel the track only when the boxes carrying the label hold MIN_TRACK_SHARE of
        # the track's airtime x bandwidth (one confirmed hop packet in 1 of a spur track's 77 boxes does not)
        small = candidate and res["track_share"] < MIN_TRACK_SHARE and not _same_label(r, res)
        moved_of[t.tid] = (res, small, candidate and not small and follow_boxes(r, res, bs))
        if res_always(t, obs) and not band_evidence:
            withdraw_packets(r, bs, pool)
    if library is not None and not band_evidence:
        from .emitters import keep_inside
        keep_inside(by_tid, rows, emitters, library, spectrum)
    if emitters and estimates and not band_evidence:
        # phase 10W: last, so that a box its own track's evidence can label (follow_boxes) keeps that label
        from .emitters import annotation, label_boxes_from, not_filled
        label_boxes_from(by_tid, emitters, spectrum)
        not_filled(by_tid, emitters)
        for r in rows:
            r["_emitters_of"] = {id(b.region): annotation(emitters, b.region.f_lo, b.region.f_hi) for b in by_tid.get(r["track"], [])}
    n_copy = 0
    if copies and library is not None and not band_evidence:
        n_copy = copies.label(by_tid, obs, library, guess=iq is not None and estimates)
    n_art, n_band, t_art = 0, 0, time.time()
    if iq is not None and library is not None and estimates and not band_evidence:
        # phase 11A: last of all, a box nothing labelled that a receiver artefact, or a burst's licensed band, explains
        from .artefacts import label_open
        n_art, n_band, art = label_open(by_tid, iq, library, (cap or {}).get("artefacts"), (cap or {}).get("receiver_profile"))
        if cap is not None:
            cap["artefacts"] = art
        for r in rows:
            if not follow_artefact(r, by_tid.get(r["track"], [])):
                follow_noise(r, by_tid.get(r["track"], []))
    t_art = time.time() - t_art
    box_figures(by_tid, rows, emitters)
    if (cap or {}).get("combed") is not None:
        say_what_was_asked(tracks, rows, by_tid, cap["combed"], cap["notes"])
    for t, r in zip(tracks, rows):
        bs = by_tid.get(t.tid, [])
        res, small, moved = moved_of[t.tid]
        r.update(track_counts(bs))
        r["box_minority"] = minority_text(res, followed=not small)
        r["label_source"] = "boxes" if moved else (r.get("label_source") or "")
        r["label_share"] = share_text(res) if moved else (share_text(res, followed=False) if small else "")
        r["box_contains"] = track_contents(bs)
        r["_boxes"] = bs
        r["_box_of"] = {id(b.region): b for b in bs}
    from .boxes import box_event_counts
    stats = {"seconds": round(time.time() - t0, 3), "pooled": len(pool) if pool is not None else 0, "box_events": box_event_counts(by_tid),
             **({"artefact_boxes": n_art, "licensed_band_boxes": n_band, "open_seconds": round(t_art, 3)} if n_art or n_band else {}),
             **({"copies": {**copies.counts(), "boxes": n_copy, "seconds": (cap or {}).get("copies_seconds", 0.0)}} if copies else {})}
    if pool is not None and len(pool):
        t1 = time.time()
        stats["events"] = event_coverage(pool, obs, tracks)
        stats["events_seconds"] = round(time.time() - t1, 3)
    if not quiet:
        n = sum(len(v) for v in by_tid.values())
        print(f"   {stem}: {n} boxes labelled in {stats['seconds']:.1f} s ({stats['pooled']} pooled results)", flush=True)
    stats["_ctx"] = cap_ctx
    return stats


def box_figures(by_tid: dict, rows: list[dict], emitters: list | None) -> None:
    """Phase 20A: the false-alarm bound and the integrity bits of the boxes that carry their track's level (log10_pfa, bits: for the annotation and
    lut_boxes.csv, no label reads them): the track's own, or those of the carrier in the box where the box has its level from that one
    (emitters.keep_inside, whose question is asked again here)."""
    from .boxes import HOW_ALWAYS_ON, HOW_INHERIT
    from .emitters import HOW_EMITTER, STEP_BINS, _whole_stations, carriers_of
    for r in rows:
        bs, cl = by_tid.get(r["track"], []), r.get("_class")
        mine = [b for b in bs if b.how in (HOW_ALWAYS_ON, HOW_INHERIT) and b.level >= Level.VERIFIED]
        if not mine or cl is None:
            continue
        lp, bits = result_figures(cl)
        t_lo, t_hi = min(float(b.region.f_lo) for b in bs), max(float(b.region.f_hi) for b in bs)
        for b in mine:
            if r.get("label_source") != HOW_EMITTER and (b.level, b.waveform) == (cl.level, cl.waveform_id):
                b.log10_pfa, b.bits = lp, float(bits or 0.0)
                continue
            b.log10_pfa, b.bits = None, 0.0
            lo, hi, col = float(b.region.f_lo), float(b.region.f_hi), float(b.region.bin_hz)
            es = [e for e in emitters or [] if e.entry.get("id") == b.entry and e.f_hi > t_lo and e.f_lo < t_hi]
            here = carriers_of(_whole_stations(es), lo, hi, STEP_BINS * col, col) if es else None
            e = next((x for x in here[1] if x.waveform == b.waveform), None) if here is not None else None
            if e is not None:
                b.log10_pfa, b.bits = e.log10_pfa, float(e.bits) if e.level == Level.CONFIRMED else 0.0


def res_always(t: Track, obs) -> bool:
    from .attribution import Support
    return bool(t.regions) and Support.of(t, obs).always_on


def back_to_signal(row: dict, why: str) -> None:
    """A verified track loses its label: its row is an open detection again."""
    cl = row["_class"]
    row.update(estimate="signal", entry="", variant="", level="detected", confidence="", integrity_bits="", payload=Payload.NOT_ATTEMPTED.value,
               encryption="", verified_by="", decoded="", decode_summary="", decode_fields="", coexist="", verified="", contradictions="",
               evidence=why, _best=None)
    cl.label, cl.level, cl.confidence, cl.waveform_id, cl.entry_id, cl.variant = "signal", Level.DETECTED, 0.0, "", "", ""
    cl.verified_by, cl.integrity_bits, cl.encryption, cl.coexist, cl.payload = "", 0.0, "", [], Payload.NOT_ATTEMPTED


def withdraw_packets(row: dict, boxes: list, pool) -> bool:
    """Phase 11A: an always-on track that packets confirmed only in passing is not theirs (a clock line at 5625 MHz that Wi-Fi crosses; a 20 MHz
    merged box over a busy part of 2.4 GHz, to which build_tracks had joined 643 boxes of other packets): when its own boxes do not carry the
    label (boxes.unsettled_packets) the track goes back to `signal` and the waveform is listed as found in its band. Its boxes without
    evidence of their own keep the record as a best guess only where they have the width and length of one of its packets
    (leftovers.fits), else they are open. True when the row changed."""
    from .boxes import HOW_NONE, HOW_TRACK, _is_packets, unsettled_packets
    from .leftovers import fits
    cl = row.get("_class")
    if cl is None or cl.level < Level.VERIFIED or pool is None or not _is_packets(pool, row.get("entry", "")) or not unsettled_packets(boxes, cl.waveform_id):
        return False
    entry = next(it.entry for it in pool.items if (it.entry or {}).get("id") == row["entry"])
    if all(w != cl.waveform_id for w, _ in cl.in_band):
        cl.in_band = sorted([*cl.in_band, (cl.waveform_id, cl.level)], key=lambda x: (-int(x[1]), x[0]))
    row["in_band"] = in_band_text(cl.in_band)
    back_to_signal(row, f"always on; {cl.waveform_id} packets cross it ({cl.verified_by[:120]})")
    for b in boxes:
        if b.how != HOW_TRACK:
            continue
        if entry.get("bandwidth_hz") and fits(entry, float(b.region.f_hi - b.region.f_lo), float(b.region.dur)):
            b.label = PREFIX + entry.get("label", "")
        else:
            b.label, b.level, b.confidence, b.waveform, b.entry, b.how, b.evidence = "signal", Level.DETECTED, 0.0, "", "", HOW_NONE, ""
    return True


def _same_label(row: dict, res: dict) -> bool:
    """The boxes carry the track's own waveform already (the ladder settled on it): only its level can follow them."""
    cl = row.get("_class")
    return cl is not None and cl.waveform_id == res["waveform"] and bool(row.get("level")) and Level[row["level"].upper()] >= Level.VERIFIED


def follow_boxes(row: dict, res: dict, boxes: list) -> bool:
    """Phase 6B round 2: a track (not always-on) takes the waveform its own-evidence boxes carry (round 3: the most
    airtime x bandwidth among the boxes it labels, contents never), at the best level those boxes reach
    (pipeline.boxes.from_boxes), where that differs from the ladder's label (the 5F rule: the
    waveform whose own events lie in most boxes) or reaches a higher level; the same waveform never loses a level. The
    row's label, entry, variant, level, confidence, integrity bits, payload, encryption, verified_by and decoded follow
    the boxes (the decode summary and fields of the old label are cleared); the track's boxes without evidence of their
    own take the new label as an estimate. Returns True when the row changed."""
    from .boxes import bare, retarget_estimates, written
    cl = row.get("_class")
    lv_t = Level[row["level"].upper()] if row.get("level") else Level.DETECTED
    w_t = cl.waveform_id if (cl is not None and lv_t >= Level.VERIFIED) else ""
    w, lvl, b = res["waveform"], Level(res["level"]), res["best"]
    if w == w_t and lvl <= lv_t:
        return False
    same = w == w_t
    lab = bare(row["estimate"]) if same else bare(b.label)
    row["estimate"] = written(lab, lvl)
    if not same:
        row["entry"], row["variant"] = b.entry, (lab.split("/", 1)[1] if "/" in lab else "")
        row["decode_summary"], row["decode_fields"] = "", ""
        if row.get("alternatives"):                     # a stage-1 tie the boxes settle
            row["resolved_by"] = f"boxes:{w}"
    row["level"], row["confidence"] = lvl.name.lower(), round(b.confidence, 3)
    row["integrity_bits"] = round(b.bits, 1) if b.bits else ""
    row["payload"], row["encryption"] = b.payload, b.encryption
    row["decoded"] = w if lvl == Level.CONFIRMED else ""
    row["verified_by"] = (f"{w}: boxes: {res['count']} of {res['n']} own-evidence boxes carry it ({res['area_share']:.2f} of their area), "
                          f"best {lvl.name.lower()}: {b.evidence}")[:300]
    if cl is not None:
        cl.label, cl.level, cl.confidence, cl.waveform_id, cl.entry_id = lab, lvl, b.confidence, w, row["entry"]
        cl.verified_by, cl.integrity_bits, cl.encryption = row["verified_by"], b.bits, b.encryption
    retarget_estimates(boxes, lab, row["entry"], res["count"] / max(res["n"], 1))
    return True


def follow_artefact(row: dict, boxes: list) -> bool:
    """Phase 11A: a track no stage verified whose boxes are, for at least half of their time, a line of the receiver or of a clock takes that label (a best
    guess). Returns True when the row changed."""
    from .artefacts import HOW_ARTEFACT, HOW_CLOCK, track_artefact
    cl = row.get("_class")
    if cl is None or cl.level >= Level.VERIFIED or (row.get("_track") is not None and row["_track"].forced_label):
        return False
    a = track_artefact(boxes)
    if a is None:
        return False
    lab, rec, share = a
    lead = max((b for b in boxes if b.how in (HOW_ARTEFACT, HOW_CLOCK) and b.entry == rec), key=lambda b: float(b.region.dur))
    row["estimate"], row["entry"], row["variant"], row["level"] = lab, rec, "", Level.CANDIDATE.name.lower()
    row["confidence"], row["label_source"], row["alternatives"] = round(lead.confidence, 3), lead.how, ""
    row["verified"], row["contradictions"], row["evidence"] = "", "", f"{share:.2f} of the time of its boxes: {lead.evidence}"
    cl.label, cl.level, cl.confidence, cl.waveform_id, cl.entry_id, cl.variant = bare_label(lab), Level.CANDIDATE, lead.confidence, "", rec, ""
    cl.evidence, cl.alternatives = row["evidence"], []
    row["_best"] = None
    return True


def follow_noise(row: dict, boxes: list) -> bool:
    """Phase 12G: a stage-1 guess about a track goes when its boxes lost it for holding nothing of their own (artefacts.is_noise) and none keeps it. Returns True when
    the row changed."""
    from .artefacts import NOISE
    cl = row.get("_class")
    if (cl is None or cl.level != Level.CANDIDATE or row["_track"].forced_label or not any(b.evidence == NOISE for b in boxes)
            or any(b.level > Level.DETECTED for b in boxes)):
        return False
    row.update(estimate="signal", entry="", variant="", level=Level.DETECTED.name.lower(), confidence="", verified="", contradictions="", alternatives="",
               evidence=f"{cl.label}, a guess of stage 1, withdrawn: {NOISE}", _best=None)
    cl.label, cl.level, cl.confidence, cl.waveform_id, cl.entry_id, cl.variant = "signal", Level.DETECTED, 0.0, "", "", ""
    cl.evidence, cl.alternatives = row["evidence"], []
    return True


def bare_label(text: str) -> str:
    return text[len(PREFIX):] if text.startswith(PREFIX) else text


def relabel_boxes(stem: str, cap: dict, tracks: list, rows: list[dict], quiet: bool = True) -> None:
    """Label the boxes again with the pool as it is now (phase 6B round 2: after `--split-wide` added the sub-channels'
    results, split_capture(pool=...)), so a parent's boxes take the sub-channel events inside them."""
    ctx = (cap.get("box_stats") or {}).get("_ctx")
    if not ctx or ctx["band_evidence"]:
        return
    if ctx.get("iq") is not None:
        cap["copies"] = copies_in(ctx["iq"], ctx["pool"], cap.get("emitters") or [])
    cap["box_stats"] = add_box_labels(stem, tracks, rows, ctx["pool"], ctx["obs"], ctx["s1_conf"], False, quiet, ctx["estimates"],
                                      ctx.get("emitters"), ctx.get("spectrum"), ctx.get("iq"), ctx.get("library"), cap)


def label_text(cl: Classification) -> str:
    """The label as written: bare when CONFIRMED, "~label" for every lower level; an open tie is "~A|B"."""
    return cl.label if cl.level == Level.CONFIRMED else PREFIX + cl.label


def in_band_text(in_band: list) -> str:
    """The `in_band` report column (phase 5F): the waveforms verified or confirmed in the track's band outside its own
    regions, better than on the track itself, "<waveform>:<level>" joined by ";" (empty when none)."""
    return ";".join(f"{w}:{Level(lv).name.lower()}" for w, lv in in_band)


def coexist_text(co: list) -> str:
    """The `coexist` report column (phase 5F): the chosen record's coexisting waveforms tried on the track's own
    evidence, a JSON list of {waveform, level, identity} (identity: network / station identities only)."""
    if not co:
        return ""
    return json.dumps([{"waveform": w, "level": Level(lv).name.lower(), **({"identity": idn} if idn else {})} for w, lv, idn in co],
                      separators=(",", ":"), sort_keys=True, default=_json_default)


def alternatives_text(alts: list[Candidate]) -> str:
    """The `alternatives` report column of a stage-1 tie (empty otherwise): a JSON list, one object per alternative in
    confidence order: entry, label (with its stage-1 variant), confidence (capped), eligible (could it have been labelled
    alone), its verified and contradicting descriptor fields, and stage2 (what its waveforms gave, after the ladder)."""
    if not alts:
        return ""
    return json.dumps([{"entry": c.entry_id, "label": c.label, "confidence": round(c.score, 3), "eligible": bool(c.hints.get("eligible")),
                        "verified": ";".join(r.name for r in c.verified),
                        "contradictions": ";".join(f"{r.name}({r.membership:.2f})" for r in c.contradictions),
                        **({"stage2": c.hints["stage2"]} if c.hints.get("stage2") else {})} for c in alts], separators=(",", ":"))


def annotate(a: dict, row: dict, region=None) -> None:
    """The estimate, ladder, decode and SDW fields of one classified track in one SigMF annotation
    (lut_classify.write_labels): the argus:* keys other tools read, as before, plus nacw:level, nacw:confidence,
    nacw:waveform, nacw:payload (and nacw:verified_by / integrity_bits / encryption when they apply). A stage-1 tie
    writes its "~A|B" label in core:label, the first alternative in argus:estimate_entry, and nacw:alternatives (and
    nacw:resolved_by once a later stage settled it).
    Phase 6B: with the `region` the annotation is (and the row's box labels, `_box_of`), core:label, nacw:level,
    nacw:confidence, nacw:waveform and nacw:entry are that box's own (pipeline.boxes), with nacw:box ({how, own_events,
    evidence, also}); every nacw:* field of the track's row moves into nacw:track ({track, label, level, ...}), and
    nacw:payload / nacw:encryption stay beside the box's label when the box verified the track's own waveform; the
    argus:* estimate keys stay the track's stage-1 estimate. Phase 20A: the box's fields are core.annotation's (docs/ANNOTATIONS.md)."""
    best = row["_best"]
    cl = row.get("_class")
    for k in list(a.keys()):
        if k.startswith("argus:estimate_") or k in ("argus:sdw", "argus:decode") or (k.startswith("nacw:") and k != DETECTIONS):
            del a[k]
    _annotate_track(a, row, best, cl)
    bx = (row.get("_box_of") or {}).get(id(region)) if region is not None else None
    if bx is not None:
        track = {k[len("nacw:"):]: a.pop(k) for k in list(a) if k.startswith("nacw:") and k != DETECTIONS}
        a["nacw:track"] = {"track": row["track"], "label": a["core:label"], **track}
        # the track's decode speaks for the box's payload ... unless the box takes the level of another carrier (emitters.keep_inside)
        lent = bx.how == "always-on track" and bx.level.name.lower() != track.get("level")
        same = bx.level >= Level.VERIFIED and bx.waveform and bx.waveform == track.get("waveform") and not lent
        a.update(box_fields(bx, *((track.get("payload", ""), track.get("encryption", "")) if same else ())))
        a["nacw:box"] = {"box": bx.box, "how": bx.how, "own_events": bx.n_events, **({"evidence": bx.evidence[:240]} if bx.evidence else {}),
                         **({"also": [{"waveform": w, "level": Level(lv).name.lower()} for w, lv in bx.also]} if bx.also else {}),
                         **({"attempts": [{"waveform": w, "level": lv} for w, lv in bx.attempts], "unasked": list(bx.unasked)} if bx.attempts is not None else {})}


    held = (row.get("_emitters_of") or {}).get(id(region)) if region is not None else None
    if held:
        a["nacw:emitters"] = held


def _annotate_track(a: dict, row: dict, best, cl) -> None:
    """annotate() of the track's row (the annotation before phase 6B)."""
    tie = best is None and cl is not None and bool(cl.alternatives)
    if best or tie or row.get("label_source") in ("boxes", "emitters", "receiver artefact", "clock interference"):
        a["core:label"] = row["estimate"]
        a["argus:estimate_entry"] = best.entry["id"] if best else (cl.entry_id if cl is not None else row.get("entry", ""))
        if best and best.variant:
            a["argus:estimate_variant"] = best.variant
        a["argus:estimate_confidence"] = row["confidence"]
        a["argus:estimate_verified"] = [r.name for r in best.verified] if best else []
        a["argus:estimate_evidence"] = row["evidence"][:600]
        if row.get("decoded") and best is not None and best.decode is not None and row.get("label_source") not in ("boxes", "emitters"):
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
