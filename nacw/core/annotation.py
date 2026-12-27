"""The labelled annotation: the one place that says what a label looks like in SigMF metadata (docs/ANNOTATIONS.md).

File mode (pipeline.cascade.annotate, core.sigmf_io), the band-only look-up and the follower's sidecars (integrations.argus.follow) all take
their fields from here; annotation_schema.json holds the same definition for other programs, and `check_meta` (`nacw check-annotations`) tests a
written file against it.

    core:label          `signal` | `~name` | `name`, as before
    nacw:label_type     unknown | soft | hard                  (from the text of the label: nothing, an estimate, a bare name)
    nacw:level          detected | candidate | verified | confirmed
    nacw:basis          where the label comes from (BASES), nacw:own_evidence whether something decoded or matched in this very region carries it
    nacw:source         detector | emitter_search | split | tightened | remainder      (an annotation that came in, or one the tool added)

Nothing here decides anything: every function writes down what a BoxLabel, an Emitter, a split child or a SnippetLabel already says.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.2.0"                      # of a file that may hold tight boxes (phase 21T)
SCHEMA_BOXES = "1.1.0"                        # of one that holds the detector's boxes as they came (`--no-tighten`, --in-place, the look-up): nothing in it is new
SCHEMA_PATH = Path(__file__).with_name("annotation_schema.json")
LABEL_TYPES = ("unknown", "soft", "hard")
SOURCES = ("detector", "emitter_search", "split", "tightened", "remainder")
TIGHT = ("tightened", "remainder")            # ... those that stand in the place of a detected box (pipeline.tighten)
ADDED = SOURCES[1:]                           # annotations of the tool's own: never read back as detector boxes, replaced by the next run
DETECTIONS = "nacw:detections"                # which detector output a box was made from when the recording had no annotation for it
LIVE_LEVEL = {"open detection": "detected", "best guess": "candidate"}
RECEIVER_IMAGE = "receiver_image"             # record id (pipeline.images.ENTRY)
RANK = {"detected": 0, "candidate": 1, "verified": 2, "confirmed": 3}

# where a label comes from; True: something decoded or matched inside this region carries it
BASES = {
    "none": "no label: nothing was found, or only contents that do not fill the region (nacw:contains)",
    "decoded_here": "frames decoded inside this region passed their integrity check",
    "matched_here": "the waveform's signature was found inside this region",
    "identity_elsewhere": "frames in this region carry an identity (of a network or a link) that is confirmed elsewhere in the recording",
    "emission_slice": "a slice of an always-on emission that was verified or confirmed over a span that contains this region",
    "emitter_inside": "emitters found by the channel search under this region hold most of its power",
    "emitter_piece": "the region lies inside the band of an always-on emitter",
    "channel_entry": "live loop: what the ledger knows of the channel this detection lies on",
    "packet_here": "live loop: a search of the channel found a packet of the ledger entry inside this region",
    "track_band": "evidence anywhere in the band of the region's track, over the whole recording (--band-evidence only)",
    "track_estimate": "the label of the track (the boxes grouped by frequency) this region belongs to, as an estimate",
    "parameter_match": "the measured parameters of the region fit a record of the library",
    "rule_band_timing": "rule: a burst of fitting width and length in a band licensed to, or shared by, known services",
    "rule_clock_line": "rule: a line of a clock whose source is not known",
    "rule_receiver_line": "rule: a line of the receiver itself",
    "rule_receiver_image": "rule: the receiver's mirror image of a stronger emission",
}
OWN = ("decoded_here", "matched_here", "packet_here")
LIVE_BASES = ("channel_entry", "emitter_piece", "packet_here")      # of an estimate the live loop gives from an entry at verified or above (pipeline.live_basis)

# pipeline's `how` -> basis, below verified and from verified up (docs/ANNOTATIONS.md lists it with counts)
HOW_BASIS = {
    "own events": ("matched_here", "matched_here"),              # decoded_here at confirmed (basis_of)
    "identity-linked": ("identity_elsewhere", "identity_elsewhere"),
    "always-on track": ("track_estimate", "emission_slice"),
    "track estimate": ("track_estimate", "track_estimate"),
    "track label": ("track_estimate", "track_band"),
    "none": ("none", "none"),
    "contains": ("none", "none"),
    "emitters": ("emitter_inside", "emitter_inside"),
    "piece of an emitter": ("emitter_piece", "emitter_piece"),
    "slice of an emitter": ("emission_slice", "emission_slice"),     # a tight box drawn on it (pipeline.tighten)
    "licensed band": ("rule_band_timing", "rule_band_timing"),
    "burst in a shared band": ("rule_band_timing", "rule_band_timing"),
    "clock interference": ("rule_clock_line", "rule_clock_line"),
    "receiver artefact": ("rule_receiver_line", "rule_receiver_line"),       # rule_receiver_image by the record (basis_of)
}


def label_type(text: str) -> str:
    """`unknown` for an open detection, `soft` for an estimate (`~name`), `hard` for a bare name."""
    if not text or text == "signal":
        return "unknown"
    return "soft" if text.startswith("~") else "hard"


def basis_of(how: str, level: str, entry: str = "") -> str:
    """The closed `nacw:basis` of a box labelled `how` (pipeline.boxes, emitters, artefacts, leftovers, images) at `level`."""
    if level == "detected":
        return "none"
    if how == "own events" and level == "confirmed":
        return "decoded_here"
    if how == "receiver artefact" and entry == RECEIVER_IMAGE:
        return RECEIVER_IMAGE_BASIS
    return HOW_BASIS[how][RANK[level] >= RANK["verified"]]


RECEIVER_IMAGE_BASIS = "rule_receiver_image"


def figure(x, digits: int = 1) -> float | None:
    """A bound or a count of bits as written: JSON has no infinity."""
    if x is None or x == "" or math.isnan(float(x)):
        return None
    return round(max(min(float(x), 9999.0), -9999.0), digits)


def label_fields(text: str, level: str, basis: str, *, confidence: float | None = None, own: bool | None = None, source: str = "detector",
                 waveform: str = "", entry: str = "", log10_pfa=None, bits=None, payload: str = "", encryption: str = "", also=(), contains=(),
                 evidence: str = "") -> dict:
    """The label of one annotation: core:label and every nacw:* field it has (an absent field has nothing to say)."""
    out = {"core:label": text or "signal", "nacw:label_type": label_type(text), "nacw:level": level}
    if confidence is not None:
        out["nacw:confidence"] = confidence
    out.update({"nacw:basis": basis, "nacw:own_evidence": (basis in OWN) if own is None else bool(own), "nacw:source": source})
    if RANK[level] >= RANK["verified"]:                   # no bound or bits belong to a guess, whatever was tried
        if (lp := figure(log10_pfa)) is not None:
            out["nacw:log10_pfa"] = min(lp, 0.0)
        if bits and (b := figure(bits)):
            out["nacw:integrity_bits"] = b
    for k, v in (("waveform", waveform), ("entry", entry), ("payload", payload if payload != "not_attempted" else ""), ("encryption", encryption[:200]),
                 ("also", list(also)), ("contains", list(contains)), ("evidence", evidence[:240])):
        if v:
            out["nacw:" + k] = v
    return out


def state_of(encryption: str) -> str:
    """What a stage says of the encryption, without the key's id and the message indicator P25 and DMR append to it."""
    return re.split(r"[,;]? (?:key id|MI) ", encryption or "")[0]


def _lv(level) -> str:
    return level if isinstance(level, str) else level.name.lower()


def box_fields(b, payload: str = "", encryption: str = "") -> dict:
    """A detector box (pipeline.boxes.BoxLabel). `payload`, `encryption`: what the track's decode states, before the box's own."""
    level = _lv(b.level)
    basis = basis_of(b.how, level, b.entry)
    own_state = not payload and RANK[level] >= RANK["verified"]
    return label_fields(b.label, level, basis, confidence=round(b.confidence, 4) if level != "detected" else None,
                        own=basis in OWN or basis == "emitter_inside" and RANK[level] >= RANK["verified"], waveform=b.waveform, entry=b.entry,
                        log10_pfa=b.log10_pfa, bits=b.bits, payload=b.payload if own_state else payload, encryption=state_of(b.encryption) if own_state else encryption,
                        also=[w for w, _ in b.also], contains=[{"waveform": w, "level": _lv(lv), "events": n} for w, lv, n in b.contains], evidence=b.evidence)


def _place(t0: float, t1: float, f_lo: float, f_hi: float, rate: float, n_total: int | None) -> dict:
    a, z = max(0, round(t0 * rate)), max(0, round(t1 * rate))
    if n_total:
        a, z = min(a, n_total - 1), min(z, n_total)
    return {"core:sample_start": a, "core:sample_count": max(z - a, 1), "core:freq_lower_edge": round(float(f_lo), 1), "core:freq_upper_edge": round(float(f_hi), 1)}


def region_place(r) -> dict:
    """Where a detector region lies, in samples of its recording (one that has no annotation: mask arrays, snippet folders)."""
    a = max(0, round(r.t0 * r.rate))
    return {"core:sample_start": a, "core:sample_count": max(round((r.t0 + r.dur) * r.rate) - a, 0), "core:freq_lower_edge": float(r.f_lo),
            "core:freq_upper_edge": float(r.f_hi), "core:label": "signal"}


def emitter_span(e, tracks: list, analysed_s: float) -> tuple[float, float]:
    """When an emitter was seen: the boxes of its track where the ladder settled it there, else the first to the last thing its stages found, else
    the time that was searched."""
    if e.source.startswith("track "):
        rs = [r for t in tracks if f"track {t.tid}" == e.source for r in t.regions]
        here = [r for r in rs if r.f_hi > e.f_lo and r.f_lo < e.f_hi] or rs
        if here:
            return min(r.t0 for r in here), max(r.t0 + r.dur for r in here)
    ev = [x for r in (e.v, e.d) if r is not None for x in r.events or []]
    if ev:
        return min(x.t0 for x in ev), max(x.t1 for x in ev)
    return 0.0, analysed_s


def emitter_annotation(e, part: str, cap: dict) -> dict:
    """An added region for one emitter (pipeline.emitters.Emitter; `part` is its row of lut_emitters.csv)."""
    level, hard = _lv(e.level), _lv(e.level) == "confirmed"
    lab = e.label + (f"/{e.variant}" if e.variant else "")
    t0, t1 = emitter_span(e, cap.get("tracks_") or [], cap.get("analysed_s") or 0.0)
    d = e.d if hard else None
    search = "" if e.source.startswith("track ") else f", {e.tried} channel{'s' if e.tried != 1 else ''} searched"
    return {**_place(t0, t1, e.f_lo, e.f_hi, cap["rate"], cap.get("n_total")),
            **label_fields(lab if hard else "~" + lab, level, "decoded_here" if hard else "matched_here", confidence=round(e.confidence, 4),
                           source="emitter_search", waveform=e.waveform, entry=e.entry.get("id", ""), log10_pfa=e.log10_pfa, bits=e.bits if hard else None,
                           payload=getattr(d.payload, "value", str(d.payload)) if d is not None else "", encryption=state_of(d.encryption) if d is not None else "",
                           evidence=f"{e.waveform} {'decoded' if hard else 'signature found'} at {e.fc / 1e6:.4f} MHz{search}"),
            "nacw:emitter": {"part": part, "fc_hz": round(float(e.fc), 1), "found_by": e.source, "channels_tried": int(e.tried)}}


def split_annotation(row: dict, cap: dict) -> dict:
    """An added region for one child of --split-wide (a row of pipeline.subchannels.split_capture)."""
    reg, cl, level = row["_region"], row["_class"], row["level"]
    rs = [r for r in (*cl.verify, *cl.demod) if r is not None and r.waveform_id == cl.waveform_id]
    here = any(x.t1 >= reg.t0 and x.t0 <= reg.t0 + reg.dur for r in rs for x in r.events or [])
    sure = RANK[level] >= RANK["verified"]
    basis = "parameter_match" if not sure else "emission_slice" if not here else "decoded_here" if level == "confirmed" else "matched_here"
    lp, bits = result_figures(cl)
    n = len({w for w, _ in cl.attempts})
    return {**_place(reg.t0, reg.t0 + reg.dur, reg.f_lo, reg.f_hi, cap["rate"], cap.get("n_total")),
            **label_fields(row["estimate"], level, basis, confidence=round(cl.confidence, 4), source="split", waveform=cl.waveform_id if sure else "",
                           entry=row["entry"], log10_pfa=lp, bits=bits, payload=cl.payload.value if sure else "", encryption=state_of(cl.encryption) if sure else "",
                           evidence=f"{row['evidence']}; {n} waveform{'s' if n != 1 else ''} tried"),
            "nacw:split": {"part": str(row["track"]), "of_track": int(str(row["track"]).split(".")[0])}}


def bare_annotation(a: dict) -> dict:
    """An annotation as the detector gave it: without what this tool wrote into it."""
    lab = a.get("argus:detector_label", a.get("core:label", ""))
    out = {k: v for k, v in a.items() if k == DETECTIONS or not k.startswith(("nacw:", "argus:estimate_")) and k not in ("argus:sdw", "argus:decode", "argus:detector_label")}
    return {**out, "core:label": lab}


def tight_annotation(p, cap: dict, detected: list[dict]) -> dict:
    """A box of the output set that is none of the detector's (pipeline.tighten.Piece): an emission's own box, or what is left of a detected one. `detected`: the detections it comes
    from, [{index, annotation}] as they were: a later run on this file starts from them again (detector_annotations)."""
    r = p.label.region
    child = p.kind == "tightened"
    place = _place(r.t0, r.t0 + r.dur, r.f_lo, r.f_hi, cap["rate"], cap.get("n_total"))
    fields = box_fields(p.label)
    fields["nacw:source"] = p.kind
    row = p.row("")
    return {**place, **fields, "nacw:tight": {"part": row["part"], "of": [{"track": int(b.track), "box": int(b.box)} for b in p.of],
                                              **({"stated": {k: row[f"{k}_from"] for k in p.axes}} if child else {"over_floor_db": p.db} if p.db is not None else {})},
            "nacw:detected": detected}


def result_figures(cl) -> tuple[float | None, float | None]:
    """(log10 of the false-alarm bound, integrity bits) behind a Classification's waveform; None where there is none."""
    from ..pipeline.confidence import bound
    if not cl.waveform_id:
        return None, None
    v = next((x for x in reversed(cl.verify) if x.waveform_id == cl.waveform_id and x.verified), None)
    d = next((x for x in reversed(cl.demod) if x.waveform_id == cl.waveform_id and x.ok), None)
    return bound(v, d), (d.integrity_bits if d is not None else None)


def snippet_basis(x) -> str:
    """The closed basis of a SnippetLabel: of an estimate from verified up what the loop knows of this box (`x.basis`), else what the label says."""
    kind = label_type(x.label)
    if kind != "soft":
        return "none" if kind == "unknown" else "decoded_here"
    if x.basis in LIVE_BASES and x.level in ("verified", "confirmed"):
        return x.basis
    return RECEIVER_IMAGE_BASIS if x.evidence else "channel_entry"


def snippet_fields(x) -> dict:
    """A detection of the live loop (integrations.argus.loop.SnippetLabel), or None for one it has said nothing of. A bare label: these samples
    were decoded. An estimate has the level of its channel's ledger entry and is soft, also when the entry is confirmed; its basis says what of that
    holds for this region (LIVE_BASES).
    SnippetLabel has no bound and no count of bits, so neither is written."""
    if x is None:
        return label_fields("signal", "detected", "none")
    level = LIVE_LEVEL.get(x.level, x.level)
    out = label_fields(x.label, level, snippet_basis(x), confidence=x.confidence, waveform=x.waveform, payload=x.payload, also=x.also, contains=x.contains, evidence=x.evidence)
    if x.payload:                                         # what the sidecar has always said, "not_attempted" and an empty entry included
        out["nacw:payload"] = x.payload
    out.update({"nacw:level_text": x.level, "nacw:final": x.final, "nacw:entry": x.entry})
    if x.identity:
        out["nacw:identity"] = x.identity
    if x.children:                                        # what lies in it has annotations of its own (snippet_children): what is left is open, as in file mode
        held: dict = {}
        for c in x.children:
            lv, n = held.get(c["waveform"], ("detected", 0))
            held[c["waveform"]] = (max(lv, LIVE_LEVEL.get(c["level"], c["level"]), key=RANK.get), n + 1)
        out = {**label_fields("signal", "detected", "none", contains=[{"waveform": w, "level": lv, "events": n} for w, (lv, n) in held.items() if w]),
               "nacw:level_text": "open detection", "nacw:final": x.final, "nacw:entry": "", "nacw:tight": {"part": str(x.annotation), "children": [f"{x.annotation}.{k}" for k in range(len(x.children))]}}
    return out


def snippet_children(x, k: int, detected: dict) -> list[dict]:
    """The annotations of a live detection's children, placed in its snippet: `detected` is annotation k of the snippet. A child whose time is the detection's has the detection's samples."""
    a0, n0, out = int(detected.get("core:sample_start", 0)), int(detected.get("core:sample_count", 0)), []
    rate = float(detected.get("wfgt:snippet_sample_rate") or (n0 / x.dur_s if x.dur_s else 0.0))
    for n, c in enumerate(x.children):
        level = LIVE_LEVEL.get(c["level"], c["level"])
        a, z = a0, a0 + n0
        if "time" in c["stated"]:                          # (at the snippet's start x.t0_s; what of it lies before is not in the snippet)
            a = max(0, a0 + round((c["t0_s"] - x.t0_s) * rate))
            z = max(a + 1, a0 + round((c["t1_s"] - x.t0_s) * rate))
        ex = getattr(_verifier(c["waveform"]), "extent", None)
        stated = {q: w for q, w in (("time", ex.time), ("band", ex.band)) if q in c["stated"]} if ex is not None else {}
        out.append({"core:sample_start": a, "core:sample_count": z - a, "core:freq_lower_edge": c["f_lo_hz"], "core:freq_upper_edge": c["f_hi_hz"],
                    **label_fields(c["label"], level, c["basis"], confidence=1.0 if label_type(c["label"]) == "hard" else x.confidence or 0.95, source="tightened", waveform=c["waveform"]),
                    "nacw:level_text": c["level"], "nacw:final": x.final, "nacw:entry": c["entry"],
                    "nacw:tight": {"part": f"{k}.{n}", "stated": stated}, "nacw:detected": []})
    return out


def _verifier(waveform: str):
    from . import registry
    return registry.verifier(waveform)


# =========================================================================================== a file
def is_added(a: dict) -> bool:
    return a.get("nacw:source") in ADDED


def detector_annotations(meta: dict) -> list[dict]:
    """The annotations of a file without those the tool added: the detections a run starts from (Region.ann_index counts these). A detection a tight box replaced is put back at its place
    from what that box says of it (nacw:detected)."""
    anns = meta.get("annotations", [])
    out = [a for a in anns if not is_added(a)]
    gone = {d["index"]: d["annotation"] for a in anns if is_added(a) for d in a.get("nacw:detected") or []}
    for i in sorted(gone):
        out.insert(i, dict(gone[i]))
    return out


def has_edges(a: dict) -> bool:
    return a.get("core:freq_lower_edge") is not None and a.get("core:freq_upper_edge") is not None


def in_order(anns: list[dict], added: list[dict]) -> list[dict]:
    """Annotations with the added ones among them. SigMF wants them by sample_start; a detector's list that is not sorted is left as it is, the
    added ones behind it."""
    def start(a):
        return a.get("core:sample_start", 0)
    if all(start(x) <= start(y) for x, y in zip(anns, anns[1:])):
        return sorted([*anns, *added], key=start)
    return [*anns, *sorted(added, key=start)]


def declare(g: dict, run: dict) -> dict:
    """The global object with the nacw extension declared and nacw:run set (in place)."""
    version = run.get("schema", SCHEMA_VERSION)
    ext, mine = g.get("core:extensions"), {"name": "nacw", "version": version, "optional": True}
    if isinstance(ext, dict):                             # the form of SigMF before 1.0: {name: version}
        g["core:extensions"] = {**ext, "nacw": version}
    else:
        g["core:extensions"] = [x for x in ext or [] if not (isinstance(x, dict) and x.get("name") == "nacw")] + [mine]
    g["nacw:run"] = run
    return g


def run_info(tool: str, library: dict, engine: dict, options: dict, schema: str = SCHEMA_VERSION) -> dict:
    """nacw:run: what wrote the labels, with which library, engine and options. No path in it."""
    from .. import __version__
    entries = library.get("entries") or []
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, default=str).encode()).hexdigest()[:12]
    c = commit()
    return {"schema": schema, "tool": tool, "version": __version__, **({"commit": c} if c else {}),
            "library": {"name": Path(str(library.get("_library_path") or "library")).name, "records": len(entries), "sha256": digest},
            "engine": engine, "options": options, "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def commit() -> str:
    """The commit of the source tree this package runs from ("+" after it: with changes in the package), or "" when it runs from no checkout."""
    here = Path(__file__).resolve().parents[1]

    def git(*a):
        return subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, timeout=20)
    try:
        if git("ls-files", "--error-unmatch", "__init__.py").returncode:
            return ""
        return git("rev-parse", "--short=10", "HEAD").stdout.strip() + ("+" if git("status", "--porcelain", "--", ".").stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return ""


# =========================================================================================== the check
def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}


def _against(x, s: dict, defs: dict, at: str) -> list[str]:
    """The part of JSON Schema the published schema uses."""
    if "$ref" in s:
        s = defs[s["$ref"].rsplit("/", 1)[1]]
    t = s.get("type")
    if t and (not isinstance(x, _TYPES[t]) or isinstance(x, bool) and t in ("integer", "number")):
        return [f"{at}: {type(x).__name__}, not {t}"]
    out = []
    if "enum" in s and x not in s["enum"]:
        out.append(f"{at}: {x!r} is none of {', '.join(map(str, s['enum']))}")
    if "const" in s and x != s["const"]:
        out.append(f"{at}: {x!r}, not {s['const']!r}")
    if t in ("integer", "number") and not math.isfinite(x):
        out.append(f"{at}: not a finite number")
    if "minimum" in s and x < s["minimum"] or "maximum" in s and x > s["maximum"]:
        out.append(f"{at}: {x} is outside {s.get('minimum', '')} .. {s.get('maximum', '')}")
    if "minLength" in s and len(x) < s["minLength"] or "maxLength" in s and len(x) > s["maxLength"]:
        out.append(f"{at}: {len(x)} characters")
    if t == "object":
        out += [f"{at}: {k} is missing" for k in s.get("required", []) if k not in x]
        props = s.get("properties", {})
        for k, v in x.items():
            if k in props:
                out += _against(v, props[k], defs, f"{at}.{k}")
            elif s.get("additionalProperties") is False or k.startswith("nacw:") and s.get("x-closed-namespace"):
                out.append(f"{at}: {k} is not in the schema")
    if t == "array" and "items" in s:
        for i, v in enumerate(x):
            out += _against(v, s["items"], defs, f"{at}[{i}]")
    return out


def _agrees(a: dict) -> list[str]:
    """What the fields of one annotation must say together (docs/ANNOTATIONS.md, "Rules")."""
    lab, kind, level, basis, src = (a.get(k) for k in ("core:label", "nacw:label_type", "nacw:level", "nacw:basis", "nacw:source"))
    out = []

    def rule(ok, text):
        if not ok:
            out.append(text)
    rule(kind == label_type(lab), f"label {lab!r} is not {kind}")
    rule((kind == "unknown") == (level == "detected"), f"{kind} at level {level}")
    rule((kind == "unknown") == (basis == "none"), f"{kind} with basis {basis}")
    rule(kind != "hard" or level == "confirmed", f"hard at level {level}")
    live = "nacw:level_text" in a
    rule(kind != "soft" or level != "confirmed" or basis == "channel_entry" or live and basis in LIVE_BASES, "soft at level confirmed: only the live loop says that of a channel")
    rule(basis != "packet_here" or live and kind == "soft" and level in ("verified", "confirmed"), "packet_here: an estimate of the live loop, from verified up")
    rule(basis != "decoded_here" or level == "confirmed", f"decoded_here at level {level}")
    rule(basis not in OWN or a.get("nacw:own_evidence") is True, f"{basis} without own_evidence")
    rule(not a.get("nacw:own_evidence") or basis in (*OWN, "emitter_inside"), f"own_evidence with basis {basis}")
    rule(kind == "unknown" or "nacw:confidence" in a, "a label without nacw:confidence")
    rule(level in ("verified", "confirmed") or not ({"nacw:log10_pfa", "nacw:integrity_bits"} & set(a)), f"a bound or integrity bits at level {level}")
    rule((src == "emitter_search") == ("nacw:emitter" in a) and (src == "split") == ("nacw:split" in a), f"source {src} and nacw:emitter / nacw:split disagree")
    rule(src not in ADDED or (kind == "unknown") == (src == "remainder"), "an added region without a label, or a remainder with one")
    rule((src in TIGHT) == ("nacw:detected" in a), f"source {src} and nacw:detected disagree")
    if has_edges(a):
        rule(a["core:freq_lower_edge"] < a["core:freq_upper_edge"], "frequency edges out of order")
    return out


def check_meta(meta: dict) -> list[str]:
    """Every way a labelled SigMF metadata object breaks the schema ([]: none). An annotation without frequency edges is no detection: only what it
    says in nacw:* is checked, and it need say nothing."""
    s = load_schema()
    defs = s["$defs"]
    out = _against({k: v for k, v in meta.items()}, s, defs, "file")
    ext = (meta.get("global") or {}).get("core:extensions")
    if not (isinstance(ext, dict) and "nacw" in ext or isinstance(ext, list) and any(isinstance(x, dict) and x.get("name") == "nacw" for x in ext)):
        out.append("file.global: core:extensions does not declare nacw")
    for i, a in enumerate(meta.get("annotations") or []):
        if has_edges(a) or any(k.startswith("nacw:") for k in a):
            bad = _against(a, defs["annotation"], defs, f"annotations[{i}]")
            out += bad or [f"annotations[{i}]: {t}" for t in _agrees(a)]
    return out


def _no_constant(x):
    raise ValueError(f"{x} is not JSON")


def check_file(path: Path) -> list[str]:
    try:
        return check_meta(json.loads(Path(path).read_text(), parse_constant=_no_constant))
    except (OSError, ValueError) as ex:
        return [f"cannot be read: {ex}"]
