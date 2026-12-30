"""The waveform library: one YAML file per entry in nacw/stage1_lut/waveforms/, read into one dict.

    load_library()   every entry (band plan + descriptor layer) in its historical order: what stage 1 matches
    load_manifest()  the band-plan view of the same files: the entries of the original manifest without their
                     descriptor layer (what the band-only look-up and the sweep collector read)

PyYAML implements YAML 1.1, where "98.0e6" is a *string* (the exponent needs a sign), so every numeric-looking
string is coerced to a number after loading. Users can therefore write 98e6, 98.0e6 or 98.0e+6 interchangeably.
Given file paths instead of a folder, both read the two-file layout of the original repository
(common_ota_waveforms_manifest_usa.yaml + lut_library_usa.yaml) exactly as before the split.

An entry or a variant marked `status: off_air` (with `off_air_since: <date>`: a decommissioned transmitter, kept in
its file as a record rather than deleted) is never matched: both loaders leave such entries out of `entries` (they are
listed under the library's `_off_air`) and move such variants from `variants` to the entry's `_off_air_variants`.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

_NUM_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")

# --------------------------------------------------------------------------------------------- manifest
def _coerce(x):
    if isinstance(x, dict):
        return {k: _coerce(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_coerce(v) for v in x]
    if isinstance(x, str):
        s = x.strip()
        if _NUM_RE.match(s):
            try:
                return float(s) if any(c in s for c in ".eE") else int(s)
            except ValueError:
                return x
    if isinstance(x, (_dt.date, _dt.datetime)):
        return x.isoformat()
    return x


REQUIRED_ENTRY_KEYS = ("id", "label", "tier", "freq_ranges_hz", "temporal")
OFF_AIR = "off_air"         # `status` of a decommissioned entry or variant: kept as a record, never matched


def _is_off_air(x) -> bool:
    return isinstance(x, dict) and x.get("status") == OFF_AIR


def skip_off_air(m: dict) -> dict:
    """Take what is off the air out of what stage 1 matches: entries marked `status: off_air` leave `entries` (listed
    by id under `_off_air`), variants marked so move from `variants` to the entry's `_off_air_variants`. In place."""
    keep, gone = [], []
    for e in m["entries"]:
        if _is_off_air(e):
            gone.append(e["id"])
            continue
        vs = e.get("variants")
        if isinstance(vs, list) and any(_is_off_air(v) for v in vs):
            e["variants"] = [v for v in vs if not _is_off_air(v)]
            e["_off_air_variants"] = [v for v in vs if _is_off_air(v)]
        keep.append(e)
    m["entries"] = keep
    m["_off_air"] = gone
    return m

# the packaged library: <id>.yaml per entry plus _index.yaml (top-level keys and the entry order)
DEFAULT_LIBRARY = Path(__file__).resolve().parents[1] / "stage1_lut" / "waveforms"
INDEX_FILE = "_index.yaml"


def load_manifest(path: str | Path | None = None) -> dict:
    """Band plan. `path`: a waveforms folder (default: the packaged one), whose band-plan view is returned, or a
    manifest YAML of the original two-file layout."""
    if path is None or Path(path).is_dir():
        return _load_folder(Path(path) if path is not None else DEFAULT_LIBRARY, band_plan=True)
    import yaml  # PyYAML
    with open(path) as f:
        raw = yaml.safe_load(f)
    m = _coerce(raw)
    if "entries" not in m or not isinstance(m["entries"], list):
        raise ValueError(f"{path}: no 'entries' list")
    seen = set()
    for e in m["entries"]:
        for k in REQUIRED_ENTRY_KEYS:
            if k not in e:
                raise ValueError(f"{path}: entry {e.get('id', '?')} lacks '{k}'")
        if e["id"] in seen:
            raise ValueError(f"{path}: duplicate entry id {e['id']}")
        seen.add(e["id"])
        e.setdefault("sweep", {"default": False})
        e.setdefault("requires", [])
        e.setdefault("band_exclusive", False)
        e.setdefault("iq_signature", "any")
        if "bandwidth_hz" in e:
            bw = e["bandwidth_hz"]
            bw.setdefault("nominal", 0.5 * (bw["min"] + bw["max"]))
    m["_path"] = str(Path(path).resolve())
    return skip_off_air(m)


def entry_by_id(manifest: dict) -> dict:
    return {e["id"]: e for e in manifest["entries"]}


def entries_covering(manifest: dict, fc_hz: float) -> list[dict]:
    """Entries whose freq_ranges contain fc (absolute entries only)."""
    out = []
    for e in manifest["entries"]:
        if e.get("relative_to_capture_center"):
            continue
        if any(lo <= fc_hz <= hi for lo, hi in e["freq_ranges_hz"]):
            out.append(e)
    return out


# --------------------------------------------------------------------------------------------- LUT library
# keys of the descriptor layer (the former lut_library_usa.yaml); `waveforms` replaced its `decode`. `coexist` names
# waveforms present together with the record's main one (an FM station's HD Radio sidebands and the SAME bursts in its
# audio; LTE-M on an LTE cell; HT, Wi-Fi Direct and AWDL frames on a Wi-Fi channel), not instead of it; they need not be in
# `waveforms:` (the file pipeline tries only that list); `coexist_rare` those of them that are on air only now and then. `shown_as`: the text of a box, by
# waveform and variant, where <label>/<variant> would say more or less than was shown (shown_as below)
LIBRARY_ONLY_KEYS = ("new", "descriptor", "variants", "synth", "synth_more", "source", "requires_descriptors", "waveforms", "coexist", "coexist_rare", "shown_as")
# keys a band-plan entry never had: dropped from the band-plan view
_DESCRIPTOR_LAYER_KEYS = LIBRARY_ONLY_KEYS + ("requires_fields", "requires_strict", "weights", "grid")
DESCRIPTOR_WEIGHTS = {"symbol_rate": 3.0, "ofdm": 3.0, "chirp": 3.0, "pri": 2.0, "period": 2.0, "gap": 2.0, "pulse": 2.0,
                      "pulse_pair": 3.0, "modulation": 2.0, "deviation": 1.0, "fm_tones": 3.0, "am_tones": 2.0,
                      "carrier_line": 1.0, "hop": 2.0, "hd_sidebands": 3.0, "duty": 1.0, "burst": 1.5}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_library(manifest_path: str | Path | None = None, library_path: str | Path | None = None) -> dict:
    """The whole library. `library_path`: a waveforms folder (default: the packaged one) or, with the original
    two-file layout, the descriptor YAML: library entries with an existing id add `descriptor`, `variants`,
    `synth`, `source` (and may override manifest fields); `new: true` entries are appended whole. A two-file
    library is returned as it was read before the split (its decoders are named in `decode:`, not `waveforms:`)."""
    lib_path = Path(library_path) if library_path else DEFAULT_LIBRARY
    if lib_path.is_dir():
        if manifest_path:
            raise ValueError(f"{lib_path} is a waveforms folder (self-contained): a manifest path applies to a two-file library only")
        return _load_folder(lib_path, band_plan=False)
    import yaml
    with open(lib_path) as f:
        lib = _coerce(yaml.safe_load(f))
    mpath = Path(manifest_path) if manifest_path else lib_path.parent / lib.get("extends", "common_ota_waveforms_manifest_usa.yaml")
    m = load_manifest(mpath)
    by_id = {e["id"]: e for e in m["entries"]}
    n_ext = n_new = 0
    for le in lib.get("entries", []):
        if le.get("new"):
            if le["id"] in by_id:
                raise ValueError(f"{lib_path}: entry {le['id']} is marked new but exists in the manifest")
            e = dict(le)
            for k in REQUIRED_ENTRY_KEYS:
                if k not in e:
                    raise ValueError(f"{lib_path}: new entry {e['id']} lacks '{k}'")
            e.setdefault("sweep", {"default": False})
            e.setdefault("requires", [])
            e.setdefault("band_exclusive", False)
            e.setdefault("iq_signature", "any")
            if "bandwidth_hz" in e:
                e["bandwidth_hz"].setdefault("nominal", 0.5 * (e["bandwidth_hz"]["min"] + e["bandwidth_hz"]["max"]))
            m["entries"].append(e)
            by_id[e["id"]] = e
            n_new += 1
        else:
            if le["id"] not in by_id:
                raise ValueError(f"{lib_path}: entry {le['id']} is not in the manifest (add new: true to define it here)")
            e = by_id[le["id"]]
            for k, v in le.items():
                if k == "id":
                    continue
                if k in ("descriptor",) and isinstance(e.get(k), dict):
                    e[k] = _deep_merge(e[k], v)
                else:
                    e[k] = v
            n_ext += 1
    skip_off_air(m)
    _library_defaults(m["entries"])
    m["_library_path"] = str(lib_path.resolve())
    m["_library_counts"] = {"extended": n_ext, "new": n_new}
    m["name"] = lib.get("name", m.get("name"))
    return m


def _library_defaults(entries: list[dict]) -> None:
    """Descriptor-layer defaults of every entry (the last step of load_library before the split)."""
    for e in entries:
        e.setdefault("descriptor", {})
        e.setdefault("variants", [])
        e.setdefault("source", "")
        # a descriptor-level burst range defaults to the manifest burst_s
        d = e["descriptor"]
        if "burst_s" in e and e.get("temporal") in ("bursty", "tdd") and "burst_s" not in d.get("timing", {}):
            d.setdefault("timing", {})["burst_s"] = e["burst_s"]
        if e.get("requires_descriptors") is None:
            e["requires_descriptors"] = 0 if e.get("band_exclusive") else 1


def _load_folder(folder: Path, band_plan: bool) -> dict:
    """<folder>/_index.yaml (top-level keys + `order`) and one <id>.yaml per entry -> the structure the two-file
    loaders returned. band_plan: only the entries of the original manifest, without their descriptor layer."""
    import yaml
    idx_path = folder / INDEX_FILE
    with open(idx_path) as f:
        m = _coerce(yaml.safe_load(f))
    order = m.pop("order", None)
    if not isinstance(order, list) or not order:
        raise ValueError(f"{idx_path}: no 'order' list")
    files = {p.name[: -len(".yaml")] for p in folder.glob("*.yaml") if p.name != INDEX_FILE}
    missing = [i for i in order if i not in files]
    unlisted = sorted(files - set(order))
    if missing or unlisted:
        raise ValueError(f"{folder}: entries listed in {INDEX_FILE} without a file: {missing}; files not listed in its order: {unlisted}")
    entries, seen = [], set()
    n_ext = n_new = 0
    for eid in order:
        p = folder / f"{eid}.yaml"
        with open(p) as f:
            e = _coerce(yaml.safe_load(f))
        if not isinstance(e, dict) or e.get("id") != eid:
            raise ValueError(f"{p}: the file must define the entry id {eid!r}")
        if eid in seen:
            raise ValueError(f"{idx_path}: duplicate entry id {eid}")
        seen.add(eid)
        for k in REQUIRED_ENTRY_KEYS:
            if k not in e:
                raise ValueError(f"{p}: entry {eid} lacks '{k}'")
        check_coexist(e, p)
        check_shown_as(e, p)
        if e.get("new"):
            n_new += 1
            if band_plan:
                continue
        elif any(k in e for k in _DESCRIPTOR_LAYER_KEYS):
            n_ext += 1
        if band_plan:
            for k in _DESCRIPTOR_LAYER_KEYS:
                e.pop(k, None)
        e.setdefault("sweep", {"default": False})
        e.setdefault("requires", [])
        e.setdefault("band_exclusive", False)
        e.setdefault("iq_signature", "any")
        if "bandwidth_hz" in e:
            bw = e["bandwidth_hz"]
            bw.setdefault("nominal", 0.5 * (bw["min"] + bw["max"]))
        entries.append(e)
    m["entries"] = entries
    m["_path"] = str(folder.resolve())
    skip_off_air(m)
    if band_plan:
        return m
    _library_defaults(m["entries"])
    m["_library_path"] = str(folder.resolve())
    m["_library_counts"] = {"extended": n_ext, "new": n_new}
    return m


def check_coexist(e: dict, where="") -> None:
    """`coexist:` is a list of distinct waveform ids that are not the record's main waveform (the first of
    `waveforms:`); they may also be in `waveforms:` (then the file pipeline's ladder tries them too) or only here (then
    only the live ledger probes them). `coexist_rare:` is a subset of `coexist:`."""
    co, rare, wf = e.get("coexist"), e.get("coexist_rare"), e.get("waveforms") or []
    for name, lst in (("coexist", co), ("coexist_rare", rare)):
        if lst is None:
            continue
        if not isinstance(lst, list) or not all(isinstance(w, str) for w in lst) or len(set(lst)) != len(lst):
            raise ValueError(f"{where}: entry {e.get('id')}: {name} must be a list of distinct waveform ids")
    if co and wf and wf[0] in co and len(wf) > 1:
        raise ValueError(f"{where}: entry {e.get('id')}: coexist names {wf[0]}, the first (main) waveform of its waveforms list")
    bad = [w for w in (rare or []) if w not in (co or [])]
    if bad:
        raise ValueError(f"{where}: entry {e.get('id')}: coexist_rare {bad} not in its coexist list")


def check_shown_as(e: dict, where="") -> None:
    """`shown_as:` {waveform id: {variant: label}}; the waveforms are among those the record tries."""
    x = e.get("shown_as")
    if x is None:
        return
    ids = [*(e.get("waveforms") or []), *(e.get("coexist") or [])]
    if not isinstance(x, dict) or not all(isinstance(t, dict) and t and all(isinstance(k, str) and isinstance(v, str) and v for k, v in t.items()) for t in x.values()):
        raise ValueError(f"{where}: entry {e.get('id')}: shown_as must be {{waveform id: {{variant: label}}}}")
    bad = [w for w in x if w not in ids]
    if bad:
        raise ValueError(f"{where}: entry {e.get('id')}: shown_as names {bad}, in neither waveforms nor coexist")


def shown_as(e: dict, waveform: str, variant: str = "") -> str:
    """The label of a box that shows this waveform of a record, `variant` being what its demodulator (or stage 1) added, "" for nothing: the record's own text for it
    (`shown_as`), else <label>/<variant>. For a waveform whose signature says more than the record's label (802.11ax on a Wi-Fi channel) or less (a drone's link)."""
    lab = e.get("label") or waveform
    return ((e.get("shown_as") or {}).get(waveform) or {}).get(variant) or lab + (f"/{variant}" if variant else "")


def coexisting(e: dict) -> tuple[list[str], list[str]]:
    """(waveforms present together with the record's main one, those of them on air only now and then)."""
    return list(e.get("coexist") or []), list(e.get("coexist_rare") or [])


def descriptor_fields(e: dict) -> list[str]:
    """Which descriptor tests an entry (or variant descriptor) defines."""
    d = e.get("descriptor", {}) if "descriptor" in e else e
    out = []
    if d.get("modulation"):
        out.append("modulation")
    if d.get("symbol_rate_hz"):
        out.append("symbol_rate")
    if d.get("ofdm", {}).get("scs_hz"):
        out.append("ofdm")
    if d.get("chirp"):
        out.append("chirp")
    if d.get("deviation_hz"):
        out.append("deviation")
    t = d.get("timing", {})
    for k, name in (("pulse_s", "pulse"), ("burst_s", "burst"), ("pri_s", "pri"), ("gap_s", "gap"), ("period_s", "period"),
                    ("pulse_pair_s", "pulse_pair"), ("duty", "duty")):
        if t.get(k):
            out.append(name)
    s = d.get("spectral", {})
    if s.get("fm_tones_hz"):
        out.append("fm_tones")
    if s.get("am_tones_hz"):
        out.append("am_tones")
    if s.get("hd_sidebands"):
        out.append("hd_sidebands")
    if "carrier_line" in s:
        out.append("carrier_line")
    if d.get("hop"):
        out.append("hop")
    return out


def check_manifest(m: dict) -> int:
    bad = 0
    for e in m["entries"]:
        if e["tier"] not in ("A", "B", "C"):
            print(f"{e['id']}: tier {e['tier']}")
            bad += 1
        if e["temporal"] not in ("continuous", "bursty", "either", "tdd"):
            print(f"{e['id']}: temporal {e['temporal']}")
            bad += 1
        if not e.get("relative_to_capture_center") and e.get("kind") != "cross_track" and "bandwidth_hz" not in e:
            print(f"{e['id']}: missing bandwidth_hz")
            bad += 1
        for lo, hi in e["freq_ranges_hz"]:
            if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo < hi):
                print(f"{e['id']}: bad range {lo}-{hi}")
                bad += 1
        for r in e.get("requires", []):
            if r not in ("raster", "channels", "bandwidth", "temporal", "burst", "iq"):
                print(f"{e['id']}: unknown requires item {r}")
                bad += 1
            if r == "raster" and not e.get("raster") and not e.get("channel_centers_hz"):
                print(f"{e['id']}: requires raster but has none")
                bad += 1
            if r == "channels" and not e.get("channel_centers_hz") and not e.get("raster"):
                print(f"{e['id']}: requires channels but has none")
                bad += 1
        if e.get("grid", "preferred") != "preferred":
            print(f"{e['id']}: grid {e['grid']} (only `preferred` is known)")
            bad += 1
    print(f"{len(m['entries'])} entries, {bad} problems")
    return 1 if bad else 0
