#!/usr/bin/env python3
"""One-off: split the two library YAML files of commit f60ea81 into one self-contained file per entry.

    python -m tools.dev.split_library [--rev f60ea81] [--out nacw/stage1_lut/waveforms] [--check-only]

Reads common_ota_waveforms_manifest_usa.yaml (band plan) and lut_library_usa.yaml (descriptor layer) from git
(`git show <rev>:<file>`), cuts their YAML *text* per entry and per top-level key (so every human comment stays
with the key it annotates), merges the two blocks of each entry, writes the keys in a fixed reading order
(identity and label, where it lives, what it looks like, how it is tested, source) and writes `_index.yaml` (both
file headers, the top-level keys and the entry order). `decode: [<protocol>]` becomes `waveforms: [<stage-3 id>]`,
and every entry the old decoder registry mapped to a protocol lists it there. Then it checks that the new files load
to exactly what the old two-file loader returned (apart from that rename).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST, LIBRARY = "common_ota_waveforms_manifest_usa.yaml", "lut_library_usa.yaml"

# old protocol name (decode_waveforms.REGISTRY at f60ea81) -> stage-3 waveform id
PROTOCOL_IDS = {"adsb": "mode_s_adsb_1090", "rds": "fm_broadcast", "ble_adv": "bluetooth_le", "lte": "lte_downlink",
                "pocsag": "pocsag", "flex": "flex", "ert": "itron_ert", "p25": "p25_phase1", "dmr": "dmr", "dect": "dect",
                "zigbee": "ieee802154_oqpsk", "uat": "uat_978"}
# decode_waveforms.REGISTRY[protocol]["entries"] at f60ea81, in the registry's order
REGISTRY_ENTRIES = {
    "adsb": ["ssr_adsb_1090"], "rds": ["fm_broadcast"], "ble_adv": ["bluetooth_le"],
    "lte": ["cell_600_dl", "cell_700_dl", "cell_850_dl", "cell_1900_dl", "cell_aws_dl", "cell_2500_tdd"],
    "pocsag": ["paging_929"], "flex": ["paging_929"], "ert": ["ism_900_generic"],
    "p25": ["lmr_vhf_high", "lmr_uhf_450", "lmr_800_trunked", "amateur_70cm", "amateur_2m", "murs_151"],
    "dmr": ["lmr_vhf_high", "lmr_uhf_450", "lmr_800_trunked", "amateur_70cm", "amateur_2m"],
    "dect": ["dect_6_0"], "zigbee": ["zigbee_802154"], "uat": ["uat_978"]}

# reading order of an entry file; a blank line separates the groups
KEY_GROUPS = [
    ["id", "new", "label", "name", "service", "tier", "parent", "kind", "catch_all"],                       # identity and label
    ["relative_to_capture_center", "freq_ranges_hz", "band_exclusive", "raster", "channel_centers_hz",      # where it lives
     "channel_tolerance_hz", "bandwidth_hz", "bandwidth_sets_hz", "bandwidth_bins", "raster_multiples", "pilot_grids"],
    ["temporal", "burst_s", "iq_signature", "modulation", "comb", "descriptor", "variants", "requires",     # what it looks like
     "requires_descriptors", "requires_fields", "weights", "waveforms", "notes"],
    ["synth", "sweep", "radio_min"],                                                                        # how it is tested
    ["source"],
]
KEY_ORDER = [k for g in KEY_GROUPS for k in g]


def protocols_for_entry(entry_id: str, entry: dict) -> list[str]:
    """decode_waveforms.protocols_for_entry at f60ea81."""
    if entry and entry.get("decode"):
        return [p for p in entry["decode"] if p in REGISTRY_ENTRIES]
    return [p for p, ents in REGISTRY_ENTRIES.items() if entry_id in ents]


def git_show(rev: str, name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{name}"], check=True, capture_output=True, text=True).stdout


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def parse(text: str, name: str) -> tuple[list[str], list[dict], list[str]]:
    """-> (lines before `entries:`, [{id, pre: [section comment lines before the entry], lines: [entry lines]}], trailing lines)."""
    lines = text.splitlines()
    for ln in lines:
        if ln.rstrip().endswith((": |", ": >", ": |-", ": >-")):
            raise ValueError(f"{name}: block scalars are not handled: {ln!r}")
    i0 = next(i for i, ln in enumerate(lines) if ln.rstrip() == "entries:")
    blocks, cur, pending = [], None, []
    for ln in lines[i0 + 1:]:
        s = ln.strip()
        if ln.startswith("  - id:"):
            if cur:
                blocks.append(cur)
            cur = {"id": ln.split(":", 1)[1].split("#")[0].strip(), "pre": pending, "lines": ["    " + ln[4:]]}
            pending = []
        elif not s or (s.startswith("#") and _indent(ln) <= 2):
            pending.append(ln)
        else:
            if cur is None or _indent(ln) < 4:
                raise ValueError(f"{name}: unexpected line {ln!r}")
            if pending:
                if any(p.strip() for p in pending):
                    raise ValueError(f"{name}: a section comment inside entry {cur['id']}")
                cur["lines"] += pending
                pending = []
            cur["lines"].append(ln)
    if cur:
        blocks.append(cur)
    return lines[:i0], blocks, pending


def chunks(entry_lines: list[str], where: str) -> dict[str, list[str]]:
    """Entry lines -> {top-level key: its lines (leading comments, the key line, continuation lines)}, de-indented."""
    out: dict[str, list[str]] = {}
    lead: list[str] = []
    last = None
    for ln in entry_lines:
        s = ln.strip()
        if not s:
            continue                                   # blank lines inside an entry carry nothing
        ind = _indent(ln)
        if ind == 4 and s.startswith("#"):
            lead.append(ln)
        elif ind == 4:
            key = s.split(":", 1)[0]
            if key in out:
                raise ValueError(f"{where}: key {key} twice")
            out[key] = lead + [ln]
            lead, last = [], key
        else:
            out[last].append(ln)
    if lead:
        out[last] += lead
    for k, v in out.items():
        for ln in v:
            if ln.strip() and not ln.startswith("    "):
                raise ValueError(f"{where}: {k}: under-indented line {ln!r}")
        out[k] = [ln[4:] for ln in v]
    return out


def waveforms_chunk(ids: list[str], comment: str = "") -> list[str]:
    return [f"waveforms: [{', '.join(ids)}]" + (f"  {comment}" if comment else "")]


def build(rev: str):
    import yaml
    from nacw.core.library import _coerce
    mtext, ltext = git_show(rev, MANIFEST), git_show(rev, LIBRARY)
    m_head, m_blocks, m_tail = parse(mtext, MANIFEST)
    l_head, l_blocks, l_tail = parse(ltext, LIBRARY)
    if any(s.strip() for s in m_tail + l_tail):
        raise ValueError("comments after the last entry are not handled")
    m_by, l_by = {b["id"]: b for b in m_blocks}, {b["id"]: b for b in l_blocks}
    files: dict[str, str] = {}
    order: list[str] = []
    for b in [*m_blocks, *[x for x in l_blocks if x["id"] not in m_by]]:
        eid = b["id"]
        order.append(eid)
        mc = chunks(m_by[eid]["lines"], f"{MANIFEST}:{eid}") if eid in m_by else {}
        lc = chunks(l_by[eid]["lines"], f"{LIBRARY}:{eid}") if eid in l_by else {}
        merged = dict(mc)
        for k, v in lc.items():
            if k == "id":
                if not merged:
                    merged["id"] = v
                continue
            if k in merged:
                a, b_ = yaml.safe_load("\n".join(merged[k])), yaml.safe_load("\n".join(v))
                if _coerce(a) != _coerce(b_):
                    raise ValueError(f"{eid}: {k} differs between the two files; this one-off script only merges equal values")
                continue                                # the same value in both files: written once (band-plan text)
            merged[k] = v
        # decode: [protocol] -> waveforms: [stage-3 id]; entries the registry mapped get the list too
        parsed = _coerce(yaml.safe_load("\n".join(sum(merged.values(), []))))
        protos = protocols_for_entry(eid, parsed)
        if "decode" in merged:
            line = merged.pop("decode")
            if len(line) != 1:
                raise ValueError(f"{eid}: multi-line decode list")
            comment = line[0].split("#", 1)[1].strip() if "#" in line[0] else ""
            merged["waveforms"] = waveforms_chunk([PROTOCOL_IDS[p] for p in protos], f"# {comment}" if comment else "")
        elif protos:
            merged["waveforms"] = waveforms_chunk([PROTOCOL_IDS[p] for p in protos])
        unknown = set(merged) - set(KEY_ORDER)
        if unknown:
            raise ValueError(f"{eid}: keys without a place in the reading order: {sorted(unknown)}")
        out = []
        for g in KEY_GROUPS:
            part = [ln for k in g if k in merged for ln in merged[k]]
            if part:
                out += ([""] if out else []) + part
        files[eid] = "\n".join(out) + "\n"
    files["_index"] = index_text(m_head, l_head, m_blocks, l_blocks, order, m_by)
    return files, order, mtext, ltext


def index_text(m_head, l_head, m_blocks, l_blocks, order, m_by) -> str:
    def split_head(head):
        i = next(i for i, ln in enumerate(head) if ln and not ln.startswith("#"))
        return head[:i], head[i:]
    m_comments, m_keys = split_head(m_head)
    l_comments, l_keys = split_head(l_head)
    lib_name = next(ln for ln in l_keys if ln.startswith("name:"))
    keys = []
    for ln in m_keys:
        if ln.startswith("name:"):
            ln = lib_name + "            # merged library name (the band plan alone was common_ota_waveforms_usa)"
        elif ln.startswith("updated:"):
            l_upd = next(x for x in l_keys if x.startswith("updated:")).split(":", 1)[1].strip()
            ln = ln + f"            # band plan; descriptor layer {l_upd}; split into per-entry files from f60ea81"
        keys.append(ln)
    while keys and not keys[-1].strip():
        keys.pop()
    L = ["# Waveform library index: top-level keys and the order of the per-entry files",
         "# ===========================================================================",
         "# One file per library entry in this folder, named by its id (<id>.yaml) and self-contained: identity and label,",
         "# where it lives (bands, raster, widths), what it looks like (temporal class, descriptor, variants, the stage-3",
         "# `waveforms` that may confirm it), how it is tested (synth recipe, sweep plan) and its sources.",
         "# nacw.core.library.load_library() reads them in the `order` below; load_manifest() returns their band-plan view",
         "# (the entries of the original manifest without the descriptor layer), which the band-only look-up reads.",
         "#",
         f"# Written by tools/dev/split_library.py from the two files of commit f60ea81, whose headers follow unchanged:",
         f"# {MANIFEST} (the band plan, {len(m_blocks)} entries) and {LIBRARY} (the descriptor layer over",
         f"# them plus {len(order) - len(m_blocks)} entries marked `new: true`). Their `decode: [<protocol>]` lists are now",
         "# `waveforms: [<stage-3 id>]` (nacw/stage3_demod/waveforms/<id>.py), and every entry a decoder served lists it.",
         "# The library's `extends:` key is gone: there is nothing left to extend.",
         "#", f"# ---------------------------------------------------------------- {MANIFEST}"]
    L += m_comments
    L += ["#", f"# ---------------------------------------------------------------- {LIBRARY}"]
    L += l_comments
    L += [""] + keys + ["", "order:"]
    # band-plan entries in manifest order with the manifest's section comments (plus the descriptor layer's
    # explanatory notes of the same place); then the entries the descriptor layer added, under its section headers
    l_by = {b["id"]: b for b in l_blocks}
    for b in m_blocks:
        pre = [ln for ln in b["pre"] if ln.strip()]
        notes = [ln for ln in l_by.get(b["id"], {}).get("pre", []) if ln.strip() and "-----" not in ln]
        if pre or notes:
            L += [""] + pre + notes
        L.append(f"  - {b['id']}")
    L += ["", "  # ================================================================== added by the descriptor layer (new: true)"]
    section = None
    for b in l_blocks:
        hdrs = [ln for ln in b["pre"] if "-----" in ln]
        if hdrs:
            section = hdrs[-1]
        if b["id"] in m_by:
            continue
        notes = [ln for ln in b["pre"] if ln.strip() and "-----" not in ln]
        if section is not None:
            L += ["", section]
            section = None
        L += notes
        L.append(f"  - {b['id']}")
    return "\n".join(L) + "\n"


def same(a, b, path="") -> list[str]:
    """Strict deep equality (types included: 1 and 1.0 differ); returns the differences."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} {a!r} vs {type(b).__name__} {b!r}"]
    if isinstance(a, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        for k in a:
            if k in b:
                out += same(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def old_with_waveforms(entries: list[dict]) -> list[dict]:
    """The old merged entries with `decode` renamed the way the split renames it."""
    out = []
    for e in entries:
        e = dict(e)
        protos = protocols_for_entry(e["id"], e)
        e.pop("decode", None)
        if protos:
            e["waveforms"] = [PROTOCOL_IDS[p] for p in protos]
        out.append(e)
    return out


def verify(folder: Path, mtext: str, ltext: str) -> list[str]:
    from nacw.core import library as L
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / MANIFEST).write_text(mtext)
        (Path(td) / LIBRARY).write_text(ltext)
        old_lib = L.load_library(Path(td) / MANIFEST, Path(td) / LIBRARY)
        old_man = L.load_manifest(Path(td) / MANIFEST)
    new_lib, new_man = L.load_library(None, folder), L.load_manifest(folder)
    errs = []
    if [e["id"] for e in old_lib["entries"]] != [e["id"] for e in new_lib["entries"]]:
        errs.append("library: entry order differs")
    errs += same(old_with_waveforms(old_lib["entries"]), new_lib["entries"], "library")
    errs += same(old_man["entries"], new_man["entries"], "band plan")
    top_old = {k: v for k, v in old_lib.items() if not k.startswith("_") and k != "entries"}
    top_new = {k: v for k, v in new_lib.items() if not k.startswith("_") and k != "entries"}
    errs += same(top_old, top_new, "top-level")
    errs += same(old_lib["_library_counts"], new_lib["_library_counts"], "counts")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="f60ea81")
    ap.add_argument("--out", default=str(ROOT / "nacw" / "stage1_lut" / "waveforms"))
    ap.add_argument("--check-only", action="store_true", help="only compare the existing folder with the two files of --rev")
    a = ap.parse_args(argv)
    out = Path(a.out)
    files, order, mtext, ltext = build(a.rev)
    if not a.check_only:
        out.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (out / f"{name}.yaml").write_text(text)
        print(f"wrote {len(order)} entry files + _index.yaml -> {out}")
    errs = verify(out, mtext, ltext)
    for e in errs[:50]:
        print("DIFF", e)
    print(f"{len(order)} entries: " + ("identical to the two-file library of " + a.rev + " (decode -> waveforms)" if not errs else f"{len(errs)} differences"))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
