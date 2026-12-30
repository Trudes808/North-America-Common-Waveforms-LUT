#!/usr/bin/env python3
"""Which stages exist for each waveform, how far each can go and what is pinned of it: docs/WAVEFORM_STATUS.md, made from the tree itself.

    python -m tools.waveform_status            # write docs/WAVEFORM_STATUS.md and the "built" marks in docs/US_WAVEFORM_MAP.md
    python -m tools.waveform_status --check    # write nothing; exit 1 when either file is not what this would write

Sources: the registry (which modules exist), the stage classes (`ceiling`, `integrity`), the first sentence of the module docstrings, the look-up
records, and two pinned tables under tests/data. Of the table of recorded captures only the waveform id and the level of a row are read, never what
was decoded. `tests/test_waveform_status.py` fails when a file is stale.

The waveform map itself is made by tools/dev/build_catalog_tables.py, which does not know the ids of this tree: after that tool, run this one."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacw.core import registry                                            # noqa: E402
from nacw.core.library import load_library                                # noqa: E402
from nacw.core.sigmf_io import ALTERNATIVES_SEP, ESTIMATE_PREFIX          # noqa: E402
from nacw.core.types import Level                                         # noqa: E402
from nacw.pipeline.ledger import waveform_ceiling                         # noqa: E402
from nacw.stage1_lut.band_score import MAX_ALTERNATIVES                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "docs" / "WAVEFORM_STATUS.md"
MAP = ROOT / "docs" / "US_WAVEFORM_MAP.md"
SYNTHETIC = ROOT / "tests" / "data" / "lut_synthetic_rows_ladder.csv"
RECORDED = ROOT / "tests" / "data" / "real_regions_ladder.csv"
LEVELS = ("confirmed", "verified", "candidate", "detected")
SAID = {"confirmed": "confirmed", "verified": "verified", "candidate": "best guess"}
HEADINGS = {"its": "Intelligent transport"}                               # services whose word is no heading
MAX_CELL = 300                                                            # characters of a docstring's sentence

# Library id -> row(s) of the waveform map, where the research catalogue uses another id for the air interface, or one row for several of ours.
MAP_ROWS = {
    "bluetooth_le_data": ("bluetooth_le",), "bluetooth_le_ext_adv": ("bluetooth_le",), "dect": ("dect_6_0",),
    "dji_lightbridge_uplink": ("dji_lightbridge_link",), "dji_ocusync_uplink": ("dji_ocusync_link",), "edacs_control": ("edacs_9600",),
    "flex": ("paging_flex",), "glonass_l1of": ("glonass_fdma",), "gps_l1_ca": ("gps_l1", "sbas_l1"), "ieee802154_oqpsk": ("ieee802154_oqpsk_2g4",),
    "itron_ert": ("itron_ert_900",), "itron_idm": ("itron_ert_900",), "lte_downlink": ("lte_dl",), "lte_laa_b46": ("laa_5g",),
    "mode_s_adsb_1090": ("ssr_adsb_1090",), "motorola_type2_control": ("motorola_smartnet_3600",), "neptune_r900": ("neptune_r900_900",),
    "p25_phase1": ("p25_phase1_c4fm",), "pocsag": ("paging_pocsag",), "radiosonde_imet4": ("radiosonde_imet",),
    "remote_id_wifi": ("remote_id_astm_f3411",), "sensor_telemetry_433": ("acurite_433", "ambient_f007th_433", "lacrosse_tx141_433"),
    "uat_978": ("uat_978_adsb",),
}
NO_MAP_ROW = {"ism900_fhss_beacon_a": "an unidentified emitter, found on the air and not in the research catalogue"}


# ---------------------------------------------------------------------------------------------- reading the tree
def cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().replace("|", "\\|").replace("<", "&lt;")


def sentences(obj) -> list[str]:
    """The sentences of the first paragraph of the module docstring behind a stage object."""
    doc = (sys.modules[type(obj).__module__].__doc__ or "").strip()
    return [s.strip() for s in re.split(r"(?<=[a-z0-9)*`\"'])\.\s+(?=[A-Z*`])", re.sub(r"\s+", " ", doc.split("\n\n")[0])) if s.strip()]


def says(obj) -> str:
    first = (sentences(obj) or [""])[0].rstrip(".")
    if len(first) > MAX_CELL:
        first = first[:MAX_CELL].rsplit(" ", 1)[0].rstrip(" ,;:(") + " ..."
    return cell(first)


def reach(wid: str) -> tuple[Level, str]:
    """(highest level by design, why it is not confirmed): the declared `ceiling`; where none is declared, one the demodulator's text states."""
    dem = registry.demodulator(wid)
    level, note = waveform_ceiling(wid), ""
    if level == Level.CONFIRMED and dem is not None:
        m = re.search(r"\bceiling is (VERIFIED|CANDIDATE)\b", " ".join(sentences(dem)))
        if m:
            level, note = Level[m[1]], " (stated in the demodulator's text; no `ceiling` is declared)"
    if level == Level.CONFIRMED:
        return level, ""
    why = getattr(dem, "integrity", "") or ""
    why = why[6:] if why.startswith("none: ") else "check: " + why if why else ""
    if level == Level.CANDIDATE:                       # "no check" says why it is not confirmed; the text says why it is not even verified
        why = next((re.sub(r"^.*?\bstage 3: ", "", s.rstrip(".")) for s in sentences(dem) if "stops at CANDIDATE" in s), why)
    return level, cell(why) + note


def number(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".")


def ticks(names) -> str:
    return ", ".join(f"`{n}`" for n in names)


def ranges(e: dict) -> str:
    return ", ".join(f"{number(lo / 1e6)}-{number(hi / 1e6)}" for lo, hi in e["freq_ranges_hz"])


def width(e: dict) -> str:
    b = e.get("bandwidth_hz")
    if not b:
        return ""
    lo, hi = float(b["min"]), float(b["max"])
    f, unit = (1e6, "MHz") if hi >= 1e6 else (1e3, "kHz")
    return f"{lo / f:.3g} to {hi / f:.3g} {unit} wide"


def homes(entries: list[dict]) -> tuple[dict, dict]:
    """id -> records that name it under `waveforms`; id -> records that look for it beside their own (`coexist`, `coexist_rare`)."""
    own, beside = defaultdict(list), defaultdict(list)
    for e in entries:
        for w in dict.fromkeys(e.get("waveforms") or ()):
            own[w].append(e)
        for w in dict.fromkeys([*(e.get("coexist") or ()), *(e.get("coexist_rare") or ())]):
            beside[w].append(e)
    return own, beside


def record_cell(own: list[dict], beside: list[dict]) -> str:
    if own:
        return "<br>".join(f"`{e['id']}` {ranges(e)} MHz, {width(e)}" for e in own)
    if beside:
        return "none; looked for beside " + "<br>".join(f"`{e['id']}` {ranges(e)} MHz" for e in beside)
    return "none"


def rows_of(path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def attempts(row: dict) -> dict[str, str]:
    return dict(a.rsplit(":", 1) for a in row["decode_attempts"].split(";") if ":" in a)


def named_by(row: dict) -> str:
    """The waveform a pinned synthetic row owes its level to ("" below verified)."""
    if row["level"] not in ("verified", "confirmed"):
        return ""
    return row["decoded"] or next((w for w, lv in attempts(row).items() if lv == row["level"]), "")


def synthetic() -> tuple[dict, int, int]:
    """id -> Counter of (level, other waveform the level came from); captures in all; captures that belong to no id."""
    out, n, none = defaultdict(Counter), 0, 0
    for r in rows_of(SYNTHETIC):
        n += 1
        by = named_by(r)
        wid = json.loads(r["truth_params"] or "{}").get("waveform") or by
        if wid:
            out[wid][(r["level"], "" if by in ("", wid) else by)] += 1
        else:
            none += 1
    return out, n, none


def recorded() -> tuple[dict, int, int]:
    """id -> Counter of levels; captures; rows. Only the id and the level of a row are read."""
    out, rows = defaultdict(Counter), rows_of(RECORDED)
    for r in rows:
        if r["level"] in ("verified", "confirmed"):
            out[r["decoded"] or r["verified_by"].split(":", 1)[0]][r["level"]] += 1
    return out, len({r["capture"] for r in rows}), len(rows)


def synthetic_cell(c: Counter) -> str:
    if not c:
        return "0"
    parts = [f"{lv or 'no box'} {k}" + (f" as `{by}`" if by else "") for (lv, by), k in
             sorted(c.items(), key=lambda x: ((*LEVELS, "").index(x[0][0]), x[0][1]))]
    return f"{sum(c.values())}: " + ", ".join(parts)


def recorded_cell(c: Counter) -> str:
    return f"{sum(c.values())}: " + ", ".join(f"{lv} {c[lv]}" for lv in LEVELS if c[lv]) if c else "0"


# ---------------------------------------------------------------------------------------------- the status document
def status_md() -> str:
    entries = load_library()["entries"]
    ids = sorted({w for s in ("verify", "demod", "synth") for w in registry.available(s)})
    own, beside = homes(entries)
    unknown = sorted((set(own) | set(beside)) - set(ids))
    if unknown:
        raise SystemExit(f"look-up records name waveforms without code: {unknown}")
    syn, n_syn, n_none = synthetic()
    rec, n_cap, n_rec = recorded()
    top = {w: reach(w) for w in ids}
    by_level = Counter(lv.name.lower() for lv, _ in top.values())
    first = {w: (own[w] or beside[w])[0] if own[w] or beside[w] else None for w in ids}
    place = {w: (min(lo for lo, _ in first[w]["freq_ranges_hz"]) if first[w] else 0.0, w) for w in ids}
    groups = defaultdict(list)
    for w in sorted(ids, key=place.get):
        groups[first[w]["service"] if first[w] else "no record"].append(w)

    out = ["# Status of every waveform", "",
           "Generated by `python -m tools.waveform_status` from the tree; do not edit by hand. `python -m tools.waveform_status --check` and "
           "`tests/test_waveform_status.py` fail when it is stale.", "",
           "| Count | |", "|---|---|",
           f"| waveform ids | {len(ids)} |",
           f"| look-up records | {len(entries)}, of which {sum(1 for e in entries if e.get('waveforms'))} name waveforms |",
           f"| verifiers (stage 2) | {len(registry.available('verify'))} |",
           f"| demodulators (stage 3) | {len(registry.available('demod'))} |",
           f"| test transmitters | {len(registry.available('synth'))} |",
           "| ids by highest level they can reach | " + ", ".join(f"{SAID[k]} {by_level[k]}" for k in LEVELS[:3]) + " |",
           f"| ids with a pinned synthetic capture | {sum(1 for w in ids if syn.get(w))} |",
           f"| ids with a pinned row from a recorded capture | {sum(1 for w in ids if rec.get(w))} |", "",
           "**Levels.** *detected*: the detector's box, nothing more; *candidate*: a best guess, the measured parameters fit a look-up record.  ",
           "*verified*: the waveform's own signature was found, within a false-alarm bound; *confirmed*: it was demodulated and an integrity check passed.", "",
           "**Reading the table.** *Synthetic*: the pinned captures made with the id's test transmitter, or named as the id at verified or above, by the level "
           "of the capture's label; \"as `x`\": the label got that level from waveform `x`, on which the id rides or which it shares a record with. "
           f"{n_none} of the {n_syn} captures belong to no id: they are drawn from the look-up values of a record alone and no waveform verified in them. "
           f"*Recorded*: rows (tracks) that the id verified or confirmed in the {n_cap} pinned recorded captures ({n_rec} rows; a row below verified names a "
           "record, not an id). 0 there does not mean \"never seen on the air\": other recordings are named in the reports under `docs/dev/reports/`. "
           "*Highest level*: by design, with the reason where it is not confirmed. An id stands under the service of the first record that names it.", "",
           "## Waveforms", ""]
    for g in sorted(groups, key=lambda g: place[groups[g][0]]):
        out += ["### " + HEADINGS.get(g, g.replace("_", " ").capitalize()), "",
                "| Waveform | Look-up record: MHz, width | Stage 2: signature | Stage 3: demodulation and check | Test transmitter | Synthetic | Recorded | Highest level |",
                "|---|---|---|---|---|---|---|---|"]
        for w in groups[g]:
            v, d = registry.verifier(w), registry.demodulator(w)
            level, why = top[w]
            stop = getattr(v, "ceiling", None)
            s2 = "no" if v is None else says(v) + (f" *(ceiling: {SAID[Level(stop).name.lower()]})*" if stop is not None and stop < Level.CONFIRMED else "")
            out.append(f"| `{w}` | {record_cell(own[w], beside[w])} | {s2} | {'no' if d is None else says(d)} | {'yes' if w in registry.available('synth') else 'no'} | "
                       f"{synthetic_cell(syn.get(w))} | {recorded_cell(rec.get(w))} | {SAID[level.name.lower()]}{': ' + why if why else ''} |")
        out.append("")
    out += labels_md(entries, top)
    return "\n".join(out).rstrip("\n") + "\n"


def labels_md(entries: list[dict], top: dict) -> list[str]:
    """Second section: the names a label is made of."""
    names = defaultdict(list)
    for e in entries:
        names[e["label"]].append(e)
    out = ["## Labels", "",
           f"What `core:label` can be made of ([`ANNOTATIONS.md`](ANNOTATIONS.md) has the rules). A label is `signal`, `{ESTIMATE_PREFIX}NAME`, `NAME` (confirmed), or a tie "
           f"`{ESTIMATE_PREFIX}A{ALTERNATIVES_SEP}B` (stage 1: at most {MAX_ALTERNATIVES} names). NAME is the label of a look-up record, alone or with a suffix `/variant`: "
           "one of the record's variants below (stage 1), or what the demodulator read (its `variant`: a mode, a rate, a maker), which is not listed here. "
           "A record may keep a text of its own for a waveform (`shown_as`): those that are not NAME with a suffix have a row too. "
           "The waveform's id is in `nacw:waveform`, not in the label. The last column is the best level a waveform of the record can give; "
           "a record without waveforms is a best guess and never more.", "",
           "| Name | Record | Variants of stage 1 | Waveforms, and those looked for beside them | Best level |", "|---|---|---|---|---|"]
    own = defaultdict(dict)                                      # a record's own text for one of its waveforms (`shown_as`), where it is not the record's name with a variant
    for e in entries:
        for w, texts in (e.get("shown_as") or {}).items():
            for text in texts.values():
                if not text.startswith(e["label"] + "/"):
                    own[text].setdefault(e["id"], []).append(w)
    for name in sorted([*names, *own], key=str.lower):
        if name in own:
            ws = list(dict.fromkeys(w for v in own[name].values() for w in v))
            out.append(f"| `{name}` | {ticks(own[name])} |  | {ticks(ws)} | {SAID[max(top[w][0] for w in ws).name.lower()]} |")
            continue
        es = names[name]
        ws = list(dict.fromkeys(w for e in es for w in e.get("waveforms") or ()))
        co = [w for w in dict.fromkeys(w for e in es for w in [*(e.get("coexist") or ()), *(e.get("coexist_rare") or ())]) if w not in ws]
        var = list(dict.fromkeys(v.get("suffix") or v["id"] for e in es for v in e.get("variants") or ()))
        shown = f"`{name}`" + (f", `{name}_<spacing>MHz`" if any(e.get("comb") for e in es) else "")
        best = max((top[w][0] for w in ws + co), default=Level.CANDIDATE)
        beside_text = ("; beside: " if ws else "beside: ") + ticks(co) if co else ""
        out.append(f"| {shown} | {ticks(e['id'] for e in es)} | {ticks(var)} | {ticks(ws)}{beside_text} | {SAID[best.name.lower()]} |")
    return out


# ---------------------------------------------------------------------------------------------- the marks in the waveform map
MARK = re.compile(r" · \*\*built:\*\* `[a-z0-9_]+`(?:, `[a-z0-9_]+`)*")
NOTE = "- **built:**"


def map_md(text: str) -> str:
    """The waveform map with every implemented id marked at its row (old marks replaced)."""
    ids = registry.available("verify")
    lines = [ln for ln in MARK.sub("", text).split("\n") if not ln.startswith(NOTE)]
    at = defaultdict(list)
    for w in ids:
        for r in MAP_ROWS.get(w, () if w in NO_MAP_ROW else (w,)):
            at[r].append(w)
    done = set()
    for i, ln in enumerate(lines):
        m = re.match(r"\| (?:\d+ \| \*\*|_)[^`]*`([a-z0-9_]+)`", ln)
        if m and m[1] in at and m[1] not in done:
            lines[i] = ln[:m.end()] + " · **built:** " + ticks(at[m[1]]) + ln[m.end():]
            done.add(m[1])
    if missing := sorted(set(at) - done):
        raise SystemExit(f"no row in {MAP.name} for {missing}: correct MAP_ROWS")
    note = (f"{NOTE} the waveform is implemented (look-up, verifier, demodulator, test transmitter) under the id or ids named; state of each: "
            f"[`WAVEFORM_STATUS.md`](WAVEFORM_STATUS.md). {len(ids)} ids; the marks are put in by `tools/waveform_status.py`, to be run after the generator, and hold "
            "where another column or heading, written before the build, says otherwise (**Have** `D`, \"Decoder today\", \"Not built\"). Without a row: "
            + ", ".join(f"`{w}` ({why})" for w, why in NO_MAP_ROW.items()) + ".")
    k = next(i for i, ln in enumerate(lines) if ln.startswith("- **Have**"))
    return "\n".join(lines[:k + 1] + [note] + lines[k + 1:])


# ---------------------------------------------------------------------------------------------- command
def stale() -> list[str]:
    """The documents that are not what this tool would write."""
    want = {STATUS: status_md(), MAP: map_md(read(MAP))}
    return [p.relative_to(ROOT).as_posix() for p, text in want.items() if read(p) != text]


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8") if path.exists() else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when a document is stale")
    a = ap.parse_args(argv)
    if a.check:
        old = stale()
        for p in old:
            print(f"{p} is stale: run python -m tools.waveform_status")
        return 1 if old else 0
    for path, text in ((STATUS, status_md()), (MAP, map_md(read(MAP)))):
        path.write_bytes(text.encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
