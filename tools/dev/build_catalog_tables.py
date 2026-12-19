#!/usr/bin/env python3
"""Build the US waveform map of docs/PLAN.md from the sourced research records in docs/catalog/*.yaml.

    python tools/dev/build_catalog_tables.py            # rewrite the generated block of docs/PLAN.md,
                                                        # docs/US_BAND_MAP.md and docs/US_SITE_PROFILES.md
    python tools/dev/build_catalog_tables.py --check    # report what the records lack, write nothing

Inputs (all optional; a missing file leaves its section out):
    docs/catalog/00_allocation_backbone.yaml   band by band: services, rule parts, emitters, sites
    docs/catalog/0[1-7]_*.yaml                 one family each: waveform records (lut / verify / demod blocks)
    docs/catalog/08_us_site_profiles.yaml      per site type: ranked emitters; non-terrestrial; unintentional
    docs/catalog/priorities.yaml               optional overrides {waveform id: build wave 1..6}

The records are research output with some variation in shape, so every accessor here tolerates a missing or
differently typed field and the --check report lists what it had to skip.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs" / "catalog"
PLAN = ROOT / "docs" / "PLAN.md"
BEGIN, END = "<!-- BEGIN:GENERATED_US_MAP -->", "<!-- END:GENERATED_US_MAP -->"

SITES = [("indoor_home", "Hm"), ("indoor_office", "Of"), ("indoor_industrial", "In"), ("indoor_medical", "Md"),
         ("outdoor_urban", "Ur"), ("outdoor_suburban", "Su"), ("outdoor_rural", "Ru"), ("roadside", "Rd"),
         ("airport", "Ap"), ("coastal_port", "Co"), ("at_sea", "Se"), ("rail", "Rl"), ("military_range", "Ml"),
         ("event_venue", "Ev"), ("tower_site", "Tw"), ("sky_view", "Sky")]
SITE_NAMES = {"indoor_home": "home", "indoor_office": "office / retail", "indoor_industrial": "industrial",
              "indoor_medical": "medical", "outdoor_urban": "urban", "outdoor_suburban": "suburban",
              "outdoor_rural": "rural", "roadside": "roadside", "airport": "airport", "coastal_port": "coast / port",
              "at_sea": "at sea", "rail": "rail", "military_range": "military / range", "event_venue": "event venue",
              "tower_site": "tower site", "sky_view": "from the sky"}
FAMILY_TITLES = {"01": "Broadcast, time signals, satellite radio, broadcast auxiliary",
                 "02": "Aviation, maritime, radionavigation, radar, GNSS and satellites",
                 "03": "Land mobile, public safety, paging, personal radio, amateur, rail and utility data",
                 "04": "Cellular and licensed broadband",
                 "05": "Wi-Fi, Bluetooth, 802.15.4, DECT, drones, proprietary 2.4 / 5.8 GHz",
                 "06": "Sub-GHz unlicensed devices, metering, LPWAN, RFID",
                 "07": "Other",
                 "08": "Between the families: cable leakage, industrial, unintentional and site-specific emitters"}
# stage-3 modules that exist today (legacy decoder -> waveform id); refreshed from the registry when importable
HAVE_DEMOD = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "lte_downlink", "pocsag", "flex", "itron_ert",
              "p25_phase1", "dmr", "dect", "ieee802154_oqpsk", "uat_978"}


# ------------------------------------------------------------------------------------------- small helpers
def esc(s) -> str:
    """One table cell: no pipes, no newlines, collapsed spaces."""
    s = "" if s is None else str(s)
    return re.sub(r"\s+", " ", s).replace("|", "/").strip()


def clip(s, n: int) -> str:
    s = esc(s)
    return s if len(s) <= n else s[: n - 1].rstrip(" ,;") + "…"


def as_list(x) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def num(x) -> str:
    """A compact number: 4800 -> 4800, 10762238.0 -> 10.762 M, 1.0e6 -> 1 M."""
    if isinstance(x, bool) or x is None:
        return ""
    if isinstance(x, (int, float)):
        a = abs(x)
        if a >= 1e9:
            return f"{x / 1e9:.4g} G"
        if a >= 1e6:
            return f"{x / 1e6:.5g} M"
        if a >= 1e4:
            return f"{x / 1e3:.5g} k"
        return f"{x:.6g}"
    return esc(x)


def bands_text(b, limit: int = 4) -> str:
    """US bands as 'lo-hi' in MHz."""
    if isinstance(b, dict):
        b = b.get("us", b.get("usa"))
    out = []
    for r in as_list(b):
        if isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(v, (int, float)) for v in r):
            out.append(f"{r[0]:g}" if r[0] == r[1] else f"{r[0]:g}-{r[1]:g}")
        elif isinstance(r, (int, float)):
            out.append(f"{r:g}")
        elif r:
            out.append(esc(r))
    if len(out) > limit:
        out = out[:limit] + [f"+{len(out) - limit}"]
    return ", ".join(out)


def first_band_lo(rec: dict) -> float:
    b = rec.get("bands_mhz")
    if isinstance(b, dict):
        b = b.get("us")
    for r in as_list(b):
        if isinstance(r, (list, tuple)) and r and isinstance(r[0], (int, float)):
            return float(r[0])
        if isinstance(r, (int, float)):
            return float(r)
    return 1e12


def sites_of(rec: dict) -> list[str]:
    known = {s for s, _ in SITES}
    return [s for s in as_list(rec.get("us_sites")) if s in known]


def sites_text(rec: dict) -> str:
    s = sites_of(rec)
    if len(s) >= 12:
        return "everywhere"
    return ", ".join(SITE_NAMES[x] for x in s)


def flat(x, limit: int = 3) -> str:
    """Render a scalar / list / dict research value as short text."""
    if x is None or x == "" or x == [] or x == {}:
        return ""
    if isinstance(x, dict):
        parts = [f"{k} {flat(v, 2)}" for k, v in x.items() if v not in (None, "", [], {})]
        return "; ".join(parts[:limit])
    if isinstance(x, (list, tuple)):
        parts = [flat(v, 2) for v in x if v not in (None, "", [], {})]
        return ", ".join(parts[:limit]) + (" …" if len(parts) > limit else "")
    return num(x)


# ------------------------------------------------------------------------------------------- record -> cells
def lut_cell(rec: dict) -> str:
    L = rec.get("lut") or {}
    parts = []
    if L.get("modulation"):
        parts.append(clip(L["modulation"], 70))
    for key, unit in (("symbol_rate_hz", "sym/s"), ("chip_rate_hz", "chip/s"), ("bit_rate_bps", "bps")):
        if L.get(key) not in (None, "", []):
            parts.append(f"{flat(L[key])} {unit}")
            break
    if L.get("deviation_hz") not in (None, "", []):
        parts.append(f"dev {flat(L['deviation_hz'])} Hz")
    o = L.get("ofdm")
    if isinstance(o, dict) and o:
        scs = o.get("scs_hz")
        parts.append("OFDM" + (f" {flat(scs)} Hz" if scs else "") + (f", CP {flat(o.get('cp_us'))} us" if o.get("cp_us") else ""))
    sp = L.get("spreading")
    if isinstance(sp, dict) and sp:
        parts.append("spread " + flat(sp, 2))
    ch = rec.get("channel") or {}
    if isinstance(ch, dict) and ch.get("bandwidth_khz") not in (None, "", []):
        parts.append(f"BW {flat(ch['bandwidth_khz'])} kHz")
    t = L.get("timing")
    if isinstance(t, dict):
        tt = [f"{k.replace('_ms', '')} {flat(v, 2)} ms" for k, v in t.items() if k.endswith("_ms") and v not in (None, "", [])]
        if tt:
            parts.append(", ".join(tt[:2]))
    marks = [m for m in as_list(L.get("spectral_marks")) if m and str(m).lower() != "none"]
    if marks:
        parts.append(clip(marks[0], 50))
    return clip("; ".join(parts), 230)


def verify_cell(rec: dict) -> str:
    V = rec.get("verify") or {}
    parts = []
    for s in as_list(V.get("sync"))[:2]:
        if isinstance(s, dict):
            name = s.get("name", "sync")
            val = s.get("value_hex") or s.get("value") or s.get("pattern") or s.get("sequence")
            bits = s.get("bits")
            parts.append(clip(f"{name}" + (f" {val}" if val not in (None, "") else "") + (f" ({bits} bits)" if bits else ""), 90))
        elif s:
            parts.append(clip(s, 90))
    if V.get("matched_filter"):
        parts.append(clip(V["matched_filter"], 60))
    ks = as_list(V.get("known_structure"))
    if ks:
        parts.append(clip(ks[0], 70))
    if not parts:
        ms = as_list(V.get("measurable"))
        if ms:
            parts.append(clip(", ".join(str(m) for m in ms[:2]), 110))
    return clip("; ".join(parts), 240)


def demod_cell(rec: dict) -> str:
    D = rec.get("demod") or {}
    parts = []
    integ = as_list(D.get("integrity"))
    if integ:
        parts.append("proof: " + clip(", ".join(str(i) for i in integ[:2]), 80))
    of = as_list(D.get("open_fields"))
    if of:
        parts.append("open: " + clip(", ".join(str(i) for i in of[:4]), 110))
    if D.get("encryption"):
        parts.append("encryption: " + clip(D["encryption"], 110))
    return clip("; ".join(parts), 330)


def state_cell(rec: dict) -> str:
    s = []
    if rec.get("existing_entry"):
        s.append("L")
    wid = rec.get("id", "")
    if wid in HAVE_DEMOD or rec.get("existing_entry") in HAVE_DEMOD:
        s.append("D")
    return "+".join(s) or "-"


def prevalence(rec: dict) -> str:
    p = rec.get("prevalence")
    if isinstance(p, dict):
        p = p.get("us")
    return esc(p or "")


def default_wave(rec: dict) -> int:
    """Build wave by the plan's rule: how often it is met x how much is open x how much exists."""
    if state_cell(rec) != "-" and "D" in state_cell(rec):
        return 1
    prev = prevalence(rec).lower()
    sites = sites_of(rec)
    cx = str((rec.get("demod") or {}).get("complexity", "")).lower()
    integ = as_list((rec.get("demod") or {}).get("integrity"))
    if "sky_view" in sites and len(sites) <= 2:
        return 5
    if not integ and not as_list((rec.get("verify") or {}).get("sync")):
        return 6
    if prev.startswith("common") and len(sites) >= 6:
        return 2
    if prev.startswith("common"):
        return 3
    if prev.startswith("occasional"):
        return 4 if cx in ("high", "very_high") else 3
    return 4


# ------------------------------------------------------------------------------------------- loading
def load_all() -> dict:
    data = {"families": {}, "backbone": None, "sites": None, "priorities": {}, "problems": []}
    if not CATALOG.is_dir():
        return data
    for p in sorted(CATALOG.glob("*.yaml")):
        try:
            y = yaml.safe_load(p.read_text())
        except yaml.YAMLError as ex:
            data["problems"].append(f"{p.name}: does not parse ({str(ex)[:80]})")
            continue
        if not isinstance(y, dict):
            continue
        if p.name.startswith("00_"):
            data["backbone"] = y
        elif p.name == "priorities.yaml":
            data["priorities"] = y
        else:
            if p.name.startswith("08_"):
                data["sites"] = y
            if y.get("waveforms") or y.get("band_plan"):
                data["families"][p.name[:2]] = (p.name, y)
    return data


# ------------------------------------------------------------------------------------------- writers
def family_tables(data: dict) -> tuple[list[str], list[dict]]:
    out, allrecs = [], []
    n = 0
    for key, (fname, y) in sorted(data["families"].items()):
        recs = [r for r in as_list(y.get("waveforms")) if isinstance(r, dict) and r.get("id")]
        if not recs:
            continue
        recs.sort(key=first_band_lo)
        out += [f"#### {FAMILY_TITLES.get(key, y.get('family', key))}", "",
                f"{len(recs)} waveforms. Full records with sources: [`catalog/{fname}`](catalog/{fname}).", "",
                "| # | Waveform | US bands (MHz) | Where a sensor sees it | Stage 1: look-up record | Stage 2: signature to verify | Stage 3: demodulator | Have | Wave |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in recs:
            n += 1
            r["_n"], r["_family"] = n, key
            wave = data["priorities"].get(r["id"], default_wave(r))
            r["_wave"] = wave
            name = esc(r.get("name", r["id"]))
            prev = prevalence(r)
            out.append(f"| {n} | **{name}** `{esc(r['id'])}`" + (f" ({prev})" if prev and not prev.startswith("common") else "")
                       + f" | {bands_text(r.get('bands_mhz'))} | {sites_text(r)}"
                       + (f"; {esc(r.get('rx_level'))}" if r.get("rx_level") else "")
                       + f" | {lut_cell(r)} | {verify_cell(r)} | {demod_cell(r)} | {state_cell(r)} | {wave} |")
            allrecs.append(r)
        out.append("")
    return out, allrecs


def site_matrix(recs: list[dict]) -> list[str]:
    out = ["| # | Waveform | " + " | ".join(a for _, a in SITES) + " |", "|---|---|" + "---|" * len(SITES)]
    for r in recs:
        s = set(sites_of(r))
        if not s:
            continue
        out.append(f"| {r['_n']} | {clip(r.get('name', r['id']), 48)} | " + " | ".join("●" if k in s else "" for k, _ in SITES) + " |")
    return out


def render(data: dict) -> tuple[str, dict]:
    fam, recs = family_tables(data)
    L = [BEGIN, "## 1. The US waveform map", ""]
    waves = {}
    for r in recs:
        waves[r["_wave"]] = waves.get(r["_wave"], 0) + 1
    L += [f"{len(recs)} waveforms across {len(data['families'])} families, each with what stage 1 looks up, what stage 2 "
          "verifies and what stage 3 decodes. Generated by `tools/dev/build_catalog_tables.py` from the sourced records in "
          "[`catalog/`](catalog/); every number in a record names the regulation or standard it came from, and fields "
          "the researchers could not confirm from an opened source are listed there under `unverified`.", "",
          "**Reading the tables.** *Where*: the site types at which a US sensor plausibly receives it, then the typical "
          "level. *Have*: `L` a look-up entry exists today, `D` a decoder exists today, `-` neither. *Wave*: build order "
          "(section 5): 1 exists and becomes three-stage, 2 everywhere every day, 3 outdoor and roadside, 4 site "
          "specific, 5 from the sky, 6 named but not decoded. "
          + ", ".join(f"wave {k}: {v}" for k, v in sorted(waves.items())) + ".", ""]
    L += ["### 1.1 Where each waveform is seen", "",
          "Site columns: " + ", ".join(f"**{a}** {SITE_NAMES[s]}" for s, a in SITES) + ".", ""]
    L += site_matrix(recs) + [""]
    L += ["### 1.2 The waveforms, by family", ""] + fam
    sp = data.get("sites") or {}
    nt = [x for x in as_list(sp.get("non_terrestrial")) if isinstance(x, dict)]
    if nt:
        L += ["### 1.3 From the sky: everything non-terrestrial below 7.2 GHz", "",
              "| Signal | Band (MHz) | Source | Level at a wideband antenna | Waveform | Open content |", "|---|---|---|---|---|---|"]
        for x in sorted(nt, key=first_band_lo):
            L.append(f"| {clip(x.get('name'), 60)} | {bands_text(x.get('bands_mhz'))} | {clip(x.get('source'), 60)} | "
                     f"{clip(x.get('rx_level'), 14)}" + (f"; {clip(x.get('receivable_with'), 70)}" if x.get("receivable_with") else "")
                     + f" | {clip(x.get('waveform_summary'), 90)} | {clip(x.get('open_content'), 80)} |")
        L.append("")
    ue = [x for x in as_list(sp.get("unintentional_emitters")) if isinstance(x, dict)]
    if ue:
        L += ["### 1.4 Not communications: emitters to name so they are not mislabelled", "",
              "| Emitter | Signature | Band (MHz) | Sites | How to tell |", "|---|---|---|---|---|"]
        for x in ue:
            L.append(f"| {clip(x.get('name'), 50)} | {clip(x.get('signature'), 150)} | {bands_text(x.get('bands_mhz'))} | "
                     f"{clip(', '.join(SITE_NAMES.get(s, s) for s in as_list(x.get('sites'))), 70)} | "
                     f"{clip('; '.join(str(t) for t in as_list(x.get('distinguishing_tests'))[:2]), 150)} |")
        L.append("")
    oos = []
    for _, (fname, y) in sorted(data["families"].items()):
        oos += [x for x in as_list(y.get("out_of_scope")) if isinstance(x, dict)]
    if oos:
        L += ["### 1.5 Out of reach", "", "| What | Why |", "|---|---|"]
        L += [f"| {clip(x.get('name'), 70)} | {clip(x.get('reason'), 150)} |" for x in oos] + [""]
    bb = data.get("backbone") or {}
    if bb.get("bands"):
        L += [f"### 1.6 Band by band", "",
              f"The FCC allocation table from 0.5 MHz to 7.25 GHz in {len(bb['bands'])} segments, with the services, rule parts, "
              "emitters and site types of each: [`US_BAND_MAP.md`](US_BAND_MAP.md). What each site type should expect, ranked: "
              "[`US_SITE_PROFILES.md`](US_SITE_PROFILES.md).", ""]
    L.append(END)
    return "\n".join(L), {"waveforms": len(recs), "waves": waves, "non_terrestrial": len(nt), "unintentional": len(ue)}


def band_map_md(data: dict) -> str | None:
    bb = data.get("backbone") or {}
    rows = [b for b in as_list(bb.get("bands")) if isinstance(b, dict)]
    if not rows:
        return None
    L = ["# US band map: 0.5 MHz to 7.25 GHz", "",
         "Generated from [`catalog/00_allocation_backbone.yaml`](catalog/00_allocation_backbone.yaml) (FCC Table of Frequency "
         "Allocations, 47 CFR 2.106, and the service rule parts). One row per segment: who is allocated, under which rules, "
         "what actually transmits, and where a sensor would see it.", "",
         "| MHz | US services | Rule parts | What transmits | Activity | Sites |", "|---|---|---|---|---|---|"]
    for b in sorted(rows, key=lambda r: float(r.get("lo_mhz", 0) or 0)):
        us = b.get("us") if isinstance(b.get("us"), dict) else {}
        L.append(f"| {b.get('lo_mhz')}-{b.get('hi_mhz')} | {clip(', '.join(str(s) for s in as_list(us.get('services'))), 90)}"
                 f"{' (federal)' if us.get('federal') is True else ''} | {clip(', '.join(str(s) for s in as_list(us.get('rule_parts'))), 30)} | "
                 f"{clip('; '.join(str(e) for e in as_list(b.get('emitters'))), 330)} | {clip(b.get('typical_activity'), 14)} | "
                 f"{clip(', '.join(SITE_NAMES.get(s, s) for s in as_list(b.get('us_sites'))), 90)} |")
    for title, key in (("Recent changes that alter what is on the air", "recent_changes"), ("Passive or quiet segments", "passive_or_quiet")):
        if bb.get(key):
            L += ["", f"## {title}", ""] + [f"- {esc(flat(x, 6))}" for x in as_list(bb[key])]
    return "\n".join(L) + "\n"


def site_profiles_md(data: dict) -> str | None:
    sp = data.get("sites") or {}
    sites = [s for s in as_list(sp.get("sites")) if isinstance(s, dict)]
    if not sites:
        return None
    L = ["# What a US sensor should expect, by site", "",
         "Generated from [`catalog/08_us_site_profiles.yaml`](catalog/08_us_site_profiles.yaml). For each kind of place, the "
         "emitters a wideband antenna there plausibly receives, most likely first.", ""]
    for s in sites:
        L += [f"## {SITE_NAMES.get(s.get('id'), esc(s.get('id')))} (`{esc(s.get('id'))}`)", "", esc(s.get("description", "")), ""]
        if s.get("propagation_note"):
            L += [f"*{esc(s['propagation_note'])}*", ""]
        L += ["| Emitter | Band (MHz) | How likely | Level | Activity | Notes |", "|---|---|---|---|---|---|"]
        for e in as_list(s.get("emitters")):
            if isinstance(e, dict):
                L.append(f"| {clip(e.get('name'), 80)} | {bands_text(e.get('bands_mhz'), 3)} | {esc(e.get('likelihood'))} | {esc(e.get('rx_level'))} | "
                         f"{clip(e.get('activity'), 60)} | {clip(e.get('notes') or e.get('transmitter'), 100)} |")
        L.append("")
    for title, key in (("Sub-types worth telling apart", "extra_site_types"), ("Special US situations", "special_us_situations")):
        items = [x for x in as_list(sp.get(key)) if isinstance(x, dict)]
        if items:
            L += [f"## {title}", ""]
            for x in items:
                L.append(f"- **{esc(x.get('id'))}**: {esc(flat(x.get('differs_by') or x.get('notes'), 8))}")
            L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    data = load_all()
    block, stats = render(data)
    for p in data["problems"]:
        print("problem:", p)
    print(stats)
    if a.check:
        return 0
    text = PLAN.read_text()
    i, j = text.index(BEGIN), text.index(END) + len(END)
    PLAN.write_text(text[:i] + block + text[j:])
    for name, fn in (("US_BAND_MAP.md", band_map_md), ("US_SITE_PROFILES.md", site_profiles_md)):
        md = fn(data)
        if md:
            (ROOT / "docs" / name).write_text(md)
            print("wrote", name)
    print("updated", PLAN.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
