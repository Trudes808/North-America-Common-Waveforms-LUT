#!/usr/bin/env python3
"""Build the US waveform map and its companion documents from the sourced research records in docs/catalog/.

    python tools/dev/build_catalog_tables.py                      # write docs/US_WAVEFORM_MAP.md, docs/US_BAND_MAP.md,
                                                                  # docs/US_SITE_PROFILES.md and the generated block of
                                                                  # docs/PLAN.md (section 1, between the markers)
    python tools/dev/build_catalog_tables.py --check              # build everything in memory, write nothing; report
                                                                  # malformed tables, garbage cells, missing waves
    python tools/dev/build_catalog_tables.py --derive-priorities  # rewrite docs/catalog/priorities.yaml: the rule's
                                                                  # wave for every id, then the hand-curated sections

Inputs (all optional; a missing file leaves its section out):
    docs/catalog/00_allocation_backbone.yaml   band by band: services, rule parts, emitters, sites
    docs/catalog/0[1-7]_*.yaml                 one family each: waveform records (lut / verify / demod blocks)
    docs/catalog/08_us_site_profiles.yaml      per site type: ranked emitters; non-terrestrial; unintentional; records
    docs/catalog/priorities.yaml               build wave per id, off-the-air list, duplicates, moves by hand

The records are research output with some variation in shape (a rate may be a number, a list, a dict or a sentence),
so every accessor here tolerates a missing or differently typed field. Nothing is ever rendered as a Python repr: lists
become comma lists, dicts become "key value; key value", and every cell is clipped at a word boundary, except sync-word
constants, which are never clipped (prose around them is dropped first).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CATALOG = DOCS / "catalog"
PLAN = DOCS / "PLAN.md"
MAP_MD = DOCS / "US_WAVEFORM_MAP.md"
BAND_MD = DOCS / "US_BAND_MAP.md"
SITE_MD = DOCS / "US_SITE_PROFILES.md"
PRIORITIES = CATALOG / "priorities.yaml"
BEGIN, END = "<!-- BEGIN:GENERATED_US_MAP -->", "<!-- END:GENERATED_US_MAP -->"

SITES = [("indoor_home", "Hm"), ("indoor_office", "Of"), ("indoor_industrial", "In"), ("indoor_medical", "Md"),
         ("outdoor_urban", "Ur"), ("outdoor_suburban", "Su"), ("outdoor_rural", "Ru"), ("roadside", "Rd"),
         ("airport", "Ap"), ("coastal_port", "Co"), ("at_sea", "Se"), ("rail", "Rl"), ("military_range", "Ml"),
         ("event_venue", "Ev"), ("tower_site", "Tw"), ("sky_view", "Sk")]
SITE_IDS = [s for s, _ in SITES]
SITE_NAMES = {"indoor_home": "home", "indoor_office": "office / retail", "indoor_industrial": "industrial",
              "indoor_medical": "medical", "outdoor_urban": "urban", "outdoor_suburban": "suburban",
              "outdoor_rural": "rural", "roadside": "roadside", "airport": "airport", "coastal_port": "coast / port",
              "at_sea": "at sea", "rail": "rail", "military_range": "military / range", "event_venue": "event venue",
              "tower_site": "tower site", "sky_view": "sky view"}
FAMILY_TITLES = {"01": "Broadcast, time signals, satellite radio, broadcast auxiliary",
                 "02": "Aviation, maritime, radionavigation, radar, GNSS and satellites",
                 "03": "Land mobile, public safety, paging, personal radio, amateur, rail and utility data",
                 "04": "Cellular and licensed broadband",
                 "05": "Wi-Fi, Bluetooth, 802.15.4, DECT, drones, proprietary 2.4 / 5 / 6 GHz",
                 "06": "Sub-GHz unlicensed devices, metering, LPWAN, RFID",
                 "07": "Other",
                 "08": "Between the families: leakage, industrial, military HF / VHF and site-specific emitters"}
FAMILY_SHORT = {"01": "Broadcast", "02": "Aero / marine / radar / GNSS / satellite", "03": "Land mobile, paging, amateur, rail",
                "04": "Cellular and licensed broadband", "05": "Wi-Fi, Bluetooth, 802.15.4, DECT, drones",
                "06": "Sub-GHz ISM, metering, LPWAN, RFID", "07": "Other", "08": "Between the families"}
# the `family` vocabulary of 08_us_site_profiles.yaml -> family file prefix
SITE_FAMILY_KEYS = {"broadcast": "01", "aero_marine_sat": "02", "lmr": "03", "cellular": "04", "wifi_bt": "05",
                    "subghz": "06", "between_families": "08", "allocation": "00"}

# Decoders that exist in this repository today (legacy decoders of the November 2026 experiment), by waveform id.
HAVE_DECODER = {"ssr_adsb_1090": "ADS-B / Mode S 1090", "fm_broadcast": "FM RDS", "bluetooth_le": "BLE advertising",
                "lte_dl": "LTE downlink cell identity", "paging_pocsag": "POCSAG", "paging_flex": "FLEX",
                "itron_ert_900": "Itron ERT", "p25_phase1_c4fm": "P25 phase 1", "dmr": "DMR", "dect_6_0": "DECT",
                "ieee802154_oqpsk_2g4": "802.15.4 O-QPSK", "uat_978_adsb": "UAT 978"}
WAVES = {0: "not built: off the air", 1: "exists today, becomes three-stage", 2: "everywhere, every day",
         3: "outdoor and roadside", 4: "site specific", 5: "from the sky", 6: "named, not decoded"}
PREV_RANK = {"common": 0, "occasional": 1, "rare": 2, "sunset": 3}
RX_RANK = {"strong": 0, "moderate": 1, "weak": 2, "below_noise": 3}
LIKELY_RANK = {"always": 0, "usually": 1, "sometimes": 2, "rarely": 3}


# ============================================================================================== text helpers
_WS = re.compile(r"\s+")


def empty(x) -> bool:
    return x is None or (isinstance(x, (str, list, tuple, dict)) and len(x) == 0) or (isinstance(x, str) and not x.strip())


def as_list(x) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def isnum(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def num(x) -> str:
    """A number as short text: 4800 -> 4800, 2.0 -> 2, 1.023e6 -> 1023000, 0.0576 -> 0.0576."""
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if x != x:
            return "?"
        if x.is_integer() and abs(x) < 1e15:
            return str(int(x))
        return f"{x:.8g}"
    return norm(x)


def to_float(x):
    if isnum(x):
        return float(x)
    if isinstance(x, str) and re.fullmatch(r"\s*[-+]?\d+(\.\d*)?([eE][-+]?\d+)?\s*", x):
        return float(x)
    return None


def eng(x, unit: str = "") -> str:
    """Engineering notation for rates: 4800 -> '4800', 250000 -> '250 k', 1.023e6 -> '1.023 M'."""
    v = to_float(x)
    if v is None:
        return norm(x)
    a = abs(v)
    if a >= 1e9:
        s = f"{v / 1e9:.8g} G"
    elif a >= 1e6:
        s = f"{v / 1e6:.8g} M"
    elif a >= 1e5:
        s = f"{v / 1e3:.8g} k"
    else:
        s = num(v)
        return f"{s} {unit}".strip() if unit else s
    return f"{s}{unit}" if unit else s.strip()


def hz(x) -> str:
    v = to_float(x)
    if v is None:
        return norm(x)
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.8g} GHz"
    if a >= 1e6:
        return f"{v / 1e6:.8g} MHz"
    if a >= 1e3:
        return f"{v / 1e3:.8g} kHz"
    return f"{num(v)} Hz"


def humankey(k) -> str:
    k = str(k)
    return re.sub(r"_(hz|ms|us|s|khz|mhz|bps|db|dbm|w|kw)$", r" (\1)", k).replace("_", " ")


def fmt(x, limit: int | None = None, depth: int = 0) -> str:
    """Render any research value as short plain text (never a Python repr)."""
    if empty(x):
        return ""
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isnum(x):
        return num(x)
    if isinstance(x, str):
        return _WS.sub(" ", x).strip()
    if isinstance(x, dict):
        parts = [f"{humankey(k)} {fmt(v, 4, depth + 1)}".strip() for k, v in x.items() if not empty(v)]
        if limit and len(parts) > limit:
            parts = parts[:limit] + ["…"]
        return "; ".join(parts) if depth == 0 else ", ".join(parts)
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and all(isnum(v) for v in x) and depth > 0:
            return f"{num(x[0])}-{num(x[1])}"
        parts = [fmt(v, 4, depth + 1) for v in x if not empty(v)]
        if limit and len(parts) > limit:
            parts = parts[:limit] + [f"+{len(parts) - limit}"]
        return ", ".join(parts)
    return _WS.sub(" ", str(x)).strip()


def norm(s) -> str:
    if s is None:
        return ""
    if isinstance(s, (bool, int, float)):
        return num(s)
    if isinstance(s, (list, tuple, dict)):
        return fmt(s)
    return _WS.sub(" ", str(s)).strip()


def clip(s, n: int | None) -> str:
    """Clip text at a word boundary, marking the cut with an ellipsis."""
    s = norm(s)
    if n is None or len(s) <= n:
        return s
    cut = s[: max(1, n - 1)]
    m = max(cut.rfind(" "), cut.rfind(";"), cut.rfind(","))
    if m > n * 0.6:
        cut = cut[:m]
    return cut.rstrip(" ,;:(-/") + "…"


def first_sentence(s, n: int) -> str:
    """The first sentence(s) of s that fit in n characters, else s clipped."""
    s = norm(s)
    if len(s) <= n:
        return s
    out = ""
    for sent in re.split(r"(?<=[.;])\s+", s):
        if len(out) + len(sent) + 1 > n:
            break
        out = (out + " " + sent).strip()
    out = out.rstrip(" ;,") if len(out) >= n * 0.4 else clip(s, n)
    return out


_MD_SPECIAL = [("\\", "\\\\"), ("|", "/"), ("`", "'"), ("*", "\\*"), ("~", "\\~"), ("$", "\\$"), ("<", "&lt;"),
               ("[", "\\["), ("]", "\\]")]


def md(s) -> str:
    """Escape text for a Markdown table cell (GitHub flavour): no pipes, no stray emphasis, math, tags or links."""
    s = norm(s)
    for a, b in _MD_SPECIAL:
        s = s.replace(a, b)
    s = re.sub(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])", r"\\_", s)
    return s


def cell(s, n: int | None = None) -> str:
    return md(clip(s, n))


def code(s) -> str:
    s = norm(s).replace("`", "'").replace("|", "/")
    return f"`{s}`" if s else ""


def slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def mhz(v: float) -> str:
    return f"{v:.10g}"


# ============================================================================================== record access
def us_ranges(b) -> tuple[list[tuple[float, float]], list[str]]:
    if isinstance(b, dict):
        b = b.get("us", b.get("usa"))
    out, extra = [], []
    for r in as_list(b):
        if isinstance(r, (list, tuple)) and len(r) >= 2 and isnum(r[0]) and isnum(r[1]):
            out.append((float(min(r[0], r[1])), float(max(r[0], r[1]))))
        elif isnum(r):
            out.append((float(r), float(r)))
        elif isinstance(r, (list, tuple)) and len(r) == 1 and isnum(r[0]):
            out.append((float(r[0]), float(r[0])))
        elif not empty(r):
            extra.append(norm(r))
    return out, extra


def merge_ranges(rs):
    m = []
    for lo, hi in sorted(rs):
        if m and lo <= m[-1][1] + 1e-9:
            m[-1] = (m[-1][0], max(m[-1][1], hi))
        else:
            m.append((lo, hi))
    return m


def bands_text(b, limit: int = 5) -> str:
    rs, extra = us_ranges(b)
    parts = [mhz(lo) if lo == hi else f"{mhz(lo)}-{mhz(hi)}" for lo, hi in merge_ranges(rs)]
    if len(parts) > limit:
        parts = parts[:limit] + [f"+{len(parts) - limit} more"]
    parts += [clip(e, 90) for e in extra]
    return ", ".join(parts)


def first_band_lo(rec: dict) -> float:
    rs, _ = us_ranges(rec.get("bands_mhz"))
    return min((lo for lo, _ in rs), default=1e12)


def sites_of(rec: dict, key: str = "us_sites") -> list[str]:
    s = {x for x in as_list(rec.get(key)) if isinstance(x, str)}
    return [x for x in SITE_IDS if x in s]


def sites_text(sites: list[str]) -> str:
    if len(sites) == len(SITE_IDS):
        return "everywhere"
    if len(sites) >= 12:
        return "everywhere but " + ", ".join(SITE_NAMES[x] for x in SITE_IDS if x not in sites)
    return ", ".join(SITE_NAMES[x] for x in sites)


def prevalence(rec: dict) -> str:
    p = rec.get("prevalence")
    if isinstance(p, dict):
        p = p.get("us")
    return norm(p).lower()


def platforms(rec: dict) -> set[str]:
    return {str(p).lower() for p in as_list(rec.get("platform"))}


def short_name(rec: dict, n: int = 38) -> str:
    name = norm(rec.get("name") or rec.get("id"))
    name = re.split(r"\s\(|:\s", name, maxsplit=1)[0]
    return clip(name, n)


def integrity_items(rec: dict) -> list[str]:
    return [norm(i) for i in as_list((rec.get("demod") or {}).get("integrity")) if not empty(i)]


_REAL_CHECK = re.compile(r"(?i)(crc|bch|reed|\brs ?\(|golay|parity|checksum|check sum|hamming|syndrome|checkword|ldpc|"
                         r"\bfcs\b|\bhec\b|turbo|polar|\bfec\b|viterbi|convolutional|fletcher|\blrc\b|\becc\b|cmac|\bmic\b)")
_NONE_CHECK = re.compile(r"(?i)^\s*(none|no |n/a|unknown|not |analog|analogue)")
_UNKNOWN_CHECK = re.compile(r"(?i)not published|unpublished|\bunknown\b|\(null\)|not public|none public|not found|not documented")


def real_check(item: str) -> bool:
    """An integrity item that names an actual, known check (not 'none', not 'unknown / not published')."""
    return bool(_REAL_CHECK.search(item)) and not _NONE_CHECK.match(item) and not _UNKNOWN_CHECK.search(item)


def has_integrity(rec: dict) -> bool:
    return any(real_check(i) for i in integrity_items(rec))


_NO_SYNC = re.compile(r"(?i)\b(unknown|not (published|public|found|known|documented)|unpublished|proprietary)\b")


def syncs(rec: dict) -> list[dict]:
    return [s for s in as_list((rec.get("verify") or {}).get("sync")) if isinstance(s, dict)]


def has_sync(rec: dict) -> bool:
    for s in syncs(rec):
        if not empty(s.get("value_hex")):
            return True
        txt = norm(s.get("as_symbols")) + " " + norm(s.get("definition"))
        if txt.strip() and not _NO_SYNC.search(txt):
            return True
    return False


def has_sync_hex(rec: dict) -> bool:
    return any(not empty(s.get("value_hex")) for s in syncs(rec))


_ANALOG = re.compile(r"(?i)\b(AM|A3E|A2A|DSB|SSB|J3E|USB|LSB|VSB|FM|F3E|WBFM|NBFM|NFM|analog|analogue|NTSC|CW|A1A|"
                     r"morse|tones?|swept|sweep|chirp|chirps|FMCW|FMICW|pulsed?|pulses)\b")
_RADAR = re.compile(r"(?i)radar|altimeter|profiler|sounder|ionosonde|racon|codar|nexrad|tdwr")
_NAMED_ONLY = re.compile(r"(?i)oven|leakage|jammer|booster|heating|part18|powerline|homeplug|vdsl|g\.?fast|moca|"
                         r"spoofer|rf_eas|eas_rf|article surveillance")


def is_radar(rec: dict) -> bool:
    return bool(_RADAR.search(str(rec.get("id", "")))) or isinstance((rec.get("lut") or {}).get("pulse"), dict)


def has_content(rec: dict) -> bool:
    """Something stage 3 can recover: a sync / integrity structure, analog content to demodulate, or a pulse train."""
    mod = norm((rec.get("lut") or {}).get("modulation"))
    return has_sync(rec) or has_integrity(rec) or bool(_ANALOG.search(mod)) or is_radar(rec)


def rule_wave(rec: dict) -> tuple[int, str]:
    """Build wave by rule (docs/PLAN.md section 5): how often a US sensor meets it x how much is open."""
    wid = rec.get("id", "")
    if wid in HAVE_DECODER:
        return 1, "a decoder exists today"
    if "satellite" in platforms(rec) or platforms(rec) == {"balloon"}:
        return 5, "a satellite system (downlink, or terminal and downlink together), or a balloon-borne sonde"
    if _NAMED_ONLY.search(f"{wid} {rec.get('name', '')}"):
        return 6, "unintentional emitter, leakage, jammer or booster"
    if not has_content(rec):
        return 6, "no sync word, no integrity check, no analog content"
    if is_radar(rec):
        return 4, "radar or sounder: pulse / sweep parameters, site specific"
    prev, rx, sites = prevalence(rec), norm(rec.get("rx_level")).lower(), set(sites_of(rec))
    everyday = sites & {"indoor_home", "indoor_office", "outdoor_urban", "outdoor_suburban"}
    outdoor = sites & {"outdoor_urban", "outdoor_suburban", "outdoor_rural", "roadside"}
    digital = has_sync(rec) or has_integrity(rec)
    if prev == "common" and rx in ("strong", "moderate") and len(sites) >= 10 and len(everyday) >= 3 and digital:
        return 2, "common, digital, at most site types including homes, offices and towns"
    if prev in ("common", "occasional") and rx != "below_noise" and len(outdoor) >= 2 and len(sites) >= 5:
        return 3, "common or occasional outdoors"
    return 4, "rare, below the noise or at few site types"


# ============================================================================================== loading
def load_yaml(p: Path, problems: list):
    try:
        return yaml.safe_load(p.read_text())
    except (OSError, yaml.YAMLError) as ex:
        problems.append(f"{p.name}: does not parse ({str(ex)[:100]})")
        return None


def load_all() -> dict:
    data = {"families": {}, "backbone": None, "sites": None, "priorities": {}, "problems": [], "records": []}
    if not CATALOG.is_dir():
        return data
    for p in sorted(CATALOG.glob("*.yaml")):
        y = load_yaml(p, data["problems"])
        if not isinstance(y, dict):
            continue
        if p.name.startswith("00_"):
            data["backbone"] = y
        elif p.name == "priorities.yaml":
            data["priorities"] = y
        elif re.match(r"0\d_", p.name):
            if p.name.startswith("08_"):
                data["sites"] = y
            data["families"][p.name[:2]] = (p.name, y)
    for fam, (fname, y) in sorted(data["families"].items()):
        for r in as_list(y.get("waveforms")):
            if isinstance(r, dict) and r.get("id"):
                r["_fam"], r["_file"], r["_key"] = fam, fname, f"{fam}/{r['id']}"
                data["records"].append(r)
            else:
                data["problems"].append(f"{fname}: a waveform entry without an id was skipped")
    pr = data["priorities"] or {}
    dups = {k: v for k, v in (pr.get("duplicates") or {}).items() if isinstance(v, dict)}
    keys = {r["_key"]: r for r in data["records"]}
    for k, v in dups.items():
        if k not in keys or v.get("same_as") not in keys:
            data["problems"].append(f"priorities.yaml duplicates: {k} -> {v.get('same_as')} does not resolve")
    for r in data["records"]:
        r["_dropped"] = r["_key"] in dups and dups[r["_key"]].get("same_as") in keys
        r["_also"] = [k for k, v in dups.items() if v.get("same_as") == r["_key"] and k in keys]
    off = pr.get("off_the_air") or {}
    waves = pr.get("waves") or {}
    for r in data["records"]:
        if r["id"] in off:
            r["_wave"], r["_why"] = 0, norm(off[r["id"]])
        elif isinstance(waves.get(r["id"]), int):
            r["_wave"], r["_why"] = waves[r["id"]], "priorities.yaml"
        else:
            r["_wave"], r["_why"] = rule_wave(r)
    return data


def map_records(data: dict) -> list[dict]:
    """Records the map shows in its main tables (no folded duplicates, nothing off the air), numbered."""
    recs = [r for r in data["records"] if not r["_dropped"] and r["_wave"] != 0]
    recs.sort(key=lambda r: (r["_fam"], first_band_lo(r), r["id"]))
    for i, r in enumerate(recs, 1):
        r["_n"] = i
    return recs


def rank_key(r: dict):
    return (PREV_RANK.get(prevalence(r), 4), -len(sites_of(r)), RX_RANK.get(norm(r.get("rx_level")).lower(), 4), r["id"])


# ============================================================================================== cells of one record
def rate_text(L: dict) -> list[str]:
    out = []
    sr = L.get("symbol_rate_hz")
    if not empty(sr):
        if isinstance(sr, dict):
            out.append("sym/s " + "; ".join(f"{humankey(k)} {eng(v)}" for k, v in sr.items() if not empty(v)))
        else:
            out.append(", ".join(eng(v) for v in as_list(sr) if not empty(v)) + " sym/s")
    cr = L.get("chip_rate_hz")
    if empty(cr) and isinstance(L.get("spreading"), dict):
        cr = L["spreading"].get("chip_rate_hz")
    if not empty(cr):
        out.append(", ".join(eng(v) for v in as_list(cr) if not empty(v)) + " chip/s")
    br = L.get("bit_rate_bps")
    if not empty(br):
        vals = [eng(v) for v in as_list(br) if not empty(v)]
        if len(vals) > 6:
            vals = vals[:3] + ["…"] + vals[-1:]
        out.append(", ".join(vals) + " bit/s")
    return out


def khz_list(v) -> str:
    """A kHz value or list as text, in MHz when every value is >= 1000 kHz; free text passes through."""
    vals = [x for x in as_list(v) if not empty(x)]
    nums = [to_float(x) for x in vals]
    if not vals or any(n is None for n in nums):
        return fmt(v, 4)
    if all(n >= 1000 for n in nums):
        return ", ".join(num(n / 1000) for n in nums) + " MHz"
    return ", ".join(num(n) for n in nums) + " kHz"


def lut_cell(rec: dict, budget: int = 300) -> str:
    L = rec.get("lut") or {}
    ch = rec.get("channel") or {}
    parts: list[str] = []
    if not empty(L.get("modulation")):
        parts.append(clip(L["modulation"], 100))
    parts += [clip(x, 90) for x in rate_text(L)]
    mods = []
    if not empty(L.get("deviation_hz")):
        mods.append("dev " + fmt(L["deviation_hz"], 6) + " Hz")
    for key, label in (("mod_index", "h"), ("bt", "BT"), ("rolloff", "rolloff")):
        if not empty(L.get(key)):
            mods.append(f"{label} {fmt(L[key], 4)}")
    if mods:
        parts.append(clip(", ".join(mods), 100))
    o = L.get("ofdm")
    if isinstance(o, dict) and o:
        q = []
        if not empty(o.get("scs_hz")):
            q.append("SCS " + ", ".join(hz(v) for v in as_list(o["scs_hz"]) if not empty(v)))
        fft = o.get("fft_size") if not empty(o.get("fft_size")) else o.get("fft_size_by_bw")
        if not empty(fft):
            q.append("FFT " + clip(fmt(fft, 6), 60))
        if not empty(o.get("cp_us")):
            q.append("CP " + clip(fmt(o["cp_us"], 6), 70) + " us")
        if not empty(o.get("n_used")):
            q.append("used " + clip(fmt(o["n_used"], 4), 40))
        if not empty(o.get("symbol_us")):
            q.append("symbol " + clip(fmt(o["symbol_us"], 4), 40) + " us")
        parts.append("OFDM " + ", ".join(q) if q else "OFDM")
    elif isinstance(o, str) and o.strip():
        parts.append("OFDM " + clip(o, 80))
    sp = L.get("spreading")
    if isinstance(sp, dict) and not empty(sp.get("code")):
        parts.append("code " + clip(sp["code"], 80) + (f", SF {fmt(sp.get('sf'), 4)}" if not empty(sp.get("sf")) else ""))
    pu = L.get("pulse")
    if isinstance(pu, dict) and pu:
        q = []
        for key, label, unit in (("prf_hz", "PRF", "Hz"), ("pri_us", "PRI", "us"), ("width_us", "PW", "us"),
                                 ("width_ns", "PW", "ns"), ("chirp_mhz", "chirp", "MHz"), ("stagger", "stagger", "")):
            if not empty(pu.get(key)):
                q.append(f"{label} {clip(fmt(pu[key], 6), 60)} {unit}".strip())
        if q:
            parts.append(clip(", ".join(q), 160))
    for key, label in (("pulse_width_us", "PW (us)"), ("pulse_widths_us", "PW (us)"), ("pulse_pair_spacing_us", "pair spacing (us)")):
        if not empty(L.get(key)):
            parts.append(f"{label} {clip(fmt(L[key], 6), 80)}")
    for key in ("chirp", "sweep", "tones_hz", "tone_hz", "subcarrier_hz", "afsk", "bootstrap"):
        if not empty(L.get(key)):
            parts.append(f"{humankey(key)} {clip(fmt(L[key], 4), 110)}")
    bw = ch.get("bandwidth_khz") if isinstance(ch, dict) else None
    if not empty(bw):
        parts.append("BW " + clip(khz_list(bw), 60))
    if isinstance(ch, dict) and not empty(ch.get("raster_khz")):
        parts.append("raster " + clip(khz_list(ch["raster_khz"]), 60))
    t = L.get("timing")
    if isinstance(t, dict):
        tt = []
        for k, v in t.items():
            if empty(v) or k in ("notes", "note", "duty"):
                continue
            if k == "hop":
                tt.append("hop " + clip(fmt(v, 3), 70))
            elif re.search(r"_(ms|us|s|tu)$", k) or k in ("tdd_pattern", "tdd"):
                unit = re.search(r"_(ms|us|s|tu)$", k)
                tt.append(f"{k[: unit.start()].replace('_', ' ') if unit else k} {clip(fmt(v, 4), 40)}{(' ' + unit.group(1)) if unit else ''}")
        if not empty(t.get("duty")) and isnum(t.get("duty")):
            tt.append(f"duty {num(t['duty'])}")
        if tt:
            parts.append(clip(", ".join(tt[:5]), 200))
    marks = [m for m in as_list(L.get("spectral_marks")) if not empty(m) and norm(m).lower() not in ("none", "none known")]
    for m in marks[:2]:
        parts.append(clip(m, 90))
    if not empty(L.get("emission_designator")):
        parts.append("emission " + clip(L["emission_designator"], 40))
    out = []
    for p in parts:
        if not p:
            continue
        if sum(len(x) + 2 for x in out) + len(p) > budget and out:
            continue
        out.append(p)
    return md("; ".join(out)) or "-"


_HEXRUN = re.compile(r"(0x)?([0-9A-Fa-f]{33,})")


def group_hex(v: str) -> str:
    """Break a long hex run into groups of 16 digits so it can wrap; the digits are unchanged."""
    def rep(m):
        h = m.group(2)
        return (m.group(1) or "") + " ".join(h[i:i + 16] for i in range(0, len(h), 16))
    return _HEXRUN.sub(rep, v)


def sync_text(s: dict, name_len: int = 48, sym_len: int = 110) -> tuple[str, bool]:
    """One sync entry: 'Name: VALUE (N bits)'. The value is never clipped. Returns (markdown, has_constant)."""
    name = clip(s.get("name") or "sync", name_len)
    val = norm(s.get("value_hex"))
    bits = s.get("bits")
    bits_t = f" ({md(fmt(bits))} bits)" if not empty(bits) else ""
    if val:
        val = group_hex(val)
        is_hex = re.fullmatch(r"(0x)?[0-9A-Fa-f ]+", val) is not None
        return f"{md(name)}: {code(val) if is_hex else '**' + md(val) + '**'}{bits_t}", True
    sym = norm(s.get("as_symbols")) or norm(s.get("definition"))
    if sym:
        c = clip(sym, sym_len)
        return f"{md(name)}{bits_t}: {md(c)}" + (" (full in catalog)" if c != sym else ""), False
    return f"{md(name)}{bits_t}", False


def verify_cell(rec: dict, prose_budget: int = 170) -> str:
    V = rec.get("verify") or {}
    ss = syncs(rec)
    with_val = [s for s in ss if not empty(s.get("value_hex"))]
    without = [s for s in ss if empty(s.get("value_hex"))]
    many = len(ss) > 5
    parts = [sync_text(s, 24 if many else 48)[0] for s in with_val]          # every constant, never clipped
    room = 3 if with_val else 4
    for s in without[:room]:
        parts.append(sync_text(s, 30 if many else 48, 70 if many else 110)[0])
    if len(without) > room:
        parts.append(f"+{len(without) - room} more patterns in the record")
    prose = []
    mf = norm(V.get("matched_filter"))
    if mf and not re.fullmatch(r"(?i)none\.?", mf):
        prose.append("filter: " + clip(re.sub(r"^None\b", "none", mf), 80))
    for k in as_list(V.get("known_structure"))[:2]:
        prose.append(clip(k, 90))
    if not ss and not prose:
        for m in as_list(V.get("measurable"))[:3]:
            prose.append(clip(m, 80))
    for key in ("pdw_signature", "processing_gain", "prn_code_check"):
        if not empty(V.get(key)):
            prose.append(clip(V[key], 110))
    used = 0
    for p in prose:
        if used + len(p) > prose_budget and used:
            break
        parts.append(md(p))
        used += len(p)
    return "; ".join(parts) or "-"


def demod_cell(rec: dict) -> str:
    D = rec.get("demod") or {}
    parts = []
    integ = integrity_items(rec)
    if integ:
        real = [i for i in integ if real_check(i)] + [i for i in integ if not real_check(i)]
        parts.append("**Proof:** " + md("; ".join(clip(i, 78) for i in real[:2]) + (f" (+{len(integ) - 2} more)" if len(integ) > 2 else "")))
    else:
        parts.append("**Proof:** none stated")
    of = [norm(x) for x in as_list(D.get("open_fields")) if not empty(x)]
    if of:
        parts.append("**Open:** " + md(", ".join(clip(x, 40) for x in of[:4]) + (f" (+{len(of) - 4} more)" if len(of) > 4 else "")))
    enc = norm(D.get("encryption"))
    if enc:
        parts.append("**Encryption:** " + md(first_sentence(enc, 165)))
    need = []
    if isnum(D.get("min_snr_db")):
        need.append(f"{num(D['min_snr_db'])} dB")
    if isnum(D.get("min_cn0_dbhz")):
        need.append(f"C/N0 {num(D['min_cn0_dbhz'])} dB-Hz")
    if isnum(D.get("min_capture_ms")):
        need.append(f"{num(D['min_capture_ms'])} ms")
    if need:
        parts.append("needs " + ", ".join(need))
    return "; ".join(parts)


_LIB_IDS: set | None = None


def library_ids() -> set:
    """Entry ids of the present look-up library (lut_library_usa.yaml at the repository root), read once."""
    global _LIB_IDS
    if _LIB_IDS is None:
        try:
            y = yaml.safe_load((ROOT / "lut_library_usa.yaml").read_text()) or {}
            _LIB_IDS = {e["id"] for e in as_list(y.get("entries")) if isinstance(e, dict) and e.get("id")}
        except (OSError, yaml.YAMLError, KeyError):
            _LIB_IDS = set()
    return _LIB_IDS


def has_library_entry(rec: dict) -> bool:
    """`existing_entry` names an entry of lut_library_usa.yaml (and does not say that entry fails to cover it)."""
    ee = norm(rec.get("existing_entry"))
    if not ee or re.search(r"(?i)matches neither|does not match|not covered", ee):
        return False
    lib = library_ids()
    if lib:
        return any(re.search(rf"\b{re.escape(i)}\b", ee) for i in lib)
    return not re.match(r"(?i)^(none|null|no\b)", ee)


def have_cell(rec: dict) -> str:
    s = []
    if has_library_entry(rec):
        s.append("L")
    if rec.get("id") in HAVE_DECODER:
        s.append("D")
    return "+".join(s) or "-"


def name_cell(rec: dict, with_also: bool = True) -> str:
    out = f"**{md(clip(rec.get('name', rec['id']), 72))}** {code(rec['id'])}"
    p = prevalence(rec)
    if p and p != "common":
        out += f" ({md(p)})"
    if with_also and rec.get("_also"):
        out += "; also in " + ", ".join(code(k) for k in rec["_also"])
    return out


def where_cell(rec: dict) -> str:
    out = md(sites_text(sites_of(rec)))
    if not empty(rec.get("rx_level")):
        out += f"; **{md(rec['rx_level'])}**"
    if not empty(rec.get("us_activity")):
        out += "; " + cell(rec["us_activity"], 60)
    return out


# ============================================================================================== documents
def table(header: list[str], rows: list[list[str]], align: list[str] | None = None) -> list[str]:
    align = align or ["---"] * len(header)
    return ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def family_heading(fam: str) -> str:
    return f"{fam}. {FAMILY_TITLES.get(fam, fam)}"


def waveform_map_md(data: dict) -> str:
    recs = map_records(data)
    allr = data["records"]
    off = [r for r in allr if r["_wave"] == 0 and not r["_dropped"]]
    fams = sorted({r["_fam"] for r in recs})
    sp = data.get("sites") or {}
    L = ["# The US waveform map", "",
         "Every waveform a wideband antenna on an SDR can expect to receive at a US site (indoors, outdoors, on the coast "
         "and at sea, near airports, rail, ranges, venues and tower sites, and from the sky), each with what stage 1 looks "
         "up, what stage 2 verifies and what stage 3 decodes. Generated by `tools/dev/build_catalog_tables.py` from the "
         f"sourced research records in [`catalog/`](catalog/) (researched 2026-12-19); do not edit by hand. Companion "
         "documents: [`US_BAND_MAP.md`](US_BAND_MAP.md) (the allocation table, band by band), "
         "[`US_SITE_PROFILES.md`](US_SITE_PROFILES.md) (what each kind of site should expect, ranked), "
         "[`PLAN.md`](PLAN.md) section 1 (the summary).", ""]
    toc = ["How to read it", "Totals", "Site matrix"] + [family_heading(f) for f in fams] + [
        "Off the air", "Cellular band plan", "Everything non-terrestrial", "Non-communication emitters to name", "Out of reach"]
    L += ["**Contents:** " + " · ".join(f"[{t}](#{slug(t)})" for t in toc), ""]
    # ---- how to read
    L += ["## How to read it", "",
          "- **One row per air interface** (receiver chain). A technology whose receivers differ is split (P25 phase 1 "
          "C4FM and phase 2 TDMA; SiriusXM satellite and terrestrial); one whose receiver is shared is one row with variants.",
          "- **#** numbers rows across all families; the site matrix uses the same numbers.",
          "- **US bands** are the US allocations in MHz, contiguous ranges merged; `+N more` means the record lists more.",
          "- **Where a sensor sees it**: the site types at which a US sensor plausibly receives it (`everywhere but …` "
          "lists the exceptions), then the typical level (strong / moderate / weak / below_noise) and how often it is "
          "on the air.",
          "- **Stage 1** is the ELINT-style look-up record: modulation, symbol / chip / bit rate, deviation or index, OFDM "
          "numerology, pulse parameters, bandwidth, raster, timing and spectral marks.",
          "- **Stage 2** is the signature to verify: every sync word, preamble or unique word with a fixed value is shown "
          "in full (hex, as the record gives it; runs longer than 32 hex digits are grouped by 16 so the cell can wrap), "
          "with its length in bits; sequences defined by a formula or a long ±1 list are abbreviated and marked "
          "*(full in catalog)*; then the matched filter and the known structure.",
          "- **Stage 3** is the demodulator: **Proof** is the integrity check that confirms a decode (a waveform with "
          "none can be verified but not confirmed), **Open** the fields in the clear, **Encryption** exactly how "
          "protection shows in the protocol or that it does not, then the SNR and capture length needed.",
          "- **Have**: `L` the record's `existing_entry` names an entry of today's `lut_library_usa.yaml` (often a "
          "band-level entry such as `lmr_uhf_450`, not a waveform-specific one), `D` a decoder exists today, `-` neither.",
          "- **Wave**: build order (PLAN.md section 5): " + "; ".join(f"{k} {v}" for k, v in WAVES.items() if k) + ". "
          "Assigned by rule and reviewed by hand in [`catalog/priorities.yaml`](catalog/priorities.yaml).",
          "- Cells are clipped at a word boundary (…); the full record, with the source of every number and the list of "
          "fields the researchers could not confirm (`unverified`), is in the catalog file named under each family. "
          "Unconfirmed facts, ordered by what rests on them: [`catalog/UNVERIFIED.md`](catalog/UNVERIFIED.md). "
          "Holes and duplicates: [`catalog/COVERAGE.md`](catalog/COVERAGE.md).", ""]
    # ---- totals
    L += ["## Totals", "",
          f"**{len(recs)} waveforms** in the main tables, from {len(allr)} records in {len(data['families'])} family files "
          f"({sum(1 for r in allr if r['_dropped'])} records folded into another as the same waveform, {len(off)} off the air). "
          f"Plus {len(as_list(sp.get('non_terrestrial')))} non-terrestrial signals, "
          f"{len(as_list(sp.get('unintentional_emitters')))} non-communication emitters and "
          f"{sum(len(as_list(y.get('out_of_scope'))) for _, y in data['families'].values())} out-of-reach entries listed below.", "",
          "### By family", ""]
    rows = []
    for f in fams:
        fr = [r for r in recs if r["_fam"] == f]
        pc = Counter(prevalence(r) for r in fr)
        wc = Counter(r["_wave"] for r in fr)
        rows.append([f"[{md(FAMILY_SHORT.get(f, f))}](#{slug(family_heading(f))})", str(len(fr)),
                     str(pc.get("common", 0)), str(pc.get("occasional", 0)), str(pc.get("rare", 0) + pc.get("sunset", 0)),
                     " · ".join(f"{w}: {wc[w]}" for w in sorted(wc)), str(sum(1 for r in fr if "D" in have_cell(r)))])
    tot_p = Counter(prevalence(r) for r in recs)
    tot_w = Counter(r["_wave"] for r in recs)
    rows.append(["**all**", f"**{len(recs)}**", str(tot_p.get("common", 0)), str(tot_p.get("occasional", 0)),
                 str(tot_p.get("rare", 0) + tot_p.get("sunset", 0)), " · ".join(f"{w}: {tot_w[w]}" for w in sorted(tot_w)),
                 str(sum(1 for r in recs if "D" in have_cell(r)))])
    L += table(["Family", "Waveforms", "Common", "Occasional", "Rare / sunset", "By wave", "Decoder today"], rows) + [""]
    L += ["### By site", "", "Waveform records that list the site type, and the entries of the site's ranked profile "
          "in [`US_SITE_PROFILES.md`](US_SITE_PROFILES.md).", ""]
    prof = {s.get("id"): s for s in as_list(sp.get("sites")) if isinstance(s, dict)}
    rows = []
    for s, ab in SITES:
        fr = [r for r in recs if s in sites_of(r)]
        ents = [e for e in as_list((prof.get(s) or {}).get("emitters")) if isinstance(e, dict)]
        rows.append([f"{md(SITE_NAMES[s])} ({ab})", str(len(fr)), str(sum(1 for r in fr if prevalence(r) == "common")),
                     str(len(ents)), str(sum(1 for e in ents if norm(e.get("likelihood")) == "always"))])
    L += table(["Site", "Waveforms listing it", "of them common", "Profile entries", "of them always there"], rows) + [""]
    L += ["### By build wave", ""]
    rows = []
    for w in sorted(set(tot_w) | {0}):
        ws = sorted([r for r in (recs if w else off)], key=rank_key)
        ws = [r for r in ws if r["_wave"] == w]
        rows.append([str(w), md(WAVES.get(w, "?")), str(len(ws)), md(", ".join(short_name(r, 28) for r in ws[:8]) + (" …" if len(ws) > 8 else ""))])
    L += table(["Wave", "Meaning", "Waveforms", "Most common first"], rows) + [""]
    # ---- site matrix
    L += ["## Site matrix", "", "One row per waveform, one column per site type; ● where a US sensor at that kind of site "
          "plausibly receives it. Columns: " + ", ".join(f"**{a}** {SITE_NAMES[s]}" for s, a in SITES) + ".", ""]
    rows = []
    for r in recs:
        s = set(sites_of(r))
        rows.append([str(r["_n"]), cell(short_name(r, 40))] + ["●" if k in s else "" for k in SITE_IDS] + [str(r["_wave"])])
    L += table(["#", "Waveform"] + [a for _, a in SITES] + ["Wave"], rows,
               ["--:", "---"] + [":-:"] * len(SITES) + [":-:"]) + [""]
    # ---- family tables
    for f in fams:
        fname, y = data["families"][f]
        fr = [r for r in recs if r["_fam"] == f]
        L += [f"## {family_heading(f)}", "",
              f"{len(fr)} waveforms. Records with sources and unconfirmed fields: [`catalog/{fname}`](catalog/{fname})."
              + (f" Family scope: {md(clip(y.get('family'), 300))}." if y.get("family") else ""), ""]
        rows = [[str(r["_n"]), name_cell(r), md(bands_text(r.get("bands_mhz"))), where_cell(r), lut_cell(r), verify_cell(r),
                 demod_cell(r), have_cell(r), str(r["_wave"])] for r in fr]
        L += table(["#", "Waveform", "US bands (MHz)", "Where a sensor sees it", "Stage 1: look-up record",
                    "Stage 2: signature to verify", "Stage 3: demodulator", "Have", "Wave"], rows,
                   ["--:", "---", "---", "---", "---", "---", "---", ":-:", ":-:"]) + [""]
    # ---- off the air
    L += ["## Off the air", "", "Records the researchers found shut down in the 50 states by late 2026. Not built (wave 0); "
          "kept so that a stray emission (a territory, a test, a leftover unit) still has a name.", ""]
    rows = [[f"_{md(clip(r.get('name'), 80))}_ {code(r['id'])}", f"_{md(bands_text(r.get('bands_mhz'), 4))}_",
             f"_{cell(r['_why'], 260)}_", f"[`{r['_fam']}`](catalog/{r['_file']})"] for r in sorted(off, key=first_band_lo)]
    L += table(["Waveform", "US bands (MHz)", "Status", "Record"], rows) + [""]
    # ---- band plan
    bp = []
    if "04" in data["families"]:
        bp = [b for b in as_list(data["families"]["04"][1].get("band_plan")) if isinstance(b, dict)]
    L += ["## Cellular band plan", "", f"{len(bp)} US cellular and licensed-broadband band segments, from "
          "[`catalog/04_cellular.yaml`](catalog/04_cellular.yaml) `band_plan`. The air interfaces themselves are in the "
          f"[cellular table](#{slug(family_heading('04'))}).", ""]
    rows = []
    for b in sorted(bp, key=lambda b: (us_ranges({"us": [b.get("dl_mhz")]})[0] or [(1e9, 0)])[0][0]):
        us = b.get("us") if isinstance(b.get("us"), dict) else {}
        rows.append([f"**{cell(b.get('band'), 40)}**", cell(b.get("name"), 40), cell(b.get("duplex"), 12),
                     md(bands_text({"us": [b.get("dl_mhz")]}) if not empty(b.get("dl_mhz")) else "-"),
                     md(bands_text({"us": [b.get("ul_mhz")]}) if not empty(b.get("ul_mhz")) else "-"),
                     cell(fmt(us.get("operators"), 4), 220), cell(fmt(us.get("tech")), 30), cell(fmt(b.get("channel_bw_mhz"), 8), 40),
                     cell(fmt(b.get("nr_scs_khz")), 20), cell(b.get("sync_raster"), 90), cell(b.get("notes"), 200)])
    L += table(["Band", "Name", "Duplex", "DL (MHz)", "UL (MHz)", "US operators", "Tech", "Ch. BW (MHz)", "NR SCS (kHz)",
                "Sync raster", "Notes"], rows) + [""]
    # ---- non-terrestrial
    nt = [x for x in as_list(sp.get("non_terrestrial")) if isinstance(x, dict)]
    L += ["## Everything non-terrestrial", "", f"{len(nt)} signals that arrive from space or a high-altitude platform "
          "below 7.2 GHz, from [`catalog/08_us_site_profiles.yaml`](catalog/08_us_site_profiles.yaml) `non_terrestrial`. "
          "Authoritative constants are in the family records (mostly family 02); these are summaries.", ""]
    rows = [[f"**{cell(x.get('name'), 70)}**", md(bands_text(x.get("bands_mhz"), 4)), cell(x.get("source"), 140),
             f"**{md(x.get('rx_level'))}**" + ("; " + cell(x.get("receivable_with"), 110) if x.get("receivable_with") else ""),
             cell(x.get("waveform_summary"), 170), cell(x.get("open_content"), 130), md(x.get("family"))]
            for x in sorted(nt, key=first_band_lo)]
    L += table(["Signal", "MHz", "Source", "Level; receivable with", "Waveform", "Open content", "Family"], rows) + [""]
    # ---- unintentional
    ue = [x for x in as_list(sp.get("unintentional_emitters")) if isinstance(x, dict)]
    L += ["## Non-communication emitters to name", "", f"{len(ue)} emitters that are not communications but fill wideband "
          "captures; naming them removes most of what would otherwise stay `signal`. From "
          "[`catalog/08_us_site_profiles.yaml`](catalog/08_us_site_profiles.yaml) `unintentional_emitters`.", ""]
    rows = [[f"**{cell(x.get('name'), 70)}**", cell(x.get("signature"), 240), md(bands_text(x.get("bands_mhz"), 4)),
             md(sites_text(sites_of(x, "sites"))), cell("; ".join(norm(t) for t in as_list(x.get("distinguishing_tests"))[:3]), 260)]
            for x in ue]
    L += table(["Emitter", "Signature", "MHz", "Sites", "How to tell"], rows) + [""]
    # ---- out of reach
    seen, rows = set(), []
    for f, (fname, y) in sorted(data["families"].items()):
        for x in as_list(y.get("out_of_scope")):
            if not isinstance(x, dict):
                continue
            k = re.sub(r"\W+", " ", norm(x.get("name")).lower()).strip()
            if k in seen:
                continue
            seen.add(k)
            rows.append([cell(x.get("name"), 120), cell(x.get("reason"), 200), f"`{f}`"])
    L += ["## Out of reach", "", f"{len(rows)} things the researchers looked at and left out: above 7.2 GHz, below 0.5 MHz, "
          "far below the noise, or not on the air in the US. From the `out_of_scope` list of each family file.", ""]
    L += table(["What", "Why", "Family"], rows) + [""]
    return "\n".join(L) + "\n"


def band_map_md(data: dict) -> str | None:
    bb = data.get("backbone") or {}
    rows_in = [b for b in as_list(bb.get("bands")) if isinstance(b, dict)]
    if not rows_in:
        return None
    L = ["# US band map: 0.5 MHz to 7.25 GHz", "",
         "Generated by `tools/dev/build_catalog_tables.py` from "
         "[`catalog/00_allocation_backbone.yaml`](catalog/00_allocation_backbone.yaml) (FCC Table of Frequency Allocations, "
         "47 CFR 2.106, the NTIA federal band reports and the service rule parts, researched 2026-12-19); do not edit by hand. "
         f"{len(rows_in)} segments, one row each: who is allocated, under which rules, what actually transmits there and "
         "where a sensor would see it. The waveforms themselves: [`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md).", "",
         "**Fed.**: `F` federal only, `NF` non-federal only, `S` shared. **Activity**: how busy the segment typically is. "
         "**Sites**: site types where its emitters are plausibly received. Emitters are clipped; the record has the full "
         "text, notes and the facts the researcher could not confirm.", ""]
    rows = []
    for b in sorted(rows_in, key=lambda r: (to_float(r.get("lo_mhz")) or 0, to_float(r.get("hi_mhz")) or 0)):
        us = b.get("us") if isinstance(b.get("us"), dict) else {}
        fed = us.get("federal")
        fed_t = {True: "F", False: "NF"}.get(fed, "S" if norm(fed).lower() == "shared" else norm(fed))
        em = [norm(e) for e in as_list(b.get("emitters")) if not empty(e)]
        em_t = " · ".join(clip(e, 150) for e in em[:4]) + (f" · (+{len(em) - 4})" if len(em) > 4 else "")
        rows.append([f"{num(b.get('lo_mhz'))}-{num(b.get('hi_mhz'))}", cell(", ".join(norm(s) for s in as_list(us.get("services"))), 160),
                     md(fed_t), cell(", ".join(norm(s) for s in as_list(us.get("rule_parts"))), 40), md(em_t),
                     cell(b.get("typical_activity"), 20), md(sites_text(sites_of(b)))])
    L += table(["MHz", "US services", "Fed.", "Rule parts", "What transmits", "Activity", "Sites"], rows) + [""]
    if bb.get("recent_changes"):
        L += ["## Recent changes that alter what is on the air", ""] + [f"- {md(fmt(x))}" for x in as_list(bb["recent_changes"])] + [""]
    pq = as_list(bb.get("passive_or_quiet"))
    if pq:
        rows = []
        for x in pq:
            if isinstance(x, (list, tuple)) and len(x) >= 3:
                rows.append([f"{num(x[0])}-{num(x[1])}", cell(x[2], 200)])
            else:
                rows.append(["", cell(fmt(x), 200)])
        L += ["## Passive or quiet segments", "", "Nothing should transmit here; a detection is interference, a harmonic or "
              "a receiver artefact.", ""] + table(["MHz", "Why quiet"], rows) + [""]
    if bb.get("unverified_global"):
        L += ["## Not verified (whole table)", ""] + [f"- {md(fmt(x))}" for x in as_list(bb["unverified_global"])] + [""]
    src = [s for s in as_list(bb.get("sources")) if isinstance(s, dict)]
    if src:
        L += ["## Sources", ""] + [f"- {md(s.get('what'))}: <{norm(s.get('url'))}>" for s in src] + [""]
    return "\n".join(L) + "\n"


def site_profiles_md(data: dict) -> str | None:
    sp = data.get("sites") or {}
    sites = [s for s in as_list(sp.get("sites")) if isinstance(s, dict)]
    if not sites:
        return None
    L = ["# What a US sensor should expect, by site", "",
         "Generated by `tools/dev/build_catalog_tables.py` from "
         "[`catalog/08_us_site_profiles.yaml`](catalog/08_us_site_profiles.yaml) (researched 2026-12-19); do not edit by "
         "hand. For each kind of place, the emitters a wideband antenna there plausibly receives, most likely first. These "
         "profiles become the site priors of stage 1 (PLAN.md section 3.3): they reweight, they never forbid. The "
         "waveforms behind the names: [`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md).", ""]
    rows = []
    for s in sites:
        ents = [e for e in as_list(s.get("emitters")) if isinstance(e, dict)]
        title = f"{SITE_NAMES.get(s.get('id'), norm(s.get('id')))} ({s.get('id')})"
        rows.append([f"[{md(SITE_NAMES.get(s.get('id'), s.get('id')))}](#{slug(title)})", str(len(ents)),
                     str(sum(1 for e in ents if norm(e.get("likelihood")) == "always")), cell(s.get("description"), 160)])
    L += table(["Site", "Entries", "Always there", "What it is"], rows) + [""]
    for s in sites:
        sid = norm(s.get("id"))
        L += [f"## {SITE_NAMES.get(sid, sid)} ({sid})", "", md(s.get("description", "")), ""]
        if s.get("propagation_note"):
            L += [f"> **Propagation.** {md(s['propagation_note'])}", ""]
        ents = [e for e in as_list(s.get("emitters")) if isinstance(e, dict)]
        ents = sorted(enumerate(ents), key=lambda ie: (LIKELY_RANK.get(norm(ie[1].get("likelihood")), 9), ie[0]))
        rows = [[str(i), f"**{cell(e.get('name'), 110)}**", md(bands_text(e.get("bands_mhz"), 3)), md(e.get("likelihood")),
                 md(e.get("rx_level")), cell(e.get("activity"), 110), cell(e.get("transmitter"), 140), cell(e.get("notes"), 180),
                 md(e.get("family"))] for i, (_, e) in enumerate(ents, 1)]
        L += table(["#", "Emitter", "MHz", "How likely", "Level", "Activity", "Transmitter", "Notes", "Family"], rows) + [""]
    est = [x for x in as_list(sp.get("extra_site_types")) if isinstance(x, dict)]
    if est:
        L += ["## Sub-types worth telling apart", "", "Variants of the sixteen site types whose spectrum differs enough to "
              "deserve their own prior.", ""]
        by_parent = defaultdict(list)
        for x in est:
            by_parent[norm(x.get("parent"))].append(x)
        for parent in [p for p in SITE_IDS if p in by_parent] + [p for p in by_parent if p not in SITE_IDS]:
            L.append(f"**{md(SITE_NAMES.get(parent, parent))}**")
            L.append("")
            for x in by_parent[parent]:
                L.append(f"- {code(x.get('id'))}: " + md("; ".join(norm(d) for d in as_list(x.get("differs_by")))))
            L.append("")
    ss = [x for x in as_list(sp.get("special_us_situations")) if isinstance(x, dict)]
    if ss:
        L += ["## Special US situations", ""]
        for x in ss:
            L += [f"### {md(norm(x.get('id')).replace('_', ' '))}", ""] + [f"- {md(n)}" for n in as_list(x.get("notes"))] + [""]
    fg = [x for x in as_list(sp.get("family_gap_flags")) if isinstance(x, dict)]
    if fg:
        L += ["## Flagged to the families", "", "Emitters the site research found that a family file should cover.", ""]
        L += table(["Family", "Item", "Why"], [[md(x.get("family")), cell(x.get("item"), 120), cell(x.get("why"), 300)] for x in fg]) + [""]
    src = [s for s in as_list(sp.get("sources")) if isinstance(s, dict)]
    if src:
        L += ["## Sources", ""] + [f"- {md(s.get('what'))}: <{norm(s.get('url'))}>" for s in src] + [""]
    return "\n".join(L) + "\n"


def plan_block(data: dict) -> str:
    recs = map_records(data)
    if not recs:
        return "\n".join([BEGIN, "## 1. The US waveform map", "",
                          "_Generated from `docs/catalog/*.yaml` by `tools/dev/build_catalog_tables.py`; no records found._", END])
    sp = data.get("sites") or {}
    off = [r for r in data["records"] if r["_wave"] == 0 and not r["_dropped"]]
    fams = sorted({r["_fam"] for r in recs})
    wc = Counter(r["_wave"] for r in recs)
    L = [BEGIN, "## 1. The US waveform map", "",
         "_Generated by `tools/dev/build_catalog_tables.py` from the sourced research records in [`catalog/`](catalog/) "
         "(2026-12-19). This section is the summary; the full tables are in three generated documents:_", "",
         f"- **[`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md)**: all {len(recs)} waveforms, one row each with the stage-1 look-up "
         "record, the stage-2 signature (sync words in full), the stage-3 proof, open fields and encryption indicator, "
         "plus the site matrix, the cellular band plan, everything non-terrestrial, the non-communication emitters, what "
         "is off the air and what is out of reach.",
         f"- **[`US_BAND_MAP.md`](US_BAND_MAP.md)**: the US allocation table from 0.5 MHz to 7.25 GHz in "
         f"{len(as_list((data.get('backbone') or {}).get('bands')))} segments: services, federal / non-federal, rule parts, what transmits.",
         f"- **[`US_SITE_PROFILES.md`](US_SITE_PROFILES.md)**: what each of the {len(as_list(sp.get('sites')))} site types should "
         f"expect, {sum(len(as_list(s.get('emitters'))) for s in as_list(sp.get('sites')) if isinstance(s, dict))} ranked entries.",
         "- Cross-checks: [`catalog/COVERAGE.md`](catalog/COVERAGE.md) (duplicates, holes, disagreements between files), "
         "[`catalog/CORRECTIONS_TO_LIBRARY.md`](catalog/CORRECTIONS_TO_LIBRARY.md) (what the research says the present "
         "library gets wrong), [`catalog/UNVERIFIED.md`](catalog/UNVERIFIED.md) (what still needs a source).", "",
         f"**Totals.** {len(recs)} waveforms to build or name, {len(off)} off the air, "
         f"{len(as_list(sp.get('non_terrestrial')))} non-terrestrial signals, "
         f"{len(as_list(sp.get('unintentional_emitters')))} non-communication emitters. By build wave (section 5): "
         + ", ".join(f"wave {w} ({WAVES[w]}) **{wc[w]}**" for w in sorted(wc)) + ".", "",
         "### By family", ""]
    rows = []
    for f in fams:
        fr = sorted([r for r in recs if r["_fam"] == f], key=rank_key)
        rows.append([md(FAMILY_SHORT.get(f, f)), str(len(fr)), str(sum(1 for r in fr if prevalence(r) == "common")),
                     md(", ".join(short_name(r, 30) for r in fr[:6])),
                     f"[map](US_WAVEFORM_MAP.md#{slug(family_heading(f))})"])
    L += table(["Family", "Waveforms", "Common", "Most common", "Table"], rows) + [""]
    L += ["### By site", ""]
    prof = {s.get("id"): s for s in as_list(sp.get("sites")) if isinstance(s, dict)}
    rows = []
    for s, _ in SITES:
        ents = [e for e in as_list((prof.get(s) or {}).get("emitters")) if isinstance(e, dict)]
        always = [e for e in ents if norm(e.get("likelihood")) == "always"]
        title = f"{SITE_NAMES[s]} ({s})"
        rows.append([md(SITE_NAMES[s]), cell("; ".join(clip(re.split(r"\s\(", norm(e.get("name")))[0], 40) for e in always[:5])
                                             + (f" (+{len(always) - 5})" if len(always) > 5 else ""), 260),
                     str(len(ents)), str(sum(1 for r in recs if s in sites_of(r))), f"[profile](US_SITE_PROFILES.md#{slug(title)})"])
    L += table(["Site", "Always there", "Expected emitters", "Waveforms listing it", "Profile"], rows) + [""]
    L += ["### By build wave", ""]
    rows = []
    for w in sorted(wc):
        ws = sorted([r for r in recs if r["_wave"] == w], key=rank_key)
        rows.append([str(w), md(WAVES[w]), str(len(ws)), md(", ".join(short_name(r, 26) for r in ws[:10]) + (" …" if len(ws) > 10 else ""))])
    L += table(["Wave", "Meaning", "Waveforms", "Examples, most common first"], rows) + [""]
    first = sorted([r for r in recs if r["_wave"] == 1], key=rank_key) + sorted([r for r in recs if r["_wave"] == 2], key=rank_key)
    shown = first[:42]
    L += [f"### Waves 1 and 2: the first {len(shown)} to build" + (f" (of {len(first)})" if len(first) > len(shown) else ""), "",
          "Signature: the sync words or preambles stage 2 correlates against. Proof: the check that lets stage 3 confirm. "
          "Row numbers point into the map.", ""]
    rows = []
    for r in shown:
        sig = []
        for s in syncs(r)[:6]:
            t, has_const = sync_text(s, 28, 50)
            if has_const or len(sig) < 2:
                sig.append(t)
            if len(sig) >= 3:
                break
        if not sig:
            ks = as_list((r.get("verify") or {}).get("known_structure"))
            sig = [cell(ks[0], 90)] if ks else ["-"]
        integ = [i for i in integrity_items(r) if real_check(i)] or integrity_items(r)
        rows.append([str(r["_n"]), f"**{md(short_name(r, 34))}** {code(r['id'])}", str(r["_wave"]), md(bands_text(r.get("bands_mhz"), 3)),
                     "; ".join(sig), cell(integ[0], 90) if integ else "none stated"])
    L += table(["#", "Waveform", "Wave", "US bands (MHz)", "Signature to verify", "Proof of decode"], rows) + [""]
    L.append(END)
    return "\n".join(L)


# ============================================================================================== priorities
def derive_priorities(data: dict) -> str:
    pr = data.get("priorities") or {}
    off = pr.get("off_the_air") or {}
    dups = pr.get("duplicates") or {}
    moved = pr.get("moved_by_hand") or {}
    ids = {}
    for r in data["records"]:
        ids.setdefault(r["id"], r)
    final, comment = {}, {}
    for wid, r in ids.items():
        rw, why = rule_wave(r)
        if wid in off:
            final[wid], comment[wid] = 0, f"off the air (rule {rw})"
        elif isinstance(moved.get(wid), dict) and isinstance(moved[wid].get("wave"), int):
            final[wid], comment[wid] = moved[wid]["wave"], f"moved by hand from rule {rw}"
        else:
            final[wid], comment[wid] = rw, f"rule: {why}"

    def q(s) -> str:
        return '"' + norm(s).replace("\\", "\\\\").replace('"', '\\"') + '"'

    L = ["# Build wave for every waveform id of docs/catalog/0[1-8]_*.yaml (docs/PLAN.md section 5).",
         "#",
         "# Written by `tools/dev/build_catalog_tables.py --derive-priorities`: the `waves` map is the rule's result",
         "# (function rule_wave in that script) with the three hand-curated sections below applied on top. Edit",
         "# off_the_air, duplicates or moved_by_hand, then re-derive; do not edit `waves` by hand.",
         "#",
         "# Waves: " + "; ".join(f"{k} = {v}" for k, v in list(WAVES.items())[:4]) + ";",
         "#        " + "; ".join(f"{k} = {v}" for k, v in list(WAVES.items())[4:]) + ".",
         "#",
         "# The rule, in order: a decoder exists today -> 1; a satellite among the platforms, or balloon only -> 5;",
         "# unintentional emitter / leakage / jammer / booster -> 6; no sync word, no integrity check and no analog content -> 6;",
         "# radar or sounder -> 4; common, digital, strong or moderate, at >= 10 site types including >= 3 of home,",
         "# office, urban, suburban -> 2; common or occasional, not below the noise, at >= 5 site types including >= 2",
         "# outdoor ones -> 3; everything else -> 4.",
         "",
         "off_the_air:   # wave 0: shut down in the 50 states; the map lists them greyed, nothing is built",
         ]
    for k, v in off.items():
        L.append(f"  {k}: {q(v)}")
    L += ["", "duplicates:    # same waveform described twice ('family/id'); the map shows `same_as` and folds this one into it"]
    for k, v in dups.items():
        if isinstance(v, dict):
            L.append(f"  {k}: {{same_as: {v.get('same_as')}, why: {q(v.get('why'))}}}")
    L += ["", "moved_by_hand: # rule result overridden after review; `rule` is what the rule gave"]
    for k, v in moved.items():
        if isinstance(v, dict):
            rw = rule_wave(ids[k])[0] if k in ids else v.get("rule")
            L.append(f"  {k}: {{rule: {rw}, wave: {v.get('wave')}, why: {q(v.get('why'))}}}")
    L += ["", "waves:"]
    for w in sorted(set(final.values())):
        L.append(f"  # ---- wave {w}: {WAVES[w]}")
        for wid in sorted([k for k, v in final.items() if v == w], key=lambda k: (ids[k]["_fam"], first_band_lo(ids[k]), k)):
            L.append(f"  {wid}: {w}   # {ids[wid]['_fam']}; {comment[wid]}")
    return "\n".join(L) + "\n"


# ============================================================================================== checks
_GARBAGE = re.compile(r"\{'|\['|'\]|'\}|'\s*:\s*None\b|\[None\b|\bNone\]|\bnan\b(?! [a-z])|<built-in|object at 0x")


def check_tables(name: str, text: str) -> list[str]:
    """Every table row must have as many cells as its header; no Python reprs in cells."""
    errs = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|(\s*:?-+:?\s*\|)+\s*$", lines[i + 1]):
            ncol = lines[i].count("|") - 1
            if lines[i + 1].count("|") - 1 != ncol:
                errs.append(f"{name}:{i + 2}: separator has {lines[i + 1].count('|') - 1} cells, header {ncol}")
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                n = len(re.findall(r"(?<!\\)\|", lines[j])) - 1
                if n != ncol:
                    errs.append(f"{name}:{j + 1}: {n} cells, header has {ncol}: {lines[j][:100]}")
                if not lines[j].rstrip().endswith("|"):
                    errs.append(f"{name}:{j + 1}: row does not end with a pipe")
                m = _GARBAGE.search(lines[j])
                if m:
                    errs.append(f"{name}:{j + 1}: looks like a Python repr ({m.group(0)!r}): {lines[j][max(0, m.start() - 40):m.start() + 40]}")
                j += 1
            i = j
        else:
            i += 1
    return errs


def record_report(data: dict) -> list[str]:
    out = []
    recs = data["records"]
    pr = data.get("priorities") or {}
    waves = pr.get("waves") or {}
    ids = {r["id"] for r in recs}
    missing = sorted(ids - set(waves) - set(pr.get("off_the_air") or {}))
    if missing:
        out.append(f"{len(missing)} ids have no wave in priorities.yaml (rule used): {', '.join(missing[:12])}{' …' if len(missing) > 12 else ''}")
    extra = sorted(set(waves) - ids)
    if extra:
        out.append(f"priorities.yaml names ids that no record has: {', '.join(extra)}")
    c = Counter()
    for r in recs:
        if empty((r.get("lut") or {}).get("modulation")):
            c["no modulation"] += 1
        if not syncs(r):
            c["no sync entry"] += 1
        if not has_integrity(r):
            c["no integrity check"] += 1
        if not sites_of(r):
            c["no us_sites"] += 1
        if not us_ranges(r.get("bands_mhz"))[0]:
            c["no numeric US band"] += 1
    out.append("records lacking: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    idc = Counter(r["id"] for r in recs)
    same = [k for k, v in idc.items() if v > 1]
    if same:
        out.append(f"ids used by more than one family file: {', '.join(sorted(same))}")
    return out


# ============================================================================================== main
def build(data: dict) -> dict[str, str]:
    docs = {"US_WAVEFORM_MAP.md": waveform_map_md(data)}
    for name, fn in (("US_BAND_MAP.md", band_map_md), ("US_SITE_PROFILES.md", site_profiles_md)):
        md_ = fn(data)
        if md_:
            docs[name] = md_
    block = plan_block(data)
    text = PLAN.read_text()
    i, j = text.index(BEGIN), text.index(END) + len(END)
    docs["PLAN.md"] = text[:i] + block + text[j:]
    return docs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="build in memory, report problems, write nothing")
    ap.add_argument("--derive-priorities", action="store_true", help="rewrite docs/catalog/priorities.yaml and stop")
    a = ap.parse_args(argv)
    data = load_all()
    for p in data["problems"]:
        print("problem:", p)
    if a.derive_priorities:
        PRIORITIES.write_text(derive_priorities(data))
        print("wrote", PRIORITIES.relative_to(ROOT))
        return 0
    docs = build(data)
    errs = []
    for name, text in docs.items():
        errs += check_tables(name, text)
    recs = map_records(data)
    print(f"{len(data['records'])} records, {len(recs)} in the map; waves", dict(sorted(Counter(r['_wave'] for r in data['records'] if not r['_dropped']).items())))
    for line in record_report(data):
        print(line)
    for e in errs[:60]:
        print("table:", e)
    if len(errs) > 60:
        print(f"table: … {len(errs) - 60} more")
    if a.check:
        print("check:", "FAIL" if errs or data["problems"] else "ok", f"({len(errs)} table problems)")
        return 1 if errs or data["problems"] else 0
    for name, text in docs.items():
        (DOCS / name).write_text(text)
        print("wrote", f"docs/{name}", f"({text.count(chr(10))} lines, {len(text.encode()) // 1024} KiB)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
