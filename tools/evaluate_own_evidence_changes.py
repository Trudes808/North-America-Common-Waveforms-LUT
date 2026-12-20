"""What labelling each track from its own evidence changed (phase 5F): every report row whose label, level or
ladder columns moved from the baselines at the start of the package, by category and per capture, the seven
Bluetooth rows of the wave-2D report, and the always-on captures. Writes tests/data/own_evidence_changes.md.

    python -m tools.evaluate_own_evidence_changes [--base 82e52c2] [--out tests/data/own_evidence_changes.md]
    python -m tools.evaluate_own_evidence_changes --runs <before dir> <after dir>    # two folders of classifier reports
    python -m tools.evaluate_own_evidence_changes --pin <tests/data/real_regions_ladder.csv> <report dir> ...   # re-pin

Categories (a row is in exactly one):
  * kept its label and level (other ladder columns may have moved: decode_attempts, verified_by, in_band, coexist);
  * lost a level: the evidence that gave it was in the band, not in the track's own regions (the waveform that set the
    old level is listed in the new row's `in_band`, or its own events were too few);
  * gained a level because a try was freed: the waveform that set the new level was not tried before (a skipped
    waveform no longer uses one of the four tries);
  * gained a level, the waveform was tried before: a stopgap removed (the BR/EDR 1.6 MHz box and 10 % share rules,
    the Wi-Fi 12 MHz box rule: the old decode_attempts list a waveform that skipped as a candidate), its own evidence
    now read where the band's was refused, or the Bluetooth LE record order;
  * changed label at the same level.
No column of a changes file or pinned file carries a network name or a device address: decode summaries are written
only for the waveforms whose summary holds none (PIN_SUMMARY), the rest are left empty as the baselines always did for
Wi-Fi.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
BASE = "82e52c2"           # phase1b-stage1-batch with its corrected baselines (merged into this branch)
PIN_COLUMNS = ["capture", "track", "estimate", "entry", "variant", "confidence", "verified", "contradictions", "decoded", "level",
               "integrity_bits", "payload", "encryption", "verified_by", "decode_attempts", "decode_summary", "alternatives", "resolved_by",
               "in_band", "coexist"]
# decode summaries pinned (they carry counts and station / cell identities only); every other waveform's summary holds
# network names (Wi-Fi SSIDs), device names (BLE local names) or link / device addresses and is left empty
PIN_SUMMARY = {"lte_downlink", "fm_broadcast", "bluetooth_classic", "ble_beacons_trackers", "atsc_tv"}
LEVELS = {"detected": 0, "candidate": 1, "verified": 2, "confirmed": 3}
TABLES = [("189 synthetic captures of the corrected library, every track (lut_synth_regions)", "lut_synth_regions_ladder.csv"),
          ("Nine N320 stress captures (real_regions)", "real_regions_ladder.csv")]
ALWAYS_ON = ("n320_fm_broadcast", "n320_cell700_downlink", "n320_hdtv_uhf", "n320_adsb_dme")
SEVEN = [("n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0", "6", "BR/EDR on a 643 kHz box"),
         ("n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0", "13", "LE 2M verified on a 119 kHz box"),
         ("n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0", "239", "LE 2M confirmed on a 224 kHz box"),
         ("n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0", "5", "LE advertising -> BR/EDR (2403.06 MHz, 1.07 MHz box)")]
# the sweep rows of the same list (sweep 100 MSps t84, t114; oddrate t0, t83) are not pinned: see the report


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def read_at(rev: str, name: str) -> list[dict]:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:tests/data/{name}"], capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(StringIO(out)))


def md(x) -> str:
    return str(x).replace("|", "\\|")


def lvl(r: dict) -> int:
    return LEVELS.get(r.get("level", ""), 0)


def waveform_of(r: dict) -> str:
    """The waveform that set a row's level: the decoded one, else the one named in verified_by (beacon formats are
    read from bluetooth_le's packets: counted as bluetooth_le)."""
    w = r.get("decoded") or (r.get("verified_by", "").split(":")[0] if r.get("verified_by") else "")
    return "bluetooth_le" if w == "ble_beacons_trackers" else w


def tried(r: dict) -> list[str]:
    out = [x.split(":")[0] for x in (r.get("decode_attempts") or "").split(";") if x]
    return out + (["bluetooth_le"] if "ble_beacons_trackers" in out else [])


def category(o: dict, n: dict) -> tuple[str, str]:
    """(category, reason) of a before / after row pair."""
    if o["estimate"] == n["estimate"] and o["level"] == n["level"]:
        moved = [c for c in ("decode_attempts", "verified_by", "decoded", "integrity_bits", "confidence") if o.get(c, "") != n.get(c, "")]
        return "kept its label and level", (", ".join(moved) + " moved") if moved else ""
    w_old, w_new = waveform_of(o), waveform_of(n)
    band = dict(x.split(":") for x in (n.get("in_band") or "").split(";") if ":" in x)
    if lvl(n) < lvl(o):
        why = (f"{w_old} {o['level']} before; " + (f"in band now: {w_old}:{band[w_old]}" if w_old in band else
                                                   f"{w_old} on its own regions: {dict((x.split(':')[0], x.split(':')[1]) for x in n.get('decode_attempts', '').split(';') if ':' in x).get(w_old, 'not tried')}"))
        return "lost a level: the evidence was in band", why
    if lvl(n) > lvl(o):
        if w_new and w_new not in tried(o):
            return "gained a level: a try was freed", f"{w_new} {n['level']}, not tried before ({o.get('decode_attempts')})"
        return "gained a level, tried before (stopgap removed, record order)", f"{w_new} {n['level']} (before {w_old or '-'} {o['level']})"
    return "changed label at the same level", f"{w_old or '-'} -> {w_new or '-'}"


def compare(title: str, old: list[dict], new: list[dict]) -> list[str]:
    ko, kn = [(r["capture"], r["track"]) for r in old], [(r["capture"], r["track"]) for r in new]
    if ko != kn:
        return [f"## {title}", "", f"**track lists differ** ({len(ko)} base rows, {len(kn)} new rows)", ""]
    per = defaultdict(Counter)
    rows = defaultdict(list)
    for o, n in zip(old, new):
        cat, why = category(o, n)
        per[o["capture"]][cat] += 1
        if cat != "kept its label and level" or why:
            rows[cat].append((o, n, why))
    cats = ["kept its label and level", "lost a level: the evidence was in band", "gained a level: a try was freed",
            "gained a level, tried before (stopgap removed, record order)", "changed label at the same level"]
    L = [f"## {title}", "", f"{len(old)} rows.", "", "| capture | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    quiet = [cap for cap in per if set(per[cap]) <= {cats[0]}] if len(per) > 20 else []
    for cap in sorted(per):
        if cap not in quiet:
            L.append(f"| {cap[:64]} | " + " | ".join(str(per[cap].get(c, 0)) for c in cats) + " |")
    if quiet:
        L.append(f"| ({len(quiet)} other captures: every row kept its label and level) | {sum(per[c][cats[0]] for c in quiet)} | 0 | 0 | 0 | 0 |")
    tot = Counter()
    for c in per.values():
        tot.update(c)
    L.append("| **all** | " + " | ".join(f"**{tot.get(c, 0)}**" for c in cats) + " |")
    L.append("")
    lv = Counter((o["level"], n["level"]) for o, n in zip(old, new) if o["level"] != n["level"])
    if lv:
        L += ["Level moves (before -> after): " + ", ".join(f"{a} -> {b} x{k}" for (a, b), k in sorted(lv.items())), ""]
    for cat in cats[1:]:
        if rows[cat]:
            L += [f"### {cat} ({len(rows[cat])})", "", "| capture | track | before | after | why |", "|---|---|---|---|---|"]
            for o, n, why in rows[cat]:
                L.append(f"| {o['capture'][:56]} | {o['track']} | {md(o['estimate'])} {o['level']} | {md(n['estimate'])} {n['level']} | {md(why[:240])} |")
            L.append("")
    kept_moved = [(o, n, why) for o, n, why in rows["kept its label and level"]]
    if kept_moved:
        L += [f"Rows that kept their label and level but whose ladder columns moved: {len(kept_moved)} "
              f"({', '.join(f'{k} {v}' for k, v in Counter(w for _, _, w in kept_moved).most_common(6))}).", ""]
    return L


def seven(old: list[dict], new: list[dict]) -> list[str]:
    ko = {(r["capture"], r["track"]): r for r in old}
    kn = {(r["capture"], r["track"]): r for r in new}
    L = ["## The pinned Bluetooth rows of the wave-2D report", "", "| capture | track | report | before | after | in band (after) |", "|---|---|---|---|---|---|"]
    for cap, t, what in SEVEN:
        o, n = ko.get((cap, t)), kn.get((cap, t))
        if o is None or n is None:
            continue
        L.append(f"| {cap[:40]} | {t} | {what} | {md(o['estimate'])} {o['level']} ({waveform_of(o) or '-'}) | {md(n['estimate'])} {n['level']} "
                 f"({waveform_of(n) or '-'}) | {md(n.get('in_band', ''))} |")
    return L + [""]


def always_on(old: list[dict], new: list[dict]) -> list[str]:
    L = ["## Always-on captures (FM, 700 MHz downlink, HDTV, ADS-B): rows whose label or level moved", ""]
    moved = [(o, n) for o, n in zip(old, new) if o["capture"].startswith(ALWAYS_ON) and (o["estimate"], o["level"]) != (n["estimate"], n["level"])]
    if not moved:
        return L + ["None.", ""]
    L += ["| capture | track | before | after | why |", "|---|---|---|---|---|"]
    for o, n in moved:
        L.append(f"| {o['capture'][:40]} | {o['track']} | {md(o['estimate'])} {o['level']} | {md(n['estimate'])} {n['level']} | {md(category(o, n)[1][:200])} |")
    return L + [""]


def compare_scores(old: list[dict], new: list[dict]) -> list[str]:
    L = ["## 189 synthetic captures, scored against their truth (lut_synthetic_rows)", "", "| status | before | after |", "|---|---|---|"]
    co, cn = Counter(r["status"] for r in old), Counter(r["status"] for r in new)
    for k in ("exact", "parent", "tie", "signal", "wrong", "none"):
        L.append(f"| {k} | {co.get(k, 0)} | {cn.get(k, 0)} |")
    moved = [(o, n) for o, n in zip(old, new) if (o["status"], o["estimate"], o.get("level")) != (n["status"], n["estimate"], n.get("level"))]
    L += [""] + (["Captures whose score row moved:", ""] + [f"- {o['capture']} (truth {o['entry']}): {o['status']} {md(o['estimate'])} {o.get('level')} -> "
                                                              f"{n['status']} {md(n['estimate'])} {n.get('level')}" for o, n in moved]
                 if moved else ["No capture's score row moved."]) + [""]
    return L


def load_runs(d: Path) -> list[dict]:
    rows = []
    for p in sorted(d.rglob("lut_regions.csv")):
        rows += read(p)
    rows.sort(key=lambda r: (r["capture"], int(r["track"])))
    return rows


def pin(out: Path, reports: list[Path]) -> None:
    rows = []
    for d in reports:
        rows += load_runs(d)
    rows.sort(key=lambda r: (r["capture"], int(r["track"])))
    for r in rows:
        if r.get("decoded") not in PIN_SUMMARY:
            r["decode_summary"] = ""
    sdw = [c for c in rows[0] if c.startswith("sdw_") and c != "sdw_seconds"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PIN_COLUMNS + sdw, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"pinned {len(rows)} rows of {len({r['capture'] for r in rows})} captures -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=str(DATA / "own_evidence_changes.md"))
    ap.add_argument("--runs", nargs=2, default=None, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--pin", nargs="+", default=None, metavar=("FILE", "REPORT"))
    a = ap.parse_args()
    if a.pin:
        pin(Path(a.pin[0]), [Path(x) for x in a.pin[1:]])
        return 0
    if a.runs:
        b, n = Path(a.runs[0]), Path(a.runs[1])
        old = read(b) if b.is_file() else load_runs(b)
        new = load_runs(n)
        keep = {(r["capture"], r["track"]) for r in new}
        old = [r for r in old if (r["capture"], r["track"]) in keep]
        print("\n".join(compare("runs", old, new) + seven(old, new) + always_on(old, new)))
        return 0
    L = ["# Own-evidence changes: phase 5F against the ladder baselines at the branch start", "",
         f"_Generated by `python -m tools.evaluate_own_evidence_changes` from tests/data/*_ladder.* at git `{a.base}` and in the "
         "working tree._", "",
         "What moves on purpose: a track is labelled only from the evidence inside its own detector regions (time x frequency, "
         "padded one row and one bin; a track that fills at least half of the analysed time owns its whole band); what its "
         "verifiers find elsewhere in its band is listed in `in_band` and no longer labels it. A waveform that skips no longer "
         "uses one of the four tries. The Bluetooth LE record tries bluetooth_le first (beacon formats coexist). A settled "
         "track lists its record's coexisting waveforms in `coexist`. The BR/EDR and Wi-Fi box-width / share stopgaps are gone.", ""]
    for title, name in TABLES:
        old, new = read_at(a.base, name), read(DATA / name)
        L += compare(title, old, new)
        if name.startswith("real"):
            L += seven(old, new) + always_on(old, new)
    L += compare_scores(read_at(a.base, "lut_synthetic_rows_ladder.csv"), read(DATA / "lut_synthetic_rows_ladder.csv"))
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
