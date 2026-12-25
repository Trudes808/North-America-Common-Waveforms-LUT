"""Make nacw/core/atsc3/tables.json: the numbers of ATSC A/321 and A/322 that the ATSC 3.0 engine and its test transmitter use.

    python tools/dev/build_atsc3_tables.py --gr <checkout of gr-atsc3> [--patents <folder of text files>] [--check]

First source: gr-atsc3 (https://github.com/drmpeg/gr-atsc3), a transmitter whose README says that its base line was checked
against ATSC's own verification and validation suite. Only numbers are read out of it, never code.
Second source (`--patents`, each file the text of one US patent of a contributor to the standard): every table marked
"patent" below is looked for there as a run of the same numbers, and the build stops when one is missing.
  US 10,554,222 / 11,239,861  "Transmitter and parity permutation method thereof": parity check matrices of the 16200-bit codes
                              of rate 3/15 and 6/15, order of shortening, group-wise parity permutation, puncturing constants
                              (gr-atsc3 has 12766 for L1-Basic mode 7, the three patents 12776, which also gives whole cells; no
                              bootstrap can signal that mode, and nothing here uses it)
  US 10,158,518               "System discovery and signaling": Zadoff-Chu root, pseudo-noise generator and seed of the bootstrap
What has no second source in print here is listed in the file under "single_source"; the stored recordings check it (L1-Basic
and L1-Detail of two stations pass their 32-bit checks through the carrier maps, pilots and interleavers of their modes).
atsc.org refuses automated requests, so the standards themselves were not opened.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "nacw/core/atsc3/tables.json"
NUM = r"-?\d+(?:\.\d+)?"


def braces(text: str, name: str) -> str:
    """The initialiser `{...}` of the array `name`."""
    m = re.search(re.escape(name) + r"((?:\[\w*\])+)\s*=\s*\{", text)
    if m is None:
        raise SystemExit(f"{name} not found")
    i = j = m.end() - 1
    depth = 0
    while True:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
        if depth == 0:
            return re.sub(r"//.*|/\*.*?\*/", "", text[i:j])


def numbers(s: str) -> list:
    return [float(v) if "." in v else int(v) for v in re.findall(NUM, s)]


def rows(s: str) -> list:
    return [numbers(r) for r in re.findall(r"\{([^{}]*)\}", s)]


def points(s: str) -> list:
    return [[[float(a), float(b)] for a, b in re.findall(rf"gr_complex\(({NUM}),\s*({NUM})\)", r)] for r in re.findall(r"\{([^{}]*)\}", s)]


def trim(row: list, groups: int) -> list:
    return row[:groups]


def read(gr: Path) -> dict:
    fm, pil, fi, par = ((gr / "lib" / n).read_text() for n in ("framemapper_cc_impl.cc", "pilotgenerator_cc_impl.cc", "freqinterleaver_cc_impl.cc", "params.h"))
    boot = (gr / "lib/bootstrap_cc_impl.cc").read_text()
    seeds = [int(v, 16) for v in re.findall(r"seed = (0x[0-9a-f]+);", boot)]
    seeds = {"0": seeds[:8], "1": seeds[9:17]}                              # each list ends with the default case
    roots = [int(v) for v in re.findall(r"init_zadoff_chu_sequence\((\d+)\)", boot)]
    cfg = (gr / "include/atsc3/atsc3_config.h").read_text()
    ld = lambda n: [r[1:1 + r[0]] for r in rows(braces(fm, n))]            # noqa: E731  (first entry of a row: its length)
    sh, gp = rows(braces(fm, "shortening_table")), rows(braces(fm, "group_table"))
    q16, q64, q256 = (points(braces(fm, f"mod_table_{n}QAM")) for n in (16, 64, 256))
    bch = re.findall(r"const int polys\d+\[\] = \{([^}]*)\}", fm[fm.index("bch_poly_build_tables(void)"):])
    return {
        "zc_root": {"0": roots[0], "1": roots[1]}, "pn_seed": seeds,
        "min_time_ms": [int(v) for v in re.findall(r"MTTN_(\d+)", cfg)],
        "ldpc_3_15": ld("ldpc_tab_3_15S"), "ldpc_6_15": ld("ldpc_tab_6_15S"),
        "ldpc_3_15_type_a": {"m1": 1080, "q1": 3, "q2": 33},
        # rows: L1-Basic (all modes), then L1-Detail modes 1 .. 7
        "shortening": [trim(r, 9 if i < 3 else 18) for i, r in enumerate(sh)],
        "parity_groups": gp,
        "bch_short": [numbers(b) for b in bch[:12]],
        "carriers": rows(braces(par, "carriers_table")), "preamble_dx": numbers(braces(par, "preamble_dx_table")),
        "preamble_boost_db": numbers(braces(par, "preamble_power_table")), "preamble_cells": rows(braces(par, "preamble_cells_table")),
        "scattered_boost_db": rows(braces(pil, "scattered_power_table")),
        "continual_pilots": {n: numbers(braces(pil, f"continual_pilot_table_{n}")) for n in ("8K", "16K", "32K")},
        "fi_perm": {"8K": [numbers(braces(fi, "bitperm8keven")), numbers(braces(fi, "bitperm8kodd"))],
                    "16K": [numbers(braces(fi, "bitperm16keven")), numbers(braces(fi, "bitperm16kodd"))],
                    "32K": [numbers(braces(fi, "bitperm32k"))] * 2},
        "qam_quadrant": {"l1_mode4": q16[6], "l1_mode5": q64[7], "l1_mode6": q256[7], "l1_mode7": q256[11]},
    }


def second(t: dict, folder: Path) -> dict:
    """Which tables the patents' text holds, as runs of the same numbers (any separator between them)."""
    text = {p.name.split(".")[0]: p.read_text() for p in sorted(folder.glob("*.txt"))}

    def find(vals) -> list:
        pat = re.compile(r"(?<!\d)" + r"[^\d]{1,12}".join(str(v) for v in vals) + r"(?!\d)")
        return [n for n, s in text.items() if pat.search(s)]

    def pieces(vals) -> list:
        """The patents whose text holds the row cut into at most four runs of six numbers or more; the runs may come from
        different patents (single digits are misprinted in one or the other: 25 for 26, 26 for 28, 25 for 35)."""
        def cut(i, left):
            if i == len(vals):
                return []
            for j in range(len(vals), i + 5, -1) if left else ():
                hit = find(vals[i:j])
                rest = cut(j, left - 1) if hit else None
                if rest is not None:
                    return hit[:1] + rest
            return None
        return sorted(set(cut(0, 4) or []))
    out = {}
    for name in ("ldpc_3_15", "ldpc_6_15"):
        hit = [find(r) for r in t[name]]
        out[name] = sorted(set.intersection(*(set(h) for h in hit)))
    for name in ("shortening", "parity_groups"):
        out[name] = [find(r) or pieces(r) for r in t[name]]            # a long row is printed in two or three lines
    out["puncturing"] = {str(k): find([k]) for k in (9360, 11460, 12360, 12292, 12350, 12432, 12776, 3672, 6036, 4653, 3200, 4284, 4900, 8246)}
    out["zc_root"] = [n for n, s in text.items() if re.search(r"root[^.]{0,80}\b137\b|\b137\b[^.]{0,80}root|q\s*=\s*137", s)]
    out["pn_seed"] = [n for n, s in text.items() if re.search(r"(?i)0?x?0?19D\b", s)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gr", type=Path, required=True)
    ap.add_argument("--patents", type=Path)
    ap.add_argument("--check", action="store_true", help="compare with the stored file instead of writing it")
    a = ap.parse_args(argv)
    t = read(a.gr)
    if a.patents:
        s = second(t, a.patents)
        print(json.dumps(s, indent=1))
        missing = [k for k in ("ldpc_3_15", "ldpc_6_15", "zc_root", "pn_seed") if not s[k]]
        missing += [f"{k}[{i}]" for k in ("shortening", "parity_groups") for i, h in enumerate(s[k]) if not h]
        missing += [f"puncturing {k}" for k, h in s["puncturing"].items() if not h]
        if missing:
            print("NOT in the second source:", ", ".join(missing))
    t = {"source": "gr-atsc3 (numbers only) and US patents 10,554,222 / 11,239,861 / 10,158,518; made by tools/dev/build_atsc3_tables.py",
         "single_source": ["min_time_ms", "carriers", "preamble_dx", "preamble_boost_db", "preamble_cells", "scattered_boost_db", "continual_pilots", "fi_perm", "qam_quadrant", "bch_short", "pn_seed of minor versions 1-7 and of major version 1"], **t}
    s = json.dumps(t, separators=(",", ":")).replace('],"', '],\n"') + "\n"
    if a.check:
        ok = OUT.read_text() == s
        print("equal" if ok else "DIFFERENT")
        return 0 if ok else 1
    OUT.write_text(s)
    print(OUT, len(s), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
