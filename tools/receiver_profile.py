"""Make, show and check the profile of a receiver: the lines it shows with nothing on its port (nacw/pipeline/receiver_profile.py).

    python -m tools.live_look capture --radio n320 --centres 135.3e6 189.2e6 ... --rate 200e6 --seconds 0.1 --allow-deaf --name survey
    python -m tools.receiver_profile build ~/NACW-live/<date>_survey [--out <file or folder>] [--allow-antenna]
    python -m tools.receiver_profile show <profile>.json
    python -m tools.receiver_profile check <profile>.json <recording or folder> ... [--csv <file>]

Take recordings with nothing connected (or a 50 ohm load), at many tunings that are not on a round frequency: each stretch of the spectrum
from at least two of them, since what tells a clock from a mixing product is whether it stays when the radio is retuned. A step of a quarter of the
rate does that; 0.1 s a look is enough. `build` takes recordings marked argus:deaf_port (tools/live_look.py does so when no reference
is heard); others only with --allow-antenna, as a steady carrier off the air would be learnt as a line of the receiver. The profile goes to
$NACW_RECEIVER_PROFILES or ~/.config/nacw/receivers as <serial>.json, where file mode finds it by the serial in a recording's metadata.

`check` lists, look by look, the steady lines the profile names and those the library's grids name, and how often each names a line moved by a
random 0.3 to 3 MHz (what it takes wrongly).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.pipeline import artefacts as af
from nacw.pipeline import receiver_profile as rp


def recordings(paths) -> list[Path]:
    """The .sigmf-meta files under the given files and folders that have their samples."""
    out = []
    for p in (Path(p).expanduser() for p in paths):
        out += [p] if p.is_file() else sorted(p.rglob("*.sigmf-meta"))
    return [m for m in out if m.with_suffix(".sigmf-data").is_file()]


def read(meta: Path, backend: str | None) -> tuple[rp.Seen, dict]:
    m = json.loads(meta.read_text())
    iq = CaptureIQ(meta.with_suffix(".sigmf-data"), m["global"]["core:datatype"], float(m["global"]["core:sample_rate"]),
                   float(m["captures"][0]["core:frequency"]), backend=backend)
    return rp.look_lines(iq, m, af.radio_of(m), meta.name[: -len(".sigmf-meta")]), m


def cmd_build(a) -> int:
    looks, serials, radios = [], set(), set()
    for p in recordings(a.recordings):
        s, m = read(p, a.backend)
        if not m["global"].get("argus:deaf_port") and not a.allow_antenna:
            print(f"left out, not marked as a port with nothing on it: {p.name}", file=sys.stderr)
            continue
        looks.append(s)
        serials.add(rp.serial_of(m))
        radios.add(af.radio_of(m))
    if len({round(s.fc / 1e5) for s in looks}) < 2 or len(serials) != 1 or len(radios) != 1:
        print(f"a profile needs recordings of one radio at two tunings or more: {len(looks)} looks, serials {sorted(serials)}, radios {sorted(radios)}", file=sys.stderr)
        return 2
    serial = a.serial or serials.pop()
    if not serial:
        print("the recordings do not name the radio's serial: give --serial", file=sys.stderr)
        return 2
    prof = rp.build(looks, serial, radios.pop())
    prof.built = dt.date.today().isoformat()
    out = Path(a.out).expanduser() if a.out else rp.profile_dir()
    if out is None:
        print(f"${rp.ENV} is empty: give --out", file=sys.stderr)
        return 2
    print(show(prof))
    print("wrote", prof.save(out if out.suffix == ".json" else out / f"{serial}.json"))
    return 0


def show(p: rp.Profile) -> str:
    n = {k: sum(x.get(k, 0) for x in p.looks) for k in ("lines", "leakage", "fixed", "product", "offset", "sideband", "spread", "unexplained")}
    L = [f"{p.radio} {p.serial}, {len(p.looks)} looks, {p.built}: {n['lines']} steady lines: " + ", ".join(f"{v} {k}" for k, v in n.items() if k != "lines"),
         f"leakage: {p.leakage}",
         f"{len(p.lines)} fixed lines; the strongest: " + ", ".join(f"{x['f_hz'] / 1e6:.4f} ({x['db']:.0f} dB)" for x in sorted(p.lines, key=lambda x: -x["db"])[:12]),
         "clocks: " + (", ".join(f"{c['spacing_hz'] / 1e6:.5f} MHz ({c['lines']} lines)" for c in p.clocks) or "none"),
         "products k: " + (", ".join(f"{x['k']} ({x['seen']}x, {x['db']:.0f} dB)" for x in p.products) or "none"),
         "offsets: " + (", ".join(f"{x['d_hz'] / 1e6:+.4f} MHz ({x['seen']} of {x['covered']}, {x['db']:.0f} dB)" for x in p.offsets) or "none"),
         "spread clocks: " + (", ".join(f"{x['lo_hz'] / 1e6:.2f}-{x['hi_hz'] / 1e6:.2f} MHz" for x in p.spread) or "none")]
    return "\n".join(L)


def check(s: rp.Seen, prof: rp.Profile, grids: af.Grids, rng, draws: int = 20) -> dict:
    """What names the steady unmodulated lines of one look (the leakage left out), and lines moved at random."""
    def by_profile(f):
        return bool(prof.name(f, s.df) or prof.moving(f, s.df, s.lo, s.clock))

    def by_grids(f):
        return bool(grids.name(f, s.df) or grids.folded(f, s.df, s.fc, s.rate))
    f = [x.f for x in s.lines if x.narrow and abs(x.f - s.fc) > rp.LEAKAGE_HZ]
    a, b = [by_profile(x) for x in f], [by_grids(x) for x in f]
    moved = [x + d * sg for x in f for d, sg in zip(rng.uniform(0.3e6, 3e6, draws), rng.choice([-1, 1], draws))]
    return {"look": s.name, "lines": len(f), "profile": sum(a), "grids": sum(b), "both": sum(x and y for x, y in zip(a, b)),
            "random": len(moved), "random_profile": sum(map(by_profile, moved)), "random_grids": sum(map(by_grids, moved))}


def cmd_check(a) -> int:
    prof, lib, rng, rows = rp.Profile.load(a.profile), load_library(), np.random.default_rng(1), []
    for p in recordings(a.recordings):
        s, m = read(p, a.backend)
        if rp.serial_of(m) not in ("", prof.serial) or af.radio_of(m) != prof.radio:
            continue
        rows.append(check(s, prof, af.Grids(lib, af.radio_of(m)), rng))
        r = rows[-1]
        print(f"{r['look'][:70]:70s} {r['lines']:4d} lines: profile {r['profile']:4d}, grids {r['grids']:4d}, both {r['both']:4d}", flush=True)
    if rows:
        t = {k: sum(r[k] for r in rows) for k in rows[0] if k != "look"}
        print(f"{len(rows)} looks, {t['lines']} lines: profile {t['profile']}, grids {t['grids']}, both {t['both']}; a random line is named by the profile "
              f"{t['random_profile'] / max(t['random'], 1):.2%}, by the grids {t['random_grids'] / max(t['random'], 1):.2%}")
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("numpy", "cupy"), default=None, help="where the averaged spectra are made (default: numpy)")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("recordings", nargs="+")
    b.add_argument("--out", default=None)
    b.add_argument("--serial", default=None)
    b.add_argument("--allow-antenna", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("profile")
    c = sub.add_parser("check")
    c.add_argument("profile")
    c.add_argument("recordings", nargs="+")
    c.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    if a.command == "show":
        print(show(rp.Profile.load(a.profile)))
        return 0
    return cmd_build(a) if a.command == "build" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
