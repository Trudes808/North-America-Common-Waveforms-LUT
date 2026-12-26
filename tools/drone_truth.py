"""What the library says of the labelled drone recordings of DroneDetect V2, by channel search, no detector (wave 3J).

    python -m tools.drone_truth --root <DroneDetect_V2> --index 1 4 --condition CLEAN --out <scratch>/truth.jsonl [--jobs 4]
    python -m tools.drone_truth --table <scratch>/truth.jsonl

Each file (2 s, raw complex float32, 60 MS/s around 2437.5 MHz) goes through pipeline.emitters._pulsed, the code file mode searches these channels with, as if the detector had drawn one box over the band, and the
Wi-Fi ids are asked on the 20 MHz channels that lie in it. The recordings are opened memory-mapped, read only. A row holds the file's place in the dataset, waveform ids, levels, variants and counts: nothing read
off the air. A file counts for a link when a waveform of that link is verified or confirmed in it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

RATE, CENTRE = 60e6, 2437.5e6
LINK = {"AIR": "OcuSync 3", "MP2": "OcuSync 2", "MP1": "OcuSync 1", "INS": "Lightbridge", "PHA": "Lightbridge", "MIN": "DJI Wi-Fi", "DIS": "Parrot Wi-Fi"}
IDS = ("dji_ocusync_uplink", "dji_ocusync_link", "dji_droneid_ocusync", "dji_lightbridge_uplink", "dji_lightbridge_link", "wifi_ofdm_5mhz")
WIFI = ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_80211b_dsss", "drone_wifi_link")


def link_of(waveform: str, variant: str) -> str | None:
    """The link a verified waveform speaks for; None for one that names no drone. DroneID names OcuSync 2 or later, not which."""
    if waveform == "dji_droneid_ocusync":
        return "OcuSync 2 or later"
    for key, link in (("OcuSync_1", "OcuSync 1"), ("OcuSync_2", "OcuSync 2"), ("OcuSync_3", "OcuSync 3"), ("Lightbridge", "Lightbridge"), ("DJI_5MHz", "DJI Wi-Fi"), ("DJI_WiFi", "DJI Wi-Fi"),
                      ("Parrot", "Parrot Wi-Fi"), ("Skydio", "Skydio Wi-Fi")):
        if key in variant:
            return link
    return None


def one(job: tuple) -> dict:
    path, cond, folder, index, wifi, backend, ids = job
    from nacw.core import registry
    from nacw.core.capture import CaptureIQ
    from nacw.core.types import Emission, Level
    from nacw.pipeline import emitters as em
    from nacw.pipeline.confidence import ladder
    cap = CaptureIQ(Path(path), "cf32_le", RATE, CENTRE, backend=backend)
    region = SimpleNamespace(f_lo=CENTRE - 0.49 * RATE, f_hi=CENTRE + 0.49 * RATE)
    entry = {"id": "drone_link_ofdm", "label": "Drone_control_video_OFDM", "freq_ranges_hz": [[2400e6, 2483.5e6]]}
    found = [(e.waveform, e.level.name.lower(), e.variant, round(e.fc / 1e6, 1), round(e.log10_pfa)) for e in em._pulsed(cap, [SimpleNamespace(regions=[region])], {w: [entry] for w in ids}, None)]
    if wifi:
        for fc in (2422e6, 2427e6, 2432e6, 2437e6, 2442e6, 2447e6, 2452e6):
            e = Emission(source=cap, f_lo=fc - 9e6, f_hi=fc + 9e6, t0=0.0, t1=1.0)
            for w in WIFI:
                ver = registry.verifier(w)
                ver_c, ver.centres = ver.centres, lambda em_, cand=None, f=fc: [f]
                try:
                    v = ver.verify(e)
                    if v.verified:
                        d = registry.demodulator(w).demod(e, v)
                        lv = ladder(0.5, v, d)[0]
                        if lv >= Level.VERIFIED:
                            found.append((w, lv.name.lower(), d.variant, fc / 1e6, round(v.log10_pfa)))
                finally:
                    ver.centres = ver_c
    return {"condition": cond, "folder": folder, "index": index, "found": found}


def table(rows: list[dict]) -> str:
    """Files by condition, aircraft and state: verified, confirmed; then the cross table."""
    out, cross, n = [], defaultdict(Counter), Counter()
    by = defaultdict(list)
    for r in rows:
        by[r["condition"], *r["folder"].split("_")].append(r)
    out.append("| condition | aircraft | state | files | its link verified | confirmed | by |")
    out.append("|---|---|---|---|---|---|---|")
    for (cond, drone, state), rs in sorted(by.items()):
        ok = conf = 0
        ids: Counter = Counter()
        for r in rs:
            links = [(link_of(w, v), lv, w) for w, lv, v, *_ in r["found"]]
            mine = [(lv, w) for k, lv, w in links if k == LINK[drone] or k == "OcuSync 2 or later" and LINK[drone] in ("OcuSync 2", "OcuSync 3")]
            ok += bool(mine)
            conf += any(lv == "confirmed" for lv, _ in mine)
            ids.update({w for _, w in mine})
            n[drone] += 1
            cross[drone].update({k for k, _, _ in links if k})
        out.append(f"| {cond} | {drone} | {state} | {len(rs)} | {ok} | {conf} | " + ", ".join(f"{w} {c}" for w, c in ids.most_common()) + " |")
    links = sorted({k for c in cross.values() for k in c})
    out += ["", "| aircraft (files) | " + " | ".join(links) + " |", "|---|" + "---|" * len(links)]
    out += [f"| {d} ({n[d]}) | " + " | ".join(str(cross[d][k]) for k in links) + " |" for d in sorted(n)]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--condition", nargs="+", default=["CLEAN", "BLUE", "WIFI", "BOTH"])
    ap.add_argument("--folder", nargs="+", default=None)
    ap.add_argument("--index", nargs="+", type=int, default=[1])
    ap.add_argument("--ids", nargs="+", default=list(IDS))
    ap.add_argument("--no-wifi", action="store_true", help="leave the Wi-Fi ids out")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--backend", choices=["numpy", "cupy"], default="numpy", help="cupy: one file after another in this process, on the device engine")
    ap.add_argument("--out")
    ap.add_argument("--table", nargs="+")
    a = ap.parse_args(argv)
    if a.table:
        print(table([json.loads(x) for p in a.table for x in open(p)]))
        return 0
    jobs = []
    for cond in a.condition:
        for d in sorted((Path(a.root) / cond).iterdir()):
            files = sorted(d.glob("*.dat"))
            jobs += [(str(files[i]), cond, d.name, i, not a.no_wifi, a.backend, tuple(a.ids)) for i in a.index if i < len(files) and (not a.folder or d.name in a.folder)]
    if a.backend == "cupy":
        from nacw.core.stage_engine import engine, stage_scope
        with open(a.out, "a") as f, engine("device"), stage_scope():
            for j in jobs:
                f.write(json.dumps(one(j)) + "\n")
                f.flush()
        return 0
    from multiprocessing import get_context
    with open(a.out, "a") as f, get_context("spawn").Pool(a.jobs, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
