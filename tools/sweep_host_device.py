#!/usr/bin/env python
"""Host path against device path on synthetic emissions: how often, and by how much, log10 Pfa and the results differ.

Every case of a waveform's test transmitter goes through verify() (and demod() when verified) on the NumPy path and on
the device path. The device path starts from the host's case on the device, as tools/audit_gpu_stages.py does. One
JSON line per case, then a summary per waveform and SNR: cases, host / device verified and demod-ok counts, |dlog10 Pfa|
> 0.1, the largest one, and structural differences (verified, PCI-like identities, events, passes, integrity bits).

    python tools/sweep_host_device.py --waveforms nbiot --snrs -8 -6 -4 -2 0 2 4 6 8 10 --seeds 40 --out s.jsonl
    python tools/sweep_host_device.py --relative --snrs -3 0 6 --seeds 4 --out all.jsonl        # every waveform, SNR
                                                                # relative to its transmitter's verify_min_snr_db

Measures only; writes nothing but --out. Seeds: 9000 + 101 seed + round(10 snr).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacw.core import registry, stage_engine  # noqa: E402
from nacw.core.backend import free_pools  # noqa: E402
from tools.audit_gpu_stages import clear_result_caches, emission_factory  # noqa: E402

TOL = 0.1


def one(wid: str, case, device: bool) -> dict:
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    clear_result_caches()
    with stage_engine.engine("device" if device else "host"), stage_engine.stage_scope():
        em = emission_factory(case, device)()
        v = ver.verify(em)
        d = dem.demod(em, v) if v.verified else None
    m = v.measurements or {}
    out = {"verified": bool(v.verified), "lp": None if v.log10_pfa is None else float(v.log10_pfa), "pci": m.get("pci"),
           "n_events": len(v.events or []), "window_s": (v.handoff or {}).get("window_s"),
           "error": v.evidence if str(v.evidence).startswith("error") else None,
           "ok": None if d is None else bool(d.ok), "n_ok": None if d is None else int(d.n_ok),
           "n_tried": None if d is None else int(d.n_tried),
           "bits": None if d is None else round(float(d.integrity_bits), 1)}
    if wid == "nbiot":
        out.update(f_r=m.get("symbol_phase_rate_hz"), coh=m.get("npss_coherent"), frames=m.get("frames"))
        out["check"] = bool(d is not None and registry.synth(wid).check(case.truth, d))
    return out


STRUCT = ("verified", "pci", "n_events", "window_s", "error", "ok", "n_ok", "n_tried", "bits")


def differ(h: dict, g: dict) -> tuple[float, list]:
    a, b = h["lp"], g["lp"]
    dlp = 0.0 if a is None and b is None else float("inf") if (a is None) != (b is None) else 0.0 if a == b else abs(a - b)
    keys = [k for k in STRUCT if (not np.allclose(h[k], g[k], rtol=0, atol=1e-9) if k == "window_s" and h[k] and g[k]
                                  else h[k] != g[k])]
    return dlp, keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveforms", nargs="*")
    ap.add_argument("--snrs", nargs="+", type=float, default=[-3.0, 0.0, 6.0])
    ap.add_argument("--relative", action="store_true", help="--snrs are relative to the waveform's verify_min_snr_db")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    with open(a.out, "w") as fh:
        for wid in a.waveforms or registry.available("verify"):
            t0 = time.time()
            try:
                sy = registry.synth(wid)
                for s in a.snrs:
                    snr = s + (float(sy.verify_min_snr_db) if a.relative else 0.0)
                    for k in range(a.seeds):
                        case = sy.case(np.random.default_rng(9000 + 101 * k + int(round(10 * snr))), snr)
                        h, g = one(wid, case, False), one(wid, case, True)
                        dlp, keys = differ(h, g)
                        rows.append({"waveform": wid, "snr": snr, "seed": k, "dlp": dlp, "struct": keys, "host": h, "device": g})
                        fh.write(json.dumps(rows[-1], default=float) + "\n")
                        fh.flush()
                        free_pools()
            except Exception as ex:  # noqa: BLE001  report and go on with the next waveform
                print(f"{wid}: stopped, {type(ex).__name__}: {str(ex)[:160]}", flush=True)
            print(f"-- {wid}: {time.time() - t0:.0f} s", flush=True)
    print(f"{'waveform':24s} {'SNR':>6s} {'n':>4s} {'ver h/d':>9s} {'ok h/d':>9s} {'>0.1':>5s} {'max dlp':>9s} structural")
    for wid in dict.fromkeys(r["waveform"] for r in rows):
        mine = [r for r in rows if r["waveform"] == wid]
        for snr in [*dict.fromkeys(r["snr"] for r in mine), None]:
            q = [r for r in mine if snr is None or r["snr"] == snr]
            n = {(e, f): sum(bool(r[e][f]) for r in q) for e in ("host", "device") for f in ("verified", "ok")}
            st = [(r["snr"], r["seed"], r["struct"]) for r in q if r["struct"]]
            ver, ok = (f"{n['host', f]}/{n['device', f]}" for f in ("verified", "ok"))
            print(f"{wid:24s} {'all' if snr is None else f'{snr:+.1f}':>6s} {len(q):4d} {ver:>9s} {ok:>9s} "
                  f"{sum(r['dlp'] > TOL for r in q):5d} {max(r['dlp'] for r in q):9.2g} {len(st)} {st[:4] if snr is None else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
