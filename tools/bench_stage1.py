#!/usr/bin/env python3
"""Stage-1 measurement speed per capture: legacy `measure_track` (one track at a time) against the batched
`measure_tracks` on NumPy and on CuPy, with a breakdown by measurement and tracks per second.

    python tools/bench_stage1.py <OTA>/<capture> [<OTA>/<capture> ...] --masks M12S [--modes legacy numpy cupy]
           [--out bench.md] [--json bench.json] [--repeat 2]

Only the measurement is timed (the tracks are built from the detector masks first; the matcher and the decoders
do not run). Parts:

    extraction   band extraction (legacy: CaptureIQ.extract; batch: Channelizer.extract_many, chunk FFTs included)
    psd          the wide-band Welch PSD and noise floor
    bursts       burst detection at four scales, own-region gates, timing statistics, gap depth, on-CV, periods
    ofdm         cyclic-prefix autocorrelation
    rate_lines   |y|^2, y^2, y^4 line spectra
    modulation   envelope moments, modulation PSD and spectral shape, per-burst envelope statistics, discriminator
                 features (deviation, levels, chirp, transition line), classify
    tones        FM-demodulated and AM-envelope lines, HD sidebands
    other        the rest (legacy: the measure_track body; batch: host assembly of the dicts, grouping)

The legacy breakdown times the legacy module functions (outermost call only, so a Welch inside rate_lines counts
as rate_lines). On CuPy the device is synchronised before every reading, and a first untimed run warms up the
kernels and the FFT plans (`--repeat` runs are timed after it; the best is reported). Every batch run counts the
batches that fell back to the legacy measure_track (measure_batch.FALLBACKS); the tool prints them and exits with
status 1 when there is any. Writes into the report files only, never into a dataset.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacw.core.backend import free_pools, gpu_available  # noqa: E402
from nacw.core.capture import CaptureIQ  # noqa: E402
from nacw.core.sigmf_io import regions_from_masks, regions_from_sigmf  # noqa: E402
from nacw.core.tracks import build_tracks  # noqa: E402
from nacw.stage1_lut import measure as legacy  # noqa: E402
from nacw.stage1_lut import measure_batch as mb  # noqa: E402

PARTS = ("extraction", "psd", "bursts", "ofdm", "rate_lines", "modulation", "tones", "other")
LEGACY_PARTS = {"_welch": "psd", "detect_bursts": "bursts", "timing_stats": "bursts", "_gap_depth": "bursts", "_on_cv": "bursts",
                "_bursts_in": "bursts", "_region_intervals": "bursts", "_interval_mask": "bursts", "envelope_periods": "bursts",
                "ofdm_cp": "ofdm", "rate_lines": "rate_lines", "modulation_features": "modulation", "envelope_stats": "modulation",
                "finst_features": "modulation", "classify": "modulation", "fm_demod_lines": "tones", "am_env_lines": "tones",
                "hd_sidebands": "tones"}


@contextlib.contextmanager
def legacy_probes(sink: dict):
    """Time the legacy measurement functions (outermost call only) into `sink`."""
    depth = [0]
    saved = {}

    def wrap(fn, part):
        def timed(*a, **kw):
            if depth[0]:
                return fn(*a, **kw)
            depth[0] += 1
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                sink[part] = sink.get(part, 0.0) + time.perf_counter() - t
                depth[0] -= 1
        return timed

    for name, part in LEGACY_PARTS.items():
        saved[name] = getattr(legacy, name)
        setattr(legacy, name, wrap(saved[name], part))
    saved_extract = CaptureIQ.extract
    CaptureIQ.extract = wrap(saved_extract, "extraction")
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(legacy, name, fn)
        CaptureIQ.extract = saved_extract


def load(path: Path, masks: str | None):
    if masks:
        caps = regions_from_masks(path, masks)
    else:
        caps = regions_from_sigmf(path, None)
    out = []
    for stem, cap in caps.items():
        if cap.get("data_path"):
            out.append((stem, cap, build_tracks(cap["regions"], cap["n_frames"])))
    return out


def run_mode(mode: str, cap: dict, tracks: list, repeat: int) -> dict:
    parts: dict = {}
    fallbacks = (0, [])
    if mode == "legacy":
        ciq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"])
        t = time.perf_counter()
        with legacy_probes(parts):
            for tr in tracks:
                try:
                    legacy.measure_track(tr, ciq)
                except Exception:  # noqa: BLE001
                    pass
        total = time.perf_counter() - t
    else:
        import numpy as np
        if mode == "cupy":
            import cupy as xp
        else:
            xp = np
        best = None
        for k in range(repeat + (1 if mode == "cupy" else 0)):
            ciq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"], backend=mode)
            p: dict = {}
            if mode == "cupy":
                xp.cuda.Device().synchronize()
            mb.reset_fallbacks()
            t = time.perf_counter()
            mb.measure_tracks(tracks, ciq, xp=xp, timings=p)
            if mode == "cupy":
                xp.cuda.Device().synchronize()
            tot = time.perf_counter() - t
            ciq.free()
            del ciq
            free_pools()
            fb = (mb.fallback_count(), list(mb.FALLBACKS["events"]))
            if fb[0] > fallbacks[0]:
                fallbacks = fb                                  # the worst run (warm-up included) is reported
            if mode == "cupy" and k == 0:
                continue                                        # warm-up
            if best is None or tot < best[0]:
                best = (tot, p)
        total, parts = best
    parts = {k: round(v, 3) for k, v in parts.items()}
    parts["other"] = round(max(total - sum(v for k, v in parts.items() if k != "other"), 0.0), 3)
    return {"total_s": round(total, 3), "tracks": len(tracks), "tracks_per_s": round(len(tracks) / max(total, 1e-9), 2), "parts": parts,
            "fallbacks": fallbacks[0], "fallback_events": fallbacks[1]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="capture folders (with --masks) or .sigmf-meta files")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--modes", nargs="*", default=["legacy", "numpy", "cupy"], choices=["legacy", "numpy", "cupy"])
    ap.add_argument("--repeat", type=int, default=1, help="timed batch runs per mode (best kept; CuPy adds one warm-up)")
    ap.add_argument("--max-tracks", type=int, default=0)
    ap.add_argument("--out", default=None, help="Markdown table")
    ap.add_argument("--json", default=None, help="raw results")
    a = ap.parse_args(argv)
    modes = [m for m in a.modes if m != "cupy" or gpu_available()]
    results = {}
    for inp in a.inputs:
        for stem, cap, tracks in load(Path(inp).expanduser(), a.masks):
            tracks = tracks[: a.max_tracks or None]
            results[stem] = {}
            for m in modes:
                r = run_mode(m, cap, tracks, a.repeat)
                results[stem][m] = r
                print(f"{stem}: {m:6s} {r['total_s']:8.2f} s  {r['tracks']} tracks  {r['tracks_per_s']:8.1f} tracks/s  "
                      f"fallbacks {r['fallbacks']}  {r['parts']}", flush=True)
    L = ["| capture | tracks | " + " | ".join(f"{m} s" for m in modes) + " | " + " | ".join(f"{m} tracks/s" for m in modes)
         + (" | legacy / cupy" if "legacy" in modes and "cupy" in modes else "") + " |",
         "|---|---:|" + "---:|" * (2 * len(modes)) + ("---:|" if "legacy" in modes and "cupy" in modes else "")]
    tot = {m: 0.0 for m in modes}
    ntr = 0
    for stem, r in results.items():
        ntr += r[modes[0]]["tracks"]
        for m in modes:
            tot[m] += r[m]["total_s"]
        row = f"| {stem} | {r[modes[0]]['tracks']} | " + " | ".join(f"{r[m]['total_s']:.2f}" for m in modes) + " | " + \
              " | ".join(f"{r[m]['tracks_per_s']:.1f}" for m in modes)
        if "legacy" in modes and "cupy" in modes:
            row += f" | {r['legacy']['total_s'] / max(r['cupy']['total_s'], 1e-9):.1f}x"
        L.append(row + " |")
    row = f"| **all** | {ntr} | " + " | ".join(f"{tot[m]:.2f}" for m in modes) + " | " + " | ".join(f"{ntr / max(tot[m], 1e-9):.1f}" for m in modes)
    if "legacy" in modes and "cupy" in modes:
        row += f" | {tot['legacy'] / max(tot['cupy'], 1e-9):.1f}x"
    L.append(row + " |")
    L += ["", "Seconds per part, summed over the captures:", "", "| part | " + " | ".join(modes) + " |", "|---|" + "---:|" * len(modes)]
    for p in PARTS:
        L.append(f"| {p} | " + " | ".join(f"{sum(r[m]['parts'].get(p, 0.0) for r in results.values()):.2f}" for m in modes) + " |")
    fb = {(stem, m): r[m] for stem, r in results.items() for m in modes if m != "legacy" and r[m]["fallbacks"]}
    L += ["", f"Batches that fell back to measure_track: {sum(v['fallbacks'] for v in fb.values())}"]
    for (stem, m), r in fb.items():
        for e in r["fallback_events"]:
            L.append(f"- {stem} {m}: batch of {e['tracks']} tracks, {e['error']}")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
    return 1 if fb else 0                       # a batch timing that includes legacy fallbacks is not a batch timing


if __name__ == "__main__":
    sys.exit(main())
