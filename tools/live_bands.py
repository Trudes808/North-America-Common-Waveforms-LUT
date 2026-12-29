"""Made-up streams for the live loop, one per waveform: its test transmitter among the usual signals of its band, through the ARGUS plug-in's loop (docs/dev/reports/2026-12-28_live_loop_many_ids.md).

    python -m tools.live_bands absent [--ids a b ...]     the usual signals alone, with the whole library and without every id that came after the ones boxes wait for: equal?
    python -m tools.live_bands present [--ids a b ...]    with the waveform on the air: is it found, at what level, how soon; what do its stages say of the same signal alone?
    python -m tools.live_bands late [--ids a b ...]       the same stream worked on time and worked late: equal?

Prints waveforms, places, levels and counts. The clock counts calls (audit_live_labels.CountingClock), so nothing depends on the machine."""
from __future__ import annotations

import argparse
import copy
import math
import sys
import zlib

import numpy as np

RATES = (8e6, 12.5e6, 20e6, 25e6, 30.72e6, 50e6)
NOT_ALONE = {"ble_beacons_trackers", "wifi_awdl_apple", "wifi_direct_nan", "wifi_ht_80211n"}      # coexisting ids boxes never waited for, older than the list


def later_ids(library: dict) -> list[str]:
    """Every id of the records that came after the ones boxes wait for were listed: coexisting ones and those the band's own search looks for included."""
    from nacw.pipeline.beside import WAITED
    return sorted({w for e in library["entries"] for k in ("waveforms", "coexist") for w in e.get(k) or []} - set(WAITED) - NOT_ALONE)


def without(library: dict, drop) -> dict:
    lib = copy.deepcopy(library)
    for e in lib["entries"]:
        for k in ("waveforms", "coexist", "coexist_rare"):
            if e.get(k):
                e[k] = [w for w in e[k] if w not in drop]
    return lib


def noise(rng, n: int, power: float) -> np.ndarray:
    return (rng.standard_normal(2 * n, dtype=np.float32) * np.float32(math.sqrt(0.5 * power))).view(np.complex64)


def ranges_of(library: dict, w: str) -> list[tuple]:
    return [tuple(r) for e in library["entries"] if w in (e.get("waveforms") or []) + (e.get("coexist") or []) for r in e.get("freq_ranges_hz", [])]


def transmitter(library: dict, w: str, rng, dur: float) -> tuple:
    """(samples at its own rate, that rate, width, [(start, length)] of its bursts or None, centre) of the waveform's test transmitter as its record's `synth_more` sets it: one case, again
    and again for `dur` seconds. A case its own stages do not verify (some draws of a transmitter that has many are not meant to) is drawn again."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    from nacw.pipeline.cascade import run_stages
    sy = copy.copy(registry.synth(w))
    syn = next((s for e in library["entries"] for s in e.get("synth_more") or [] if s.get("waveform") == w), {})
    if syn.get("mode"):
        sy.mode = syn["mode"]
    for _ in range(6):
        if hasattr(sy, "draw_mode") and not syn.get("mode"):
            sy.draw_mode(rng)
        x = np.asarray(sy.frames(rng)[0], dtype=np.complex64)
        v, _d = run_stages(w, Emission(source=SnippetSource(x + noise(rng, len(x), 1e-3), sy.fs, sy.fc_hz), f_lo=sy.fc_hz - 0.5 * sy.bw_hz, f_hi=sy.fc_hz + 0.5 * sy.bw_hz, snr_db=25.0))
        if v is not None and v.verified:
            break
    fs, bw, f = float(sy.fs), float(syn.get("bw_hz", sy.bw_hz)), float(syn.get("f_center_hz") or sy.fc_hz)
    on = np.flatnonzero(np.diff(np.concatenate([[0], (np.abs(x) > 0).astype(np.int8), [0]])))
    bursts: list = []
    for a, b in zip(on[::2], on[1::2]):
        if bursts and a - bursts[-1][1] < 0.1e-3 * fs:
            bursts[-1][1] = b
        else:
            bursts.append([a, b])
    spans = None if sum(b - a for a, b in bursts) > 0.95 * len(x) else [(a / fs, (b - a) / fs) for a, b in bursts]
    n, one = int(dur * fs), max(len(x), 1)
    if one < 0.95 * n:
        k = -(-n // one)
        spans = [(j * one / fs + a, b) for j in range(k) for a, b in (spans or [(0.0, one / fs)])]
        x = np.tile(x, k)[:n]
        spans = [(a, min(b, dur - a)) for a, b in spans if a < dur - 1e-4]
    return x, fs, bw, spans, f


def channels_of(library: dict, w: str, fc: float, half: float, rng) -> list[float]:
    """The channels of a waveform within `half` of fc, in no order: those its verifier names in its records' bands."""
    from nacw.core import registry
    from nacw.core.types import Emission
    from nacw.pipeline.intake import _Rate
    sy, ver, out = registry.synth(w), registry.verifier(w), set()
    if getattr(sy, "channels_hz", None):
        out = {float(f) for f in sy.channels_hz}
    else:
        for e in library["entries"]:
            if w not in (e.get("waveforms") or []) + (e.get("coexist") or []):
                continue
            r = e.get("raster") or {}
            step, off = float(r.get("spacing_hz") or max(sy.bw_hz, 25e3)), float(r.get("offset_hz") or 0.0)
            for lo, hi in e.get("freq_ranges_hz", []):
                a, b = max(lo + 0.5 * sy.bw_hz, fc - half), min(hi - 0.5 * sy.bw_hz, fc + half)
                k = np.arange(math.ceil((a - off) / step), math.floor((b - off) / step) + 1) if b >= a else []
                for i in rng.permutation(len(k))[:40]:
                    f = off + float(k[i]) * step
                    cs = ver.centres(Emission(source=_Rate(2.5 * half, fc), f_lo=f - 0.5 * sy.bw_hz, f_hi=f + 0.5 * sy.bw_hz)) if ver is not None else [f]
                    out |= {float(cs[0])} if len(cs) else set()
    got = sorted(f for f in out if abs(f - fc) <= half and any(a <= f <= b for a, b in ranges_of(library, w)))
    return [got[i] for i in rng.permutation(len(got))]


def scene(library: dict, w: str, seconds: float = 1.6, present: bool = True, snr_db: float = 25.0, usual: int = 3) -> dict:
    """A capture for audit_live_labels.run_plugin: {rate, fc, regions, geometry, n, x, usual: [(waveform, centre)], at: the waveform's centre}."""
    from nacw.core import registry
    from nacw.core.tracks import Region
    from nacw.integrations.argus.geometry import frame_geometry
    from nacw.pipeline.beside import WAITED
    from nacw.synth.waveforms._base import on_power, resample_complex
    rng = np.random.default_rng([11, zlib.crc32(w.encode())])
    own = transmitter(library, w, rng, seconds)
    need = max(2.4 * own[2], 1.25 * float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0) + own[2])
    rate = next((r for r in RATES if r >= need), RATES[-1])
    has = lambda at: {u for u in WAITED if registry.synth(u) is not None and registry.synth(u).bw_hz < 0.7 * rate and any(a < at + 0.42 * rate and b > at - 0.42 * rate for a, b in ranges_of(library, u))}      # noqa: E731
    fc = max((own[4] + x * rate for x in ((0.13, -0.13, 0.35, -0.35) if need < 0.6 * rate else (0.03,)) if abs(x) * rate + 0.5 * own[2] < 0.45 * rate), key=lambda at: len(has(at)))
    parts, taken = [(w, own)] if present else [], [(own[4], own[2])]
    mine = ranges_of(library, w)
    cands = [u for u in sorted(WAITED) if any(a < fc + 0.4 * rate and b > fc - 0.4 * rate for a, b in ranges_of(library, u)) and registry.synth(u) is not None]
    rng2 = np.random.default_rng([12, zlib.crc32(w.encode())])
    chosen = []
    for u in [cands[i] for i in rng2.permutation(len(cands))]:
        if len(chosen) >= usual:
            break
        sy = registry.synth(u)
        if sy.bw_hz > 0.7 * rate:
            continue
        fs_ = [f for f in channels_of(library, u, fc, 0.45 * rate - 0.5 * sy.bw_hz, rng2) if all(abs(f - g) > 0.6 * (sy.bw_hz + bw) for g, bw in taken)]
        if not fs_:
            continue
        part = transmitter(library, u, rng2, seconds)
        parts.append((u, (*part[:4], fs_[0])))
        taken.append((fs_[0], part[2]))
        chosen.append((u, fs_[0]))
    n = int(seconds * rate)
    x = noise(rng2, n, 1.0)
    geo = frame_geometry(rate)
    bin_hz, row, FS = geo["bin_hz"], geo["row_s"], int(geo["frame_samples"])
    frame_s = FS / rate
    regions = []
    for u, (y, fs, bw, spans, f) in parts:
        y = y * np.float32(math.sqrt(10 ** (snr_db / 10) * bw / rate / max(on_power(y), 1e-12)))
        y = resample_complex(y, fs, rate)[:n]
        t = np.arange(len(y), dtype=np.float64) * ((f - fc) / rate)
        x[: len(y)] += (y * np.exp(2j * np.pi * (t - np.floor(t)))).astype(np.complex64)
        lo, hi = (fc - rate / 2 + g(z) * bin_hz for g, z in ((math.floor, (f - bw / 2 - fc + rate / 2) / bin_hz), (math.ceil, (f + bw / 2 - fc + rate / 2) / bin_hz)))
        for a, d in spans or [(0.0, seconds)]:
            r0, r1 = math.floor(a / row), max(math.ceil((a + d) / row), math.floor(a / row) + 1)
            for k in range(int(r0 * row // frame_s), int((r1 * row - 1e-9) // frame_s) + 1):      # a box ends with its frame
                s, e = max(r0 * row, k * frame_s), min(r1 * row, (k + 1) * frame_s, seconds)
                if e - s > 0.5 * row:
                    regions.append(Region("scene", lo, hi, s, e - s, k, rate, fc, bin_hz, row, frame_s, None, None, "source"))
    regions.sort(key=lambda r: (r.t0, r.f_lo))
    return {"rate": rate, "fc": fc, "regions": regions, "geometry": geo, "n": n, "x": (x / 60.0).astype(np.complex64), "usual": chosen, "at": own[4], "bw": own[2], "mine": mine, "dir": None, "data_path": None}


def play(cap: dict, library: dict, mode: str = "frequency", step: float | None = None, budget: float | None = None) -> dict:
    """The loop on the stream. On time: all the budget it wants, a clock that counts calls. Late (`step`): each reading of the clock takes `step` seconds, a budget of the stream's own length;
    what waits is worked to the end afterwards."""
    import importlib

    import tools.audit_live_labels as A
    from nacw.integrations.argus import loop
    mods = [importlib.import_module(f"nacw.pipeline.{m}") for m in A.LIVE_MODULES] + [loop]
    was = [(m, m.time) for m in mods if hasattr(m, "time")]
    A.count_calls()
    keep = A._library, A.CountingClock.t, A.CountingClock.perf_counter
    A._library = lambda: library
    A.CountingClock.t = 0.0
    if step is not None:
        def tick(self):
            A.CountingClock.t += step
            return A.CountingClock.t
        A.CountingClock.perf_counter = tick
    late = {"credit": 0.0, "per_frame": cap["geometry"]["frame_samples"] / cap["rate"]} if step is not None else {}
    try:
        return {**A.run_plugin(cap, mode, 1, source=lambda a, n: cap["x"][a: a + n], **({"late": late} if late else {})), "left": late.get("left")}
    finally:
        A._library, A.CountingClock.t, A.CountingClock.perf_counter = keep
        for m, t in was:                                   # (a test that comes after runs on the real clock)
            m.time = t


def entries(r: dict, least: int = 2) -> list[tuple]:
    from tools.audit_live_labels import RANK, entry_place
    return sorted((e["waveform_id"] or "-", e["level"], round(entry_place(e)[0] / 1e3)) for e in r["ledger"]["entries"] if RANK[e["level"]] >= least)


def boxes(r: dict) -> dict:
    return {(round(x["t0"], 6), round(x["f_lo"]), round(x["f_hi"])): (x["label"], x["level"], x["basis"], x["waveform"]) for x in r["rows"]}


def main(argv=None) -> int:
    from nacw.core import registry
    from nacw.core.library import load_library
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("absent", "present", "late"))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--modes", nargs="*", default=["frequency"])
    ap.add_argument("--seconds", type=float, default=1.6)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args(argv)
    lib = load_library()
    later = later_ids(lib)
    bad = 0
    for w in (a.ids or later)[a.part:: a.parts]:
        if registry.synth(w) is None:
            print(f"{w}: no test transmitter", flush=True)
            continue
        try:
            cap = scene(lib, w, a.seconds, present=a.what != "absent")
        except Exception as ex:  # noqa: BLE001
            print(f"{w}: no stream ({type(ex).__name__}: {str(ex)[:120]})", flush=True)
            bad += 1
            continue
        if not cap["regions"]:
            print(f"{w}: no usual signal in its band", flush=True)
            continue
        where = f"{w}: {cap['fc'] / 1e6:.2f} MHz, {cap['rate'] / 1e6:g} MSps, usual {[f'{u} {f / 1e6:.3f}' for u, f in cap['usual']]}"
        for m in a.modes:
            if a.what == "absent":
                p, q = play(cap, without(lib, later), m), play(cap, lib, m)
            elif a.what == "late":
                p, q = play(cap, lib, m), play(cap, lib, m, step=0.02)
            else:
                q = play(cap, lib, m)
                got = [(e["level"], round((e.get("first_seen") or 0.0), 3), (e.get("reached") or {})) for e in q["ledger"]["entries"] if e["waveform_id"] == w]
                print(f"{where} {m}: {'FOUND' if got else 'not found'} {[(g[0], g[2]) for g in got]}; alone: {alone(w, cap)}; all {entries(q)}", flush=True)
                bad += not got
                continue
            ea, eb, ba, bb = entries(p), entries(q), boxes(p), boxes(q)
            diff = [k for k in ba if ba[k] != bb.get(k)]
            same = ea == eb and not diff and ba.keys() == bb.keys()
            bad += not same
            print(f"{where} {m}: {'equal' if same else 'DIFFERS'}, {len(ea)} entries, {len(ba)} boxes" + ("" if same else
                  f"; gone {sorted(set(ea) - set(eb))} new {sorted(set(eb) - set(ea))}; {len(diff)} boxes, e.g. {[(ba[k][:2], bb.get(k, ('', ''))[:2]) for k in diff[:3]]}"), flush=True)
    print(f"{bad} to look at", flush=True)
    return 0


def alone(w: str, cap: dict) -> str:
    """What the waveform's stages say of the whole stream on its own channel: what a search of the recording can reach."""
    from nacw.core.capture import SnippetSource
    from nacw.core.types import Emission
    from nacw.pipeline.cascade import run_stages
    from nacw.pipeline.confidence import ladder
    v, d = run_stages(w, Emission(source=SnippetSource(cap["x"], cap["rate"], cap["fc"]), f_lo=cap["at"] - 0.5 * cap["bw"], f_hi=cap["at"] + 0.5 * cap["bw"], snr_db=25.0))
    return ladder(0.0, v, d)[0].name.lower()


if __name__ == "__main__":
    sys.exit(main())
