"""The novelty test of the live ledger, measured: does a repeated detection of one emitter match its own entry, and is
a detection of another waveform at the same spot ever absorbed by an existing entry?

Two steps, so that tolerances can be tried without measuring again:

  measure   stage-1 descriptor (pipeline.scheduler.LiveClassifier._measure, the live code path) of every detection,
            one detection at a time (what a spot check measures), and of each emitter's entry (the live intake: its
            first detections, at most 0.25 s), cached as JSON:
              real       the N320 stress captures (M12-S masks); emitter = file-pipeline track (build_tracks), its
                         file-mode label from tests/data/real_regions_ladder.csv
              synthetic  groups of waveforms placed on one spot (2.4 GHz: BLE, BR/EDR, 802.15.4, Wi-Fi OFDM, 802.11b;
                         LMR 12.5 kHz: P25 C4FM, DMR, NBFM voice, POCSAG), at 10 / 20 / 30 dB, boxes from a simple
                         spectrogram detector at the resolution of a 1024-column detector
  evaluate  with a set of tolerances (pipeline.ledger.Tolerances): (a) self-match, the share of an emitter's later
            detections its entry explains (same footprint, or inside its channel, and no contradicting field);
            (b) absorption, the share of another waveform's detections at the same spot that an entry explains.

    python tools/evaluate_live_novelty.py measure-real <out.json> <capture dir> [...]
    python tools/evaluate_live_novelty.py measure-synth <out.json>
    python tools/evaluate_live_novelty.py evaluate <real.json> [...] --synth <synth.json> [--tol key=value ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from nacw.core.channels import centres_for
from nacw.core.capture import SnippetSource
from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.core.sigmf_io import collect_inputs
from nacw.core.tracks import build_tracks
from nacw.core.types import Level
from nacw.pipeline.ledger import WAVEFORM_CLASS, Entry, Footprint, Params, Tolerances, class_disagreements, compare_params
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig

LADDER = Path(__file__).resolve().parents[1] / "tests" / "data" / "real_regions_ladder.csv"


# =========================================================================================== measuring
def _live(lib) -> LiveClassifier:
    return LiveClassifier(lib, config=LiveConfig(split_wide=False))


def _params(live, dets) -> dict:
    t, sdw, dn, dt, _ = live._measure(dets)
    from nacw.pipeline.ledger import params_from_sdw
    p = params_from_sdw(sdw, t.f_lo, t.f_hi, t.temporal)
    best = dn[0]
    return {"params": p.to_dict(), "s": round(dt, 4), "stage1": best.label if best else ("|".join(m.label for m in dn.alternatives) or "signal")}


def measure_real(out: Path, cap_dirs: list[str], max_regions: int = 4000) -> None:
    lib = load_library(None, str(DEFAULT_LIBRARY))
    live = _live(lib)
    pinned = defaultdict(dict)
    with open(LADDER, newline="") as f:
        for r in csv.DictReader(f):
            pinned[r["capture"]][int(r["track"])] = r
    res = json.loads(out.read_text()) if out.exists() else {}
    for d in cap_dirs:
        caps, _, _ = collect_inputs(Path(d), "M12S", None)
        for stem, cap in caps.items():
            if stem in res:
                continue
            from nacw.core.capture import CaptureIQ
            capiq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"])
            tracks = build_tracks(cap["regions"], cap["n_frames"])
            rows, ents = [], {}
            n = 0
            for t in tracks:
                # the entry is seeded by the track's first band-defining region (not an edge-flicker fragment it absorbed)
                core = {id(r) for r in (t.core or t.regions)}
                regs = sorted(t.regions, key=lambda r: (id(r) not in core, r.t0, r.f_lo))
                regs = regs[:1] + sorted(regs[1:], key=lambda r: (r.t0, r.f_lo))
                dets = [Detection(r.f_lo, r.f_hi, r.t0, r.dur, capiq, 0.0, "recording", r.frame, r.bin_hz, r.row_s, r.frame_s, stem, r.rate,
                                  r.fc_cap, cap["data_path"], cap["dtype"]) for r in regs]
                for k, x in enumerate(dets):
                    x.meta["look_frame"] = x.frame
                first = [dets[0]] + [x for x in dets[1:] if 0 <= x.t0 - dets[0].t0 <= 0.25 and x.f_lo == dets[0].f_lo and x.f_hi == dets[0].f_hi]
                pr = pinned[stem].get(t.tid, {})
                ents[t.tid] = {"track": t.tid, "fp": [dets[0].f_lo, dets[0].f_hi, dets[0].bin_hz], "fc": t.fc, "bw": t.bw, "n_regions": len(dets),
                               "label": pr.get("estimate", ""), "level": pr.get("level", ""), "entry": pr.get("entry", ""),
                               "verified_by": pr.get("verified_by", "")[:80], "decode_attempts": pr.get("decode_attempts", ""),
                               "rate": cap["rate"], **_params(live, first)}
                for k, x in enumerate(dets[1:], start=1):
                    if n >= max_regions:
                        break
                    rows.append({"track": t.tid, "k": k, "f_lo": x.f_lo, "f_hi": x.f_hi, "bin": x.bin_hz, "t0": round(x.t0, 6), **_params(live, [x])})
                    n += 1
            res[stem] = {"entries": ents, "dets": rows}
            out.write_text(json.dumps(res, default=float))
            print(f"{stem}: {len(ents)} tracks, {len(rows)} detections measured", flush=True)


# ------------------------------------------------------------------------------------------- synthetic
def synth_detect(iq: np.ndarray, fs: float, fc: float, bin_hz: float, thr_db: float = 7.0, frame_s: float = 0.02, smooth=(3, 3)) -> list[tuple]:
    """Boxes of a simple detector at the resolution of a 1024-column one: |STFT|^2 at bin_hz (no overlap), smoothed
    over 3 x 3 cells, cells above the median + thr_db, closed by one cell, connected components of >= 8 cells inside
    each detector frame (frame_s) -> (f_lo, f_hi, t0, dur)."""
    from scipy import ndimage
    nfft = max(16, int(round(fs / bin_hz)))
    n = len(iq) // nfft
    X = np.fft.fftshift(np.fft.fft(iq[: n * nfft].reshape(n, nfft) * np.hanning(nfft)[None, :], axis=1), axes=1)
    P = ndimage.uniform_filter(np.abs(X) ** 2, size=smooth, mode="nearest")
    floor = float(np.median(P))
    m = ndimage.binary_closing(P > floor * 10 ** (thr_db / 10), structure=np.ones(smooth))
    row_s = nfft / fs
    rows = max(1, int(round(frame_s / row_s)))
    out = []
    for f0 in range(0, n, rows):
        lab, k = ndimage.label(m[f0: f0 + rows], structure=np.ones((3, 3)))
        for j, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None or (lab[sl] == j).sum() < 8:
                continue
            r0, r1, c0, c1 = sl[0].start + f0, sl[0].stop + f0, sl[1].start, sl[1].stop
            out.append((fc - fs / 2 + c0 * fs / nfft, fc - fs / 2 + c1 * fs / nfft, r0 * row_s, (r1 - r0) * row_s))
    return out


def _bursts(rng, dur, lens_s, gap_s):
    t, out = 1e-3, []
    while t < dur - 0.005:
        L = float(rng.choice(lens_s))
        out.append((t, L))
        t += L + float(rng.uniform(*gap_s))
    return out


def _place(fs, dur, bursts, make):
    x = np.zeros(int(dur * fs), np.complex64)
    for t, L in bursts:
        y = make(L)
        a = int(t * fs)
        n = min(len(y), len(x) - a)
        if n > 0:
            x[a: a + n] += y[:n]
    return x


def synth_groups(rng):
    """{group: (fs, fc, bin_hz, {waveform: make(dur) -> clean IQ at fs, centred on fc + offset})}"""
    from nacw.synth import modulators as sm
    from nacw.core import registry
    fs = 25e6

    def shift(x, f, fs_):
        return (x * np.exp(2j * np.pi * f * np.arange(len(x)) / fs_)).astype(np.complex64)

    def ble(dur):
        return _place(fs, dur, _bursts(rng, dur, [80e-6, 176e-6, 296e-6, 376e-6], (2e-3, 12e-3)),
                      lambda L: sm.cpm(sm.fsk_bits(int(L * 1e6), rng=rng), 1e6, fs, 0.5, 0.5))

    def bredr(dur):
        return _place(fs, dur, _bursts(rng, dur, [366e-6, 1622e-6, 2870e-6], (0.6e-3, 6e-3)),
                      lambda L: sm.cpm(sm.fsk_bits(int(L * 1e6), rng=rng), 1e6, fs, 0.32, 0.5))

    def zigbee(dur):
        return shift(_place(fs, dur, _bursts(rng, dur, [0.6e-3, 1.5e-3, 4.2e-3], (2e-3, 15e-3)),
                            lambda L: sm.oqpsk_halfsine(fs, 2e6, int(L * 2e6), rng=rng)), -1e6, fs)

    def wifi(dur):
        return shift(_place(fs, dur, _bursts(rng, dur, [0.2e-3, 0.6e-3, 1.4e-3], (1e-3, 8e-3)),
                            lambda L: sm.ofdm(fs, 312.5e3, 0.8e-6, 52, L, rng=rng)), 1e6, fs)

    def wifib(dur):
        return shift(_place(fs, dur, _bursts(rng, dur, [0.8e-3, 1.6e-3], (2e-3, 10e-3)),
                            lambda L: sm.dsss_barker(fs, int(L * 1e6), rng=rng)), 1e6, fs)

    fsl = 400e3

    def lmr_synth(wid, cont):
        syn = registry.synth(wid)

        def make(dur):
            out = np.zeros(int(dur * fsl), np.complex64)
            pos = 0
            while pos < len(out):
                x, _ = syn.frames(rng)
                from nacw.synth.waveforms._base import resample_complex
                y = resample_complex(np.asarray(x, np.complex64), syn.fs, fsl)
                n = min(len(y), len(out) - pos)
                out[pos: pos + n] = y[:n]
                pos += n + (0 if cont else int(rng.uniform(0.02, 0.1) * fsl))
            return out
        return make

    def nbfm(dur):
        return sm.nbfm_voice(fsl, dur, 3e3, 2.5e3, rng=rng).astype(np.complex64)

    return {"ism2g4": (fs, 2426e6, fs / 1024, {"ble": ble, "bredr": bredr, "zigbee": zigbee, "wifi_ofdm": wifi, "wifi_b": wifib}),
            "lmr": (fsl, 851.0125e6, 25e6 / 1024, {"p25": lmr_synth("p25_phase1", True), "dmr": lmr_synth("dmr", False), "nbfm": nbfm,
                                                     "pocsag": lmr_synth("pocsag", False)})}


def measure_synth(out: Path, snrs=(10.0, 20.0, 30.0), dur: float = 0.4, seed: int = 4) -> None:
    lib = load_library(None, str(DEFAULT_LIBRARY))
    live = _live(lib)
    rng = np.random.default_rng(seed)
    res = {}
    for g, (fs, fc, bin_hz, makers) in synth_groups(rng).items():
        for snr in snrs:
            for wname, make in makers.items():
                x = make(dur)
                on = np.abs(x) > 0
                p_on = float(np.mean(np.abs(x[on]) ** 2)) if on.any() else 1.0
                bw_ref = {"ism2g4": 2e6, "lmr": 12.5e3}[g]
                n0 = p_on / 10 ** (snr / 10) * fs / bw_ref
                y = (x + (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))).astype(np.complex64) * np.sqrt(n0 / 2)).astype(np.complex64)
                boxes = synth_detect(y, fs, fc, bin_hz, smooth=(3, 3) if g == "ism2g4" else (5, 1))
                # the emitter's own boxes: those overlapping the group's spot
                boxes = [b for b in boxes if b[0] < fc + 1.5e6 and b[1] > fc - 1.5e6] if g == "ism2g4" else [b for b in boxes if b[0] < fc + 15e3 and b[1] > fc - 15e3]
                src = SnippetSource(y, fs, fc)
                dets = [Detection(b[0], b[1], b[2], b[3], src, 0.0, "recording", int(b[2] // 0.02 + 1e-9), bin_hz, nfft_row(fs, bin_hz), 0.02, g,
                                  {"ism2g4": 25e6, "lmr": 25e6}[g], fc) for b in sorted(boxes, key=lambda b: b[2])]
                for x_ in dets:
                    x_.meta["look_frame"] = x_.frame
                if not dets:
                    res.setdefault(g, []).append({"waveform": wname, "snr": snr, "n": 0})
                    continue
                first = [x_ for x_ in dets if x_.t0 - dets[0].t0 <= 0.25][:24]
                ent = _params(live, first)
                rows = [{"f_lo": x_.f_lo, "f_hi": x_.f_hi, "bin": x_.bin_hz, "t0": round(x_.t0, 6), **_params(live, [x_])} for x_ in dets[:80]]
                res.setdefault(g, []).append({"waveform": wname, "snr": snr, "n": len(dets), "fp": [dets[0].f_lo, dets[0].f_hi, bin_hz],
                                              "entry": ent, "dets": rows})
                print(f"{g} {wname} {snr:.0f} dB: {len(dets)} boxes, entry {ent['params'].get('mod_class')} dev {ent['params'].get('dev_hz')} "
                      f"burst {ent['params'].get('burst_s')} stage1 {ent['stage1']}", flush=True)
                out.write_text(json.dumps(res, default=float))


def nfft_row(fs, bin_hz):
    return max(16, int(round(fs / bin_hz))) / fs


# =========================================================================================== evaluating
CHANNEL_RULES = {"fm_broadcast": ("raster:200e3:87.9e6", 240e3), "bluetooth_le": ("set:2402e6,2426e6,2480e6:1.3e6", 2e6),
                 "ieee802154_oqpsk": ("raster:5e6:2405e6:1.6e6", 2.5e6), "mode_s_adsb_1090": ("fixed:1090e6", 4e6), "uat_978": ("fixed:978e6", 1.3e6)}


# phase 7S round 2: a verified Wi-Fi track's entry gets its 20 MHz channel (as the live loop places it on verification,
# scheduler._channel_of) and its waveform, so that the shared-channel rule (Entry.class_fragment) is measured; off with
# --channels basic (the phase 4S evaluation)
WIFI_CENTRES = [2412e6 + 5e6 * k for k in range(11)] + [5180e6 + 20e6 * k for k in range(8)] + [5745e6 + 20e6 * k for k in range(5)]
SHARED = {"on": True}


def _entry(fp, params: dict, channel=None) -> Entry:
    ch, w = channel if (channel and isinstance(channel[0], tuple)) else (channel, "")
    e = Entry("E", [Footprint(*fp)], Params.from_dict(params), state="settled", channel=ch, waveform_id=w,
              level=Level.VERIFIED if w else Level.DETECTED)
    return e


def explains(e: Entry, d: dict, tol: Tolerances) -> tuple[bool, bool, list]:
    """(geometry gate, novelty test, contradictions) of entry e for detection row d (Ledger.novelty's rules)."""
    p = Params.from_dict(d["params"])
    rel = e.relation(d["f_lo"], d["f_hi"], d["bin"], p, tol)
    if rel == "channel" and e.class_fragment(d["f_lo"], d["f_hi"], d["bin"], tol):
        con = class_disagreements(p, e.waveform_id, d["f_hi"] - d["f_lo"], tol)
    else:
        con = compare_params(p, e.params, tol, fragment=rel not in (None, "footprint"))
    return rel == "footprint", rel is not None and not con, con if rel is not None else ["geometry"]


def real_channel(ent: dict):
    """The channel a verified / confirmed file-mode track would give its entry (waveforms with a channel rule; with
    the shared channels on, a Wi-Fi waveform's 20 MHz channel and the waveform: ((centre, width), waveform))."""
    if ent.get("level") not in ("verified", "confirmed"):
        return None
    for w, (rule, width) in CHANNEL_RULES.items():
        if w in ent.get("verified_by", "") or f"{w}:{ent['level']}" in ent.get("decode_attempts", ""):
            c = centres_for(rule, ent["fc"], ent["bw"], ent.get("rate", 25e6))
            if c:
                return (c[0], width)
    if SHARED["on"]:
        vb = ent.get("verified_by", "")
        w = next((w for w in WAVEFORM_CLASS if vb.startswith(w + ":") or f"{w}:{ent['level']}" in ent.get("decode_attempts", "")), None)
        if w:
            c = min(WIFI_CENTRES, key=lambda x: abs(x - ent["fc"]))
            if abs(c - ent["fc"]) <= 10e6:
                return ((c, 20e6), w)
    return None


def _labels(text: str) -> set:
    return {x.split("/")[0] for x in text.lstrip("~").split("|") if x}


def evaluate(real_files: list[str], synth_file: str | None, tol: Tolerances, examples: int = 8) -> dict:
    out = {"tolerances": asdict(tol), "real": {}, "synthetic": {}}
    # (a) real: an emitter's later detections against its own entry
    tot = Counter()
    fails = []
    for rf in real_files:
        data = json.loads(Path(rf).read_text())
        for stem, cap in data.items():
            ents = {int(k): v for k, v in cap["entries"].items()}
            c = Counter()
            live_e = {}                                   # online: footprints learnt as the live loop folds them
            for d in sorted(cap["dets"], key=lambda x: x["t0"]):
                ent = ents[d["track"]]
                e = _entry(ent["fp"], ent["params"], real_channel(ent))
                geom, nov, con = explains(e, d, tol)
                eo = live_e.setdefault(d["track"], _entry(ent["fp"], ent["params"], real_channel(ent)))
                g2, n2, _ = explains(eo, d, tol)
                if n2 and not g2:
                    eo.add_footprint(d["f_lo"], d["f_hi"], d["bin"], tol=tol)
                lab = "labelled" if ent["level"] in ("candidate", "verified", "confirmed") else "unlabelled"
                c[("n", lab)] += 1
                c[("geom", lab)] += geom
                c[("match", lab)] += geom or nov
                c[("online", lab)] += g2 or n2
                if not (geom or nov) and len(fails) < 400:
                    fails.append({"capture": stem[:30], "track": d["track"], "label": ent["label"], "why": "; ".join(con) if con else "geometry",
                                  "box_khz": round((d["f_hi"] - d["f_lo"]) / 1e3, 1), "entry_box_khz": round((ent["fp"][1] - ent["fp"][0]) / 1e3, 1)})
            out["real"][stem] = {f"{k}_{lab}": v for (k, lab), v in c.items()}
            tot.update(c)
            # (b) real: tracks with different file-mode labels on one spot
            lab_tracks = [v for v in ents.values() if v["level"] in ("candidate", "verified", "confirmed")]
            ab = Counter()
            ex = []
            by_track = defaultdict(list)
            for d in cap["dets"]:
                by_track[d["track"]].append(d)
            for A in lab_tracks:
                eA = _entry(A["fp"], A["params"], real_channel(A))
                for B in lab_tracks:
                    # different waveforms by the file pipeline: label sets with no record in common ("~A|B" and "~B" share B)
                    if B is A or _labels(A["label"]) & _labels(B["label"]) or abs(A["fc"] - B["fc"]) > 0.5 * max(A["bw"], B["bw"]):
                        continue
                    for d in by_track[B["track"]] + [{"f_lo": B["fp"][0], "f_hi": B["fp"][1], "bin": B["fp"][2], "params": B["params"]}]:
                        geom, nov, con = explains(eA, d, tol)
                        ab["pairs_dets"] += 1
                        ab["geom"] += geom
                        ab["absorbed"] += nov
                        if nov and len(ex) < examples:
                            ex.append(f"{A['label']} (track {A['track']}, {A['fc'] / 1e6:.4f} MHz) absorbs {B['label']} (track {B['track']}, "
                                      f"{B['fc'] / 1e6:.4f} MHz): {d['params'].get('mod_class')} vs {A['params'].get('mod_class')}")
            if ab:
                out["real"][stem]["cross"] = dict(ab)
                out["real"][stem]["cross_examples"] = ex
    out["real_total"] = {f"{k}_{lab}": v for (k, lab), v in tot.items()}
    n = tot[("n", "labelled")] + tot[("n", "unlabelled")]
    m = tot[("match", "labelled")] + tot[("match", "unlabelled")]
    out["real_self_match"] = round(m / max(n, 1), 4)
    out["real_self_match_labelled"] = round(tot[("match", "labelled")] / max(tot[("n", "labelled")], 1), 4)
    out["real_geometry_only"] = round((tot[("geom", "labelled")] + tot[("geom", "unlabelled")]) / max(n, 1), 4)
    out["real_online"] = round((tot[("online", "labelled")] + tot[("online", "unlabelled")]) / max(n, 1), 4)
    out["real_online_labelled"] = round(tot[("online", "labelled")] / max(tot[("n", "labelled")], 1), 4)
    out["real_fail_reasons"] = Counter(f["why"].split(" ")[0] for f in fails).most_common(12)
    out["real_fail_examples"] = fails[:examples]
    # synthetic (a) and (b)
    if synth_file:
        data = json.loads(Path(synth_file).read_text())
        for g, rows in data.items():
            rows = [r for r in rows if r.get("n")]
            for snr in sorted({r["snr"] for r in rows}):
                rs = [r for r in rows if r["snr"] == snr]
                for A in rs:
                    eA = _entry(A["fp"], A["entry"]["params"])
                    selfm = [explains(eA, d, tol) for d in A["dets"][1:]]
                    w0 = A["fp"][1] - A["fp"][0]
                    main = [explains(eA, d, tol) for d in A["dets"][1:] if 0.5 * w0 <= d["f_hi"] - d["f_lo"] <= 2 * w0]
                    key = f"{g} {snr:.0f}dB {A['waveform']}"
                    o = {"self_n": len(selfm), "self_match": sum(g_ or n_ for g_, n_, _ in selfm),
                         "main_n": len(main), "main_match": sum(g_ or n_ for g_, n_, _ in main)}
                    for B in rs:
                        if B is A:
                            continue
                        res = [explains(eA, d, tol) for d in B["dets"]]
                        o[f"vs_{B['waveform']}"] = {"n": len(res), "geom": sum(r[0] for r in res), "absorbed": sum(r[1] for r in res)}
                    out["synthetic"][key] = o
        sn = sum(v["self_n"] for v in out["synthetic"].values())
        sm_ = sum(v["self_match"] for v in out["synthetic"].values())
        bn = sum(x["n"] for v in out["synthetic"].values() for k, x in v.items() if k.startswith("vs_"))
        bg = sum(x["geom"] for v in out["synthetic"].values() for k, x in v.items() if k.startswith("vs_"))
        ba = sum(x["absorbed"] for v in out["synthetic"].values() for k, x in v.items() if k.startswith("vs_"))
        out["synth_self_match"] = round(sm_ / max(sn, 1), 4)
        out["synth_self_match_main_boxes"] = round(sum(v["main_match"] for v in out["synthetic"].values())
                                                   / max(sum(v["main_n"] for v in out["synthetic"].values()), 1), 4)
        out["synth_cross"] = {"n": bn, "geometry_same": bg, "absorbed": ba}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("measure-real")
    a1.add_argument("out")
    a1.add_argument("captures", nargs="+")
    a1.add_argument("--max-regions", type=int, default=4000)
    a2 = sub.add_parser("measure-synth")
    a2.add_argument("out")
    a3 = sub.add_parser("evaluate")
    a3.add_argument("real", nargs="*")
    a3.add_argument("--synth", default=None)
    a3.add_argument("--tol", nargs="*", default=[], help="Tolerances fields to override, key=value")
    a3.add_argument("--out", default=None)
    a3.add_argument("--channels", choices=("shared", "basic"), default="shared",
                    help="shared (default): verified Wi-Fi tracks' entries get their channel and waveform; basic: phase 4S")
    a = ap.parse_args(argv)
    if a.cmd == "measure-real":
        measure_real(Path(a.out), a.captures, a.max_regions)
    elif a.cmd == "measure-synth":
        measure_synth(Path(a.out))
    else:
        kw = {}
        for kv in a.tol:
            k, v = kv.split("=")
            kw[k] = None if v.lower() == "none" else float(v)
        SHARED["on"] = a.channels == "shared"
        res = evaluate(a.real, a.synth, Tolerances(**kw))
        text = json.dumps(res, indent=1, default=str)
        if a.out:
            Path(a.out).write_text(text)
        print(json.dumps({k: res[k] for k in res if k not in ("real", "synthetic", "tolerances")}, indent=1, default=str))
        for k, v in res["synthetic"].items():
            bad = {kk: vv for kk, vv in v.items() if kk.startswith("vs_") and vv["absorbed"]}
            print(f"  {k}: self {v['self_match']}/{v['self_n']}" + (f"  ABSORBS {bad}" if bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
