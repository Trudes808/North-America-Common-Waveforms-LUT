"""Synthetic accuracy test of the band-only look-up (stage1_lut.band_score.decide; matcher logic only, no detector, no IQ).

For every labelable manifest entry (tier A/B) this draws tracks that obey the entry's physics (band,
channel raster, bandwidth set, duty / persistence, burst length), quantised to a random capture geometry
(sample rate -> bin width and row time, +-1 bin edge noise), and checks that the look-up returns the entry's
label (recall). It then draws negatives from the same entry with ONE property violated (off band, off
grid, 2.5x bandwidth as when two carriers merge, wrong temporal class) plus "unusual" emitters (random
off-grid OFDM bursts, hoppers in quiet bands) and checks that NO label (or at least not that label) is
produced (false-label rate). It runs on the band-plan view of the library (core.library.load_manifest), as the
original script ran on the manifest. Expected (corrected library, tests/data/lookup_corrected.json): recall 0.700,
mislabel 0.003, negatives labelled as the entry 0.139 at n 150, seed 1, with every per-entry count identical. (The
uncorrected library of f60ea81 gave 0.716 / 0.004 / 0.147, tests/data/lookup_f60ea81.json; one random stream runs
through all entries, so a corrected range changes the draws of every later entry too: docs/catalog/CORRECTIONS_APPLIED.md
section 4.5 has the breakdown.) Since phase 2C a look-up that cannot separate two or three labels names them all
("~A|B"); the counts above are unchanged (a tie is no single label) and `split` divides each outcome further: labelled
(exact / parent / other), a tie that names the entry (or its parent), a tie that does not, none (SPLIT_EXPECTED).

  python -m pytest tests/test_look_up_synthetic.py
  python -m tests.test_look_up_synthetic [--n 150] [--seed 1]        # writes tests/results/synthetic_lookup_eval.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from nacw.core.library import entry_by_id, load_manifest
from nacw.core.tracks import Region, build_tracks
from nacw.integrations.argus.geometry import frame_geometry
from nacw.stage1_lut.band_score import decide

from tests._helpers import DATA

HERE = Path(__file__).resolve().parent

RATES = [5.0e6, 10.0e6, 12.5e6, 20.0e6, 24.576e6, 25.0e6, 31.25e6, 50.0e6, 61.44e6, 100.0e6, 200.0e6, 245.76e6]


# a record that lost a band draws as if it still had as many, so that the draws of every later record stay what they were (phase 14N)
DRAWN_RANGES = {"cell_cband_tdd": 2}


def pick_fc(rng, e, on_grid=True):
    ranges = e["freq_ranges_hz"]
    ranges = ranges * max(1, DRAWN_RANGES.get(e["id"], 1) // len(ranges))
    lo, hi = ranges[rng.integers(len(ranges))]
    if on_grid and e.get("channel_centers_hz") and (not e.get("raster") or rng.random() < 0.5):
        ch = [c for c in e["channel_centers_hz"] if lo <= c <= hi] or e["channel_centers_hz"]
        return float(rng.choice(ch))
    if on_grid and e.get("raster"):
        s, off = e["raster"]["spacing_hz"], e["raster"]["offset_hz"]
        k_lo, k_hi = int(np.ceil((lo - off) / s)), int(np.floor((hi - off) / s))
        if k_hi >= k_lo:
            return float(off + rng.integers(k_lo, k_hi + 1) * s)
    return float(rng.uniform(lo, hi))


def pick_bw(rng, e):
    sets = e.get("bandwidth_sets_hz")
    if sets:
        a, b = sets[rng.integers(len(sets))]
        return float(rng.uniform(a, b))
    bw = e["bandwidth_hz"]
    return float(rng.uniform(bw["min"], bw["max"]))


def make_track(rng, fc, bw, temporal, burst_range, rate=None):
    """Quantise to a capture geometry and build a Track with one representative region per frame."""
    rate = rate or float(rng.choice([r for r in RATES if r >= 1.3 * bw] or [RATES[-1]]))
    geo = frame_geometry(rate)
    bin_hz, row_s, frame_s = geo["bin_hz"], geo["row_s"], geo["frame_s"]
    fc_cap = fc + rng.uniform(-0.38, 0.38) * rate
    # quantised edges with +-1 bin noise
    f_lo = fc_cap - rate / 2 + (np.floor((fc - bw / 2 - fc_cap + rate / 2) / bin_hz) + rng.integers(-1, 2)) * bin_hz
    f_hi = fc_cap - rate / 2 + (np.ceil((fc + bw / 2 - fc_cap + rate / 2) / bin_hz) + rng.integers(-1, 2)) * bin_hz
    if f_hi - f_lo < bin_hz:
        f_hi = f_lo + bin_hz
    n_frames = 12
    regions = []
    if temporal == "continuous":
        pres = rng.uniform(0.85, 1.0)
        for k in range(n_frames):
            if rng.random() < pres or k == 0:
                regions.append(Region("syn", f_lo, f_hi, k * frame_s, frame_s, k, rate, fc_cap, bin_hz, row_s, frame_s))
    elif temporal == "tdd":
        # 5 ms TDD frames: ~3.5 ms downlink slots separated by ~1.5 ms uplink gaps, every frame
        for k in range(n_frames):
            t0 = 0.0
            while t0 < frame_s - 1e-6:
                dur = min(rng.uniform(3.0e-3, 4.0e-3), frame_s - t0)
                regions.append(Region("syn", f_lo, f_hi, k * frame_s + t0, dur, k, rate, fc_cap, bin_hz, row_s, frame_s))
                t0 += 5.0e-3
    else:  # bursty
        pres = rng.uniform(0.1, 0.9)
        bmin, bmax = burst_range
        for k in range(n_frames):
            if rng.random() < pres or k == 0:
                dur = float(np.exp(rng.uniform(np.log(bmin), np.log(bmax))))
                dur = max(row_s, np.ceil(dur / row_s) * row_s)
                if dur >= frame_s:  # a transmission longer than the frame fills whole frames
                    regions.append(Region("syn", f_lo, f_hi, k * frame_s, frame_s, k, rate, fc_cap, bin_hz, row_s, frame_s))
                    continue
                nb = int(rng.integers(1, 4))
                for j in range(nb):
                    if k * frame_s + j * dur * 2 + dur <= (k + 1) * frame_s:
                        regions.append(Region("syn", f_lo, f_hi, k * frame_s + j * dur * 2, dur, k, rate, fc_cap, bin_hz, row_s, frame_s))
    tracks = build_tracks(regions, n_frames)
    return tracks[0]


def label_of(track, manifest):
    best, _, why = decide(track, manifest)
    return (best.label if best else None), why


def decision_of(track, manifest):
    """(single label or None, the labels of a tie, why)."""
    dn = decide(track, manifest)
    return (dn.best.label if dn.best else None), [m.label for m in dn.alternatives], dn.why


def evaluate(n: int = 150, seed: int = 1, manifest=None) -> dict:
    """Positives, single-violation negatives and unusual emitters per labelable entry (the original script's loops)."""
    a = argparse.Namespace(n=n, seed=seed)
    rng = np.random.default_rng(a.seed)
    m = load_manifest(manifest)
    entries = [e for e in m["entries"] if e["tier"] in ("A", "B") and not e.get("relative_to_capture_center") and e.get("kind") != "cross_track"]
    by_id = entry_by_id(m)
    parent_label = {e["label"]: by_id[e["parent"]]["label"] for e in entries if e.get("parent")}
    rows = []
    tot = Counter()
    conf_matrix = Counter()
    split = Counter()            # positives: exact / parent / other / tie_with_entry / tie_without_entry / none; negatives and unusual: ties
    for e in entries:
        temporal = e["temporal"]
        burst = (e.get("burst_s") or {"min": 1e-4, "max": 1e-2})
        burst_range = (burst["min"], burst["max"])
        # ---------------- positives
        hit = other = none = coarse = 0
        for _ in range(a.n):
            tmode = temporal if temporal != "either" else rng.choice(["continuous", "bursty"])
            t = make_track(rng, pick_fc(rng, e), pick_bw(rng, e), tmode, burst_range)
            lab, alts, _ = decision_of(t, m)
            if lab == e["label"]:
                hit += 1
            elif lab is None:
                none += 1
                if not alts:
                    split["pos_none"] += 1
                elif e["label"] in alts or parent_label.get(e["label"]) in alts:
                    split["pos_tie_with_entry"] += 1
                else:
                    split["pos_tie_without_entry"] += 1
                    split[f"pos_tie_without_entry:{e['id']}"] += 1
            elif lab == parent_label.get(e["label"]):
                coarse += 1          # the generic parent (e.g. ISM_900MHz_device for LoRa) is still correct
            else:
                other += 1
                conf_matrix[(e["label"], lab)] += 1
        # ---------------- negatives (one violated property each)
        neg = defaultdict(lambda: [0, 0, 0])  # kind -> [n, labelled_as_entry, labelled_other]
        for _ in range(a.n):
            kind = rng.choice(["off_band", "off_grid", "merged_bw", "wrong_temporal"])
            fc, bw = pick_fc(rng, e), pick_bw(rng, e)
            tmode = temporal if temporal != "either" else rng.choice(["continuous", "bursty"])
            if kind == "off_band":
                span = max(hi for _, hi in e["freq_ranges_hz"]) - min(lo for lo, _ in e["freq_ranges_hz"])
                fc = fc + rng.choice([-1, 1]) * (span + rng.uniform(0.02, 0.3) * fc)
                fc = float(np.clip(fc, 2e6, 7.1e9))
            elif kind == "off_grid":
                if e.get("raster"):
                    fc += e["raster"]["spacing_hz"] * rng.uniform(0.3, 0.7)
                elif e.get("channel_centers_hz"):
                    ch = np.sort(np.asarray(e["channel_centers_hz"], dtype=float))
                    sep = float(np.min(np.diff(ch))) if len(ch) > 1 else 2 * bw
                    fc += sep * rng.uniform(0.3, 0.7)
                else:
                    continue  # no grid to violate
            elif kind == "merged_bw":
                bw *= 2.5
            else:
                tmode = {"continuous": "bursty", "bursty": "continuous", "tdd": "bursty"}.get(tmode, "bursty")
                if temporal == "either":
                    continue
            t = make_track(rng, fc, bw, tmode, burst_range)
            lab, alts, _ = decision_of(t, m)
            if alts:
                split["neg_tie_with_entry" if e["label"] in alts else "neg_tie_without_entry"] += 1
            neg[kind][0] += 1
            if lab == e["label"]:
                neg[kind][1] += 1
            elif lab is not None and lab != parent_label.get(e["label"]):
                neg[kind][2] += 1
        rows.append({"id": e["id"], "label": e["label"], "tier": e["tier"], "temporal": temporal, "requires": ",".join(e.get("requires", [])),
                     "hit": hit, "none": none, "other": other, "coarse": coarse, "neg": dict(neg)})
        tot["pos"] += a.n
        tot["hit"] += hit
        tot["coarse"] += coarse
        tot["other"] += other
        for k, (n_, same, oth) in neg.items():
            tot["neg"] += n_
            tot["neg_same"] += same
            tot["neg_other"] += oth
        print(f"{e['id']:<24} recall {hit / a.n:5.2f}  coarse {coarse / a.n:5.2f}  mislabel {other / a.n:5.2f}  negatives: " +
              " ".join(f"{k}:{same}/{n_}({oth})" for k, (n_, same, oth) in neg.items()), flush=True)
    # ---------------- unusual emitters (should stay unlabelled)
    unusual = {"drone OFDM 10/20 MHz off-grid at 2.4 GHz": 0, "narrow hopper in the 1.3 GHz quiet band": 0, "40 MHz OFDM at 5.9 GHz": 0,
               "continuous 2 MHz carrier at 1.5 GHz": 0}
    u_lab = Counter()
    for _ in range(a.n):
        for name in list(unusual):
            if name.startswith("drone"):
                bw = float(rng.choice([10e6, 20e6]))
                fc = rng.uniform(2405e6, 2478e6)
                while min(abs(fc - c) for c in range(2412_000_000, 2463_000_000, 5_000_000)) < 1.5e6:
                    fc = rng.uniform(2405e6, 2478e6)
                t = make_track(rng, fc, bw, "bursty", (0.5e-3, 5e-3))
            elif name.startswith("narrow hopper"):
                t = make_track(rng, rng.uniform(1340e6, 1360e6), rng.uniform(50e3, 300e3), "bursty", (0.2e-3, 5e-3))
            elif name.startswith("40 MHz"):
                t = make_track(rng, rng.uniform(5880e6, 5920e6), 40e6, "bursty", (0.5e-3, 5e-3))
            else:
                t = make_track(rng, rng.uniform(1450e6, 1520e6), 2e6, "continuous", (1, 1))
            lab, alts, _ = decision_of(t, m)
            if alts:
                split["unusual_tie"] += 1
            if lab is not None:
                unusual[name] += 1
                u_lab[(name, lab)] += 1
    split["pos_exact"], split["pos_parent"], split["pos_other"] = tot["hit"], tot["coarse"], tot["other"]
    return {"rows": rows, "tot": dict(tot), "unusual": unusual, "u_lab": u_lab, "conf_matrix": conf_matrix, "entries": entries, "n": a.n, "seed": a.seed,
            "split": dict(split)}


def write_report(ev: dict, out: Path) -> None:
    rows, tot, unusual, u_lab, conf_matrix, entries = ev["rows"], ev["tot"], ev["unusual"], ev["u_lab"], ev["conf_matrix"], ev["entries"]
    a = argparse.Namespace(n=ev["n"], seed=ev["seed"], out=out)
    # ---------------- report
    L = ["# Synthetic look-up test", "",
         f"{len(entries)} labelable entries, {a.n} positives and {a.n} single-violation negatives each (seed {a.seed}); tracks quantised to a random capture rate "
         f"from {', '.join(f'{r / 1e6:g}' for r in RATES)} MSps with +-1 bin edge noise; no IQ features. A negative keeps every property of the entry except one: "
         "`off_band` (centre moved outside the allocation), `off_grid` (centre between channels), `merged_bw` (2.5x the bandwidth, as when adjacent carriers merge into one box), "
         "`wrong_temporal` (continuous <-> bursty).", "",
         f"**Positives:** exact label {tot['hit'] / tot['pos']:.3f} ({tot['hit']}/{tot['pos']}), generic parent label {tot['coarse'] / tot['pos']:.3f}, "
         f"mislabelled as another entry {tot['other'] / tot['pos']:.3f} ({tot['other']}); the rest stay \"signal\".  ",
         f"**Negatives:** labelled as the violated entry {tot['neg_same'] / max(tot['neg'], 1):.3f} ({tot['neg_same']}/{tot['neg']}), labelled as some other entry {tot['neg_other'] / max(tot['neg'], 1):.3f}.  ",
         f"**Ties** (\"~A|B\", counted above as no label): positives {ev['split'].get('pos_tie_with_entry', 0)} naming the entry or its parent, "
         f"{ev['split'].get('pos_tie_without_entry', 0)} not; negatives {ev['split'].get('neg_tie_with_entry', 0)} naming the violated entry, "
         f"{ev['split'].get('neg_tie_without_entry', 0)} not; unusual emitters {ev['split'].get('unusual_tie', 0)}.", "",
         "Low recall for narrow channels (NBFM voice, pagers, AIS) is expected at coarse capture rates: a 12 kHz channel at 200 MSps is a one-bin box and its raster cannot be checked, "
         "so the look-up keeps \"signal\" unless the band alone identifies the service.", "",
         "| entry | tier | temporal | requires | recall | parent label | mislabelled | off_band | off_grid | merged_bw | wrong_temporal |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def cell(k):
            v = r["neg"].get(k)
            return "-" if not v else f"{v[1]}/{v[0]}" + (f" (+{v[2]} other)" if v[2] else "")
        L.append(f"| {r['id']} | {r['tier']} | {r['temporal']} | {r['requires']} | {r['hit'] / a.n:.2f} | {r['coarse'] / a.n:.2f} | {r['other'] / a.n:.2f} | {cell('off_band')} | {cell('off_grid')} | {cell('merged_bw')} | {cell('wrong_temporal')} |")
    L += ["", "Negative cells read `labelled-as-this-entry / drawn (+labelled as another entry)`. `merged_bw` is only a true violation for entries whose bandwidth range is narrower than 2.5x; "
          "for cellular blocks a 2.5x-wide box is still a legal (multi-carrier) downlink. `off_grid` at coarse rates is unresolvable and is accepted for band-exclusive entries.", "",
          "## Unusual emitters (must stay \"signal\")", "", "| emitter | labelled | as |", "|---|---|---|"]
    for name, n_ in unusual.items():
        labs = ", ".join(f"{lab} {v}" for (nm, lab), v in u_lab.items() if nm == name) or "-"
        L.append(f"| {name} | {n_}/{a.n} | {labs} |")
    if conf_matrix:
        L += ["", "## Positives mislabelled as another entry", "", "| true | predicted | n |", "|---|---|---|"]
        for (t_, p_), n_ in conf_matrix.most_common():
            L.append(f"| {t_} | {p_} | {n_} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")


def summary(ev: dict) -> str:
    tot = ev["tot"]
    return (f"recall {tot['hit'] / tot['pos']:.3f}, mislabel {tot['other'] / tot['pos']:.3f}, negatives labelled-as-entry {tot['neg_same'] / max(tot['neg'], 1):.3f}, "
            f"unusual labelled: {ev['unusual']}")


# phase 2C: of the 1991 positives without a single label, 134 are ties that name the entry and none a tie without it;
# 12 of the 6331 negatives are ties (6 name the violated entry); no unusual emitter is a tie
SPLIT_EXPECTED = {"pos_exact": 5353, "pos_parent": 282, "pos_other": 24, "pos_tie_with_entry": 134, "pos_none": 1857,
                  "neg_tie_with_entry": 6, "neg_tie_without_entry": 6}


def test_look_up_matches_corrected():
    want = json.loads((DATA / "lookup_corrected.json").read_text())
    ev = evaluate(150, 1)
    assert ev["split"] == SPLIT_EXPECTED                                   # labelled / tie with the entry / tie without / none
    assert summary(ev).startswith("recall 0.700, mislabel 0.003, negatives labelled-as-entry 0.139")
    assert ev["tot"] == want["tot"]
    assert ev["unusual"] == want["unusual"]
    # every unusual emitter stays unlabelled except one narrow 1.3 GHz hopper of 150, whose 0.2-0.5 ms bursts the band-only
    # look-up cannot tell from an L-band radar's 409.6 us chirped pulse since correction C038 (the classifier needs a
    # verified pulse / PRI / period field for that non-exclusive entry)
    assert {k: v for k, v in ev["unusual"].items() if v} == {"narrow hopper in the 1.3 GHz quiet band": 1}
    assert dict(ev["u_lab"]) == {("narrow hopper in the 1.3 GHz quiet band", "L-band_radar_ATC"): 1}
    rows = [{**r, "neg": {k: list(v) for k, v in r["neg"].items()}} for r in ev["rows"]]
    assert rows == want["rows"]
    assert {f"{k[0]}|{k[1]}": v for k, v in ev["conf_matrix"].items()} == want["conf_matrix"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--manifest", default=None, help="band plan: a waveforms folder or a manifest YAML (default: the packaged library's band-plan view)")
    ap.add_argument("--out", default=str(HERE / "results" / "synthetic_lookup_eval.md"))
    a = ap.parse_args()
    ev = evaluate(a.n, a.seed, a.manifest)
    write_report(ev, Path(a.out))
    print(f"\n{summary(ev)}\nwrote {a.out}")


if __name__ == "__main__":
    main()
