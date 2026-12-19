"""Synthetic end-to-end test of the classifier: generate captures for every library entry that has a recipe, classify
them from their ground-truth boxes (detector bypassed, decoders on), and score labels and descriptor verification per
entry.

Expected (corrected library, tests/data/lut_synth*_corrected.csv): on the 189 captures of seed 1 (3 draws, 1 s, SNR
10-30 dB), 163 exact / 2 parent / 23 signal / 0 wrong, plus one capture that holds no emission (the LoRa recipe drew
no burst inside its 1 s: `n_bursts` 0, scored `none`), and per capture the same label, entry, variant, confidence,
verified and contradicting fields, SDW summary and decoded waveform. The captures are generated from each entry's own descriptor,
so the corrected library generates a different set from the one of f60ea81 (tests/data/lut_synth*_f60ea81.csv: 166
exact / 3 parent / 20 signal / 0 wrong, kept for comparison; docs/catalog/CORRECTIONS_APPLIED.md compares the two and
the f60ea81 set classified with the corrected library). `slow`: generation takes about 7 minutes and 22 GB (set
NACW_SYNTH_DIR to reuse a generation of the corrected library), classification about 17 minutes per measurement
engine on a CPU. The batched measurement (`--measure batch`, NumPy and, with a GPU, CuPy) must give the same
decisions, the confidence within 0.005 and the SDW summary within its rounding tolerance.

    python -m pytest -m slow tests/test_lut_synthetic.py
    python -m tests.test_lut_synthetic --out /tmp/lut_synth --draws 4 --snr 10 30 [--attempt-decode]   # report
    python -m tests.test_lut_synthetic --out /tmp/lut_synth --reuse        # score an existing generation

Writes tests/results/lut_synthetic_eval.md and lut_synthetic_rows.csv (one row per synthetic capture with the
measured SDW summary next to the truth, for the synthetic-vs-real comparison).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from nacw import cli
from nacw.core.library import entry_by_id, load_library

from nacw.core.backend import gpu_available
from tests._helpers import CONF_TOL, DATA, REGION_COLUMNS, compare_decisions, compare_regions, read_rows, sdw_columns

HERE = Path(__file__).resolve().parent


def generate(out: Path, draws: int = 3, dur: float = 1.0, snr=(10.0, 30.0), seed: int = 1, entries=None) -> None:
    argv = ["synth", "--out", str(out), "--draws", str(draws), "--dur", str(dur), "--snr", str(snr[0]), str(snr[1]), "--seed", str(seed)]
    cli.main(argv + (["--entries", *entries] if entries else []))


def classify(out: Path, report: Path, attempt_decode: bool = True, measure: str | None = None) -> None:
    cli.main(["classify", str(out), "--no-write", "--report-dir", str(report), "--quiet"] + (["--attempt-decode"] if attempt_decode else [])
             + (["--measure", measure] if measure else []))


def score(out: Path, report: Path) -> list[dict]:
    """One row per synthetic capture: the track that overlaps the emission most, its label and SDW next to the truth."""
    lib = load_library()
    by_id = entry_by_id(lib)
    truths = {}
    for tp in out.glob("*.truth.json"):
        t = json.loads(tp.read_text())
        truths[tp.name[: -len(".truth.json")]] = t
    rows = list(csv.DictReader(open(report / "lut_regions.csv")))
    # the track that overlaps the emission most (synthetic captures hold one emission; the DC spur may add a track)
    per_cap: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        per_cap[r["capture"]].append(r)
    results = []
    for stem, t in sorted(truths.items()):
        cands = per_cap.get(stem) or per_cap.get(stem.rsplit(".", 1)[0], [])     # older generations truncated the stem at its last dot
        best = None
        for r in cands:
            lo, hi = float(r["f_lo_hz"]), float(r["f_hi_hz"])
            ov = min(hi, t["f_emission_hz"] + t["bw_hz"] / 2) - max(lo, t["f_emission_hz"] - t["bw_hz"] / 2)
            if ov > 0 and (best is None or ov > best[0]):
                best = (ov, r)
        r = best[1] if best else None
        e = by_id[t["entry"]]
        want = "~" + e["label"]
        got = r["estimate"] if r else "no track"
        base = got.split("/")[0]
        status = "exact" if base == want else ("parent" if (r and r.get("entry") and (by_id.get(r["entry"], {}).get("id") == e.get("parent") or e["id"] == by_id.get(r["entry"], {}).get("parent"))) else ("signal" if got == "signal" else ("none" if not r else "wrong")))
        results.append({"capture": stem, "entry": t["entry"], "label": want, "snr_db": round(t["snr_db"], 1), "rate_hz": t["rate_hz"], "bw_hz": t["bw_hz"], "n_bursts": t["n_bursts"],
                        "estimate": got, "status": status, "confidence": r["confidence"] if r else "", "v1_confidence": r["v1_confidence"] if r else "",
                        "descriptor_factor": r["descriptor_factor"] if r else "", "verified": r["verified"] if r else "", "contradictions": r["contradictions"] if r else "",
                        "sdw_class": r["sdw_class"] if r else "", "sdw_snr_db": r["sdw_snr_db"] if r else "", "sdw_finst_line": r["sdw_finst_line"] if r else "", "sdw_abs2_line": r["sdw_abs2_line"] if r else "",
                        "sdw_sq_spacing": r["sdw_sq_spacing"] if r else "", "sdw_ofdm_scs_hz": r["sdw_ofdm_scs_hz"] if r else "", "sdw_ofdm_cp_us": r["sdw_ofdm_cp_us"] if r else "",
                        "sdw_burst_ms": r["sdw_burst_ms"] if r else "", "sdw_pri_ms": r["sdw_pri_ms"] if r else "", "sdw_gap_us": r["sdw_gap_us"] if r else "", "sdw_period_ms": r["sdw_period_ms"] if r else "",
                        "sdw_chirp_hz_s": r["sdw_chirp_hz_s"] if r else "", "sdw_dev_hz": r["sdw_dev_hz"] if r else "", "sdw_pulse_us": r["sdw_pulse_us"] if r else "",
                        "decoded": (r.get("decoded", "") if r else ""), "decode_summary": (r.get("decode_summary", "") if r else "")[:300],
                        "decode_attempts": (r.get("decode_attempts", "") if r else ""), "decodable": ";".join(by_id[t["entry"]].get("waveforms", [])),
                        "truth_params": json.dumps(t.get("params", {}), default=str)[:300],
                        "evidence": (r["evidence"] if r else "")[:500]})
    return results


def write_report(results: list[dict], res_dir: Path, draws: int, dur: float, snr, seed: int, attempt_decode: bool) -> list[str]:
    res_dir.mkdir(parents=True, exist_ok=True)
    lib = load_library()
    by_id = entry_by_id(lib)
    with open(res_dir / "lut_synthetic_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    # per-entry table
    per = defaultdict(Counter)
    ver = defaultdict(Counter)
    n_ver = Counter()
    for r in results:
        per[r["entry"]][r["status"]] += 1
        if r["verified"]:
            for v in r["verified"].split(";"):
                ver[r["entry"]][v] += 1
        n_ver[r["entry"]] += 1
    tot = Counter(r["status"] for r in results)
    n = len(results)
    L = ["# LUT classification on synthetic captures", "",
         f"{n} synthetic captures ({draws} draws per entry, {dur} s, SNR {snr[0]:g}-{snr[1]:g} dB, seed {seed}), classified from their ground-truth boxes "
         f"(detector bypassed) by `nacw classify` with the `{Path(lib['_library_path']).name}` library.", "",
         "| outcome | captures | share |", "|---|---|---|"]
    for k in ("exact", "parent", "signal", "wrong", "none"):
        L.append(f"| {k} | {tot.get(k, 0)} | {100 * tot.get(k, 0) / max(n, 1):.1f} % |")
    dec_rows = [r for r in results if r["decodable"]]
    dec_ok = [r for r in dec_rows if r["decoded"]]
    if dec_rows:
        L += ["", f"Decode attempted on the {len(dec_rows)} captures of entries with decoders: {len(dec_ok)} decoded "
              f"({', '.join(f'{k} {v}' for k, v in Counter(r['decoded'] for r in dec_ok).most_common())}); "
              f"{sum(1 for r in dec_ok if r['status'] == 'exact')} of them labelled exactly." if attempt_decode else
              f"{len(dec_rows)} captures belong to entries with decoders (run with --attempt-decode to score them)."]
    L += ["", "exact = the entry's own label (variant suffixes allowed); parent = the parent / child entry's label; signal = left unlabelled; wrong = another label.", "",
          "| entry | draws | exact | parent | signal | wrong | decoded | verified descriptor fields (count over draws) |", "|---|---|---|---|---|---|---|---|"]
    n_dec = defaultdict(int)
    for r in results:
        if r["decoded"]:
            n_dec[r["entry"]] += 1
    for eid in sorted(per):
        c = per[eid]
        vs = ", ".join(f"{k} {v}" for k, v in ver[eid].most_common())
        dec = (f"{n_dec[eid]}" if by_id[eid].get("waveforms") else "-")
        L.append(f"| {eid} | {n_ver[eid]} | {c.get('exact', 0)} | {c.get('parent', 0)} | {c.get('signal', 0)} | {c.get('wrong', 0) + c.get('none', 0)} | {dec} | {vs} |")
    wrong = [r for r in results if r["status"] in ("wrong",)]
    if wrong:
        L += ["", "Wrong labels:", ""]
        for r in wrong:
            L.append(f"- {r['capture']}: {r['estimate']} ({r['confidence']}) for {r['label']}: {r['evidence'][:200]}")
    if attempt_decode and dec_rows:
        L += ["", "## Decodes", "", "| capture | SNR dB | label | decoded | summary |", "|---|---|---|---|---|"]
        for r in sorted(dec_rows, key=lambda r: (r["entry"], r["snr_db"])):
            L.append(f"| {r['capture'][:70]} | {r['snr_db']} | {r['estimate']} | {r['decoded'] or '-'} | {r['decode_summary'][:140] or r['decode_attempts']} |")
    (res_dir / "lut_synthetic_eval.md").write_text("\n".join(L) + "\n")
    return L


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    """The 189-capture generation of the corrected library (seed 1, 3 draws): $NACW_SYNTH_DIR, else made once per
    session."""
    pinned = read_rows(DATA / "lut_synthetic_rows_corrected.csv")
    reuse = os.environ.get("NACW_SYNTH_DIR")
    if reuse and (Path(reuse) / "index.json").exists():
        out = Path(reuse)
        stems = sorted(p.name[: -len(".truth.json")] for p in out.glob("*.truth.json"))
        if stems != sorted(r["capture"] for r in pinned):
            pytest.fail(f"NACW_SYNTH_DIR={reuse} holds another generation (another library or seed): regenerate it with `nacw synth`")
        return out
    out = tmp_path_factory.mktemp("lut_synth")
    generate(out)
    return out


# legacy: every column as pinned; batch (NumPy, CuPy with a GPU): the same decisions, the confidence within 0.005 and the
# SDW summary within its rounding tolerance (tests/_helpers.SDW_TOL)
ENGINES = [pytest.param(("legacy", None), id="legacy"), pytest.param(("batch", "numpy"), id="batch-numpy"),
           pytest.param(("batch", "cupy"), id="batch-cupy", marks=pytest.mark.gpu)]


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_end_to_end_synthetic_matches_corrected(engine, synth_dir, tmp_path_factory, monkeypatch):
    measure, backend = engine
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    if backend:
        monkeypatch.setenv("NACW_BACKEND", backend)
    pinned = read_rows(DATA / "lut_synthetic_rows_corrected.csv")
    out = synth_dir
    report = tmp_path_factory.mktemp(f"lut_synth_report_{measure}_{backend}")
    classify(out, report, measure=measure)
    new_regions = read_rows(report / "lut_regions.csv")
    old_regions = read_rows(DATA / "lut_synth_regions_corrected.csv")
    sdw_cols = sdw_columns(list(old_regions[0]))
    if measure == "legacy":
        assert compare_regions(old_regions, new_regions, REGION_COLUMNS + sdw_cols, map_old=False) == []
    else:
        dec, sdw = compare_decisions(old_regions, new_regions, sdw_cols, map_old=False)
        assert dec == [] and sdw == [], (dec, sdw)
    results = score(out, report)
    assert [(r["capture"], r["entry"], r["estimate"], r["status"], r["verified"], r["decoded"]) for r in pinned] == \
           [(r["capture"], r["entry"], r["estimate"], r["status"], r["verified"], r["decoded"]) for r in results]
    conf = [(r["confidence"], n["confidence"]) for r, n in zip(pinned, results)]
    if measure == "legacy":
        assert all(a == b for a, b in conf)
    else:
        assert all((a == "") == (b == "") and (a == "" or abs(float(a) - float(b)) <= CONF_TOL) for a, b in conf)
    assert Counter(r["status"] for r in results) == Counter({"exact": 163, "signal": 23, "parent": 2, "none": 1})
    assert not any(r["status"] == "wrong" for r in results)
    assert all(int(r["n_bursts"]) == 0 for r in results if r["status"] == "none")     # nothing was transmitted there


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--dur", type=float, default=1.0)
    ap.add_argument("--snr", nargs=2, type=float, default=[10.0, 30.0])
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reuse", action="store_true", help="do not regenerate; classify / score what is in --out")
    ap.add_argument("--no-classify", action="store_true", help="score the existing report only")
    ap.add_argument("--attempt-decode", action="store_true", help="run the stage-3 demodulators and score the decodes")
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    if not a.reuse:
        generate(out, a.draws, a.dur, a.snr, a.seed, a.entries)
    if not a.no_classify:
        classify(out, out / "report", a.attempt_decode)
    results = score(out, out / "report")
    L = write_report(results, Path(a.results), a.draws, a.dur, a.snr, a.seed, a.attempt_decode)
    print("\n".join(L[:12]))
    print(f"wrote {Path(a.results) / 'lut_synthetic_eval.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
