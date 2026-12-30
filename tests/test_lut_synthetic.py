"""Synthetic end-to-end test of the classifier: generate captures for every library entry that has a recipe, classify
them from their ground-truth boxes (detector bypassed, decoders on), and score labels and descriptor verification per
entry.

Expected, on the 300 captures (189 of the corrected library and, since waves 3C to 3J and the burst of 2026-12-27, 15 + 15 + 21 + 3 + 6 + 9 + 39 + 3 made from test transmitters by `synth_more`, which the pre-ladder file does not hold; seed 1, 3 draws, 1 s, SNR 10-30 dB): the stage-1 columns of
every track equal tests/data/lut_synth_regions_corrected.csv (the pre-ladder run of the corrected library: SDW summary
of every track; entry, verified and contradicting fields of the tracks without a stage-2/3 result in either run),
every track equals the evidence-ladder baseline tests/data/lut_synth_regions_ladder.csv (label, level, confidence,
ladder columns) and every capture's score row equals tests/data/lut_synthetic_rows_ladder.csv; 0 wrong labels; the one
capture scored `none` holds no emission (the LoRa recipe drew no burst inside its 1 s). A CONFIRMED label is written
without `~` and scores as exact. A stage-1 tie the later stages did not break ("~A|B", phase 2C) scores `tie` when the
truth (or its parent / child entry) is among its alternatives and `wrong` otherwise; its stage-1 columns are those of
the pre-ladder `signal` row except the entry, which is the first alternative's (tools.evaluate_ladder_changes).
tests/data/alternatives_changes.md lists the rows the ties changed. The captures are generated from each entry's own descriptor, so the corrected library
generates a different set from the one of f60ea81 (tests/data/lut_synth*_f60ea81.csv, kept; docs/catalog/
CORRECTIONS_APPLIED.md compares the two). `slow`: generation takes about 7 minutes and 22 GB (set NACW_SYNTH_DIR to reuse
a generation of the corrected library), classification about 20.

Each run uses one of three stage-1 measurement engines: `legacy` (every assertion exactly) and the batched
measurement on NumPy and on CuPy (the confidence within tests/_helpers.CONF_TOL and the SDW summary within SDW_TOL,
everything else identical, and no batch fallen back to measure_track; see the test).

    python -m pytest -m slow tests/test_lut_synthetic.py [-k batch-numpy]
    python -m tests.test_lut_synthetic --out /tmp/lut_synth --draws 4 --snr 10 30 [--attempt-decode]   # report
    python -m tests.test_lut_synthetic --out /tmp/lut_synth --reuse        # score an existing generation
    python -m tests.test_lut_synthetic --out $NACW_SYNTH_DIR --reuse --report <dir> [--no-classify]   # report elsewhere

Writes tests/results/lut_synthetic_eval.md and lut_synthetic_rows.csv (one row per synthetic capture with the
measured SDW summary next to the truth, for the synthetic-vs-real comparison).

These pins are of quick mode (`nacw classify --quick`, the command's default until 2026-12-29), and the run here is made with --quick.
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
from nacw.core import stage_engine
from nacw.core.backend import gpu_available
from nacw.core.library import entry_by_id, load_library
from nacw.core.sigmf_io import ALTERNATIVES_SEP, estimate_labels
from nacw.stage1_lut import measure_batch as mb

from tests._helpers import (DATA, LADDER_COLUMNS, batch_normalized, compare_regions, device_normalized, pinned_summaries_only, read_rows,
                            sdw_columns)
from tools.evaluate_ladder_changes import compare_regions as stage1_check

HERE = Path(__file__).resolve().parent


def generate(out: Path, draws: int = 3, dur: float = 1.0, snr=(10.0, 30.0), seed: int = 1, entries=None) -> None:
    argv = ["synth", "--out", str(out), "--draws", str(draws), "--dur", str(dur), "--snr", str(snr[0]), str(snr[1]), "--seed", str(seed)]
    cli.main(argv + (["--entries", *entries] if entries else []))


def classify(out: Path, report: Path, attempt_decode: bool = True, measure: str | None = None, stages: str | None = None) -> None:
    cli.main(["classify", "--quick", str(out), "--no-write", "--report-dir", str(report), "--quiet"] + (["--attempt-decode"] if attempt_decode else [])
             + (["--measure", measure] if measure else []) + (["--stages", stages] if stages else []))


def open_alternatives(r: dict) -> list[dict]:
    """The alternatives an unresolved tie still names (its label text "~A|B"), from the row's `alternatives` column."""
    if ALTERNATIVES_SEP not in r.get("estimate", ""):
        return []
    named = set(estimate_labels(r["estimate"]))
    return [a for a in json.loads(r.get("alternatives") or "[]") if a["label"] in named]


def related(by_id: dict, truth: dict, entry_id: str) -> bool:
    """The existing parent rule: the entry is the truth's parent, or the truth is the entry's parent."""
    return by_id.get(entry_id, {}).get("id") == truth.get("parent") or truth["id"] == by_id.get(entry_id, {}).get("parent")


def score(out: Path, report: Path) -> list[dict]:
    """One row per synthetic capture: the track that overlaps the emission most, its label and SDW next to the truth.
    Status: exact (the truth's label, or the text the truth's record keeps for the waveform that was sent: `shown_as`), parent (parent / child entry), tie (an unresolved tie that
    names the truth or its parent / child), signal, none (no track), wrong (another label, or a tie without the truth)."""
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
        sent = (t.get("params") or {}).get("waveform") if isinstance(t.get("params"), dict) else None
        shown = {"~" + x.split("/")[0] for x in ((e.get("shown_as") or {}).get(sent) or {}).values()}       # the record's own text for what was sent (a 5 MHz 802.11 signal of the drone link's record reads as Wi-Fi)
        got = r["estimate"] if r else "no track"
        base = got.split("/")[0]
        base = base if base.startswith("~") or base in ("signal", "no track") else "~" + base     # CONFIRMED labels are bare
        alts = open_alternatives(r) if r else []
        if alts:
            status = "tie" if any("~" + a["label"].split("/")[0] == want or related(by_id, e, a["entry"]) for a in alts) else "wrong"
        else:
            status = "exact" if base == want or (base in shown and r and r.get("entry") == t["entry"]) else ("parent" if (r and r.get("entry") and related(by_id, e, r["entry"])) else ("signal" if got == "signal" else ("none" if not r else "wrong")))
        results.append({"capture": stem, "entry": t["entry"], "label": want, "snr_db": round(t["snr_db"], 1), "rate_hz": t["rate_hz"], "bw_hz": t["bw_hz"], "n_bursts": t["n_bursts"],
                        "estimate": got, "status": status, "level": r.get("level", "") if r else "", "confidence": r["confidence"] if r else "", "v1_confidence": r["v1_confidence"] if r else "",
                        "descriptor_factor": r["descriptor_factor"] if r else "", "verified": r["verified"] if r else "", "contradictions": r["contradictions"] if r else "",
                        "sdw_class": r["sdw_class"] if r else "", "sdw_snr_db": r["sdw_snr_db"] if r else "", "sdw_finst_line": r["sdw_finst_line"] if r else "", "sdw_abs2_line": r["sdw_abs2_line"] if r else "",
                        "sdw_sq_spacing": r["sdw_sq_spacing"] if r else "", "sdw_ofdm_scs_hz": r["sdw_ofdm_scs_hz"] if r else "", "sdw_ofdm_cp_us": r["sdw_ofdm_cp_us"] if r else "",
                        "sdw_burst_ms": r["sdw_burst_ms"] if r else "", "sdw_pri_ms": r["sdw_pri_ms"] if r else "", "sdw_gap_us": r["sdw_gap_us"] if r else "", "sdw_period_ms": r["sdw_period_ms"] if r else "",
                        "sdw_chirp_hz_s": r["sdw_chirp_hz_s"] if r else "", "sdw_dev_hz": r["sdw_dev_hz"] if r else "", "sdw_pulse_us": r["sdw_pulse_us"] if r else "",
                        "alternatives": ";".join(a["entry"] for a in alts), "resolved_by": (r.get("resolved_by", "") if r else ""),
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
    for k in ("exact", "parent", "tie", "signal", "wrong", "none"):
        L.append(f"| {k} | {tot.get(k, 0)} | {100 * tot.get(k, 0) / max(n, 1):.1f} % |")
    dec_rows = [r for r in results if r["decodable"]]
    dec_ok = [r for r in dec_rows if r["decoded"]]
    if dec_rows:
        L += ["", f"Decode attempted on the {len(dec_rows)} captures of entries with decoders: {len(dec_ok)} decoded "
              f"({', '.join(f'{k} {v}' for k, v in Counter(r['decoded'] for r in dec_ok).most_common())}); "
              f"{sum(1 for r in dec_ok if r['status'] == 'exact')} of them labelled exactly." if attempt_decode else
              f"{len(dec_rows)} captures belong to entries with decoders (run with --attempt-decode to score them)."]
    L += ["", "exact = the entry's own label (variant suffixes allowed); parent = the parent / child entry's label; tie = an unresolved stage-1 tie "
          "(\"~A|B\") that names the entry or its parent / child; signal = left unlabelled; wrong = another label, or a tie without the entry.", "",
          "| entry | draws | exact | parent | tie | signal | wrong | decoded | verified descriptor fields (count over draws) |", "|---|---|---|---|---|---|---|---|---|"]
    n_dec = defaultdict(int)
    for r in results:
        if r["decoded"]:
            n_dec[r["entry"]] += 1
    for eid in sorted(per):
        c = per[eid]
        vs = ", ".join(f"{k} {v}" for k, v in ver[eid].most_common())
        dec = (f"{n_dec[eid]}" if by_id[eid].get("waveforms") else "-")
        L.append(f"| {eid} | {n_ver[eid]} | {c.get('exact', 0)} | {c.get('parent', 0)} | {c.get('tie', 0)} | {c.get('signal', 0)} | {c.get('wrong', 0) + c.get('none', 0)} | {dec} | {vs} |")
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


RESULT_COLUMNS = ["capture", "entry", "estimate", "status", "level", "confidence", "verified", "decoded", "alternatives", "resolved_by"]


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    """The 300-capture generation (seed 1, 3 draws: 189 of the corrected library and, since waves 3C to 3J, 111 of `synth_more`): $NACW_SYNTH_DIR, else made once per
    session (the three measurement engines below share it)."""
    pinned = read_rows(DATA / "lut_synthetic_rows_ladder.csv")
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


# legacy (measure_track per track): every assertion exactly. batch (stage1_lut.measure_batch on NumPy, and on CuPy with
# a GPU; stages 2 and 3 then also take their IQ from the Channelizer): the same assertions with only the confidence
# within CONF_TOL and the SDW summary within SDW_TOL; label, level, entry, variant, verified / contradicting fields,
# integrity bits, payload, encryption, decode attempts, alternatives and resolved_by identical; verified_by, the decode
# summary and each alternative's stage-2 text equal under the measured-number rule (_helpers.measured_text_diff); no
# batch fell back.
# The three cases above run stages 2 / 3 on host arrays (`--stages host`); batch-cupy-device (phase 8P) hands them the
# channelizer's CuPy arrays and is compared under the device rule (_helpers.device_normalized: also every printed log10
# Pfa within 0.1; the named KNOWN_DEVICE_FLIPS, empty) and must have no failed stage call (core.stage_engine.FALLBACKS).
ENGINES = [pytest.param(("legacy", None, "host"), id="legacy"), pytest.param(("batch", "numpy", "host"), id="batch-numpy"),
           pytest.param(("batch", "cupy", "host"), id="batch-cupy", marks=pytest.mark.gpu),
           pytest.param(("batch", "cupy", "device"), id="batch-cupy-device", marks=pytest.mark.gpu)]


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_end_to_end_synthetic_stage1_unchanged_and_ladder_pinned(engine, synth_dir, tmp_path_factory, monkeypatch):
    measure, backend, stages = engine
    if backend == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    if backend:
        monkeypatch.setenv("NACW_BACKEND", backend)
    pinned = read_rows(DATA / "lut_synthetic_rows_ladder.csv")
    out = synth_dir
    report = tmp_path_factory.mktemp(f"lut_synth_report_{measure}_{backend}_{stages}")
    mb.reset_fallbacks()
    stage_engine.reset_fallbacks()
    classify(out, report, measure=measure, stages=stages)
    new_regions = read_rows(report / "lut_regions.csv")
    corrected = read_rows(DATA / "lut_synth_regions_corrected.csv")
    before = {r["capture"] for r in corrected}                          # the pre-ladder baseline knows no capture added since (nacw synth, synth_more)
    known = [r for r in new_regions if r["capture"] in before]
    old_regions = read_rows(DATA / "lut_synth_regions_ladder.csv")
    sdw_cols = sdw_columns(list(old_regions[0]))
    results = score(out, report)
    if measure == "legacy":
        _, s1 = stage1_check(corrected, known, "synthetic")
        assert s1 == [], "\n".join(s1)
        diffs = compare_regions(old_regions, pinned_summaries_only(old_regions, new_regions),
                                LADDER_COLUMNS + ["decode_summary"] + sdw_cols, map_old=False)
        assert diffs == [], "\n".join(diffs)
        assert [tuple(r[c] for c in RESULT_COLUMNS) for r in pinned] == [tuple(str(r[c]) for c in RESULT_COLUMNS) for r in results]
    else:
        assert mb.fallback_count() == 0, mb.FALLBACKS["events"]       # every batch was measured by the batch path
        if stages == "device":                                         # no stage call failed on the device (phase 8P)
            assert stage_engine.fallback_count() == 0, stage_engine.fallback_events()
        norm = device_normalized if stages == "device" else batch_normalized
        _, s1 = stage1_check(corrected, norm(corrected, known, sdw_cols)[0], "synthetic")
        assert s1 == [], "\n".join(s1)
        new_lad, _ = norm(old_regions, new_regions, sdw_cols)
        new_lad = pinned_summaries_only(old_regions, new_lad)
        diffs = compare_regions(old_regions, new_lad, LADDER_COLUMNS + ["decode_summary"] + sdw_cols, map_old=False)
        assert diffs == [], "\n".join(diffs)
        res_n, _ = norm(pinned, [{k: str(v) for k, v in r.items()} for r in results], [])
        assert [tuple(r[c] for c in RESULT_COLUMNS) for r in pinned] == [tuple(r[c] for c in RESULT_COLUMNS) for r in res_n]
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
    ap.add_argument("--report", default=None, help="classifier report folder (default: <out>/report; set it to keep a shared generation read-only)")
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    report = Path(a.report).expanduser() if a.report else out / "report"
    if not a.reuse:
        generate(out, a.draws, a.dur, a.snr, a.seed, a.entries)
    if not a.no_classify:
        classify(out, report, a.attempt_decode)
    results = score(out, report)
    L = write_report(results, Path(a.results), a.draws, a.dur, a.snr, a.seed, a.attempt_decode)
    print("\n".join(L[:12]))
    print(f"wrote {Path(a.results) / 'lut_synthetic_eval.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
