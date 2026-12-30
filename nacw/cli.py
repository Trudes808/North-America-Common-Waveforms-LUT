"""Command line: `nacw <command>` or `python -m nacw.cli <command>`.

    nacw classify <input> [--masks M12S] [--quick [--attempt-decode]] ...   the classifier (all stages, every possibility; --quick: the first answers), lut_regions.csv, lut_boxes.csv
    nacw lookup <input> [--masks M12S] ...                        the band-only look-up (v1), lookup_regions.csv
    nacw measure <input> [--masks M12S] [--out sdw.json]          signal descriptor words of every track
    nacw decode <capture>.sigmf-meta --protocol <id> --fc <Hz>    one waveform's verifier + demodulator on one band
    nacw synth --out <dir> [--draws 3] ...                        synthetic captures from the library recipes
    nacw check-annotations <file or folder> ...                   does labelled metadata keep to the schema (docs/ANNOTATIONS.md)
    nacw check-library                                            consistency check of the waveform library
    nacw live <capture> [<capture> ...] --report-dir <dir>        replay recordings through the live loop (ledger, budget)
    nacw argus-follow <sink folder> --out <dir>                   follow ARGUS's snippet files as they appear (docs/ARGUS_BRIDGE.md)

`classify` writes the labelled metadata to <report folder>/annotated/ and leaves the input alone; --in-place writes into the input.

Inputs: a preprocess_dataset.py snippet folder (<dir>_preprocessed; add --data-root or $NACW_DATA when its
recordings moved), a SigMF capture (.sigmf-meta) or a folder of them, a capture folder with --masks <model>
(run_ota_detections.py masks/<model>.npz), or a folder of such capture folders. The options of each command are those
of the script it replaces (lut_classify.py, common_waveforms_look_up.py, measure_descriptors.py,
decode_waveforms.py, synth_lut_scenes.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .core import annotation, registry, stage_engine
from .core.capture import CaptureIQ
from .core.library import DEFAULT_LIBRARY, check_manifest, load_library, load_manifest
from .core.sigmf_io import ALTERNATIVES_SEP, collect_inputs, inputs_of, regions_from_masks, regions_from_preprocessed, regions_from_sigmf, write_labels, write_recording
from .core.tracks import build_tracks
from .core.types import Emission, Level
from .pipeline import cascade, grouped, lookup, tighten
from .pipeline.thorough import Budget
from .stage1_lut import measure as md
from .stage1_lut import measure_batch as mb

# decode_waveforms.py protocol names (accepted by `nacw decode --protocol` as aliases of the stage-3 ids)
LEGACY_PROTOCOLS = {"adsb": "mode_s_adsb_1090", "rds": "fm_broadcast", "ble_adv": "bluetooth_le", "lte": "lte_downlink",
                    "pocsag": "pocsag", "flex": "flex", "ert": "itron_ert", "p25": "p25_phase1", "dmr": "dmr", "dect": "dect",
                    "zigbee": "ieee802154_oqpsk", "uat": "uat_978"}
DATA_ROOT_HELP = ("folder to search for <capture>.sigmf-data when a snippet folder's preprocess_summary.json points to a folder "
                  "that does not exist here (repeatable; $NACW_DATA adds more, os.pathsep-separated)")


# =========================================================================================== classify (lut_classify.py)
def cmd_classify(a) -> int:
    library = load_library(a.manifest, a.library)
    if Path(library.get("_library_path", "")).is_file():
        print("note: a two-file library is read as before the split; its decode: lists are not stage-3 waveform ids "
              "and are not tried (the per-entry library names them in waveforms:)", file=sys.stderr)
    inp = Path(a.input).expanduser()
    if a.out_dir and (a.in_place or a.no_write):
        a._parser.error("--out-dir names the folder for the labelled metadata: not with --in-place or --no-write")
    settle_mode(a)
    caps, default_report, _ = collect_inputs(inp, a.masks, a.cols, a.data_root)
    report_dir = Path(a.report_dir) if a.report_dir else default_report
    out_dir = None if a.in_place or a.no_write else Path(a.out_dir).expanduser() if a.out_dir else report_dir / "annotated"
    if out_dir is not None:                     # said before the work, not after it
        for stem, cap in caps.items():
            if (out_dir / f"{stem}.sigmf-meta").resolve() in inputs_of(cap):
                a._parser.error(f"--out-dir: {stem}.sigmf-meta there is the recording's own metadata; name another folder, or --in-place to label that file")
    report_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, list] = {}                  # capture -> its rows, and the regions the tool adds
    added: dict[str, list] = {}
    tight: dict = {}                            # capture -> its output set (phase 21T)
    run = None
    all_rows = []
    ctx = None
    split_rows: list[dict] = []                 # --split-wide: sub-channel rows (report only, never written into annotations)
    t_all = time.time()
    for stem, cap in caps.items():
        if a.select and not any(s in stem for s in a.select):
            continue
        t0 = time.time()
        n_split = len(split_rows)
        with mb.engine(a.measure), stage_engine.engine(a.stages), grouped.ladder(a.ladder):
            run = run or annotation.run_info(cascade.VERSION, library, {
                "measure": mb.current_engine(), "stages": stage_engine.current_engine(), "ladder": grouped.current_ladder(),
                "arrays": mb.extract_backend() or "numpy"}, label_options(a),
                annotation.SCHEMA_BOXES if a.no_tighten or a.in_place else annotation.SCHEMA_VERSION)
            tracks, rows, sdws, band = cascade.run_capture(stem, cap, library, a.margin, not a.no_measure, a.max_tracks, a.quiet, a.attempt_decode,
                                                           a.max_decode_tracks, band_evidence=a.band_evidence,
                                                           box_estimates=not a.no_box_estimates, emitters=not a.no_emitters,
                                                           whole=not a.first_part_only, artefacts=not a.no_artefacts, receiver_profile=a.receiver_profile,
                                                           thorough=None if a.quick else Budget(a.time_budget))
            all_rows.extend(rows)
            cap["tracks_"] = tracks
            done[stem] = rows
            if a.split_wide:
                from .pipeline.subchannels import split_capture
                ctx = (cap.get("box_stats") or {}).get("_ctx") or {}
                split_rows.extend(split_capture(stem, cap, tracks, rows, library, a.margin, a.attempt_decode, pool=ctx.get("pool")))
                cascade.relabel_boxes(stem, cap, tracks, rows, a.quiet)                # the parents' boxes, with the sub-channels pooled
            if not a.no_tighten:
                tight[stem] = tighten.of_capture(cap, rows, a.tighten_level)
        added[stem] = [] if a.no_added_regions else (
            [annotation.emitter_annotation(e, f"E{k}", cap) for k, e in enumerate(cap.get("emitters") or []) if e.level >= Level.CANDIDATE]
            + [annotation.split_annotation(r, cap) for r in split_rows[n_split:] if r["level"] != "detected"])
        (report_dir / f"sdw_{stem}.json").write_text(json.dumps({"tracks": sdws, "band": band}, default=cascade._json_default))
        if not a.quiet:
            c = Counter(r["estimate"] for r in rows)
            print(f"{stem}: {len(cap['regions'])} regions -> {len(tracks)} tracks in {time.time() - t0:.0f} s; " + ", ".join(f"{k} {v}" for k, v in c.most_common()), flush=True)
        ctx = None
        cascade.let_go(cap)                     # nothing below reads the recording again: a folder needs the memory of its largest capture, not of all
    n_written, where = 0, ""
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        n_written = sum(write_recording(out_dir / f"{stem}.sigmf-meta", caps[stem], rows, cascade.annotate, run, added[stem], tight.get(stem)) for stem, rows in done.items())
        where = str(out_dir)
    elif a.in_place:
        if any(t.stats.get("replaced") for t in tight.values()):
            print("note: --in-place keeps the detector's boxes, which are the input's own; without it the labelled metadata has the tight ones (lut_tight.csv lists them)", file=sys.stderr)
        made = [stem for stem in done if caps[stem]["detections"].startswith("masks:")]
        n_written = sum(write_recording(caps[stem]["meta"], caps[stem], done[stem], cascade.annotate, run, added[stem]) for stem in made)
        rest = [r for stem, rows in done.items() if stem not in made for r in rows]
        n_written += write_labels(rest, inp if inp.is_dir() else None, cascade.annotate, run=run,
                                  added={caps[stem]["meta"]: added[stem] for stem in done if not caps[stem]["detections"]})
        where = "the input"
        lost = sum(len(added[stem]) for stem in done if caps[stem]["detections"] == "snippets")
        if lost:
            print(f"note: {lost} regions the tool adds have no place in a snippet folder and are not written; without --in-place the metadata of "
                  "the whole recording holds them", file=sys.stderr)
    fields = [k for k in all_rows[0].keys() if not k.startswith("_")] if all_rows else ["capture"]
    with open(report_dir / "lut_regions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows + split_rows)
    box_rows = [b.row(r["capture"], r["estimate"], r.get("level", "")) for r in all_rows for b in r.get("_boxes", [])]
    with open(report_dir / "lut_boxes.csv", "w", newline="") as f:          # phase 6B: one row per detector box
        w = csv.DictWriter(f, fieldnames=list(box_rows[0]) if box_rows else ["capture"], extrasaction="ignore")
        w.writeheader()
        w.writerows(box_rows)
    if tight:                                                              # phase 21T: the boxes that go out, children in the place of what was too wide
        t_rows = [p.row(stem) for stem, t in tight.items() for p in t.pieces]
        with open(report_dir / "lut_tight.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(t_rows[0]) if t_rows else ["capture"])
            w.writeheader()
            w.writerows(t_rows)
    em_rows = [e.row(stem, k, cap.get("tracks_", [])) for stem, cap in caps.items() for k, e in enumerate(cap.get("emitters") or [])]
    if em_rows:                                                            # phase 10W: what the boxes hold, channel by channel
        with open(report_dir / "lut_emitters.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(em_rows[0]))
            w.writeheader()
            w.writerows(em_rows)
    labels = Counter(r["estimate"] for r in all_rows)
    summ = {"tool": cascade.VERSION, "mode": mode_of(a), "library": library.get("_library_path"), "input": str(inp), "tracks": len(all_rows), "attempt_decode": a.attempt_decode,
            "decoded": Counter(r["decoded"] for r in all_rows if r.get("decoded")).most_common(),
            "confirmed": Counter(r["decoded"] for r in all_rows if r.get("level") == "confirmed").most_common(),
            "labelled": sum(v for k, v in labels.items() if k != "signal"),
            "tied": sum(v for k, v in labels.items() if ALTERNATIVES_SEP in k),                   # open stage-1 ties "~A|B"
            "resolved": sum(1 for r in all_rows if r.get("resolved_by")),                        # ties a later stage settled
            "labels": dict(labels.most_common()),
            "levels": dict(Counter(r.get("level", "") for r in all_rows).most_common()),
            "emitters": dict(Counter(f"{e['waveform']}:{e['level']}" for e in em_rows).most_common()), "boxes": len(box_rows), "box_levels": dict(Counter(b["level"] for b in box_rows).most_common()),
            "box_how": dict(Counter(b["how"] for b in box_rows).most_common()),
            "box_stats": {stem: {k: v for k, v in cap["box_stats"].items() if not k.startswith("_")} for stem, cap in caps.items()
                          if cap.get("box_stats") is not None},
            "measured": sum(1 for r in all_rows if r.get("sdw_measured")), "annotations_written": n_written, "written_to": where,
            "regions_added": Counter(x["nacw:source"] for xs in added.values() for x in xs) if where else {}, "seconds": round(time.time() - t_all, 1),
            **({"tight": {stem: {**t.stats, "strips_db": {k: [round(float(q), 1) for q in np.percentile(v, [0, 10, 50, 90, 100])] for k, v in t.strips_db.items() if v}}
                          for stem, t in tight.items()}} if tight else {}),
            **({} if a.quick else {"thorough": thorough_figures(caps, a.time_budget)}),
            **({"split_children": len(split_rows), "split_labelled": Counter(r["level"] for r in split_rows)} if a.split_wide else {})}
    (report_dir / "lut_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    if not a.quick:                             # what was asked and what the budget left unasked: a run is never silently partial
        (report_dir / "run.json").write_text(json.dumps({"tool": cascade.VERSION, "mode": mode_of(a), "input": str(inp), "seconds": summ["seconds"], "thorough": summ["thorough"]}, indent=1) + "\n")
        left = {stem: x["unasked"] for stem, x in summ["thorough"]["captures"].items() if x["unasked"]}
        if left:
            print(f"note: --time-budget {a.time_budget:g} left waveforms unasked on {len(left)} of {len(done)} recordings (run.json lists them; stations and cells the detector seldom drew: "
                  + ("not looked for" if any(x["stations_and_cells_unasked"] for x in summ["thorough"]["captures"].values()) else "looked for") + "): "
                  + ", ".join(sorted({w for x in left.values() for w in x})), file=sys.stderr)
    if not a.quiet:
        print(f"tracks {summ['tracks']}, labelled {summ['labelled']} ({summ['levels']}; {summ['tied']} tied, {summ['resolved']} ties settled): "
              f"{summ['labels']} -> {report_dir / 'lut_regions.csv'}; boxes {summ['boxes']} ({summ['box_levels']}) -> lut_boxes.csv"
              + (f"; {n_written} annotations labelled in {where}" if where else ""))
    return 0


def thorough_figures(caps: dict, budget: float | None) -> dict:
    return {"time_budget_s": budget, "captures": {stem: cap["combed"].stats for stem, cap in caps.items() if cap.get("combed") is not None}}


QUICK_ONLY = {"max_tracks": ("--max-tracks", "the default goes through every track", 600), "max_decode_tracks": ("--max-decode-tracks", "the default goes through every track", 400),
              "band_evidence": ("--band-evidence", "the default labels boxes from their own evidence", False),
              "first_part_only": ("--first-part-only", "the default goes through the whole recording", False)}      # attribute -> (option, why it says nothing of the default, its value in quick mode when it is not given)


def mode_of(a) -> str:
    """`thorough` (the command as it is) or `quick` (--quick): what a run writes as its `mode`."""
    return "quick" if a.quick else "thorough"


def settle_mode(a) -> None:
    """The mode of a run and the options that belong to one of the two. An option of the other mode is an error, never a change of mode. Without --quick stages 2 and 3 always run."""
    for k, (option, why, usual) in QUICK_ONLY.items():
        given = getattr(a, k)
        if given is None or given is False:
            setattr(a, k, usual)
        elif not a.quick:
            a._parser.error(f"{option} is an option of quick mode ({why}): add --quick")
    if a.quick and a.time_budget is not None:
        a._parser.error("--time-budget is not an option of quick mode, which asks no more than it always does: leave out --quick")
    a.attempt_decode = a.attempt_decode or not a.quick


def label_options(a) -> dict:
    """The options of `nacw classify` that can change a label, for nacw:run. The receiver's profile is not named: its file has the radio's serial."""
    return {"mode": mode_of(a), "masks": a.masks or "", "cols": a.cols or 0, "measured": not a.no_measure, "margin": a.margin, "max_tracks": a.max_tracks, "attempt_decode": a.attempt_decode,
            "max_decode_tracks": a.max_decode_tracks, "band_evidence": a.band_evidence, "box_estimates": not a.no_box_estimates,
            "emitters": not a.no_emitters, "whole_recording": not a.first_part_only, "artefacts": not a.no_artefacts,
            "receiver_profile": "default" if a.receiver_profile is None else "none" if a.receiver_profile == "none" else "given", "split_wide": a.split_wide,
            **({} if a.no_tighten or a.in_place else {"tighten": a.tighten_level}), **({} if a.quick else {"time_budget_s": a.time_budget or 0})}


def add_classify(sub) -> None:
    ap = sub.add_parser("classify", help="classify detector tracks (stage 1 + stage 3)", description=cascade.__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY), help="waveforms folder (default: the packaged library) or a two-file library YAML")
    ap.add_argument("--manifest", default=None, help="manifest YAML of a two-file library")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--select", nargs="*", default=None, help="only captures whose name contains one of these substrings")
    ap.add_argument("--no-measure", action="store_true", help="v1 scoring only (no SDW)")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--in-place", action="store_true",
                     help="write the labels into the input: the annotations of the SigMF files or snippets it was given and their manifest.csv; with "
                          "--masks, one annotation per box into the recording's own .sigmf-meta (until phase 20A the default, without masks)")
    how.add_argument("--no-write", action="store_true", help="reports only, no labelled metadata")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="folder for the labelled metadata, one complete <recording>.sigmf-meta each (default: annotated/ under the report folder). The "
                         "input is not changed. docs/ANNOTATIONS.md says what is in it")
    ap.add_argument("--no-added-regions", action="store_true",
                    help="label the detector's boxes only: no annotations of the tool's own for the emitters (and --split-wide children) found inside them")
    ap.add_argument("--no-tighten", action="store_true",
                    help="write the detector's boxes as they came. By default a box that is clearly too wide for what was found in it gives way to one box per emission, with the emission's own start, stop and band "
                         "edges (pipeline.tighten; lut_tight.csv, docs/ANNOTATIONS.md); lut_boxes.csv lists the detector's boxes either way")
    ap.add_argument("--tighten-level", choices=tuple(tighten.LEVELS), default="confirmed",
                    help="the least an emission must have reached for a box to be tightened to it: confirmed (a decode passed its check; the default) or verified (its signature was found)")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--max-tracks", type=int, default=None, help="with --quick: measure at most this many tracks per capture (600)")
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--attempt-decode", action="store_true", help="with --quick, which without it stops after stage 1; otherwise always done: climb the evidence ladder: the stage-2 verifiers of the plausible waveforms, "
                    "then the stage-3 demodulators of the verified ones; a verified or confirmed waveform settles the label")
    ap.add_argument("--max-decode-tracks", type=int, default=None, help="with --quick: decode at most this many tracks per capture (400)")
    ap.add_argument("--band-evidence", action="store_true",
                    help="with --quick: label a track from whatever its verifiers find in its band over the whole recording, every skipped "
                         "waveform using one of the four tries, no coexisting waveforms (the ladder before phase 5F; by default "
                         "a track is labelled only from the evidence inside its own detector regions)")
    ap.add_argument("--no-box-estimates", action="store_true",
                    help="lut_boxes.csv: a box of a bursty track without evidence of its own stays `signal` (default: it takes the "
                         "track's label as a candidate estimate, `~label`, how = track estimate)")
    ap.add_argument("--no-emitters", action="store_true",
                    help="do not search the channels inside merged and unlabelled boxes for stations, cells and narrowband carriers "
                         "(pipeline.emitters; lut_emitters.csv)")
    ap.add_argument("--first-part-only", action="store_true",
                    help="with --quick: analyse only the first 64 Mi samples of a longer recording (the behaviour before phase 11A; by default the "
                         "whole recording is gone through in windows, pipeline.windows)")
    ap.add_argument("--no-artefacts", action="store_true",
                    help="leave open the boxes no stage labelled that lie on lines of the receiver (default: a best guess at DC_spur_LO_leakage or "
                         "receiver_clock_line) or of a clock of unknown source (clock_interference, spur_comb; pipeline.artefacts) or are bursts in a band licensed to one service (pipeline.leftovers)")
    ap.add_argument("--receiver-profile", default=None, metavar="FILE",
                    help="the profile of the radio that made the recording (tools/receiver_profile.py: its lines with nothing on the port), which "
                         "tells the receiver's own lines from clocks heard through the port; a file, a folder of <serial>.json, or none. Default: $NACW_RECEIVER_PROFILES or "
                         "~/.config/nacw/receivers, by the serial in the recording's metadata")
    ap.add_argument("--measure", choices=mb.ENGINES, default=None,
                    help="SDW measurement: batch (all tracks at once, NumPy or CuPy per NACW_BACKEND) or legacy (measure_track "
                         "per track); default $NACW_MEASURE, else batch")
    ap.add_argument("--stages", choices=stage_engine.ENGINES, default=None,
                    help="arrays stages 2 / 3 are handed: device (the CuPy backend's own arrays, the default when the backend is CuPy) or "
                         "host (NumPy, the exact reference); default $NACW_STAGES, else device with CuPy, host otherwise")
    ap.add_argument("--ladder", choices=grouped.LADDERS, default=None,
                    help="stages 2 / 3 of the tracks: grouped (every track's ladder in lockstep, one batched call per waveform and "
                         "round; the default) or per-track (one track after the other); the same results. Default $NACW_LADDER, else grouped")
    ap.add_argument("--data-root", action="append", default=None, help=DATA_ROOT_HELP)
    ap.add_argument("--split-wide", action="store_true", help="also cut unlabelled or very wide tracks into sub-channels (pipeline.subchannels) "
                    "and classify each child; child rows (track <parent>.<k>) are added to lut_regions.csv, those with a label to the labelled metadata")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true",
                      help="stop where the first answers are: the waveforms the look-up proposes for a box and the emitter search, at most 600 tracks measured and 400 decoded (with --attempt-decode; without it "
                           "the look-up alone). By default a run goes on through every possibility: every built waveform whose bands hold a box that nothing confirmed explains is asked, on every channel of it "
                           "the box touches, over the whole recording, and lut_boxes.csv says per box what was asked (pipeline.thorough)")
    mode.add_argument("--thorough", action="store_true", help="the default since 2026-12-29: accepted for command lines written before, changes nothing")
    ap.add_argument("--time-budget", type=float, default=None, metavar="S",
                    help="not with --quick: ask no further waveform of a recording once S seconds have gone into it, the cheapest first until then; run.json and the boxes list what was left unasked")
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(func=cmd_classify, _parser=ap)


# =========================================================================================== lookup (common_waveforms_look_up.py)
def cmd_lookup(a) -> int:
    m = load_manifest(a.manifest)
    if a.check_manifest:
        return check_manifest(m)
    if not a.input:
        a._parser.error("input is required")
    inp = Path(a.input).expanduser()
    if a.masks:
        caps = regions_from_masks(inp, a.masks)
        report_dir = Path(a.report_dir) if a.report_dir else inp
        can_write = False
    elif inp.is_file() and inp.name.endswith(".sigmf-meta"):
        caps = regions_from_sigmf(inp, a.cols)
        report_dir = Path(a.report_dir) if a.report_dir else inp.parent
        can_write = True
    elif inp.is_dir():
        caps = regions_from_preprocessed(inp, a.cols, a.data_root)
        report_dir = Path(a.report_dir) if a.report_dir else inp
        can_write = True
    else:
        a._parser.error(f"cannot read {inp}")
    report_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for stem, cap in caps.items():
        tracks, rows = lookup.run_capture(stem, cap, m, not a.no_iq, a.margin)
        all_rows.extend(rows)
        if not a.quiet:
            c = Counter(r["estimate"] for r in rows)
            print(f"{stem}: {len(cap['regions'])} regions -> {len(tracks)} tracks; " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    n_written = 0
    if can_write and not a.no_write:
        n_written = write_labels(all_rows, inp if inp.is_dir() else None, lookup.annotate_v1, exact_key_first=True,
                                 run=annotation.run_info(lookup.VERSION, m, {}, {"margin": a.margin, "iq_features": not a.no_iq}, annotation.SCHEMA_BOXES))
    fields = [k for k in all_rows[0].keys() if not k.startswith("_")] if all_rows else ["capture"]
    with open(report_dir / "lookup_regions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    summ = lookup.summarize(all_rows)
    summ.update({"tool": lookup.VERSION, "manifest": Path(m["_path"]).name, "input": str(inp), "annotations_written": n_written,
                 "iq_features": not a.no_iq})
    (report_dir / "lookup_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    if not a.quiet:
        print(f"tracks {summ['tracks']}, labelled {summ['labelled']} ({summ['tied']} tied): {summ['labels']}  -> {report_dir / 'lookup_regions.csv'}"
              + (f"; {n_written} annotations updated" if n_written else ""))
    return 0


def add_lookup(sub) -> None:
    ap = sub.add_parser("lookup", help="band-only look-up (v1): band, width, raster, timing, PSD shape", description=lookup.__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="<dir>_preprocessed | <capture>.sigmf-meta | <capture folder> (with --masks)")
    ap.add_argument("--manifest", default=None, help="band plan: a waveforms folder or a manifest YAML (default: the band-plan view of the packaged library)")
    ap.add_argument("--masks", default=None, help="model name: read <input>/masks/<model>.npz (run_ota_detections.py layout)")
    ap.add_argument("--cols", type=int, default=None, help="detector mask columns (default: 1024 for the fine-tuned DINO, app FFT size for coherent_power)")
    ap.add_argument("--no-iq", action="store_true", help="do not read the raw IQ for spectral-shape features")
    ap.add_argument("--no-write", action="store_true", help="report only; leave the SigMF metadata untouched")
    ap.add_argument("--margin", type=float, default=0.10, help="ambiguity margin between the two best entries")
    ap.add_argument("--report-dir", default=None, help="where to write lookup_regions.csv / lookup_summary.json (default: next to the input)")
    ap.add_argument("--check-manifest", action="store_true")
    ap.add_argument("--data-root", action="append", default=None, help=DATA_ROOT_HELP)
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(func=cmd_lookup, _parser=ap)


# =========================================================================================== measure (measure_descriptors.py)
def cmd_measure(a) -> int:
    inp = Path(a.input).expanduser()
    if a.masks:
        caps = regions_from_masks(inp, a.masks)
    elif inp.is_file():
        caps = regions_from_sigmf(inp, a.cols)
    else:
        caps = regions_from_preprocessed(inp, a.cols, a.data_root)
    result = {}
    for stem, cap in caps.items():
        if a.select and not any(s in stem for s in a.select):
            continue
        if not cap.get("data_path"):
            print(f"skip {stem}: no IQ", file=sys.stderr)
            continue
        tracks = build_tracks(cap["regions"], cap["n_frames"])
        with mb.engine(a.measure):
            ciq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"], backend=mb.extract_backend())
            todo = tracks[: a.max_tracks or None]
            batch = mb.measure_all(todo, ciq) if mb.current_engine() == "batch" else None
        done = []
        for t in todo:
            s = batch[t.tid] if batch is not None else md.measure_track(t, ciq)
            done.append((t, s))
            m = s.get("mod", {})
            print(f"{stem} track {t.tid}: {t.fc / 1e6:.4f} MHz bw {t.bw / 1e3:.1f} kHz {t.temporal}: class {m.get('class')} ({m.get('class_conf')}), "
                  f"snr {m.get('snr_db')} dB, cv {m.get('env_cv')}, dev {m.get('dev_p99_hz')} Hz, ofdm {s['ofdm'].get('scs_hz', '')} lines {s['lines'].get('abs2', [])[:1]} "
                  f"{s['lines'].get('finst', [])[:1]} coarse n {s['coarse'].get('n')} p50 {s['coarse'].get('dur_p50')} pri {s['coarse'].get('pri', [])[:2]} ({s['seconds']} s)", flush=True)
        band = md.measure_band(done, ciq.n / ciq.rate)
        result[stem] = {"tracks": {t.tid: s for t, s in done}, "band": band}
        print(f"{stem}: band {band}")
    out = Path(a.out) if a.out else (inp.parent if inp.is_file() else inp) / "sdw.json"
    out.write_text(json.dumps(result, default=md._json_default))
    print(f"wrote {out}")
    return 0


def add_measure(sub) -> None:
    ap = sub.add_parser("measure", help="signal descriptor words (SDW) of every track", description=md.__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--select", nargs="*", default=None, help="only tracks whose id is listed, or captures matching these substrings")
    ap.add_argument("--max-tracks", type=int, default=0)
    ap.add_argument("--out", default=None, help="JSON output (default: sdw.json next to the input)")
    ap.add_argument("--measure", choices=mb.ENGINES, default=None,
                    help="batch (all tracks at once, NumPy or CuPy per NACW_BACKEND) or legacy (measure_track per track); "
                         "default $NACW_MEASURE, else batch")
    ap.add_argument("--data-root", action="append", default=None, help=DATA_ROOT_HELP)
    ap.set_defaults(func=cmd_measure)


# =========================================================================================== decode (decode_waveforms.py)
def cmd_decode(a) -> int:
    """Stages 2 and 3 of one waveform on one band: the verifier, then (when it verified, or with --no-verify) the
    demodulator on its handoff; prints both results and the level the ladder gives. Exit 0 when CONFIRMED."""
    from .pipeline.confidence import ladder
    wid = LEGACY_PROTOCOLS.get(a.protocol, a.protocol)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    meta = json.loads(Path(a.meta).read_text())
    g = meta["global"]
    data = Path(a.meta).with_name(Path(a.meta).name[: -len(".sigmf-meta")] + ".sigmf-data")
    cap = CaptureIQ(data, g.get("core:datatype", "cf32_le"), float(g["core:sample_rate"]), float(meta["captures"][0]["core:frequency"]))
    bw = a.bw or (ver or dem).bandwidth_hz
    em = Emission(source=cap, f_lo=a.fc - 0.5 * bw, f_hi=a.fc + 0.5 * bw, t0=a.t0 or 0.0, t1=a.t1)
    v = None if (a.no_verify or ver is None) else ver.verify(em)
    d = dem.demod(em, v) if (dem is not None and (v is None or v.verified)) else None
    level, conf, why = ladder(0.0, v, d)
    out = {"waveform_id": wid, "level": level.name.lower(), "confidence": conf, "why": why}
    if v is not None:
        out["verify"] = {"verified": v.verified, "log10_pfa": None if v.log10_pfa is None else round(v.log10_pfa, 2), "score": v.score,
                         "evidence": v.evidence, "measurements": v.measurements, "seconds": round(v.seconds, 2)}
    if d is not None:
        out["demod"] = {"ok": d.ok, "weak": d.weak, "n_ok": d.n_ok, "n_tried": d.n_tried, "variant": d.variant, "depth": d.depth,
                        "integrity_bits": round(d.integrity_bits, 1), "payload": d.payload.value, "encryption": d.encryption,
                        "evidence": d.evidence, "fields": d.fields, "seconds": round(d.seconds, 2)}
    print(json.dumps(out, indent=1, default=str))
    return 0 if level.name == "CONFIRMED" else 1


def add_decode(sub) -> None:
    ap = sub.add_parser("decode", help="run one waveform's verifier and demodulator on one band of a capture",
                        description="Run one waveform's stage-2 verifier and stage-3 demodulator on the band around --fc of a SigMF capture "
                                    "and print both results and the evidence level.\n\n"
                                    "    nacw decode <capture>.sigmf-meta --fc 1090e6 --bw 4e6 --protocol mode_s_adsb_1090\n"
                                    "    nacw decode <capture>.sigmf-meta --fc 98.1e6 --bw 240e3 --protocol fm_broadcast",
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta")
    ap.add_argument("--protocol", required=True, choices=sorted(set(registry.available("demod")) | set(LEGACY_PROTOCOLS)),
                    help="stage-3 waveform id (the decode_waveforms.py protocol names are accepted too)")
    ap.add_argument("--fc", type=float, required=True, help="emission centre (Hz)")
    ap.add_argument("--bw", type=float, default=None, help="emission width (Hz, default: the demodulator's band)")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--no-verify", action="store_true", help="run the demodulator alone (its own search), without the verifier")
    ap.set_defaults(func=cmd_decode)


# =========================================================================================== synth (synth_lut_scenes.py)
def cmd_synth(a) -> int:
    from .synth import modulators as sm
    from .synth.scenes import generate, more_rng
    rng = np.random.default_rng(a.seed)
    sm.set_seed(a.seed)
    lib = load_library(None, a.library)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    background, bg_rate = None, None
    if a.background:
        bp = Path(a.background).expanduser()
        meta = json.loads(bp.with_suffix(".sigmf-meta").read_text())
        bg_rate = float(meta["global"]["core:sample_rate"])
        raw = np.fromfile(bp, dtype="<i2", count=2 * int(min(a.dur + 0.1, 1.0) * bg_rate))
        background = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)).astype(np.complex64)
        background /= max(float(np.sqrt(np.mean(np.abs(background) ** 2))), 1e-9)
    entries = [e for e in lib["entries"] if e.get("synth") and (not a.entries or e["id"] in a.entries)]
    index = json.loads((out / "index.json").read_text()) if a.more_only and (out / "index.json").exists() else []
    for e in entries if not a.more_only else []:
        for k in range(a.draws):
            tr = generate(e, rng, out, k, a.dur, a.snr, a.rates, background, bg_rate)
            if tr:
                index.append(tr)
                print(f"{e['id']:24s} draw {k}: {tr['rate_hz'] / 1e6:g} MSps, {tr['f_emission_hz'] / 1e6:.3f} MHz, bw {tr['bw_hz'] / 1e3:.4g} kHz, SNR {tr['snr_db']:.0f} dB, {tr['n_bursts']} bursts", flush=True)
    for e in [e for e in lib["entries"] if e.get("synth_more") and (not a.entries or e["id"] in a.entries)]:
        for syn in e["synth_more"]:
            for k in range(a.draws):
                tr = generate(e, more_rng(a.seed, e, syn, k), out, k, a.dur, a.snr, a.rates, background, bg_rate, recipe=syn)
                if tr:
                    index.append(tr)
                    print(f"{e['id']:24s} {syn.get('waveform', '')} draw {k}: {tr['rate_hz'] / 1e6:g} MSps, {tr['f_emission_hz'] / 1e6:.3f} MHz, SNR {tr['snr_db']:.0f} dB", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1, default=float))
    print(f"{len(index)} captures -> {out}")
    return 0


def add_synth(sub) -> None:
    from .synth import scenes
    ap = sub.add_parser("synth", help="synthetic captures from the library's synth recipes", description=scenes.__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY))
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--dur", type=float, default=1.0)
    ap.add_argument("--snr", nargs=2, type=float, default=[10.0, 30.0])
    ap.add_argument("--rates", nargs="*", default=None, help="capture rates in Hz (default: the entry's sweep rates)")
    ap.add_argument("--background", default=None, help="a real recording (.sigmf-data) used as the noise floor at its own rate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--more-only", action="store_true", help="only the captures of the records' `synth_more` recipes, added to the set in --out")
    ap.set_defaults(func=cmd_synth)


# =========================================================================================== check-library
def cmd_check_library(a) -> int:
    return check_manifest(load_library(a.manifest, a.library))


def add_check_library(sub) -> None:
    ap = sub.add_parser("check-library", help="check every library entry (tiers, temporal classes, ranges, requires)")
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY), help="waveforms folder (default: the packaged library) or a two-file library YAML")
    ap.add_argument("--manifest", default=None, help="manifest YAML of a two-file library")
    ap.set_defaults(func=cmd_check_library)


# =========================================================================================== check-annotations (phase 20A)
def cmd_check_annotations(a) -> int:
    """Check labelled SigMF metadata against the published schema (nacw/core/annotation_schema.json) and the rules of docs/ANNOTATIONS.md. In a
    folder, every .sigmf-meta below it that this tool labelled is checked; a file named by itself must be one. Exit 0: all keep to it."""
    if a.schema:
        print(annotation.SCHEMA_PATH.read_text(), end="")
        return 0
    files, skipped, bad, c = [], 0, 0, Counter()
    for inp in map(Path, a.inputs):
        if inp.is_dir():
            for p in sorted(inp.rglob("*.sigmf-meta")):
                if '"nacw:run"' in p.read_text(errors="replace"):
                    files.append(p)
                else:
                    skipped += 1
        else:
            files.append(inp)
    for p in files:
        errs = annotation.check_file(p)
        bad += bool(errs)
        for e in errs[: a.max_errors]:
            print(f"{p}: {e}")
        if len(errs) > a.max_errors:
            print(f"{p}: ... and {len(errs) - a.max_errors} more")
        if not errs:
            c.update(x.get("nacw:label_type", "no detection") + ("" if x.get("nacw:source", "detector") == "detector" else " (added)")
                     for x in json.loads(p.read_text())["annotations"])
    print(f"{len(files)} files checked, {bad} with errors" + (f", {skipped} not labelled by nacw left out" if skipped else "")
          + ("; annotations: " + ", ".join(f"{k} {v}" for k, v in c.most_common()) if c else ""))
    return 1 if bad or not files else 0


def add_check_annotations(sub) -> None:
    ap = sub.add_parser("check-annotations", help="check labelled SigMF metadata against the schema", description=cmd_check_annotations.__doc__)
    ap.add_argument("inputs", nargs="*", help=".sigmf-meta files, or folders of them")
    ap.add_argument("--max-errors", type=int, default=10, help="errors printed per file")
    ap.add_argument("--schema", action="store_true", help="print the schema (JSON) and stop")
    ap.set_defaults(func=cmd_check_annotations)


# =========================================================================================== live (phase 4S)
def cmd_live(a) -> int:
    """Replay recordings through the live loop in time order (pipeline.replay) and write the ledger."""
    from .pipeline.ledger import Ledger
    from .pipeline.replay import Play, replay, summary_counts
    from .pipeline.scheduler import LiveClassifier, LiveConfig
    library = load_library(None, a.library)
    plays = []
    for inp in a.inputs:
        caps, _, _ = collect_inputs(Path(inp).expanduser(), a.masks, a.cols, a.data_root)
        for stem, cap in caps.items():
            if not a.select or any(s in stem for s in a.select):
                plays.append(Play(stem, cap, a.loops))
    if not plays:
        print("nothing to play", file=sys.stderr)
        return 1
    led = Ledger.load(a.ledger_in) if a.ledger_in else None
    live = LiveClassifier(library, ledger=led, config=LiveConfig(split_wide=a.split_wide, spot_check_every=a.spot_check_every, guesses=a.guesses,
                                                                          receiver_profile=a.receiver_profile))
    if led is not None:                                  # stream time goes on from where the saved ledger ended
        live.now = max((e.last_seen for e in led.entries.values()), default=0.0)
    with stage_engine.engine(a.stages):
        res = replay(live, plays, a.budget_fraction, quiet=a.quiet, drain_s=a.drain_s)
    out = Path(a.report_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    live.ledger.save(out / "ledger.json")
    live.ledger.to_csv(out / "ledger.csv")
    live.ledger.to_markdown(out / "ledger.md")
    (out / "live_replay.json").write_text(json.dumps({"frames": res.frames, "plays": res.plays, "snapshot": live.snapshot()}, default=str))
    if not a.quiet:
        print(f"{sum(p['detections'] for p in res.plays)} detections in {len(res.plays)} plays, {res.wall_s:.0f} s; ledger {summary_counts(live)} -> {out}")
        k = live.intake_summary()
        print("intake: " + "; ".join(f"{n} {why}" for why, n in sorted(k["detections"].items(), key=lambda x: -x[1])))
        print(f"        {k['measured']} entries measured, {k['channels_searched']} channel searches in {k['sweeps']} batches; still queued: "
              + (", ".join(f"{n} {why}" for why, n in k["queued"].items()) or "nothing"))
    return 0


def add_live(sub) -> None:
    ap = sub.add_parser("live", help="replay recordings through the live loop (ledger, backlog, budget); writes the ledger",
                        description=cmd_live.__doc__)
    ap.add_argument("inputs", nargs="+", help="capture folders (with --masks) or snippet folders, played in order (a retune each)")
    ap.add_argument("--masks", default="M12S")
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--select", nargs="*", default=None)
    ap.add_argument("--data-root", action="append", default=None, help=DATA_ROOT_HELP)
    ap.add_argument("--library", default=str(DEFAULT_LIBRARY))
    ap.add_argument("--loops", type=int, default=1, help="play each capture this many times as continuing time")
    ap.add_argument("--budget-fraction", type=float, default=1.0, help="work per frame as a fraction of the frame's real time")
    ap.add_argument("--split-wide", action=argparse.BooleanOptionalAction, default=True, help="background splitting of wide detections")
    ap.add_argument("--spot-check-every", type=int, default=50)
    ap.add_argument("--guesses", action=argparse.BooleanOptionalAction, default=True,
                    help="ask file mode's last rules about the entries every stage left open (receiver and clock lines, bursts in a licensed band)")
    ap.add_argument("--receiver-profile", default=None, help="as for classify: the receiver's profile, a folder of profiles, or none")
    ap.add_argument("--drain-s", type=float, default=0.0, help="keep working this many stream seconds after the last play")
    ap.add_argument("--stages", choices=stage_engine.ENGINES, default=None,
                    help="arrays stages 2 / 3 are handed: device (the CuPy backend's own arrays, the default when the backend is CuPy) or "
                         "host (NumPy, the exact reference); default $NACW_STAGES, else device with CuPy, host otherwise")
    ap.add_argument("--ledger-in", default=None, help="start from a saved ledger (a restart keeps what was learned)")
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(func=cmd_live)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nacw", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    from .integrations.argus.follow import add_follow
    for add in (add_classify, add_lookup, add_measure, add_decode, add_synth, add_check_library, add_check_annotations, add_live, add_follow):
        add(sub)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
