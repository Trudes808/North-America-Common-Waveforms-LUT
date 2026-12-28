"""Detector output in, labels out: read detector regions from SigMF / ARGUS outputs, write estimates back.

Readers (from common_waveforms_look_up.py): a preprocess_dataset.py snippet folder, any annotated SigMF recording,
or mask arrays (run_ota_detections.py masks/<model>.npz), each -> {capture: {regions, n_frames, data_path, dtype,
rate, fc, ...}}; collect_inputs() picks the reader (from lut_classify.py). write_labels() writes estimated labels
into the SigMF annotations and the manifest.csv label columns (one function for the band-only look-up and the
classifier, which differ in the fields they write: see `annotate`). Phase 20A: write_recording() writes the same labels as one complete
metadata file per recording in a folder of its own and leaves the input alone; annotations the tool added (core.annotation.is_added) are
never read as detections.
"""
from __future__ import annotations

import csv
import inspect
import io
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import annotation as an
from ..integrations.argus.geometry import NFFT_MODEL, app_fft_size, frame_geometry
from .capture import _DTYPES
from .tracks import Region

ESTIMATE_PREFIX = "~"           # an estimated label is written "~<label>"; the detector's own label stays "signal"
ALTERNATIVES_SEP = "|"          # a stage-1 tie names its records "~A|B" (one prefix, in confidence order)


def estimate_labels(text: str) -> list[str]:
    """The labels an estimate names: "~A|B" -> ["A", "B"], "~A/LTE" -> ["A/LTE"], "A" (confirmed) -> ["A"],
    "signal" or "" -> []."""
    if not text or text == "signal":
        return []
    return [x for x in text[len(ESTIMATE_PREFIX):].split(ALTERNATIVES_SEP) if x] if text.startswith(ESTIMATE_PREFIX) else [text]


# =========================================================================================== recordings
def search_roots(data_roots: list | None = None) -> list[Path]:
    """Extra folders to search for a capture's recording: `data_roots` (--data-root), then $NACW_DATA (os.pathsep-separated)."""
    roots = [Path(r).expanduser() for r in (data_roots or [])]
    roots += [Path(r).expanduser() for r in os.environ.get("NACW_DATA", "").split(os.pathsep) if r.strip()]
    return roots


_RECORDINGS: dict[Path, dict[str, Path]] = {}


def find_recording(stem: str, roots: list[Path]) -> Path | None:
    """<stem>.sigmf-data anywhere under the roots (first root first; each root is indexed once)."""
    for root in roots:
        if root not in _RECORDINGS:
            index: dict[str, Path] = {}
            for p in (root.rglob("*.sigmf-data") if root.is_dir() else []):
                index.setdefault(p.name[: -len(".sigmf-data")], p)
            _RECORDINGS[root] = index
        if stem in _RECORDINGS[root]:
            return _RECORDINGS[root][stem]
    return None


# =========================================================================================== inputs
def _detector_cols(rate: float, detector: str | None, override: int | None) -> int:
    if override:
        return override
    if detector and "dino" in detector:
        return NFFT_MODEL
    if detector and "coherent" in detector:
        return app_fft_size(rate)
    return NFFT_MODEL


def regions_from_preprocessed(root: Path, cols_override: int | None, data_roots: list | None = None) -> dict[str, dict]:
    """<root>/<capture>/snippets/*.sigmf-meta -> {capture: {regions, n_frames, data_path, dtype, rate, fc}}

    The recording is looked up where preprocess_summary.json's dataset_dir says, then under `data_roots` and the
    folders of $NACW_DATA (the summary names a folder of the machine the detector ran on). Without a recording the
    capture is scored on its boxes alone: one warning per capture says so."""
    summary = {}
    sp = root / "preprocess_summary.json"
    detector = None
    if sp.exists():
        try:
            summary = json.loads(sp.read_text())
            detector = summary.get("detector")
        except json.JSONDecodeError:
            pass
    out: dict[str, dict] = {}
    # one folder per capture, directly under root or (preprocess_dataset.py --recursive) mirrored deeper
    cap_dirs = sorted({p.parent for p in root.rglob("*.source.sigmf-meta") if (p.parent / "snippets").is_dir()})
    for cap_dir in cap_dirs:
        src = sorted(cap_dir.glob("*.source.sigmf-meta"))
        if not src:
            continue
        smeta = json.loads(src[0].read_text())
        rate = float(smeta["global"]["core:sample_rate"])
        fc_cap = float((smeta.get("captures") or [{}])[0].get("core:frequency", 0.0))
        dtype = smeta["global"].get("core:datatype", "cf32_le")
        cols = _detector_cols(rate, detector, cols_override)
        geo = frame_geometry(rate, cols)
        stem = src[0].name[: -len(".source.sigmf-meta")]
        # the original recording, if it is still where the summary says
        data_path = None
        for cand in (summary.get("captures", {}) or {}).get(stem, {}).get("input", None), summary.get("dataset_dir"):
            pass
        ds = summary.get("dataset_dir")
        if ds:
            for c in Path(ds).expanduser().rglob(f"{stem}.sigmf-data"):
                data_path = c
                break
        if data_path is None:
            roots = search_roots(data_roots)
            data_path = find_recording(stem, roots)
            if data_path is None:
                where = ", ".join(str(r) for r in ([Path(ds).expanduser()] if ds else []) + roots) or "nowhere (no dataset_dir, --data-root or NACW_DATA)"
                print(f"warning: {stem}: no recording {stem}.sigmf-data found (searched {where}); "
                      "band-only scoring: no descriptor measurement, no decode", file=sys.stderr)
        regions: list[Region] = []
        frames = set()
        for mp in sorted((cap_dir / "snippets").glob("*.sigmf-meta")):
            meta = json.loads(mp.read_text())
            g = meta.get("global", {})
            for i, a in enumerate(an.detector_annotations(meta)):
                lo, hi = a.get("core:freq_lower_edge"), a.get("core:freq_upper_edge")
                if lo is None or hi is None:
                    continue
                o_start = a.get("wfgt:orig_sample_start", g.get("wfgt:orig_sample_start", 0))
                o_count = a.get("wfgt:orig_sample_count", 0)
                if not o_count:  # fall back to the snippet's own length at its own rate
                    sr = float(a.get("wfgt:snippet_sample_rate", g.get("core:sample_rate", rate)) or rate)
                    o_count = int(a.get("core:sample_count", 0)) * rate / sr
                fr = a.get("wfgt:frame_number")
                t0 = float(o_start) / rate
                if fr is None:
                    fr = int(t0 // geo["frame_s"])
                frames.add(int(fr))
                regions.append(Region(stem, float(lo), float(hi), t0, float(o_count) / rate, int(fr), rate, fc_cap,
                                      geo["bin_hz"], geo["row_s"], geo["frame_s"], mp, i, a.get("core:label", "")))
        n_frames = 0
        observed = None
        fm = cap_dir / "frame_manifest.csv"
        if fm.exists():
            with open(fm, newline="") as f:
                man = list(csv.DictReader(f))
            n_frames = len(man)
            try:                       # the time the detector analysed (phase 5F: a track owns only evidence it saw)
                observed = [(int(m["global_sample_start"]) / rate, int(m["global_data_end_sample"]) / rate) for m in man]
            except (KeyError, ValueError):
                observed = None
        if not n_frames:
            oes = cap_dir / "offline_eval_summary.json"
            if oes.exists():
                try:
                    j = json.loads(oes.read_text())
                    n_frames = int(j.get("frames_processed") or j.get("frames") or 0)
                except (json.JSONDecodeError, ValueError):
                    pass
        if not n_frames and frames:
            n_frames = max(frames) - min(frames) + 1
        out[stem] = {"regions": regions, "n_frames": max(n_frames, 1), "data_path": data_path, "dtype": dtype,
                     "rate": rate, "fc": fc_cap, "dir": cap_dir, "geometry": geo, "observed": observed,
                     "meta": src[0], "detections": "snippets"}
    return out


def regions_from_sigmf(meta_path: Path, cols_override: int | None) -> dict[str, dict]:
    meta = json.loads(meta_path.read_text())
    g = meta["global"]
    rate = float(g["core:sample_rate"])
    fc_cap = float((meta.get("captures") or [{}])[0].get("core:frequency", 0.0))
    dtype = g.get("core:datatype", "cf32_le")
    geo = frame_geometry(rate, cols_override)
    stem = meta_path.name[: -len(".sigmf-meta")]
    data_path = meta_path.with_name(stem + ".sigmf-data")
    regions = []
    frames = set()
    for i, a in enumerate(an.detector_annotations(meta)):      # ann_index: among the detections, whatever the tool added between them
        lo, hi = a.get("core:freq_lower_edge"), a.get("core:freq_upper_edge")
        if lo is None or hi is None:
            continue
        s0 = int(a.get("core:sample_start", 0))
        cnt = int(a.get("core:sample_count", 0))
        fr = a.get("wfgt:frame_number", s0 // geo["frame_samples"])
        frames.add(int(fr))
        regions.append(Region(stem, float(lo), float(hi), s0 / rate, cnt / rate, int(fr), rate, fc_cap, geo["bin_hz"], geo["row_s"], geo["frame_s"],
                              meta_path, i, a.get("core:label", "")))
    n_total = data_path.stat().st_size // _DTYPES.get(dtype, _DTYPES["cf32_le"])[2] if data_path.exists() else 0
    n_frames = max(1, n_total // geo["frame_samples"]) if n_total else (max(frames) - min(frames) + 1 if frames else 1)
    observed = [(0.0, n_total / rate)] if n_total else None          # annotations cover the whole recording
    return {stem: {"regions": regions, "n_frames": n_frames, "data_path": data_path if data_path.exists() else None, "dtype": dtype,
                   "rate": rate, "fc": fc_cap, "dir": meta_path.parent, "geometry": geo, "observed": observed,
                   "meta": meta_path, "detections": ""}}


def regions_from_masks(cap_dir: Path, model: str, min_pixels: int = 6) -> dict[str, dict]:
    from scipy import ndimage
    metas = sorted(p for p in cap_dir.glob("*.sigmf-meta") if "synth" not in p.name)
    if not metas:
        raise FileNotFoundError(f"no *.sigmf-meta in {cap_dir}")
    meta = json.loads(metas[0].read_text())
    g = meta["global"]
    rate = float(g["core:sample_rate"])
    fc_cap = float((meta.get("captures") or [{}])[0].get("core:frequency", 0.0))
    dtype = g.get("core:datatype", "cf32_le")
    z = np.load(cap_dir / "masks" / f"{model}.npz")
    cols = int(z["cols"])
    rows = int(z["rows"])
    masks = np.unpackbits(z["packed"], axis=-1)[:, :, :cols]
    frame_index = z["frame_index"]
    FS = int(z["frame_samples"])
    geo = {"rate_hz": rate, "cols": cols, "rows": rows, "frame_samples": FS, "frame_s": FS / rate, "row_s": FS / rows / rate, "bin_hz": rate / cols}
    stem = metas[0].name[: -len(".sigmf-meta")]
    regions = []
    for k, fidx in enumerate(frame_index):
        lab, n = ndimage.label(masks[k], structure=np.ones((3, 3), dtype=int))
        if n == 0:
            continue
        sizes = ndimage.sum(masks[k], lab, index=np.arange(1, n + 1))
        for j, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sizes[j - 1] < min_pixels or sl is None:
                continue
            r0, r1 = sl[0].start, sl[0].stop
            c0, c1 = sl[1].start, sl[1].stop
            f_lo = fc_cap - rate / 2 + c0 * geo["bin_hz"]
            f_hi = fc_cap - rate / 2 + c1 * geo["bin_hz"]
            t0 = int(fidx) * geo["frame_s"] + r0 * geo["row_s"]
            regions.append(Region(stem, f_lo, f_hi, t0, (r1 - r0) * geo["row_s"], int(fidx), rate, fc_cap, geo["bin_hz"], geo["row_s"], geo["frame_s"],
                                  None, None, "mask"))
    data_path = metas[0].with_name(stem + ".sigmf-data")
    # the frames the detector analysed (one in two to four): a track owns only evidence inside them (phase 5F)
    observed = [(int(f) * geo["frame_s"], (int(f) + 1) * geo["frame_s"]) for f in frame_index]
    return {stem: {"regions": regions, "n_frames": len(frame_index), "data_path": data_path if data_path.exists() else None, "dtype": dtype,
                   "rate": rate, "fc": fc_cap, "dir": cap_dir, "geometry": geo, "observed": observed,
                   "meta": metas[0], "detections": f"masks:{model}"}}


def collect_inputs(inp: Path, masks: str | None, cols: int | None, data_roots: list | None = None) -> tuple[dict, Path, bool]:
    """Any detector output (mask arrays, a SigMF file or folder, a preprocessed snippet folder) -> (captures, default
    report folder, whether the input holds an annotation for every box: not with masks). From lut_classify.py; data_roots as regions_from_preprocessed.
    A capture's `meta` is the metadata of its recording and `detections` says where its boxes come from: "" (the annotations of that very file),
    "snippets" or "masks:<model>"."""
    if masks:
        if (inp / "masks" / f"{masks}.npz").exists():
            return regions_from_masks(inp, masks), inp, False
        caps = {}
        for d in sorted(q for q in inp.iterdir() if q.is_dir() and (q / "masks" / f"{masks}.npz").exists()):
            caps.update(regions_from_masks(d, masks))
        return caps, inp, False
    if inp.is_file() and inp.name.endswith(".sigmf-meta"):
        return regions_from_sigmf(inp, cols), inp.parent, True
    if inp.is_dir():
        if (inp / "preprocess_summary.json").exists() or any((q / "snippets").is_dir() for q in inp.iterdir() if q.is_dir()):
            return regions_from_preprocessed(inp, cols, data_roots), inp, True
        caps = {}
        for mp in sorted(q for q in inp.glob("*.sigmf-meta") if not q.name.endswith(".source.sigmf-meta")):
            caps.update(regions_from_sigmf(mp, cols))
        return caps, inp, True
    raise SystemExit(f"cannot read {inp}")


# =========================================================================================== labels
def write_text(path: Path, text: str) -> None:
    """Replace a file as a whole: a temporary file beside it, then a rename. Through a symbolic link, the file it points to."""
    path = Path(path).resolve()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", newline="") as f:
            f.write(text)
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_meta(path: Path, meta: dict) -> bool:
    """Write a labelled metadata file (True), unless it holds the same already: a second run of the same tool on the same input leaves the file, and
    the date of nacw:run in it, as they are."""
    path = Path(path)
    if path.exists():
        old = path.read_text()
        try:
            date = json.loads(old)["global"]["nacw:run"]["date"]
            run = meta["global"]["nacw:run"]
            if _text({**meta, "global": {**meta["global"], "nacw:run": {**run, "date": date}}}) == old:
                return False
        except (ValueError, KeyError, TypeError):
            pass
    write_text(path, _text(meta))
    return True


def _text(meta: dict) -> str:
    return json.dumps(meta, indent=2, default=_plain) + "\n"


def _plain(o):
    return o.tolist() if isinstance(o, (np.generic, np.ndarray)) else str(o)


def _one(annotate, a: dict, row: dict, reg, per_region: bool) -> None:
    """The label of one annotation; the detector's own label is kept in argus:detector_label."""
    a["argus:detector_label"] = a.get("argus:detector_label", a.get("core:label", ""))
    if per_region:
        annotate(a, row, region=reg)
    else:
        annotate(a, row)


def _takes_region(annotate) -> bool:
    return "region" in inspect.signature(annotate).parameters     # phase 6B: each region's own box label


def _unlabelled(anns: list[dict], done: set) -> None:
    """A detection no track holds is an open one, and says so."""
    for i, a in enumerate(anns):
        if i not in done and an.has_edges(a):
            a["argus:detector_label"] = a.get("argus:detector_label", a.get("core:label", ""))
            for k in [k for k in a if k.startswith(("nacw:", "argus:estimate_")) and k != an.DETECTIONS or k in ("argus:sdw", "argus:decode")]:
                del a[k]
            a.update(an.label_fields("signal", "detected", "none"))


def inputs_of(cap: dict) -> set[Path]:
    """Every metadata file a capture was read from, and the one beside its samples: what a run must not write to unasked."""
    files = {r.meta_path for r in cap["regions"] if r.meta_path is not None} | {cap["meta"]}
    if cap.get("data_path"):
        files.add(Path(cap["data_path"]).with_suffix(".sigmf-meta"))
    return {Path(p).resolve() for p in files}


def write_recording(path: Path, cap: dict, rows: list[dict], annotate, run: dict, added: list[dict] = (), tight=None) -> int:
    """One complete metadata file for a recording: its global and captures, every annotation it has, each detection with its label, and the
    regions the tool added. Boxes that are no annotation of the recording (masks, snippets) become one each, and replace those an earlier run made
    of such boxes. `tight` (pipeline.tighten.TightSet): detections it replaced give way to its boxes, each of which names them. Returns how many detections were labelled."""
    meta = json.loads(Path(cap["meta"]).read_text())
    anns = an.detector_annotations(meta)
    per_region, done, n = _takes_region(annotate), set(), 0
    of: dict = {}                                         # region -> its annotation
    if cap["detections"]:
        anns = [a for a in anns if an.DETECTIONS not in a]
        made = []
        for row, reg in sorted(((row, r) for row in rows for r in row["_track"].regions), key=lambda x: (x[1].t0, x[1].f_lo, x[1].f_hi)):
            a = {**an.region_place(reg), an.DETECTIONS: cap["detections"]}
            of[id(reg)] = a
            _one(annotate, a, row, reg, per_region)
            made.append(a)
        n, anns = len(made), an.in_order(anns, made)
    else:
        for row in rows:
            for reg in row["_track"].regions:
                of[id(reg)] = anns[reg.ann_index]
                _one(annotate, anns[reg.ann_index], row, reg, per_region)
                done.add(reg.ann_index)
        n = len(done)
        _unlabelled(anns, done)
    if tight is not None:
        anns, mine = _tight(anns, of, tight, cap)
        added = [*added, *mine]
    meta["annotations"] = an.in_order(anns, list(added))
    an.declare(meta.setdefault("global", {}), run)
    write_meta(path, meta)
    return n


def _tight(anns: list[dict], of: dict, tight, cap: dict) -> tuple[list[dict], list[dict]]:
    """(the annotations that stay, the tight boxes) of a recording: a detection that was replaced goes, one that stayed as a parent is open and names its children."""
    at = {id(a): i for i, a in enumerate(anns)}
    was = {id(b.region): {"index": at[id(of[id(b.region)])], "annotation": an.bare_annotation(of[id(b.region)])} for p in tight.pieces for b in p.of if id(b.region) in of}
    parents = {id(p.label.region) for p in tight.pieces if p.kind == "parent"}
    mine = []
    for p in tight.pieces:
        if not p.of:
            continue
        if p.kind == "parent":
            a = of[id(p.label.region)]
            for k in [k for k in a if k.startswith("nacw:") and k not in (an.DETECTIONS, "nacw:track", "nacw:emitters")]:
                del a[k]
            a["nacw:box"] = {"box": p.label.box, "how": "contains", "own_events": 0}
            a.update({**an.box_fields(p.label), "nacw:tight": {"part": f"T{p.n}", "children": [f"T{k}" for k in p.children]}})
        else:
            mine.append(an.tight_annotation(p, cap, [was[id(b.region)] for b in p.of if id(b.region) not in parents]))      # (a parent is still there)
    gone = {id(of[id(b.region)]) for p in tight.pieces for b in p.of if id(b.region) not in parents}
    return [a for a in anns if id(a) not in gone], mine


def write_labels(rows: list[dict], root_for_manifest: Path | None, annotate, exact_key_first: bool = False, run: dict | None = None,
                 added: dict | None = None) -> int:
    """Write the estimated labels into the SigMF annotations referenced by the rows' track regions, in place, and refresh the
    label column of the manifest.csv files under root_for_manifest. `annotate(a, row)` sets the label fields of one
    annotation (the band-only look-up and the classifier write different ones; `annotate(a, row, region=r)` when it
    takes the region: since phase 6B the classifier writes each box's own label); the detector's own label is kept
    in argus:detector_label. exact_key_first: match manifest.csv rows by their exact (file, sample_start,
    freq_lower_edge) key before the 1 Hz tolerance search (the band-only look-up did; the classifier did not). `run`: nacw:run of every file
    written; `added` {metadata file: the regions the tool adds to it}, in the place of those an earlier run added."""
    per_region = _takes_region(annotate)
    by_meta: dict[Path, list] = defaultdict(list)
    for row in rows:
        for r in row["_track"].regions:
            if r.meta_path is None or r.ann_index is None:
                continue
            by_meta[r.meta_path].append((r.ann_index, row, r))
    n = 0
    label_by_key = {}
    for mp, items in by_meta.items():
        meta = json.loads(mp.read_text())
        anns = an.detector_annotations(meta)
        done = set()
        for idx, row, reg in items:
            if idx >= len(anns):
                continue
            a = anns[idx]
            _one(annotate, a, row, reg, per_region)
            done.add(idx)
            label_by_key[(mp.name[: -len(".sigmf-meta")], str(a.get("core:sample_start", 0)), str(a.get("core:freq_lower_edge")))] = a["core:label"]
            n += 1
        if run is not None:
            _unlabelled(anns, done)
            an.declare(meta.setdefault("global", {}), run)
        meta["annotations"] = an.in_order(anns, (added or {}).get(mp, []))
        write_meta(mp, meta)
    # manifest.csv (root + per capture) label columns
    if root_for_manifest:
        for mcsv in manifest_files(root_for_manifest):
            if not mcsv.exists():
                continue
            with open(mcsv, newline="") as f:
                rd = csv.DictReader(f)
                fields = rd.fieldnames or []
                rws = list(rd)
            if "label" not in fields:
                continue
            ch = 0
            for rw in rws:
                stem = Path(rw.get("file", "")).name
                stem = stem[: -len(".sigmf-data")] if stem.endswith(".sigmf-data") else stem
                lab = None
                if exact_key_first:
                    key = (stem, str(rw.get("sample_start", "0")), str(_fmt_num(rw.get("freq_lower_edge_hz"))))
                    lab = label_by_key.get(key)
                if lab is None:
                    # tolerate float formatting differences
                    for (s2, ss, fl), v in label_by_key.items():
                        if s2 == stem and ss == str(rw.get("sample_start", "0")) and _close(fl, rw.get("freq_lower_edge_hz")):
                            lab = v
                            break
                if lab is not None and rw["label"] != lab:
                    rw["label"] = lab
                    ch += 1
            if ch:
                f = io.StringIO(newline="")
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rws)
                write_text(mcsv, f.getvalue())
    return n


def manifest_files(root: Path) -> list[Path]:
    """The manifest.csv files whose label column write_labels refreshes: the root's, and each capture's, which
    preprocess_dataset.py writes next to the capture's *.source.sigmf-meta, nested at <root>/<cap>/<cap>/ (the
    legacy writers looked only one level down, at <root>/*/manifest.csv, and never found them); the one-level
    layout is still accepted."""
    root = Path(root)
    found = [root / "manifest.csv"] + sorted(root.glob("*/manifest.csv"))
    found += sorted({m.parent / "manifest.csv" for m in root.rglob("*.source.sigmf-meta")})
    out, seen = [], set()
    for p in found:
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            out.append(p)
    return out


def _fmt_num(x):
    try:
        v = float(x)
        return int(v) if v == int(v) else v
    except (TypeError, ValueError):
        return x


def _close(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1.0
    except (TypeError, ValueError):
        return False
