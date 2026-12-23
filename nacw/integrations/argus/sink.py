"""What ARGUS's file sink leaves on disk (sigmf_file_sink.cpp, signal_snip_core.cu), read back as snippets.

Three layouts, told apart by the metadata alone: one recording per snippet (`per_signal`), one recording of several snippets of one rate
and centre (`pack`), and a container of snippets of any rate (`pack` in frequency mode, and every compressed pack), where each annotation
says where its samples lie and at which rate. The samples are written before the metadata, and neither atomically: a file still being
written shows as metadata that does not parse, or as samples that are not all there; both raise `NotReady`.

Labels found in the metadata are never read: earlier runs of a classifier write theirs there.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .messages import SignalSnippet, SnipAnnotation

META, DATA = ".sigmf-meta", ".sigmf-data"


class NotReady(Exception):
    """The sink is still writing this file."""


def tuned_centre(folder: Path) -> float | None:
    """The tuned centre from the `<capture>.source.sigmf-meta` preprocess_dataset.py leaves above its snippets (a live sink leaves none)."""
    for d in (folder, folder.parent):
        for p in sorted(d.glob("*.source" + META)):
            try:
                return float(json.loads(p.read_text())["captures"][0]["core:frequency"])
            except (OSError, ValueError, KeyError, IndexError):
                continue
    return None


def read_file(meta: Path, band_center_hz: float | None = None, samples: bool = True) -> list[SignalSnippet]:
    """The snippets of one sink file; `ref` is (file stem, index of the snippet's first annotation in the file)."""
    try:
        j = json.loads(meta.read_text())
        g, anns = j.get("global", {}), j["annotations"]
    except (OSError, ValueError, KeyError) as ex:
        raise NotReady(f"{meta.name}: {type(ex).__name__}") from ex
    stem = meta.name[: -len(META)]
    data = meta.with_name(stem + DATA)
    have = samples and data.exists()                       # write_iq: false removes the samples and keeps the metadata
    size = data.stat().st_size if have else 0
    cap_fc = float((j.get("captures") or [{}])[0].get("core:frequency", 0.0))
    out: list[SignalSnippet] = []
    at: dict = {}
    for k, a in enumerate(anns):
        if "core:freq_lower_edge" not in a or "core:freq_upper_edge" not in a:
            continue
        n0, n = int(a.get("core:sample_start", 0)), int(a.get("core:sample_count", 0))
        rate = float(a.get("wfgt:snippet_sample_rate", g.get("core:sample_rate", 0.0)))
        fc = float(a.get("wfgt:center_frequency", cap_fc))
        o0 = int(a.get("wfgt:orig_sample_start", g.get("wfgt:orig_sample_start", 0)))
        ann = SnipAnnotation(float(a["core:freq_lower_edge"]), float(a["core:freq_upper_edge"]), kind=str(a.get("wfgt:kind", "waveform")))
        key = (n0, n, o0, rate, fc)
        if key in at:                                      # a time-only snippet: one annotation per detection in it
            at[key].annotations.append(ann)
            continue
        on = int(a.get("wfgt:orig_sample_count", n))
        orig = float(a.get("wfgt:orig_sample_rate") or 0.0) or rate * on / max(n, 1)
        # the annotation's own figure is the snippet's rate x samples in / samples out, which rounds up; the decimation is a whole number
        orig = _stream_rate(g, orig, rate)
        s = SignalSnippet(int(a.get("wfgt:frame_number", 0)), o0, on, orig, rate, fc, n, annotations=[ann], band_center_hz=band_center_hz, ref=(stem, k))
        codec = str(a.get("wfgt:compression", "") or "")
        if have and codec and codec != "cf32_le":
            off, nb = int(a["wfgt:comp_byte_offset"]), int(a["wfgt:comp_byte_count"])
            if off + nb > size:
                raise NotReady(f"{data.name}: {size} of {off + nb} bytes")
            s.codec, s.comp_bytes, s.comp_scale, s.comp_block = codec, nb, float(a.get("wfgt:comp_scale", 1.0)), int(a.get("wfgt:comp_block", 0))
            s.device_comp = np.fromfile(data, dtype=np.uint8, count=nb, offset=off)
        elif have:
            off = int(a["wfgt:comp_byte_offset"]) if codec else 8 * n0
            if off + 8 * n > size:
                raise NotReady(f"{data.name}: {size} of {off + 8 * n} bytes")
            s.device_iq = np.fromfile(data, dtype="<c8", count=n, offset=off)
        at[key] = s
        out.append(s)
    return out


def _stream_rate(g: dict, about: float, rate: float) -> float:
    """The full stream rate of a snippet: the file's own statement where it fits, else the nearest whole multiple of the snippet's rate."""
    for k in ("wfgt:orig_sample_rate", "core:sample_rate"):
        v = float(g.get(k) or 0.0)
        if v and abs(v / about - 1.0) < 0.02 and abs(v / rate - round(v / rate)) < 1e-3 * max(v / rate, 1.0):
            return v
    return rate * max(1, round(about / rate))


def read_folder(folder: Path, band_center_hz: float | None = None) -> list[SignalSnippet]:
    """Every snippet of a finished sink folder, by frame."""
    c = band_center_hz or tuned_centre(folder)
    out = [s for m in sorted(folder.glob("*" + META)) if not m.name.endswith(".source" + META) for s in read_file(m, c)]
    return sorted(out, key=lambda s: (s.frame_number, s.orig_sample_start))
