"""tools/plot_spectrograms.py: the stage figure (boxes by evidence level, stage lanes, legend by level) and the live
ledger figure, rendered from a small synthetic SigMF capture with a fabricated report or ledger. The files are checked
for existence and pixel size only (no pixel comparison)."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from nacw.core.sigmf_io import regions_from_sigmf
from nacw.core.tracks import build_tracks
from nacw.core.types import Level
from nacw.pipeline.ledger import Entry, Footprint, Ledger, Params
from tools import plot_spectrograms as ps

RATE, FC = 1.0e6, 100.0e6
STEM = "synthetic_stage_look_c100M_r1M"
# (centre offset Hz, width Hz) of five emitters, each boxed in both frames, and the level each track gets in the report
EMITTERS = [(-350e3, 40e3), (-200e3, 30e3), (-50e3, 20e3), (100e3, 25e3), (300e3, 60e3)]


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    """A 2-frame cf32 SigMF capture at 1 MSps (tones in noise) with one detector box per emitter and frame."""
    from nacw.integrations.argus.geometry import frame_geometry
    d = tmp_path_factory.mktemp("cap")
    geo = frame_geometry(RATE)
    fs = geo["frame_samples"]
    rng = np.random.default_rng(1)
    n = 2 * fs
    t = np.arange(n) / RATE
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.05
    for off, _ in EMITTERS:
        x += np.exp(2j * np.pi * off * t).astype(np.complex64)
    x.astype(np.complex64).tofile(d / f"{STEM}.sigmf-data")
    ann = []
    for f in range(2):
        for off, bw in EMITTERS:
            ann.append({"core:sample_start": f * fs + fs // 8, "core:sample_count": fs // 2, "core:freq_lower_edge": FC + off - bw / 2,
                        "core:freq_upper_edge": FC + off + bw / 2, "core:label": "signal", "wfgt:frame_number": f})
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": RATE, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": FC}], "annotations": ann}
    (d / f"{STEM}.sigmf-meta").write_text(json.dumps(meta))
    return d / f"{STEM}.sigmf-meta"


@pytest.fixture(scope="module")
def report(capture, tmp_path_factory):
    """lut_regions.csv covering every level (confirmed, verified, candidate, a tie, unlabelled), both extra lanes
    (in_band, coexist with an identity that must never be drawn) and two sub-channel rows of --split-wide."""
    cap = regions_from_sigmf(capture, None)[STEM]
    tracks = sorted(build_tracks(cap["regions"], cap["n_frames"]), key=lambda t: t.fc)
    assert len(tracks) == len(EMITTERS)
    spec = [("FM_broadcast/stereo", "confirmed", "", '[{"identity":{"pi":"ABCD"},"level":"verified","waveform":"hd_radio_fm"}]'),
            ("~FM_broadcast/analog", "verified", "", '[{"level":"candidate","waveform":"hd_radio_fm"}]'),
            ("~FM_broadcast", "candidate", "fm_broadcast:verified", ""),
            ("~Bluetooth_BR_EDR|Bluetooth_LE", "candidate", "", ""),
            ("signal", "detected", "fm_broadcast:verified;hd_radio_fm:confirmed", "")]
    d = tmp_path_factory.mktemp("rep")
    cols = ["capture", "track", "fc_hz", "f_lo_hz", "f_hi_hz", "estimate", "level", "confidence", "decoded", "verified_by", "in_band", "coexist",
            "alternatives", "resolved_by"]
    with open(d / "lut_regions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t, (est, lv, ib, co) in zip(tracks, spec):
            w.writerow({"capture": STEM, "track": t.tid, "fc_hz": t.fc, "f_lo_hz": t.f_lo, "f_hi_hz": t.f_hi, "estimate": est, "level": lv,
                        "confidence": 0.9 if lv != "detected" else "", "decoded": "fm_broadcast" if lv == "confirmed" else "", "verified_by": "",
                        "in_band": ib, "coexist": co, "alternatives": "", "resolved_by": ""})
        wide = tracks[-1]
        for k, (lo, hi, est, lv) in enumerate([(wide.f_lo, wide.f_lo + 12.5e3, "LMR_800MHz_trunked/P25 phase 1 C4FM", "confirmed"),
                                               (wide.f_hi - 12.5e3, wide.f_hi, "signal", "detected")]):
            w.writerow({"capture": STEM, "track": f"{wide.tid}.{k}", "fc_hz": 0.5 * (lo + hi), "f_lo_hz": lo, "f_hi_hz": hi, "estimate": est,
                        "level": lv})
    return d


def _size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def test_stage_figure_single_and_montage(capture, report, tmp_path):
    out = tmp_path / "out"
    assert ps.main([str(capture), "--report", str(report), "--out", str(out), "--dpi", "40", "--montage", "m.png", "--montage-dpi", "40"]) == 0
    png, mont = out / f"{STEM}.png", out / "m.png"
    assert png.exists() and mont.exists()
    cap = regions_from_sigmf(capture, None)[STEM]
    rows = ps.load_rows([str(report)])[STEM]
    items = ps.stage_items(cap, rows)
    assert {it.level for it in items} == {"confirmed", "verified", "candidate", "tie", "detected"}
    assert sum(it.child for it in items) == 2 and all(it.parent is not None for it in items if it.child)
    # expected size from the layout: colour bar on the right, lanes and the wrapped legend under the panel
    leg = ps.legend_height(ps.wrap_legend(ps.stage_legend(items), 7.0, 7), 7)
    W = 1.05 + 7.0 + 0.25 + 0.55
    H = 0.3 + ps.header_height(2, False) + 4.4 + 0.05 + len(ps.LANES) * 0.13 + leg + 0.38 + 0.2
    w, h = _size(png)
    assert abs(w - W * 40) <= 1 and abs(h - H * 40) <= 1
    w, h = _size(mont)
    assert abs(w - (1.05 + 5.6 + 0.25) * 40) <= 1 and h > 4.5 * 40


def test_stage_items_legend_and_tally(capture, report):
    cap = regions_from_sigmf(capture, None)[STEM]
    items = ps.stage_items(cap, ps.load_rows([str(report)])[STEM])
    lines = dict((t.split(":")[0], t) for _, t in ps.stage_legend(items))
    assert lines["confirmed"].startswith("confirmed: FM_broadcast/stereo (1)") and "(1 sub-ch.)" in lines["confirmed"]
    assert lines["tie"] == "tie: Bluetooth_BR_EDR|Bluetooth_LE (1)"
    assert "unlabelled" in lines and "in band only (the band holds it, the track does not)" in lines
    assert lines["also present on the track"].startswith("also present on the track: hd_radio_fm verified (1), candidate (1)")
    assert "ABCD" not in " ".join(t for _, t in ps.stage_legend(items))        # identities are never drawn
    assert ps.tally_text(items).startswith("5 tracks: 1 confirmed · 1 verified · 2 candidate or tie (1 tie) · 1 unlabelled")
    # every line fits its legend once wrapped, nothing is cut
    wrapped = ps.wrap_legend(ps.stage_legend(items), 2.0, 6)
    assert " ".join(t for _, t, _ in wrapped).replace(" ", "") == " ".join(t for _, t in ps.stage_legend(items)).replace(" ", "")


def test_level_of_and_columns():
    assert ps.level_of(None) == "detected"
    assert ps.level_of({"estimate": "signal", "level": "detected"}) == "detected"
    assert ps.level_of({"estimate": "~A|B", "level": "candidate"}) == "tie"
    assert ps.level_of({"estimate": "A", "level": "confirmed"}) == "confirmed"
    assert ps.level_of({"estimate": "~A"}) == "candidate"                 # a report older than the stages
    assert ps.parse_in_band("lte_downlink:verified;lte_m:confirmed") == [("lte_downlink", "verified"), ("lte_m", "confirmed")]
    assert ps.parse_coexist('[{"identity":{"pci":95},"level":"verified","waveform":"lte_m"}]') == [("lte_m", "verified")]
    assert ps.best_level([("a", "candidate"), ("b", "confirmed")]) == "confirmed"


def test_label_mode_and_span_still_render(capture, report, tmp_path):
    out = tmp_path / "out"
    assert ps.main([str(capture), "--report", str(report), "--out", str(out), "--dpi", "30", "--colour-by", "label"]) == 0
    assert _size(out / f"{STEM}.png")[0] > 0
    out2 = tmp_path / "zoom"
    assert ps.main([str(capture), "--report", str(report), "--out", str(out2), "--dpi", "30", "--span", "stage_look=99.6:99.9"]) == 0
    assert (out2 / f"{STEM}.png").exists()


def _ledger(path, stem):
    """Entries of every kind and state at the synthetic look: a settled confirmed station with a coexisting waveform
    on the same spot, a settled split parent with a confirmed sub-channel, a parked unknown, a pending candidate, a tie."""
    led = Ledger()

    def add(off, bw, label, level, state="settled", kind="detection", parent="", channel=None):
        lo, hi = FC + off - bw / 2, FC + off + bw / 2
        e = Entry(led.new_id(), [Footprint(lo, hi, RATE / 1024)], Params(FC + off, bw), state=state, stage="measured", level=level, label=label,
                  kind=kind, parent=parent, channel=channel, look=stem, identity={"pi": "ABCD"} if level == Level.CONFIRMED else {})
        return led.add(e)
    st = add(-350e3, 40e3, "FM_broadcast/stereo", Level.CONFIRMED)
    add(-350e3, 40e3, "hd_radio_fm", Level.VERIFIED, kind="sibling", parent=st.eid)
    wide = add(300e3, 60e3, "signal", Level.DETECTED)
    add(300e3 - 24e3, 12.5e3, "LMR_800MHz_trunked/P25 phase 1 C4FM", Level.CONFIRMED, kind="child", parent=wide.eid,
        channel=(FC + 300e3 - 24e3, 12.5e3))
    add(-200e3, 30e3, "signal", Level.DETECTED, state="parked")
    add(-50e3, 20e3, "FM_broadcast", Level.CANDIDATE, state="pending")
    add(100e3, 25e3, "Bluetooth_BR_EDR|Bluetooth_LE", Level.CANDIDATE, state="parked")
    led.save(path)
    return led


def test_ledger_figure(capture, tmp_path):
    lj = tmp_path / "ledger.json"
    led = _ledger(lj, STEM)
    # also the replay.json form of tools/evaluate_live_replay.py
    rj = tmp_path / "replay.json"
    rj.write_text(json.dumps({"snapshot": {"ledger": json.loads(lj.read_text())}}))
    out = tmp_path / "out"
    for src in (lj, rj):
        assert ps.main([str(capture), "--ledger", str(src), "--out", str(out), "--dpi", "40", "--montage", "m.jpg", "--montage-dpi", "40"]) == 0
        assert (out / f"{STEM}.png").exists() and (out / "m.jpg").exists()
    es, tol = ps.load_ledger([str(lj)])
    assert len(es) == len(led)
    rows = ps.stack_rows(es, 1e3)
    sib = next(e for e in es if e.kind == "sibling")
    host = next(e for e in es if e.eid == sib.parent)
    assert rows[sib.eid] != rows[host.eid]                                 # stacked, not drawn over each other
    assert {ps.entry_kind(e) for e in es} == {"detection", "sibling", "child", "parked"}
    assert {ps.entry_level(e) for e in es} == {"confirmed", "verified", "candidate", "tie", "detected"}
    cap = regions_from_sigmf(capture, None)[STEM]
    by_fc = {round(r.fc - FC): ps.box_status(r, es, tol)[0] for r in cap["regions"]}
    assert by_fc[-350000] == "settled" and by_fc[-200000] == "parked" and by_fc[-50000] == "pending"
    text = " ".join(t for _, t in ps.ledger_legend(es))
    assert "ABCD" not in text and "[coexisting]" in text and "[sub-ch.]" in text


@pytest.fixture(scope="module")
def box_report(capture, report, tmp_path_factory):
    """The report plus a lut_boxes.csv (phase 6B): the confirmed track's two boxes at two different levels, the
    unlabelled track's first box confirmed on its own events, every other box at its track's level."""
    import shutil
    cap = regions_from_sigmf(capture, None)[STEM]
    tracks = sorted(build_tracks(cap["regions"], cap["n_frames"]), key=lambda t: t.fc)
    d = tmp_path_factory.mktemp("boxrep")
    shutil.copy(report / "lut_regions.csv", d / "lut_regions.csv")
    rows = ps.load_rows([str(report)])[STEM]
    with open(d / "lut_boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["capture", "track", "box", "t0_s", "f_lo_hz", "label", "level", "how", "contains"])
        w.writeheader()
        for t in tracks:
            r = rows[str(t.tid)]
            for k, reg in enumerate(sorted(t.regions, key=lambda x: (x.t0, x.f_lo))):
                lab, lv, how = r["estimate"], r["level"], "always-on track"
                if lv == "confirmed" and k == 1:
                    lab, lv, how = "~FM_broadcast/stereo", "candidate", "track estimate"
                cont = ""
                if lv == "detected" and k == 0:
                    lab, lv, how = "Bluetooth_BR_EDR/BR", "confirmed", "identity-linked"
                elif lv == "detected":
                    how, cont = "contains", "p25_phase1:confirmed:3"
                w.writerow({"capture": STEM, "track": t.tid, "box": k, "t0_s": round(reg.t0, 7), "f_lo_hz": round(reg.f_lo, 1),
                            "label": lab, "level": lv, "how": how, "contains": cont})
    return d


def test_box_levels_figure(capture, box_report, tmp_path):
    out = tmp_path / "out"
    assert ps.main([str(capture), "--report", str(box_report), "--box-levels", "--out", str(out), "--dpi", "40", "--montage", "m.png",
                    "--montage-dpi", "40"]) == 0
    assert (out / f"{STEM}.png").exists() and (out / "m.png").exists()
    cap = regions_from_sigmf(capture, None)[STEM]
    items = ps.stage_items(cap, ps.load_rows([str(box_report)])[STEM], ps.load_boxes([str(box_report)])[STEM])
    assert all(it.boxes is not None and len(it.boxes) == len(it.track.regions) for it in items if not it.child)
    assert ps.box_tally_text(items) == "10 boxes: 2 confirmed · 2 verified · 5 candidate or tie (2 tie) · 1 contain verified events · 0 unlabelled"
    lines = dict((t.split(":")[0], t) for _, t in ps.box_legend(items))
    assert lines["confirmed"] == "confirmed: Bluetooth_BR_EDR/BR (1), FM_broadcast/stereo (1)"
    assert lines["boxes labelled by"].startswith("boxes labelled by: always-on track (7)") and "identity-linked (1)" in lines["boxes labelled by"]
    assert "ABCD" not in " ".join(t for _, t in ps.box_legend(items))
    assert lines["contains (dashed"].endswith("confirmed (1)") and sum(len(it.contains) for it in items) == 1
    # without --box-levels the same report draws tracks as before
    assert all(it.boxes is None for it in ps.stage_items(cap, ps.load_rows([str(box_report)])[STEM]))
