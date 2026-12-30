"""A small synthetic look (tools/wave3f_scene.py) through file mode: the ATSC 3.0 station between two ATSC 1.0 stations is confirmed on its own channel, its neighbours stay ATSC 1.0, the LTE carrier LTE.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene, wave3f_scene


def test_each_station_on_its_own_channel(tmp_path):
    from nacw.cli import main
    wave3c_scene.build(tmp_path / "x", wave3f_scene.RATE, wave3f_scene.CENTRE, 0.25, 18.0, scene=wave3f_scene.SCENE, name="wave3f_scene")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    got = {(r["waveform"], round(float(r["fc_hz"]) / 1e6, 1)): r["level"] for r in csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv"))}
    tv = {k: v for k, v in got.items() if k[0] in ("atsc_tv", "atsc3_tv")}
    assert tv.pop(("atsc3_tv", 575.0)) == "confirmed", got
    assert set(tv) == {("atsc_tv", 569.0), ("atsc_tv", 581.0)} and set(tv.values()) <= {"verified", "confirmed"}, got
    assert any(w == "lte_downlink" for w, _ in got), got
    boxes = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    for b in boxes:                                       # no box says ATSC 3.0 outside its channel
        if b["waveform"] == "atsc3_tv":
            assert float(b["f_hi_hz"]) > 572e6 and float(b["f_lo_hz"]) < 578e6
