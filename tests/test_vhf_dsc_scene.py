"""A small synthetic look at the marine band through file mode: a call on channel 70 is confirmed at its channel, beside voice on another channel and AIS, and nothing else is.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene


def test_a_call_in_a_look(tmp_path):
    from nacw.cli import main
    scene = [("vhf_dsc_ch70", 156.525e6, None), ("lmr_analog_nbfm", 156.8e6, None), ("ais", 161.975e6, None)]
    wave3c_scene.build(tmp_path / "x", 50e6, 168e6, 1.0, 22.0, scene=scene, name="marine_scene")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    es = list(csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv")))
    bs = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    got = [(r["waveform"], float(r["fc_hz"]), r["level"], r["estimate"]) for r in es]
    got += [(r["waveform"], 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])), r["level"], r["label"]) for r in bs]
    dsc = [g for g in got if g[0] == "vhf_dsc_ch70" and g[2] in ("verified", "confirmed")]
    assert dsc and all(abs(f - 156.525e6) < 0.1e6 for _, f, _, _ in dsc) and any(lv == "confirmed" and "/DSC" in s for _, _, lv, s in dsc), got
    assert any(w == "ais" and lv == "confirmed" for w, _, lv, _ in got)
