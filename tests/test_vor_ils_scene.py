"""A small synthetic look over 106 to 116 MHz through file mode: a VOR, two localizers and an FM station side by side, each at its level on its own channel, and nothing verifies as another.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    scene = [("vor", 113.5e6, None), ("ils_localizer", 110.3e6, None), ("ils_localizer", 109.55e6, None), ("vor", 109.2e6, None), ("fm_broadcast", 107.3e6, None)]
    rank = {"candidate": 1, "verified": 2, "confirmed": 3}
    wave3c_scene.build(tmp_path / "x", 10e6, 110.7e6, 0.6, 24.0, scene=scene, name="vor_ils_scene")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    em = [(r["waveform"], float(r["fc_hz"]), rank.get(r["level"], 0)) for r in csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv"))]
    boxes = [(r["waveform"], 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])), rank.get(r["level"], 0)) for r in csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv"))]
    for w, f, _ in scene:
        assert max((k for x, g, k in em + boxes if x == w and abs(g - f) < 30e3), default=0) >= 2, (w, f, sorted(set(em)), sorted(set(boxes))[:20])
    for x, g, k in em + boxes:
        assert k < 2 or any((x == w or (x, w) == ("hd_radio_fm", "fm_broadcast")) and abs(g - f) < 0.2e6 for w, f, _ in scene), (x, g, k)
        assert x not in ("vor", "ils_localizer") or k <= 2
