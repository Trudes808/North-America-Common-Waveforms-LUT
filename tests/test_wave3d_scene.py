"""A small synthetic look with the aviation waveforms among others (tools/wave3d_scene.py) through file mode: each emitter reaches its level at its own channel, and nothing verifies as another.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    vhf = [("air_band_voice", 124.35e6, None), ("acars_vhf", 131.55e6, None), ("vdl2_136975", 136.975e6, None), ("dmr", 158.4e6, None)]
    nav = [("ssr_interrogation_1030", 1030e6, None), ("dme", 1041e6, None), ("dme", 1019e6, "beacon")]
    want = {"air_band_voice": 2, "acars_vhf": 3, "vdl2_136975": 3, "dmr": 3, "ssr_interrogation_1030": 3, "dme": 2}
    rank = {"candidate": 1, "verified": 2, "confirmed": 3}
    for fc, scene, seconds in ((140e6, vhf, 1.0), (1035e6, nav, 0.2)):
        d = tmp_path / f"{fc / 1e6:.0f}"
        wave3c_scene.build(d / "x", 50e6, fc, seconds, 24.0, scene=scene, name="wave3d_scene")
        main(["classify", "--quick", str(d / "x"), "--no-write", "--report-dir", str(d / "r"), "--quiet", "--attempt-decode"])
        got = [(r["waveform"], float(r["fc_hz"]), rank.get(r["level"], 0)) for n in ("lut_emitters.csv",) for r in csv.DictReader(open(d / "r" / n))]
        got += [(r["waveform"], 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])), rank.get(r["level"], 0)) for r in csv.DictReader(open(d / "r" / "lut_boxes.csv"))]
        for w, f, _ in scene:
            assert max((k for x, g, k in got if x == w and abs(g - f) < 0.4e6), default=0) >= want[w], (w, f, sorted(set(got)))
        for x, g, k in got:
            assert k < 2 or any(x == w and abs(g - f) < 0.4e6 for w, f, _ in scene), (x, g, k)
