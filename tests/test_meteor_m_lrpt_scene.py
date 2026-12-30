"""Synthetic looks with the LRPT downlink among its neighbours, through file mode and the live loop: each emitter reaches its level at its own channel, and nothing verifies as another.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    scene = [("air_band_voice", 124.35e6, None), ("vdl2_136975", 136.65e6, None), ("meteor_m_lrpt", 137.1021e6, "QPSK"), ("meteor_m_lrpt", 137.8979e6, "OQPSK"), ("dmr", 158.4e6, None)]
    want = {"air_band_voice": 2, "vdl2_136975": 3, "meteor_m_lrpt": 3, "dmr": 3}
    rank = {"candidate": 1, "verified": 2, "confirmed": 3}
    wave3c_scene.build(tmp_path / "x", 50e6, 140e6, 1.0, 20.0, scene=scene, name="lrpt_scene")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    got = [(r["waveform"], float(r["fc_hz"]), rank.get(r["level"], 0)) for r in csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv"))]
    boxes = [(r["waveform"], 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])), rank.get(r["level"], 0), r["label"]) for r in csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv"))]
    got += [b[:3] for b in boxes]
    for w, f, _ in scene:
        assert max((k for x, g, k in got if x == w and abs(g - f) < 0.1e6), default=0) >= want[w], (w, f, sorted(set(got)))
    for x, g, k in got:
        assert k < 2 or any(x == w and abs(g - f) < 0.1e6 for w, f, _ in scene), (x, g, k)
    assert {b[3].lstrip("~") for b in boxes if b[0] == "meteor_m_lrpt"} == {"VHF_satellite_137/Meteor_LRPT"}


def test_the_live_loop_finds_both_channels_under_one_box(tmp_path):
    from nacw.core.library import load_library
    from nacw.core.types import Level
    from tests.test_emitters import recording
    from tests.test_live_emitters import capture, held, live_run
    fc, want = 138.5e6, [137.1021e6, 137.8979e6]
    p = recording(tmp_path, "meteor_m_lrpt", fc, [("meteor_m_lrpt", f, 124e3) for f in want])
    live = live_run(capture(p, fc, [(f - 70e3, f + 70e3) for f in want]), load_library(), loops=2)
    got = held(live, "meteor_m_lrpt")
    assert len(got) == 2 and all(e.level == Level.CONFIRMED and abs(e.fc - f) < 6e3 for e, f in zip(got, want)), got
    assert live.labels[max(live.labels)].label.lstrip("~").startswith("VHF_satellite_137")
