"""End to end on a synthetic 50 MSps look of 902-928 MHz (tools/wave3g_scene.py): a hopping Gridstream network with one frame a channel and no box drawn on any, its neighbours and a comb of lines.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
import csv

from tools import wave3g_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    wave3g_scene.build(tmp_path / "x")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    es = list(csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv")))
    hops = {float(e["fc_hz"]): e for e in es if e["waveform"] == "landis_gyr_gridstream_900"}
    assert sorted(hops) == sorted(wave3g_scene.HOPS)
    assert all(e["level"] == "confirmed" and e["estimate"] == "ISM_900MHz_device/Gridstream" for e in hops.values())       # one frame a channel: together
    rows = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    for w, f, _ in wave3g_scene.SCENE:
        on = [r for r in rows if float(r["f_lo_hz"]) <= f <= float(r["f_hi_hz"])]
        assert any(r["waveform"] == w and r["level"] in ("verified", "confirmed") for r in on), (w, f, sorted({(r["label"], r["level"]) for r in on}))
        assert not [r for r in on if r["waveform"] not in ("", w) and r["level"] in ("verified", "confirmed")], (w, f)
