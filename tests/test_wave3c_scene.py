"""End to end on a synthetic wide look (tools/wave3c_scene.py): the land-mobile and ISM 900 waveforms of wave 3C among their neighbours, 50 MSps off centre, from the file to the labels.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
import csv

from tools import wave3c_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    scene = [("nxdn", 857.0125e6, "9600"), ("p25_phase2_tdma_outbound", 859.4625e6, None), ("p25_phase1", 861.0125e6, None),
             ("wisun_sun_fsk_900", 903.0e6, "50k"), ("zwave_908", 908.41e6, "R2"), ("itron_ert", 912.6e6, None), ("zwave_908", 916.0e6, "R3")]
    want = {"nxdn": 3, "p25_phase2_tdma_outbound": 3, "p25_phase1": 3, "wisun_sun_fsk_900": 3, "zwave_908": 2, "itron_ert": 2}
    rank = {"": 0, "candidate": 1, "verified": 2, "confirmed": 3}
    for fc, part in ((870.0e6, scene[:3]), (897.0e6, scene[3:])):
        d = tmp_path / f"{fc / 1e6:.0f}"
        wave3c_scene.build(d / "x", 50e6, fc, 0.4, 20.0, scene=part)
        main(["classify", "--quick", str(d / "x"), "--no-write", "--report-dir", str(d / "r"), "--quiet", "--attempt-decode"])
        rows = list(csv.DictReader(open(d / "r" / "lut_boxes.csv")))
        for w, f, _ in part:
            on = [r for r in rows if float(r["f_lo_hz"]) <= f <= float(r["f_hi_hz"])]
            best = max((rank.get(r["level"], 0) for r in on if r["waveform"] == w), default=0)
            assert best >= want[w], (w, f, sorted({(r["label"], r["level"]) for r in on}))
            assert not [r for r in on if r["waveform"] not in ("", w) and rank.get(r["level"], 0) >= 2], (w, f)


