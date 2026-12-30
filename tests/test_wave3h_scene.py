"""End to end on a synthetic 100 MSps look of 2.4 GHz (tools/wave3h_scene.py): the ids of wave 3H beside Wi-Fi, Bluetooth and 802.15.4, each at its own channel and nothing as anything else.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
import csv

from tools import wave3h_scene

CEILING = {"microwave_oven": "verified"}


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    wave3h_scene.build(tmp_path / "x")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    es = list(csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv")))
    rows = list(csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")))
    new = ("nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", "microwave_oven")
    for w, f, _ in wave3h_scene.SCENE:
        if w in new:
            here = [e for e in es if e["waveform"] == w and abs(float(e["fc_hz"]) - f) <= (15e6 if w == "microwave_oven" else 0.6e6)]
            assert here and here[0]["level"] == CEILING.get(w, "confirmed"), (w, f, [(e["waveform"], e["fc_hz"], e["level"]) for e in es])
        on = [r for r in rows if float(r["f_lo_hz"]) <= f <= float(r["f_hi_hz"]) and float(r["f_hi_hz"]) - float(r["f_lo_hz"]) < 30e6]
        if w == "microwave_oven":                                  # a box holds one on-period, which proves nothing alone: the boxes keep the label as an estimate, the emitter is verified
            assert any(r["label"] == "~Microwave_oven" for r in on) and not any(r["level"] in ("verified", "confirmed") for r in on)
            continue
        assert any(r["waveform"] == w and r["level"] in ("verified", "confirmed") for r in on), (w, f, sorted({(r["label"], r["level"], r["how"]) for r in on}))
    for e in es:                                                  # nothing at a channel where the scene has nothing of the kind
        if e["waveform"] in new:
            assert any(w == e["waveform"] and abs(float(e["fc_hz"]) - f) <= (22e6 if w == "microwave_oven" else 1.1e6) for w, f, _ in wave3h_scene.SCENE), e
