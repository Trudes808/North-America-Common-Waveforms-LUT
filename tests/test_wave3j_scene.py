"""End to end on a synthetic 100 MSps look of the 2.4 GHz band (tools/wave3j_scene.py): links of small aircraft beside Wi-Fi, Bluetooth and 802.15.4, each at its own level, none taking another's boxes.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
import csv

from tools import wave3j_scene


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    wave3j_scene.build(tmp_path / "x")
    main(["classify", "--quick", str(tmp_path / "x"), "--no-write", "--report-dir", str(tmp_path / "r"), "--quiet", "--attempt-decode"])
    rows = [r for r in csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")) if r["level"] in ("verified", "confirmed")]
    es = list(csv.DictReader(open(tmp_path / "r" / "lut_emitters.csv")))
    for w, f, _ in wave3j_scene.SCENE:
        on = [r for r in rows if float(r["f_lo_hz"]) <= f <= float(r["f_hi_hz"])]
        got = {r["waveform"] for r in on} | {e["waveform"] for e in es if abs(float(e["fc_hz"]) - f) < 2.1e6}
        if w == "expresslrs_2g4":                                    # LoRa packets at its interval: a best guess, never more
            guess = [r for r in csv.DictReader(open(tmp_path / "r" / "lut_boxes.csv")) if float(r["f_lo_hz"]) <= f <= float(r["f_hi_hz"]) and "ExpressLRS" in r["label"]]
            assert w not in got and guess and all(r["level"] == "candidate" for r in guess)
            continue
        assert w in got or (w == "drone_wifi_link" and "wifi_ofdm_80211ag" in got), (w, f, sorted(got))
    drones = {e["waveform"] for e in es if e["waveform"].startswith("dji_")}
    assert drones == {w for w, _, _ in wave3j_scene.SCENE if w.startswith("dji_")}
