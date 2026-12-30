"""The truth run's own arithmetic (phase 22T): expectations, matching, scores and intervals, and one synthetic scene with known content through file mode."""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools import truth_expect as X
from tools import truth_run as R
from tools.truth_sets import Case, prepare

DOC = Path(__file__).resolve().parents[1] / "docs/dev/truth_expectations.md"


def em(cls, f_lo, f_hi, t0=0.0, t1=0.02, **k):
    return {"cls": cls, "f_lo": f_lo, "f_hi": f_hi, "t0": t0, "t1": t1, **k}


def test_the_page_and_the_code_name_the_same_classes():
    named = set(re.findall(r"`([A-Za-z0-9_]+)`", DOC.read_text()))
    assert set(X.CLASSES) <= named
    for c in X.CLASSES:
        X.expect(em(c, 2440e6, 2441e6))


@pytest.mark.parametrize("e, known, ceiling", [
    (em("QPSK", 5170e6, 5190e6), False, "detected"),
    (em("802_11ax", 5170e6, 5190e6, packet_s=1e-3), True, "verified"),
    (em("802_11ax", 5170e6, 5190e6, t1=3e-3, packet_s=1e-3), True, "verified"),
    (em("802_11ax", 5177e6, 5197e6, packet_s=1e-3), True, "candidate"),                      # 7 MHz off the raster
    (em("802_11ax", 1990e6, 2010e6, packet_s=1e-3), False, "detected"),
    (em("LTE", 1940e6, 1950e6), True, "verified"), (em("LTE", 1940e6, 1950e6, t1=0.01), True, "candidate"), (em("LTE", 2050e6, 2060e6), False, "detected"),
    (em("wifi_a", 2447e6, 2451e6, clock=0.25), True, "candidate"), (em("wifi_a", 2450e6, 2454e6, clock=0.25), True, "confirmed"), (em("wifi_a", 2683e6, 2687e6, clock=0.25), False, "detected"),
    (em("Bluetooth", 2440e6, 2441e6, var="Bluetooth_br_dh1"), True, "verified"), (em("wifi_cut", 2452e6, 2472e6, t1=10.2e-6), True, "candidate"), (em("EMISignal1", 5790e6, 5810e6), False, "detected")])
def test_ceilings(e, known, ceiling):
    x = X.expect(e)
    assert (x.known, x.ceiling) == (known, ceiling)


def test_judging_a_label():
    wifi, none, ism = X.expect(em("wifi_g", 2432e6, 2452e6)), X.unknown("x"), X.expect(em("SSM", 914.9e6, 915.1e6))
    assert X.judge(wifi, "confirmed", "wifi_ofdm_80211ag", "wifi_2g4", "WiFi_2.4GHz/OFDM") == "hard right"
    assert X.judge(wifi, "verified", "wifi_ht_80211n", "wifi_2g4", "~WiFi_2.4GHz") == "kin"
    assert X.judge(wifi, "candidate", "", "bluetooth_le|wifi_2g4", "~a|b") == "guess right"
    assert X.judge(wifi, "verified", "bluetooth_classic", "bluetooth_classic", "~x") == "wrong soft"
    assert X.judge(none, "detected", "", "", "signal") == "open"
    assert X.judge(none, "confirmed", "wifi_ofdm_80211ag", "wifi_2g4", "WiFi_2.4GHz/OFDM") == "wrong hard"
    assert X.judge(ism, "candidate", "", "ism_900_generic", "~ISM_900MHz_device") == "band"


def test_judging_a_drone_link():
    mp1 = X.expect(em("drone_MP1", 2408e6, 2467e6))
    up = "Drone_control_video_OFDM/DJI_OcuSync_%d_uplink"
    assert X.judge(mp1, "verified", "dji_ocusync_uplink", "drone_link_ofdm", up % 1) == "soft right"
    assert X.judge(mp1, "verified", "dji_ocusync_uplink", "drone_link_ofdm", up % 2) == "wrong soft"                # another generation
    assert X.judge(mp1, "confirmed", "dji_droneid_ocusync", "drone_link_ofdm", "x") == "hard right"
    assert X.judge(mp1, "verified", "dji_lightbridge_link", "drone_link_ofdm", "x/DJI_Lightbridge") == "wrong soft"
    assert X.judge(mp1, "confirmed", "bluetooth_classic", "bluetooth_classic", "Bluetooth_BR_EDR") == "ambient"
    assert X.judge(mp1, "candidate", "", "wifi_2g4", "~WiFi_2.4GHz") == "ambient"
    assert X.judge(X.expect(em("drone_DIS", 2408e6, 2467e6)), "confirmed", "wifi_ht_80211n", "wifi_2g4", "WiFi_2.4GHz/HT") == "hard right"


def test_a_tie_names_all_its_records():
    assert set(R.entries_of("~Bluetooth_BR_EDR|Bluetooth_LE", "bluetooth_le").split("|")) == {"bluetooth_classic", "bluetooth_le"}


def test_matching():
    truth = np.array([[0, 1, 0, 10], [0, 1, 20, 30], [2, 3, 0, 10]], float)
    boxes = np.array([[0.1, 0.3, 1, 9],       # inside the first
                      [0, 1, 6, 16],          # 4 of 10 inside: on nothing
                      [0, 1, 0, 30],          # covers two
                      [1.2, 1.8, 0, 10],      # between
                      [1.9, 3.1, -1, 11],
                      [2.1, 2.2, -10, 20]], float)    # a short piece drawn three times too wide
    assert R.match(boxes, truth) == [[0], [], [0, 1], [], [2], [2]]
    assert R.match(boxes, np.zeros((0, 4))) == [[]] * 6


def row(t0, t1, lo, hi, level="detected", waveform="", entry="", label="signal"):
    return {"t0_s": t0, "t1_s": t1, "f_lo_hz": lo, "f_hi_hz": hi, "level": level, "waveform": waveform, "entry": entry, "label": label, "how": "own events", "confidence": "", "log10_pfa": "",
            "integrity_bits": "", "evidence": "", "annotation": ""}


def test_scores_of_a_case():
    c = Case("a", "scene", Path("x"), "cf32_le", 1e8, 5190e6, [{"cls": "802_11ax", "t0": 0.0, "t1": 0.02, "f_off_lo": -20e6, "f_off_hi": 0.0, "packet_s": 1e-3},
                                                              {"cls": "QPSK", "t0": 0.0, "t1": 0.02, "f_off_lo": 5e6, "f_off_hi": 25e6}, {"cls": "BPSK", "t0": 0.03, "t1": 0.05, "f_off_lo": 5e6, "f_off_hi": 25e6}], "rec", 20.0)
    rows = [row(0.0, 0.01, 5170e6, 5190e6), row(0.01, 0.02, 5171e6, 5190e6, "confirmed", "wifi_he_80211ax", "wifi_5g", "WiFi_5GHz/HE_ax"),
            row(0.0, 0.02, 5195e6, 5215e6, "verified", "wifi_he_80211ax", "wifi_5g", "~WiFi_5GHz"), row(0.06, 0.07, 5195e6, 5215e6, "confirmed", "wifi_he_80211ax", "wifi_5g", "WiFi_5GHz")]
    e, b = R.score_case(c, rows, "detector")
    assert [x["outcome"] for x in e] == ["hard right", "wrong soft", "missed"]
    assert [x["outcome"] for x in b] == ["open", "hard right", "wrong soft", "wrong hard"]
    assert b[3]["cls"] == "no truth" and e[0]["iou"] == pytest.approx(0.976, abs=1e-3) and e[0]["d_lo"] == 487179
    s = [{k: str(v) for k, v in x.items()} for x in e], [{k: str(v) for k, v in x.items()} for x in b]
    n = R.four_numbers(*s)
    assert (n["hard labels right"]["k"], n["hard labels right"]["n"]) == (1, 2)
    assert (n["soft labels right (verified)"]["k"], n["known waveforms found"]["k"]) == (0, 1)
    assert (n["unknown left without a name"]["k"], n["unknown left without a name"]["n"]) == (0, 1)              # the missed one is not "left unknown"


def test_the_interval_is_over_recordings():
    rows = [{"recording": str(i % 10), "ok": i % 10 < 5} for i in range(1000)]
    d = R.interval(rows, lambda r: r["ok"])
    assert d["share"] == 0.5 and d["lo"] < 0.3 and d["hi"] > 0.7                  # ten recordings, not a thousand boxes
    assert R.interval(rows[:3], lambda r: True)["lo"] == pytest.approx(0.05 ** (1 / 3), abs=1e-4)


def scene(folder: Path) -> None:
    """802.11a frames at 5180 MHz and, at the same times, QPSK at 5200 MHz, 25 dB over the noise in 20 MHz, at 40 MSps."""
    from scipy.signal import firwin, lfilter

    from nacw.core import registry
    rng = np.random.default_rng(5)
    tx = registry.synth("wifi_ofdm_80211ag")
    x, _ = tx.frames(rng)
    x = np.asarray(x, np.complex64)[: int(0.02 * 20e6)]
    x /= np.sqrt(np.mean(np.abs(x[np.abs(x) > 0]) ** 2))
    n = 1 << 21
    up = np.zeros(n, np.complex64)
    y = np.zeros(2 * len(x), np.complex64)
    y[::2] = 2 * x
    y = lfilter(firwin(129, 0.5), 1, y)
    a = int(0.004 * 40e6)
    up[a: a + len(y)] = y
    t = np.arange(n) / 40e6
    out = up * np.exp(-2j * np.pi * 10e6 * t)
    s = np.exp(0.5j * np.pi * rng.integers(0, 4, n // 4 + 1))
    q = np.zeros(n, complex)
    q[::4] = s[: len(q[::4])]
    q = lfilter(firwin(65, 0.27), 1, q) * 4 / np.sqrt(2)
    on = (t >= 0.004) & (t < 0.024)
    out = out + np.where(on, q, 0) * np.exp(2j * np.pi * 10e6 * t)
    out = out + 0.056 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    folder.mkdir(parents=True, exist_ok=True)
    out.astype(np.complex64).tofile(folder / "s.sigmf-data")
    (folder / "s.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": 40e6}, "captures": [{"core:sample_start": 0, "core:frequency": 5190e6}], "annotations": []}))
    (folder / "s.truth.json").write_text(json.dumps({"snr": 25.0, "truth": [
        {"cls": "wifi_a", "t0": a / 40e6, "t1": (a + len(y)) / 40e6, "f_off_lo": -18.5e6, "f_off_hi": -1.5e6}, {"cls": "QPSK", "t0": 0.004, "t1": 0.024, "f_off_lo": 3.5e6, "f_off_hi": 16.5e6}]}))


def test_a_scene_with_known_content_through_file_mode(tmp_path):
    scene(tmp_path / "set")
    assert R.main(["run", "folder", "--path", str(tmp_path / "set"), "--work", str(tmp_path / "w"), "--cpu"]) == 0
    assert R.main(["score", "--path", str(tmp_path / "set"), "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 0
    assert R.main(["tables", "--out", str(tmp_path / "o")]) == 0
    e = list(csv.DictReader(open(tmp_path / "o" / "emissions.csv")))
    assert [x["outcome"] for x in e][0] == "hard right" and e[1]["worst"] not in ("verified", "confirmed")
    assert "Wrong confirmed labels" in (tmp_path / "o" / "tables.md").read_text()
    kept = next((tmp_path / "w" / "out").rglob("lut_regions.csv")).read_text().splitlines()[0]
    assert not set(kept.split(",")) & set(R.DROP) and not list((tmp_path / "w" / "in").rglob("*.sigmf-data"))


def test_a_cut_is_the_piece_that_was_asked_for(tmp_path):
    x = (np.arange(1000) + 0j).astype(np.complex128)
    x.tofile(tmp_path / "r.bin")
    c = Case("cut", "x", tmp_path / "r.bin", "cf64_le", 1e3, 0.0, [], start=100, count=50)
    prepare(c, tmp_path / "in")
    y = np.fromfile(tmp_path / "in" / "cut.sigmf-data", np.complex64)
    assert len(y) == 50 and y[0] == 100 and c.seconds == 0.05


def test_a_run_another_process_is_doing_is_left_to_it(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys
    done = []
    monkeypatch.setattr(R, "run_locked", lambda *a: done.append(a[4]) or {"rc": 0})
    (tmp_path / "locks").mkdir()
    hold = subprocess.Popen([sys.executable, "-c", "import fcntl, sys; f = open(sys.argv[1], 'w'); fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); sys.stdin.read()", str(tmp_path / "locks/s_truth_1_a.lock")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert hold.stdout.readline() == "held\n"
    assert R.run_group([], tmp_path, "truth", True, "s/truth/1/a").get("skipped") and "skipped" in capsys.readouterr().out
    assert R.run_group([], tmp_path, "truth", True, "s/truth/1/b") == {"rc": 0}
    hold.kill()
    hold.wait()
    assert R.run_group([], tmp_path, "truth", True, "s/truth/1/a") == {"rc": 0} and done == ["s/truth/1/b", "s/truth/1/a"]


def test_the_two_modes_of_the_command_never_share_a_folder(tmp_path, monkeypatch):
    """The pinned floors were measured in quick mode: that is what the harness runs unless it is told otherwise. Runs of the default lie apart, and each run.json says its mode."""
    case = SimpleNamespace(set="s", name="a", fc=1e9, rate=1e6, seconds=1.0, truth=[])
    monkeypatch.setitem(R.SETS, "oracle", lambda **k: [case])
    monkeypatch.setattr(R, "group_size", lambda name: 1)
    monkeypatch.setattr(R, "prepare", lambda c, src, boxes: src.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(R, "trim", lambda out: None)
    ran = []

    def run(cmd, **k):
        ran.append(cmd[cmd.index("classify"):])
        out = Path(cmd[cmd.index("--report-dir") + 1])
        if "--quick" not in cmd:
            (out / "run.json").write_text(json.dumps({"tool": "nacw classify"}))      # as the command does
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(R.subprocess, "run", run)
    for more in ([], ["--mode", "default"], ["--thorough"], []):
        assert R.main(["run", "oracle", "--work", str(tmp_path), "--cpu", *more]) == 0
    assert len(ran) == 2 and "--quick" in ran[0] and "--attempt-decode" in ran[0] and "--quick" not in ran[1]
    got = {p.parent.relative_to(tmp_path / "out").as_posix(): json.loads(p.read_text()) for p in (tmp_path / "out").rglob("run.json")}
    assert {k: v["mode"] for k, v in got.items()} == {"oracle/truth/1000/a": "quick", "oracle/truth_default/1000/a": "default"} and all(v["cases"] == ["a"] for v in got.values())
    assert [R.mode_of(x) for x in ({}, {"options": []}, {"options": ["--thorough"]})] == ["quick", "quick", "default"]


def test_a_run_cut_off_after_the_command_wrote_its_own_file_is_done_again(tmp_path, monkeypatch):
    out = tmp_path / "out" / "s" / "truth" / "1" / "a"
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"tool": "nacw classify"}))
    monkeypatch.setattr(R, "prepare", lambda *a: (_ for _ in ()).throw(RuntimeError("runs")))
    with pytest.raises(RuntimeError, match="runs"):
        R.run_locked([SimpleNamespace(truth=[], name="a")], tmp_path, "truth", True, "s/truth/1/a", "quick")


def test_scoring_reads_the_set_as_the_run_did_and_lists_what_is_not_in_it(tmp_path, monkeypatch, capsys):
    """A run keeps how its cases were drawn (--n, --select, --path, --fc). Scoring a work folder whose runs were drawn differently from the call's own choice ended in a
    KeyError (2026-12-30, a device run of five sets): now each run's set is read as the run read it, and a recording that is not in it is listed, not an error."""
    asked = []

    def cases(**kw):
        asked.append(kw)
        return [SimpleNamespace(name=n) for n in (("eq_a", "eq_b") if kw.get("select") == "eq" else ("a",))]
    monkeypatch.setitem(R.SETS, "oracle", cases)
    monkeypatch.setattr(R, "score_case", lambda c, rows, boxes, mode="": ([{"recording": c.name, "boxes": boxes, "rows": len(rows)}], []))
    for tag, info in (("new", {"cases": ["eq_a", "eq_b"], "chosen": {"select": "eq"}}), ("old", {"cases": ["a", "gone"]}), ("cut", None)):
        d = tmp_path / "out" / "oracle" / "truth" / "1000" / tag
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"tool": "nacw classify"} if info is None else {"set": "oracle", "boxes": "truth", "fc": 1e9, **info}))
        (d / "lut_boxes.csv").write_text("capture,label\neq_a,x\n")
    assert R.main(["score", "--work", str(tmp_path), "--out", str(tmp_path / "s")]) == 0
    with open(tmp_path / "s" / "emissions.csv", newline="") as f:
        got = {r["recording"]: r["rows"] for r in csv.DictReader(f)}
    assert got == {"eq_a": "1", "eq_b": "0", "a": "0"}
    assert {"select": "eq"} in asked and {"fc": 1e9} in asked
    out = capsys.readouterr().out
    assert "2 runs" in out and "NOT SCORED: 1 recordings" in out and "gone" in out


def test_a_recording_the_detector_makes_no_frame_of_is_listed_and_the_others_run(tmp_path, monkeypatch, capsys):
    """The detector's script ends in an error on a recording shorter than one of its frames, which ended the whole run (2026-12-30). The others of the group are run and
    run.json names the ones without a mask; a group of nothing else is no run and no error."""
    cs = [SimpleNamespace(set="s", name=n, fc=1e9, rate=1e6, seconds=1.0, truth=[]) for n in "ab"]
    monkeypatch.setattr(R, "prepare", lambda c, src, boxes: src.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(R, "trim", lambda out: None)
    ran = []
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(R, "detect", lambda cases, work, device: ["b"])
    info = R.run_locked(cs, tmp_path, "detector", True, "s/detector/1000/g", "quick", {"n": 2})
    assert (info["cases"], info["no_mask"], info["chosen"]) == (["a"], ["b"], {"n": 2}) and len(ran) == 1
    assert json.loads((tmp_path / "out" / "s" / "detector" / "1000" / "g" / "run.json").read_text())["no_mask"] == ["b"]
    assert not (tmp_path / "in" / "s_detector_1000_g" / "b").exists() and "no frame of 1 of 2" in capsys.readouterr().out
    monkeypatch.setattr(R, "detect", lambda cases, work, device: ["a", "b"])
    assert R.run_locked(cs, tmp_path, "detector", True, "s/detector/1000/h", "quick") == {"rc": 0, "cases": [], "no_mask": ["a", "b"]}
    assert len(ran) == 1 and not (tmp_path / "out" / "s" / "detector" / "1000" / "h").exists()
