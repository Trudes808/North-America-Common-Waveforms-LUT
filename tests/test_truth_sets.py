"""The labelled data sets as a standing test: a fixed part of them through file mode (and the drones through the channel search), held against the pinned table tests/data/truth_floor.csv. It fails when a class's
share of right names at verified or confirmed falls below its floor, or when a wrong name at these levels appears that is not known (tools/truth_score.py, KNOWN).

The small part takes a few minutes on NumPy and runs where the sets are ($NACW_TRUTH_DATA, default /srv/shared/Datasets; else it is skipped). NACW_SLOW_REAL=1 adds the slow part. The whole of it, hours:
tools/truth_run_all.sh. No sample of any set is in this repository; tests/data/truth_recordings.csv names what is used."""
from __future__ import annotations

import csv
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import truth_score as S
from tools import truth_wisig as W
from tools.truth_sets import ROOT

HERE = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ the arithmetic
def row(**k):
    return {**dict.fromkeys(S.COLS, "0"), "set": "s", "boxes": "truth", "fc_mhz": "915.0", "cls": "c", **{a: str(b) for a, b in k.items()}}


def pinned(**k):
    return {"scope": "small", "set": "s", "boxes": "truth", "fc_mhz": "915.0", "cls": "c", "recordings": "20", "n": "20", "found": "16", "confirmed": "0", "floor": "0.75", "false_max": "0", "known_false": "0", **{a: str(b) for a, b in k.items()}}


def test_a_share_below_its_floor_fails():
    assert S.compare([row(n=20, verified=15)], [pinned()])[0] == []
    bad, _ = S.compare([row(n=20, verified=14)], [pinned()])
    assert len(bad) == 1 and "the floor is 0.750" in bad[0]


def test_a_false_name_fails_unless_it_is_known():
    assert "1 false names" in S.compare([row(n=20, verified=20, false=1)], [pinned()])[0][0]
    bad, say = S.compare([row(n=20, verified=20, false=1)], [pinned(known_false=1)])
    assert bad == [] and "1 known" in say[0]
    assert S.compare([row(n=20, verified=20, false=2)], [pinned(known_false=1)])[0]
    assert S.compare([row(cls="new", n=3, false=1)], [pinned()])[0]                    # a class nobody pinned


def test_what_was_not_run_is_said():
    bad, say = S.compare([], [pinned()])
    assert bad == [] and say == ["not run: s truth 915.0 c"]


def test_the_margin():
    assert [S.floor_of(k, n) for k, n in ((0, 5), (1, 1), (2, 2), (3, 3), (1, 5), (20, 20), (16, 20))] == [0, 1, 1, 0.666, 0.2, 0.95, 0.75]


def test_wrong_generations_count_as_false_names():
    b = {"set": "s", "boxes": "truth", "fc_mhz": "1", "cls": "c", "level": "verified", "outcome": "kin"}
    assert S.card([], [b])[0]["false"] == 1 and S.card([], [{**b, "level": "candidate"}])[0]["false"] == 0


# ------------------------------------------------------------------------------------------------ WiSig's pickles
class Harm:
    def __reduce__(self):
        return (os.getenv, ("HOME",))


def test_a_pickle_that_names_anything_else_is_refused(tmp_path):
    p = tmp_path / "x.pkl"
    p.write_bytes(pickle.dumps({"data": [Harm()]}))
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        W.read(p)
    p.write_bytes(b"cbuiltins\neval\n(V1\ntR.")
    with pytest.raises(pickle.UnpicklingError, match="refused: builtins.eval"):
        W.read(p)


def test_the_converter_runs_isolated_and_writes_plain_arrays(tmp_path):
    day = tmp_path / "in/pkl_wifi_2021_01_01"
    day.mkdir(parents=True)
    x = [np.random.default_rng(k).normal(size=(3 + k, 256, 2)) for k in range(3)]
    (day / "dataset_a.pkl").write_bytes(pickle.dumps({"data": x, "node_list": ["name-1", "name-2", "name-3"]}, protocol=3))
    r = subprocess.run([sys.executable, "-I", str(HERE / "tools/truth_wisig.py"), str(tmp_path / "in"), str(tmp_path / "out"), "--packets", "100"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    y = np.load(next((tmp_path / "out").glob("*.npy")))
    assert y.shape == (12, 256) and np.allclose(y[3], x[1][0][:, 0] + 1j * x[1][0][:, 1], atol=1e-6)
    assert "name-" not in r.stdout + (tmp_path / "out/index.json").read_text()


# ------------------------------------------------------------------------------------------------ the sets
def run_and_compare(scope: str, tmp_path) -> None:
    if not S.FLOOR.exists():
        pytest.skip("no pinned table")
    assert S.run_scope(scope, tmp_path / "work", tmp_path / "out") == 0
    S.main(["card", "--out", str(tmp_path / "out"), "--direct", str(tmp_path / "work/direct")])
    with open(tmp_path / "out/scorecard.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    floor = [f for f in S.rows_of(S.FLOOR) if f["scope"] == scope]
    bad, say = S.compare(rows, floor)
    assert not bad, "\n".join(bad)
    assert not [s for s in say if s.startswith("not run")], say


def test_every_pinned_recording_has_a_place():
    recs = S.rows_of(S.RECORDINGS)
    if not recs:
        pytest.skip("no list of recordings")
    assert {r["set"] for r in recs} >= {f["set"] for f in S.rows_of(S.FLOOR)}
    assert not [r for r in recs if "/home" in r["folder"] or "X310" in r["folder"]]


@pytest.mark.data
@pytest.mark.skipif(not ROOT.is_dir(), reason="the labelled data sets are not on this machine")
def test_the_small_part(tmp_path):
    run_and_compare("small", tmp_path)


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif(not ROOT.is_dir(), reason="the labelled data sets are not on this machine")
@pytest.mark.skipif(os.environ.get("NACW_SLOW_REAL") != "1", reason="an hour on NumPy: NACW_SLOW_REAL=1")
def test_the_slow_part(tmp_path):
    run_and_compare("slow", tmp_path)
