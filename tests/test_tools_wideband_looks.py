"""tools.wideband_looks: `run` starts one process per look, which has to find the very look it is given."""
from __future__ import annotations

import json
import subprocess

from tools import wideband_looks as wl


def test_run_hands_its_rates_to_the_process_of_a_look(tmp_path, monkeypatch):
    """A look below the default lowest rate, and one above the highest asked for: the child lists the looks again by the same limits."""
    looks = [wl.Look(f"sweep/{r}", str(r), "sweep", r * 1e6, 162e6, 1.0, 1.0, "", "") for r in (5, 25, 100)]
    monkeypatch.setattr(wl, "discover", lambda root=None, lo=wl.MIN_RATE, hi=float("inf"): [x for x in looks if lo <= x.rate <= hi])
    ran = []

    def classify(look, out, *a):
        ran.append(look.id)
        out.mkdir(parents=True)
        (out / "run.json").write_text(json.dumps({"run_seconds": 1.0, "stage_fallbacks": 0}))
        return {"rc": 0}
    monkeypatch.setattr(wl, "classify", classify)
    monkeypatch.setattr(wl.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, wl.main(cmd[cmd.index("tools.wideband_looks") + 1:]), "", ""))
    assert wl.main(["run", "--min-rate", "10e6", "--max-rate", "60e6", "--out", str(tmp_path)]) == 0
    assert ran == ["sweep/25"]
    assert wl.main(["run", "--select", "sweep/5", "--min-rate", "1e6", "--out", str(tmp_path)]) == 0 and ran == ["sweep/25", "sweep/5"]


def test_a_look_is_run_in_the_mode_of_the_command_and_the_two_are_not_mixed(tmp_path, monkeypatch, capsys):
    """Every possibility unless --quick is given; run.json says which, and a folder that holds runs of one mode is not filled up with the other's."""
    look = wl.Look("sweep/5", "5", "sweep", 5e6, 162e6, 1.0, 1.0, "", "")
    monkeypatch.setattr(wl, "discover", lambda *a: [look])
    monkeypatch.setattr(wl.Look, "classify_args", lambda self: ["in"])
    calls = []
    from nacw import cli
    monkeypatch.setattr(cli, "main", lambda args: calls.append(args) or 0)
    monkeypatch.setattr(wl.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, wl.main(cmd[cmd.index("tools.wideband_looks") + 1:]), "", "") if "tools.wideband_looks" in cmd else subprocess.CompletedProcess(cmd, 0, "", ""))
    for name, more in (("a", []), ("b", ["--quick"]), ("c", ["--thorough", "--time-budget", "9"])):
        assert wl.main(["run", "--out", str(tmp_path / name), *more]) == 0
    assert [json.loads((tmp_path / x / "sweep/5/run.json").read_text())["mode"] for x in "abc"] == ["thorough", "quick", "thorough"]
    assert ["--quick" in c for c in calls] == ["--attempt-decode" in c for c in calls] == [False, True, False] and "--time-budget" in calls[2]
    assert wl.main(["run", "--out", str(tmp_path / "b"), "--quick"]) == 0 and len(calls) == 3
    assert wl.main(["run", "--out", str(tmp_path / "b")]) == 1 and len(calls) == 3 and "other mode" in capsys.readouterr().out
