"""Off-centre looks at other real rates, derived from the X410 and N320 wideband recordings (phase 10W): a fixed, seeded set.

Each look of tests/data/wideband_looks/plan.json (tools/wideband_study.py `pin`: one per target waveform, the centre and the
rate drawn at random from the radio's real list at 50 MSps and above) is derived from its recording, classified in file
mode with the detector's masks stored beside the plan (so the detector is not needed here), and scored against the truth
table. Pinned: the level every expected emitter reaches (expected.csv), misses included: the seed also drew two of the weakest
emitters of the recordings (FM 98.9 MHz, P25 852.6875 MHz). An engine may not differ from it.

    python -m pytest -m data tests/test_wideband_looks.py            (slow; re-pin with NACW_PIN_WIDEBAND=1 on the legacy engine)

The pinned levels are of quick mode (`nacw classify --quick`, the command's default until 2026-12-29), and the run here is made with --quick.
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np
import pytest

from nacw import cli
from nacw.core import stage_engine
from nacw.core.backend import gpu_available
from nacw.core.capture import CaptureIQ
from nacw.stage1_lut import measure_batch as mb
from tools import derive_looks as dl
from tools import wideband_study as ws
from tools.wideband_scorecard import RANK, TRUTH, load_ceiling, read, score_look

PLAN = json.loads((ws.PIN_DIR / "plan.json").read_text())
EXPECTED = ws.PIN_DIR / "expected.csv"
ENGINES = [pytest.param(("legacy", None, "host"), id="legacy"), pytest.param(("batch", "numpy", "host"), id="batch-numpy"),
           pytest.param(("batch", "cupy", "device"), id="batch-cupy-device", marks=pytest.mark.gpu)]


def test_the_plan_is_off_centre_at_real_rates():
    rates = dl.real_rates("n320", 50e6)
    for p in PLAN:
        assert min(abs(r - p["rate"]) for r in rates) < 1.0
        assert 0.0 < abs(p["target_hz"] - p["fc"]) / p["rate"] <= 0.40
    assert len({p["rate"] for p in PLAN}) >= 3


def _derived_level(tmp_path, p, engine, monkeypatch) -> list[tuple]:
    measure, backend, stages = engine
    if backend:
        monkeypatch.setenv("NACW_BACKEND", backend)
    meta = ws.derive_planned(p, tmp_path)
    (meta.parent / "masks").mkdir()
    shutil.copy(ws.PIN_DIR / f"{p['id']}.npz", meta.parent / "masks" / "M12S.npz")
    mb.reset_fallbacks()
    stage_engine.reset_fallbacks()
    rep = tmp_path / "rep"
    assert cli.main(["classify", "--quick", str(meta.parent), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet", "--report-dir", str(rep),
                     "--measure", measure, "--stages", stages]) == 0
    assert mb.fallback_count() == 0 and stage_engine.fallback_count() == 0, stage_engine.fallback_events()
    heard = {(w, f) for lk, w, f in load_ceiling() if lk == p["source"]}
    s = score_look(rep, read(TRUTH), p["site"], p["rate"], p["fc"], heard)
    return sorted((e["waveform"], f"{e['fc_hz'] / 1e6:.3f}", e["level"]) for e in s["emitters"])


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("p", PLAN, ids=lambda p: p["id"])
def test_levels_of_a_derived_look(p, engine, tmp_path, monkeypatch):
    if not any(x.id == p["source"] for x in ws.discover(None, 100e6)):
        pytest.skip(f"{p['source']} not here")
    if engine[1] == "cupy" and not gpu_available():
        pytest.skip("no GPU")
    got = _derived_level(tmp_path, p, engine, monkeypatch)
    if os.environ.get("NACW_PIN_WIDEBAND") == "1" and engine[0] == "legacy":
        rows = [r for r in (read(EXPECTED) if EXPECTED.exists() else []) if r["look"] != p["id"]]
        rows += [{"look": p["id"], "waveform": w, "fc_mhz": f, "level": lv} for w, f, lv in got]
        with open(EXPECTED, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["look", "waveform", "fc_mhz", "level"], lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["look"], r["waveform"], float(r["fc_mhz"]))))
    want = sorted((r["waveform"], r["fc_mhz"], r["level"]) for r in read(EXPECTED) if r["look"] == p["id"])
    assert got == want
    found = sum(1 for _, _, lv in got if RANK[lv] >= RANK["verified"])
    assert found >= 0.75 * len(got)                      # most of what the recording holds is found off centre at another rate


def test_derived_look_is_a_clean_down_conversion(tmp_path):
    """Tones come out at their own frequency and amplitude at every real rate up to 125 MSps; one beyond the output band is
    gone (no alias); the phase is continuous over the blocks."""
    fs = 200e6
    n = int(0.012 * fs)
    t = np.arange(n) / fs
    x = np.exp(2j * np.pi * 9.3e6 * t) + 0.5 * np.exp(2j * np.pi * 91e6 * t)
    p = tmp_path / "t.sigmf-data"
    x.astype(np.complex64).tofile(p)
    cap = CaptureIQ(p, "cf32_le", fs, 1e9)
    for rate in dl.real_rates("n320", 50e6, 125e6):
        fc = 1e9 - 3.123456e6
        y = dl.derive(cap, fc, rate, 0.001, 0.01)
        tt = np.arange(len(y)) / rate
        z = y * np.exp(-2j * np.pi * (1e9 + 9.3e6 - fc) * tt)
        k = slice(200, -200)
        assert np.abs(z[k] - z[k].mean()).max() < 2e-3, rate            # one tone, constant amplitude and phase
        assert abs(abs(z[k].mean()) - 1.0) < 1e-3
