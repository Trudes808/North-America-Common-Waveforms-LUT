"""One replay of a real capture through the live loop, pinned to its ledger (`data`): the N320 FM stress capture
(M12-S masks), played three times as continuing time with a budget large enough that wall-clock noise cannot change
what gets worked (1000 x real time), splitting off.

Pinned (tests/data/live_replay_fm.json): the channels the ledger holds at VERIFIED and CONFIRMED and the RDS PI codes
of the confirmed ones; the last loop is fully explained by the ledger and costs no stage-2 / 3 attempt.

    python -m pytest -m data tests/test_live_replay_real.py
"""
from __future__ import annotations

import json

import pytest

from tests._helpers import DATA

CAPTURE = "n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1"
PIN = DATA / "live_replay_fm.json"


def run_fm(ota):
    from nacw.core.library import DEFAULT_LIBRARY, load_library
    from nacw.core.sigmf_io import collect_inputs
    from nacw.pipeline.replay import Play, replay
    from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
    lib = load_library(None, str(DEFAULT_LIBRARY))
    caps, _, _ = collect_inputs(ota / CAPTURE, "M12S", None)
    live = LiveClassifier(lib, config=LiveConfig(split_wide=False, max_credit_s=1e6))
    res = replay(live, [Play(CAPTURE, caps[CAPTURE], 3)], 1000.0)
    entries = [e for e in live.ledger.entries.values() if e.level.name in ("VERIFIED", "CONFIRMED")]
    return {"verified": sorted(round(e.fc / 1e6, 4) for e in entries if e.level.name == "VERIFIED"),
            "confirmed": {f"{e.fc / 1e6:.4f}": e.identity.get("pi") for e in sorted(entries, key=lambda e: e.fc) if e.level.name == "CONFIRMED"},
            "last_loop": {k: res.plays[-1][k] for k in ("detections", "explained_frac", "attempts")}}, live


@pytest.mark.data
@pytest.mark.slow
def test_fm_replay_pinned_to_its_ledger(ota):
    if not (ota / CAPTURE).is_dir():
        pytest.skip(f"{CAPTURE} not in {ota}")
    got, live = run_fm(ota)
    pin = json.loads(PIN.read_text())
    assert got["confirmed"] == pin["confirmed"]
    assert got["verified"] == pin["verified"]
    assert got["last_loop"]["explained_frac"] == 1.0 and got["last_loop"]["attempts"] == 0
