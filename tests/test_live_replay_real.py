"""One replay of a real capture through the live loop, pinned to its ledger (`data`): the N320 FM stress capture
(M12-S masks), played three times as continuing time with a budget large enough that wall-clock noise cannot change
what gets worked (1000 x real time), splitting off.

Pinned (tests/data/live_replay_fm.json): the channels the ledger holds at VERIFIED and CONFIRMED (the stations' own
entries, not their co-resident HD Radio entries) and the RDS PI codes of the confirmed ones; the last loop is fully
explained by the ledger and costs no stage-2 / 3 attempt.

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
    # the stations' own entries; the co-resident HD Radio entries on the same channels (round 2) are pinned by the sweep test
    entries = [e for e in live.ledger.entries.values() if e.level.name in ("VERIFIED", "CONFIRMED") and e.kind != "sibling"]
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


SWEEP_PRE = "lut_sweep_2026-11-10_preprocessed_m12s"
SWEEP_FM = "n320_fm_broadcast_85.712-110.288MHz_c98M_r24p576M_g40_ch1"
PIN_SWEEP = DATA / "live_replay_fm_sweep.json"


def run_fm_sweep():
    """The 2026-11-10 sweep FM look (snippet detections of the M12-S detector, the recording found under the sweep
    folder), three loops at 1000 x real time: the analog stations, their HD Radio sidebands as entries of their own on
    the same channel (phase 4S round 2: `coexist:`), and what was tried and found absent."""
    from tests._helpers import ood_roots
    from nacw.core.library import DEFAULT_LIBRARY, load_library
    from nacw.core.sigmf_io import collect_inputs
    from nacw.pipeline.replay import Play, replay
    from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
    pre = next((r / SWEEP_PRE for r in ood_roots() if (r / SWEEP_PRE).is_dir()), None)
    if pre is None:
        return None, None
    caps, _, _ = collect_inputs(pre, None, None, [pre.parent / "lut_sweep_2026-11-10"])
    lib = load_library(None, str(DEFAULT_LIBRARY))
    live = LiveClassifier(lib, config=LiveConfig(split_wide=False, max_credit_s=1e6))
    replay(live, [Play(SWEEP_FM, caps[SWEEP_FM], 3)], 1000.0)
    es = sorted(live.ledger.entries.values(), key=lambda e: e.fc)
    main = [e for e in es if e.kind != "sibling" and e.waveform_id == "fm_broadcast"]
    return {"stations": {f"{e.fc / 1e6:.1f}": [e.level.name.lower(), e.identity.get("pi", "")] for e in main},
            "hd_radio": {f"{e.fc / 1e6:.1f}": [e.level.name.lower(), e.identity.get("call_sign") or e.identity.get("universal_short_name") or ""]
                         for e in es if e.kind == "sibling" and e.waveform_id == "hd_radio_fm"},
            "hd_radio_absent": sorted(f"{e.fc / 1e6:.1f}" for e in main if "hd_radio_fm" in e.absent)}, live


@pytest.mark.data
@pytest.mark.slow
def test_fm_sweep_stacks_pinned_to_their_ledger():
    got, live = run_fm_sweep()
    if got is None:
        pytest.skip(f"{SWEEP_PRE} not found")
    pin = json.loads(PIN_SWEEP.read_text())
    assert got == pin
    assert {"90.5", "95.5"} <= {k for k, v in got["hd_radio"].items() if v[0] == "confirmed"}    # KUT and KKMJ by HD Radio
