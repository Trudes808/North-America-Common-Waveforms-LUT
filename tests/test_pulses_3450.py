"""The record of 3450-3550 MHz (phase 14N): it says "unknown pulses, potentially cellular or radar" and causes nothing: no stage-1 label of a
track, no verifier or demodulator, no search for a carrier. Boxes here are synthetic; the label itself is tested in test_artefacts.py."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import library as L
from nacw.core.tracks import Region, Track, _track_stats
from nacw.pipeline import cascade, emitters, scheduler
from nacw.pipeline.leftovers import exclusive_record
from nacw.stage1_lut.band_score import decide
from nacw.stage1_lut.decide import decide_v2
from nacw.synth.scenes import pick_center

LO, HI = 3450e6, 3550e6
RATE, FC = 491.52e6, 3650e6
BIN, ROW, FRAME = RATE / 1024, 20e-6, 0.02


@pytest.fixture(scope="module")
def library():
    return L.load_library()


def track(f_lo, f_hi, dur=2e-3, n=12, tid=0):
    t = Track(tid, [Region("look", f_lo, f_hi, k * FRAME + 1e-3, dur, k, RATE, FC, BIN, ROW, FRAME) for k in range(n)])
    t.core = list(t.regions)
    _track_stats(t, n)
    return t


def test_the_record_claims_nothing(library):
    e = L.entry_by_id(library)["pulses_3450"]
    assert e["freq_ranges_hz"] == [[LO, HI]] and e["label"] == "pulses_3.45GHz_cellular_or_radar"
    assert "unknown pulses" in e["name"].lower() and "potentially cellular or radar" in e["name"]
    assert not e.get("waveforms") and not e.get("coexist") and not e["variants"] and "ofdm" not in e["descriptor"] and e["tier"] == "C"
    assert cascade.protocols_for_entry(e["id"], e) == []
    cb = L.entry_by_id(library)["cell_cband_tdd"]
    assert cb["freq_ranges_hz"] == [[3700e6, 3980e6]] and cb["label"] == "cellular_TDD_C-band"


def test_the_c_band_scene_stays_on_the_c_band(library):
    e = L.entry_by_id(library)["cell_cband_tdd"]
    rng = np.random.default_rng(0)
    assert all(3700e6 <= pick_center(e, rng, 95e6) - 47.5e6 and pick_center(e, rng, 95e6) + 47.5e6 <= 3980e6 for _ in range(50))
    assert "synth" not in L.entry_by_id(library)["pulses_3450"]


def test_no_other_record_covers_the_band(library):
    """So nothing in the library gives a box there a waveform to try."""
    for f in np.arange(LO + 1e6, HI, 1e6):
        assert [e["id"] for e in L.entries_covering(library, f) if e.get("kind") != "cross_track"] == ["pulses_3450"]
    assert exclusive_record(library, 3460e6, 3500e6)["id"] == "pulses_3450"
    assert exclusive_record(library, 3540e6, 3560e6) is None                  # across the edge to CBRS: neither's
    assert exclusive_record(library, 3560e6, 3580e6)["id"] == "cbrs_3550" and exclusive_record(library, 3710e6, 3750e6)["id"] == "cell_cband_tdd"


@pytest.mark.parametrize("f_lo,f_hi", [(3460e6, 3520e6), (3480e6, 3481e6), (3450e6, 3550e6)])
def test_stage_1_labels_no_track_there_and_no_stage_runs(library, f_lo, f_hi):
    t = track(f_lo, f_hi)
    s = {"measured": True, "mod": {"snr_db": 25.0, "class": "ofdm", "conf": 0.9},          # as if it measured as a perfect NR carrier
         "ofdm": {"cp_s": 2.34e-6, "tu_s": 1 / 30e3, "scs_hz": 30e3, "ratio": 50.0}, "lines": {}, "fine": {}, "coarse": {}}
    for dn in (decide(t, library), decide_v2(t, s, {}, library, 0.1)):
        assert dn.best is None and not dn.alternatives and [m.entry["id"] for m in dn.matches] == ["pulses_3450"]
    assert scheduler.ladder_waveforms(t, None, dn.matches, RATE, 99) == []
    steps = cascade.ladder_steps(t, s, None, dn.matches, SimpleNamespace(rate=RATE, fc=FC))
    with pytest.raises(StopIteration) as stop:                                 # a ladder that asks for no stage
        next(steps)
    best, cl = stop.value.value
    assert best is None and cl.label == "signal" and not cl.attempts


def test_no_carrier_is_searched_there(library, monkeypatch):
    """Boxes over all of 3420 to 3880 MHz, always on: every window handed to the NR search lies in CBRS or the C-band."""
    seen = []
    monkeypatch.setattr("nacw.pipeline.grouped.run_stages_many", lambda w, ems, *a, **k: (seen.extend((w, e.f_lo, e.f_hi) for e in ems), [(None, None)] * len(ems))[1])
    monkeypatch.setattr(emitters, "Spectrum", lambda iq, *a: SimpleNamespace())
    monkeypatch.setattr(emitters, "_nr_averaged", lambda iq, bands, *a: (seen.extend(("averaged", lo, hi) for lo, hi in bands), [])[1])
    t = track(3420e6, 3880e6, dur=FRAME)
    emitters.find_emitters(SimpleNamespace(rate=RATE, fc=FC, n=int(RATE)), [t], [{"track": 0}], library, None)
    nr = [(a, b) for w, a, b in seen if w == "nr_fr1_dl"]
    assert nr and {w for w, _, _ in seen} == {"nr_fr1_dl", "averaged"}
    assert [(a, b) for w, a, b in seen if w == "averaged"] == [(3700e6, pytest.approx(3880e6, abs=2 * BIN))]        # nor in CBRS by the search over the recording
    assert min(a for a, _ in nr) >= HI and any(a >= 3700e6 for a, _ in nr) and any(a < 3700e6 for a, _ in nr)
