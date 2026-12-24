"""The records of 3450-3550 MHz, pulses_3450 (phase 14N) and cell_3450_tdd (14P): stage 1 labels no track there; the standard NR SS/PBCH block search and decode run, on the tracks and
in the search for carriers, and nothing else does; only a block that verified or decoded names something cellular; every other burst is "unknown
pulses, potentially cellular or radar" (that label's own rule: test_artefacts.py). Every signal here comes from the repository's transmitters."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import library as L
from nacw.core.capture import CaptureIQ
from nacw.core.tracks import Region, Track, _track_stats
from nacw.core.types import Emission, Level
from nacw.pipeline import cascade, emitters, scheduler
from nacw.pipeline.emitters import HOW_EMITTER, HOW_PIECE
from nacw.pipeline.leftovers import HOW_SHARED, exclusive_record
from nacw.stage1_lut.band_score import decide
from nacw.stage1_lut.decide import decide_v2
from nacw.synth.scenes import pick_center
from nacw.synth.waveforms import nr_fr1_dl as nr
from tests.test_nr_accumulate import negative, noise

LO, HI = 3450e6, 3550e6
RATE, FC = 491.52e6, 3650e6
BIN, ROW, FRAME = RATE / 1024, 20e-6, 0.02
CELLULAR, PULSES = "cellular_TDD_3.45GHz", "pulses_3.45GHz_cellular_or_radar"
CARRIER = "cell_3450_tdd"


@pytest.fixture(scope="module")
def library():
    return L.load_library()


def track(f_lo, f_hi, dur=2e-3, n=12, tid=0):
    t = Track(tid, [Region("look", f_lo, f_hi, k * FRAME + 1e-3, dur, k, RATE, FC, BIN, ROW, FRAME) for k in range(n)])
    t.core = list(t.regions)
    _track_stats(t, n)
    return t


def test_the_burst_record_claims_nothing(library):
    e = L.entry_by_id(library)["pulses_3450"]
    assert e["freq_ranges_hz"] == [[LO, HI]] and e["label"] == PULSES and e["band_guess"] == "burst"
    assert "unknown pulses" in e["name"].lower() and "potentially cellular or radar" in e["name"]
    assert not e.get("waveforms") and not e.get("coexist") and not e["variants"] and "ofdm" not in e["descriptor"] and e["tier"] == "C"
    assert cascade.protocols_for_entry(e["id"], e) == []
    cb = L.entry_by_id(library)["cell_cband_tdd"]
    assert cb["freq_ranges_hz"] == [[3700e6, 3980e6]] and cb["label"] == "cellular_TDD_C-band"


def test_the_carrier_record_names_the_nr_block_and_nothing_else(library):
    e, cb = (L.entry_by_id(library)[i] for i in (CARRIER, "cell_cband_tdd"))
    assert e["freq_ranges_hz"] == [[LO, HI]] and e["label"] == CELLULAR and e["service"] == "cellular"
    assert e["tier"] == "C" and not e["band_exclusive"] and not e.get("band_guess") and not e.get("coexist") and not e["variants"]
    assert cascade.protocols_for_entry(e["id"], e) == e["waveforms"] == ["nr_fr1_dl"] and e["id"] not in emitters.NR_AVERAGED
    assert all(e[k] == cb[k] for k in ("bandwidth_hz", "temporal", "burst_s", "iq_signature", "descriptor", "requires"))        # tried on the tracks the C-band record would be


def test_the_c_band_scene_stays_on_the_c_band(library):
    e = L.entry_by_id(library)["cell_cband_tdd"]
    rng = np.random.default_rng(0)
    assert all(3700e6 <= pick_center(e, rng, 95e6) - 47.5e6 and pick_center(e, rng, 95e6) + 47.5e6 <= 3980e6 for _ in range(50))
    assert "synth" not in L.entry_by_id(library)["pulses_3450"] and "synth" not in L.entry_by_id(library)[CARRIER]


def test_no_other_record_covers_the_band_and_a_burst_is_unknown_pulses(library):
    """So nothing in the library gives a box there another waveform to try."""
    for f in np.arange(LO + 1e6, HI, 1e6):
        assert [e["id"] for e in L.entries_covering(library, f) if e.get("kind") != "cross_track"] == ["pulses_3450", CARRIER]
    assert exclusive_record(library, 3460e6, 3500e6)["id"] == "pulses_3450"
    assert exclusive_record(library, 3540e6, 3560e6) is None                  # across the edge to CBRS: neither's
    assert exclusive_record(library, 3560e6, 3580e6)["id"] == "cbrs_3550" and exclusive_record(library, 3710e6, 3750e6)["id"] == "cell_cband_tdd"


@pytest.mark.parametrize("dur", [2e-3, FRAME], ids=["bursts", "always on"])
@pytest.mark.parametrize("f_lo,f_hi", [(3460e6, 3520e6), (3480e6, 3500e6), (3450e6, 3550e6)])
def test_stage_1_labels_no_track_there_and_only_the_nr_block_is_tried(library, f_lo, f_hi, dur):
    t = track(f_lo, f_hi, dur)
    s = {"measured": True, "mod": {"snr_db": 25.0, "class": "ofdm", "conf": 0.9},          # as if it measured as a perfect NR carrier
         "ofdm": {"cp_s": 2.34e-6, "tu_s": 1 / 30e3, "scs_hz": 30e3, "ratio": 50.0}, "lines": {}, "fine": {}, "coarse": {}}
    for dn in (decide(t, library), decide_v2(t, s, {}, library, 0.1)):
        assert dn.best is None and not dn.alternatives and {m.entry["id"] for m in dn.matches} == {"pulses_3450", CARRIER}
    assert scheduler.ladder_waveforms(t, None, dn.matches, RATE, 99) == ["nr_fr1_dl"]
    steps = cascade.ladder_steps(t, s, None, dn.matches, SimpleNamespace(rate=RATE, fc=FC))
    assert next(steps).waveform == "nr_fr1_dl"
    with pytest.raises(StopIteration) as stop:                                 # its block did not verify: nothing else is asked for
        steps.send((None, None, True))
    best, cl = stop.value.value
    assert best is None and cl.label == "signal" and cl.level == Level.DETECTED and [w for w, _ in cl.attempts] == ["nr_fr1_dl"]


def test_a_track_too_narrow_for_a_carrier_is_not_tried(library):
    t = track(3480e6, 3481e6)
    dn = decide_v2(t, {"measured": False}, {}, library, 0.1)
    assert dn.best is None and [m.entry["id"] for m in dn.matches] == ["pulses_3450"] and scheduler.ladder_waveforms(t, None, dn.matches, RATE, 99) == []


def test_a_carrier_is_searched_by_its_block_and_never_averaged(library, monkeypatch):
    """Boxes over all of 3420 to 3880 MHz, always on: the NR search has windows in the band as in CBRS and the C-band, none below it; the search that
    averages over the recording has none."""
    seen = []
    monkeypatch.setattr("nacw.pipeline.grouped.run_stages_many", lambda w, ems, *a, **k: (seen.extend((w, e.f_lo, e.f_hi) for e in ems), [(None, None)] * len(ems))[1])
    monkeypatch.setattr(emitters, "Spectrum", lambda iq, *a: SimpleNamespace())
    monkeypatch.setattr(emitters, "_nr_averaged", lambda iq, bands, *a: (seen.extend(("averaged", lo, hi) for lo, hi in bands), [])[1])
    t = track(3420e6, 3880e6, dur=FRAME)
    emitters.find_emitters(SimpleNamespace(rate=RATE, fc=FC, n=int(RATE)), [t], [{"track": 0}], library, None)
    nr_ = [(a, b) for w, a, b in seen if w == "nr_fr1_dl"]
    assert {w for w, _, _ in seen} == {"nr_fr1_dl", "averaged"}
    assert [(a, b) for w, a, b in seen if w == "averaged"] == [(3700e6, pytest.approx(3880e6, abs=2 * BIN))]        # nor in CBRS
    here = sorted(x for x in nr_ if x[0] < HI)
    assert here[0][0] == LO and here[-1][1] == HI and all(LO <= a and b <= HI for a, b in here) and all(q[0] - p[0] <= 4e6 for p, q in zip(here, here[1:]))
    assert any(HI <= a < 3700e6 for a, _ in nr_) and any(a >= 3700e6 for a, _ in nr_)


# ------------------------------------------------------------------------------------------------ whole scenes, file mode
def scene(tmp_path, x, fs, fc, width, on=None):
    """What the loader hands run_capture: the recording, and a detector's boxes over the 100 us cells where `on` (the signal without noise) has power."""
    p = tmp_path / "scene.sigmf-data"
    (0.01 * x).astype(np.complex64).tofile(p)
    c = int(round(1e-4 * fs))
    n = len(x) // c
    P = np.mean(np.abs((x if on is None else on)[: n * c].reshape(n, c)) ** 2, axis=1)
    hot = P > 0.1 * P.max()
    per = int(round(FRAME / 1e-4))
    regs, k = [], 0
    while k < n:
        j = k
        while j < n and hot[j] and j // per == k // per:
            j += 1
        if j > k:
            regs.append(Region("scene", fc - width / 2, fc + width / 2, k * 1e-4, (j - k) * 1e-4, k // per, fs, fc, fs / 1024, ROW, FRAME))
        k = max(j, k + 1)
    frames = n // per
    return {"regions": [r for r in regs if r.frame < frames], "n_frames": frames, "data_path": p, "dtype": "cf32_le", "rate": fs, "fc": fc,
            "observed": [(0.0, frames * FRAME)]}


def classify(cap, library, decode=True):
    _, rows, _, _ = cascade.run_capture("scene", cap, library, 0.10, quiet=True, attempt_decode=decode)
    return rows, [b for r in rows for b in r["_boxes"]], cap["emitters"]


@pytest.fixture(params=["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def backend(request, monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", request.param)
    return request.param


def carrier(seconds=0.4, snr_db=20.0):
    """A TDD carrier of the NR test transmitter on the synchronisation raster inside the band: (x, the carrier without noise, fs, fc, width)."""
    case = nr.SYNTH.long_case(np.random.default_rng(3), 60.0, seconds, clock_ppm=0.0)
    y = case.iq * math.sqrt(10 ** (snr_db / 10) * case.bw_hz / case.fs) / np.sqrt(np.mean(np.abs(case.iq) ** 2))
    return y + noise(len(y), 9), y, case.fs, 3000e6 + 345 * 1.44e6, case.bw_hz


@pytest.mark.parametrize("bursts", [True, False], ids=["a box per downlink burst", "a box per frame"])
def test_a_carrier_with_a_block_is_confirmed_cellular(tmp_path, library, backend, bursts):
    x, y, fs, fc, w = carrier()
    assert LO < fc - w and fc + w < HI
    rows, boxes, found = classify(scene(tmp_path, x, fs, fc, w, y if bursts else np.ones(len(x))), library)
    assert [(r["estimate"], r["level"], r["entry"]) for r in rows] == [(CELLULAR + "/NR_TDD_30kHz", "confirmed", CARRIER)]
    assert "nr_fr1_dl" in rows[0]["verified_by"] and rows[0]["integrity_bits"] >= 24 and rows[0]["decode_attempts"] == "nr_fr1_dl:confirmed"
    assert len(boxes) >= 20 and any(b.level == Level.CONFIRMED and b.label == CELLULAR + "/NR_TDD_30kHz" for b in boxes)
    assert all(b.label.lstrip("~").startswith(CELLULAR) for b in boxes)        # the others: the track's label, as in every NR band
    assert bursts or all(b.level == Level.CONFIRMED for b in boxes)            # slices of a carrier that is always on
    assert not found or [(e.label, e.level) for e in found] == [(CELLULAR, Level.CONFIRMED)]


def test_boxes_inside_a_found_carrier_are_pieces_of_it(tmp_path, library, backend):
    """No track of its own confirms (narrow boxes beside the block); the search for carriers does, and names them as in every NR band."""
    x, _, fs, fc, w = carrier()
    cap = scene(tmp_path, x, fs, fc, w, np.ones(len(x)))
    whole = cap["regions"]
    cap["regions"] = [Region("scene", fc + s * w / 4 - w / 4, fc + s * w / 4 + w / 4, r.t0, r.dur, r.frame, fs, fc, r.bin_hz, ROW, FRAME) for r in whole for s in (-1, 1)]
    _, boxes, found = classify(cap, library)
    assert len(boxes) == 2 * len(whole) and any(e.waveform == "nr_fr1_dl" and e.label == CELLULAR and e.level == Level.CONFIRMED for e in found)
    assert all(b.label.lstrip("~").startswith(CELLULAR) and b.entry == CARRIER for b in boxes)
    assert all(b.how != HOW_SHARED for b in boxes) and (all(b.level >= Level.VERIFIED for b in boxes) or {b.how for b in boxes} & {HOW_EMITTER, HOW_PIECE})


def test_stage_1_alone_never_says_cellular(tmp_path, library, backend):
    x, y, fs, fc, w = carrier()
    rows, boxes, _ = classify(scene(tmp_path, x, fs, fc, w, y), library, decode=False)
    assert [r["estimate"] for r in rows] == ["signal"] and all(not r["entry"] for r in rows)
    assert len(boxes) >= 20 and all(b.label in ("signal", "~" + PULSES) and b.level <= Level.CANDIDATE for b in boxes)


def pulses(fs=15.36e6, seconds=0.4):
    """50 us pulses of a carrier 0.7 MHz off the centre, one a millisecond, each with a phase of its own."""
    t = np.arange(int(seconds * fs)) / fs
    ph = np.random.default_rng(5).uniform(0, 2 * np.pi, int(seconds * 1e3) + 1)
    y = (np.abs(t % 1e-3 - 450e-6) < 25e-6) * np.exp(1j * (2 * np.pi * 0.7e6 * t + ph[(t * 1e3).astype(int)]))
    return 10 * y + noise(len(t), 5), fs


@pytest.mark.parametrize("kind,width", [("pulses", 5e6), ("wifi20", 18e6), ("lte_tdd", 5e6), ("noise", 10e6)])
def test_what_has_no_block_is_never_cellular(tmp_path, library, backend, kind, width):
    x, fs = pulses() if kind == "pulses" else negative(kind)
    fc = 3500.3e6
    on = None if kind != "noise" else (np.arange(len(x)) % int(5e-3 * fs) < int(2e-3 * fs)).astype(np.float32)        # boxes over nothing
    rows, boxes, found = classify(scene(tmp_path, x, fs, fc, min(width, 0.9 * fs), on), library)
    assert len(boxes) >= 20 and not found
    # the block is tried and does not verify; a train of short pulses does not even look enough like a carrier to be tried, so its stages are run by hand
    assert all(r["decode_attempts"] == "" for r in rows) if kind == "pulses" else any("nr_fr1_dl" in r["decode_attempts"] for r in rows)
    v, d = cascade.run_stages("nr_fr1_dl", Emission(source=CaptureIQ(tmp_path / "scene.sigmf-data", "cf32_le", fs, fc, backend=backend), f_lo=fc - 5e6, f_hi=fc + 5e6))
    assert v.attempted and not v.verified and d is None
    assert all(r["level"] == "detected" and r["estimate"] == "signal" for r in rows)
    named = [b for b in boxes if b.label != "signal"]
    assert all(b.label == "~" + PULSES and b.level == Level.CANDIDATE and b.entry == "pulses_3450" and b.how == HOW_SHARED and b.confidence == 0.4 for b in named)
    assert not named if kind == "noise" else len(named) >= 0.5 * len(boxes)
