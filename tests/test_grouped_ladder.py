"""The grouped ladder (phase 8P item 5, nacw/pipeline/grouped.py): every track's ladder in lockstep, a round per waveform,
with the per-track ladder's results.

    python -m pytest -q tests/test_grouped_ladder.py                     # the driver's rules, many-emission stage calls
    python -m pytest -q -m "data and slow" tests/test_grouped_ladder.py  # both ladders on real captures, every row and box

The runs on real captures are of quick mode (`nacw classify --quick`), whose rows are the pinned ones.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from nacw import cli
from nacw.core import registry, stage_engine
from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, Level, VerifyResult
from nacw.pipeline import cascade, grouped


# ------------------------------------------------------------------------------------------------ the driver's rules
class _Pool:
    def __init__(self):
        self.items = []

    def add(self, pr, e, v, d, role="ladder"):
        self.items.append((pr, e["id"], v.evidence if v is not None else None, role))


def _fake_stages(monkeypatch, calls: list):
    """cache_key: waveforms starting with "fix" are keyed by the waveform alone; a stage result names the track that
    computed it (its emission's track id); run_stages_many records each call (waveform, tracks)."""
    monkeypatch.setattr(cascade, "cache_key", lambda pr, t, capiq: (pr,) if pr.startswith("fix") else None)
    monkeypatch.setattr(cascade, "stage_emission", lambda pr, e, m, t, snr, capiq, support=None, boxes=None:
                        (Emission(source=None, f_lo=0.0, f_hi=1.0, track_id=t.tid), None))

    def many(pr, ems, cands=None):
        calls.append((pr, [em.track_id for em in ems]))
        return [(VerifyResult(pr, attempted=True, evidence=f"{pr} by track {em.track_id}"), None) for em in ems]
    monkeypatch.setattr(grouped, "run_stages_many", many)


def _ladder(tid: int, waveforms: list, pool, cache):
    """A ladder that tries `waveforms` in order and returns what each gave."""
    t = SimpleNamespace(tid=tid)
    got = []
    for w in waveforms:
        v, d, ran = yield cascade.StageRequest((w, {"id": f"rec{tid}"}, None, t, 0.0, None, cache, None, pool, "ladder", None))
        got.append(v.evidence)
    return None, got


def _run(tracks: dict, monkeypatch, possible: dict | None = None):
    calls, cache, pool = [], {}, _Pool()
    _fake_stages(monkeypatch, calls)
    jobs = []
    for tid, ws in tracks.items():
        steps = _ladder(tid, ws, pool, cache)
        req = next(steps)
        keys = {(w,) for w in (possible or tracks)[tid] if w.startswith("fix")}
        jobs.append((tid, steps, keys, req))
    out = grouped.run_ladders(jobs)
    return {i: r[1] for i, r in out.items()}, calls, pool


def test_one_call_per_waveform_and_round(monkeypatch):
    res, calls, _ = _run({0: ["a", "b"], 1: ["a", "c"], 2: ["b"]}, monkeypatch)
    assert calls[:2] == [("a", [0, 1]), ("b", [2])]                     # round 1: a for tracks 0 and 1, b for track 2
    assert sorted(calls[2:]) == [("b", [0]), ("c", [1])]                # round 2
    assert res == {0: ["a by track 0", "b by track 0"], 1: ["a by track 1", "c by track 1"], 2: ["b by track 2"]}


def test_a_cached_waveform_is_computed_by_the_first_track_that_asks(monkeypatch):
    """Track 1 asks for the fixed-channel waveform first (its round 1), track 0 only in its round 3: the per-track ladder
    computes it on track 0's box (track 0's whole ladder runs first) and track 1 reads it; so does the grouped one."""
    res, calls, pool = _run({0: ["a", "b", "fix"], 1: ["fix", "c"]}, monkeypatch)
    assert res[1] == ["fix by track 0", "c by track 1"] and res[0][2] == "fix by track 0"
    assert ("fix", [0]) in calls and not any(pr == "fix" and 1 in ids for pr, ids in calls)
    # the pool in the per-track order: track 0's requests, then track 1's (a cached result is added again: ResultPool dedupes)
    assert [x[:2] for x in pool.items] == [("a", "rec0"), ("b", "rec0"), ("fix", "rec0"), ("fix", "rec1"), ("c", "rec1")]


def test_a_waveform_an_earlier_track_will_not_ask_for_is_not_waited_for(monkeypatch):
    res, calls, _ = _run({0: ["a", "b"], 1: ["fix"]}, monkeypatch)
    assert calls[0] == ("a", [0]) and ("fix", [1]) in calls[:2]        # round 1: no wait
    assert res[1] == ["fix by track 1"]


def test_an_earlier_track_that_might_ask_is_waited_for(monkeypatch):
    """Track 0 could ask for "fix" (it is among its possible keys) but ends without it: track 1 waits until track 0 is done,
    then computes it on its own box."""
    res, calls, _ = _run({0: ["a", "b"], 1: ["fix"]}, monkeypatch, possible={0: ["a", "b", "fix"], 1: ["fix"]})
    assert calls == [("a", [0]), ("b", [0]), ("fix", [1])]
    assert res[1] == ["fix by track 1"]


def test_ladder_selection(monkeypatch):
    monkeypatch.delenv("NACW_LADDER", raising=False)
    assert grouped.current_ladder() == "grouped"
    monkeypatch.setenv("NACW_LADDER", "per-track")
    assert grouped.current_ladder() == "per-track"
    with grouped.ladder("grouped"):
        assert grouped.current_ladder() == "grouped"
    monkeypatch.setenv("NACW_LADDER", "x")
    with pytest.raises(ValueError):
        grouped.current_ladder()


# ------------------------------------------------------------------------------------------------ many emissions at once
def _emissions(wid: str, n: int, snr: float = 20.0):
    """n emissions of `wid` test cases (each its own snippet), every third at -30 dB."""
    sy = registry.synth(wid)
    rng = np.random.default_rng(11)
    ems = []
    for i in range(n):
        c = sy.case(rng, snr if i % 3 != 2 else -30.0)
        bw = max(getattr(registry.verifier(wid), "bandwidth_hz", 0.0), 1e3)
        ems.append(Emission(source=SnippetSource(c.iq, c.fs, c.fc_hz), f_lo=c.fc_hz - 0.5 * bw, f_hi=c.fc_hz + 0.5 * bw))
    return ems


def _key(r):
    if r is None:
        return None
    return (r.waveform_id, r.attempted, getattr(r, "verified", None), getattr(r, "ok", None), r.evidence,
            getattr(r, "log10_pfa", None), getattr(r, "integrity_bits", None), getattr(r, "n_ok", None),
            [(e.t0, e.t1, e.f_lo, e.f_hi, e.kind) for e in (r.events or [])], dict(r.search),
            {k: v for k, v in (r.handoff if hasattr(r, "handoff") else r.fields).items() if not k.startswith("_")})


@pytest.mark.parametrize("wid", ["fm_broadcast", "pocsag", "bluetooth_le", "atsc_tv"])
def test_run_stages_many_equals_run_stages(wid):
    """Each emission's (v, d) from one many-emission call equals cascade.run_stages on it alone (host engine: exactly)."""
    with stage_engine.engine("host"):
        many = grouped.run_stages_many(wid, _emissions(wid, 4))
        alone = [cascade.run_stages(wid, em) for em in _emissions(wid, 4)]
    assert any(v is not None and v.verified for v, _ in alone)
    for (v1, d1), (v2, d2) in zip(many, alone):
        assert _key(v1) == _key(v2) and _key(d1) == _key(d2)


def _close(r1, r2):
    """Two results of one emission on the device engine, one from a batched call: structure exact, bounds to 1e-6."""
    if r1 is None or r2 is None:
        assert r1 is None and r2 is None
        return
    assert (r1.attempted, getattr(r1, "verified", None), getattr(r1, "ok", None), getattr(r1, "weak", None),
            getattr(r1, "n_ok", None), getattr(r1, "n_tried", None)) == \
           (r2.attempted, getattr(r2, "verified", None), getattr(r2, "ok", None), getattr(r2, "weak", None),
            getattr(r2, "n_ok", None), getattr(r2, "n_tried", None))
    for a in ("log10_pfa", "integrity_bits"):
        x, y = getattr(r1, a, None), getattr(r2, a, None)
        assert (x is None) == (y is None) and (x is None or abs(x - y) <= 1e-6), (a, x, y)
    assert [(e.kind, round(e.t0, 6), round(e.f_lo, 1)) for e in (r1.events or [])] == \
           [(e.kind, round(e.t0, 6), round(e.f_lo, 1)) for e in (r2.events or [])]
    assert r1.evidence.split("log10 Pfa")[0] == r2.evidence.split("log10 Pfa")[0]


@pytest.mark.gpu
@pytest.mark.parametrize("wid", ["atsc_tv", "fm_broadcast", "hd_radio_fm", "noaa_weather_radio", "eas_same_afsk",
                                 "p25_phase1", "p25_phase2_tdma_outbound", "dmr", "nxdn", "pocsag", "flex", "dect", "itron_ert", "uat_978", "mode_s_adsb_1090",
                                 "ieee802154_oqpsk", "lora_us915", "zwave_908", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", "nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", "microwave_oven", "neptune_r900", "itron_idm", "zwave_lr_912", "acars_vhf", "air_band_voice", "dme",
                                 "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "vdl2_136975", "uat_978_ground_uplink",
                                 "p25_phase1_lsm", "lmr_analog_nbfm", "aprs_ax25_1200", "mdc1200", "ais", "ysf_c4fm", "dstar",
                                 "dji_ocusync_link", "dji_ocusync_uplink", "dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink", "wifi_ofdm_5mhz", "expresslrs_2g4", "expresslrs_900", "radiosonde_rs41", "radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6", "vhf_dsc_ch70", "packet_9600_g3ruh"])
def test_run_stages_many_on_the_device_equals_each_emission_alone(wid):
    """Phase 8F3: on the device engine one many-emission call (native batches of the broadcast and, phase 8F5/6,
    the narrowband waveforms) gives each
    emission what cascade.run_stages gives it alone on the device engine: levels, counts, events and evidence exactly,
    bounds and bits to 1e-6."""
    from nacw.core.backend import gpu_available
    if not gpu_available():
        pytest.skip("no GPU")
    with stage_engine.engine("device"):
        many = grouped.run_stages_many(wid, _emissions(wid, 5))
        alone = [cascade.run_stages(wid, em) for em in _emissions(wid, 5)]
    # an id whose evidence carries a best guess only (ceiling candidate, 2026-12-28: ExpressLRS) is compared on what it found
    if registry.verifier(wid).ceiling == Level.CANDIDATE:
        assert any(v is not None and v.attempted and v.events for v, _ in alone) and not any(v is not None and v.verified for v, _ in alone)
    else:
        assert any(v is not None and v.verified for v, _ in alone)
    for (v1, d1), (v2, d2) in zip(many, alone):
        _close(v1, v2)
        _close(d1, d2)


# ------------------------------------------------------------------------------------------------ both ladders on real captures
def _rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("capture", ["n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1", "n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0",
                                     "n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1"])
def test_grouped_and_per_track_ladders_agree(capture, ota, tmp_path, monkeypatch):
    """Host engine, batched measurement on NumPy: every column of every track row and every box row identical."""
    if not (ota / capture).is_dir():
        pytest.skip(f"{capture} not in {ota}")
    monkeypatch.setenv("NACW_BACKEND", "numpy")
    out = {}
    for lad in ("per-track", "grouped"):
        rep = tmp_path / lad
        assert cli.main(["classify", "--quick", str(ota / capture), "--masks", "M12S", "--no-write", "--attempt-decode", "--quiet",
                         "--report-dir", str(rep), "--measure", "batch", "--stages", "host", "--ladder", lad]) == 0
        out[lad] = (_rows(rep / "lut_regions.csv"), _rows(rep / "lut_boxes.csv"))
    (ra, ba), (rb, bb) = out["per-track"], out["grouped"]
    assert len(ra) == len(rb) and len(ba) == len(bb)
    diffs = [(x["track"], k, x[k], y[k]) for x, y in zip(ra, rb) for k in x if k != "sdw_seconds" and x[k] != y[k]]
    diffs += [(x["track"], x["box"], k) for x, y in zip(ba, bb) for k in x if x[k] != y[k]]
    assert diffs == []
