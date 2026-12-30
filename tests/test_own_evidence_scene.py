"""Own evidence on a recording with ground truth (phase 5F acceptance).

One 2.4 GHz recording at 20 MSps holds, on BLE advertising channel 38 (2426 MHz) at different times, LE advertising
packets, BR/EDR packets of a piconet hopping through that channel (BR/EDR channel 24 is the same 2426 MHz), and
802.15.4 frames on channel 15 (2425 MHz), plus Wi-Fi non-HT PPDUs on channel 4 (2427 MHz) whose 16.6 MHz cover all of
them. The detector boxes are the ground-truth bursts (one region per burst). Every box, and every emitter's set of
boxes, is laddered with all four records as stage-1 candidates, its own waveform tried LAST:
  * each box takes its own waveform and no other, and its `in_band` column names the others (they are verified or
    confirmed in its band, outside its regions);
  * the BR/EDR packets crossing the advertising channel do not relabel the advertiser's boxes;
  * with --band-evidence (support=None) the same boxes take whatever is found first in their band: the failure the
    rule fixes.
A continuous FM station keeps its label and level whether or not the detector analysed every frame.

The runs of the command here are of quick mode (--quick): the ladder's own rule is under test, and --band-evidence is an option of that mode.
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.library import load_library
from nacw.core.tracks import Region, Track
from nacw.core.types import Level
from nacw.pipeline import cascade
from nacw.pipeline.attribution import Support
from nacw.stage1_lut.band_score import Match
from nacw.stage1_lut.decide import Match2
from nacw.synth.waveforms._base import on_power, resample_complex

FS, FC = 20e6, 2427e6
ROW, BIN = 51.2e-6, FS / 1024
SNR_DB = 25.0
PLAN = [  # waveform, record, channel centre, box width, start of its stretch in the recording
    ("bluetooth_le", "bluetooth_le", 2426e6, 1.0e6, 0.005),
    ("bluetooth_classic", "bluetooth_classic", 2426e6, 1.0e6, 0.215),
    ("ieee802154_oqpsk", "zigbee_802154", 2425e6, 2.0e6, 0.425),
    ("wifi_ofdm_80211ag", "wifi_2g4", 2427e6, 16.6e6, 0.460),
]
DUR = 0.48
# what each box's band column must name: the other waveforms whose search reaches the box's channel. The BR/EDR search
# is the box's own 1 MHz hop channel (2426 MHz holds the hopper; 2425 / 2427 do not), the 802.15.4 search the 5 MHz
# raster channel within 1.6 MHz of the box centre (2425 from 2426, none from 2427): so the 802.15.4 box cannot name
# BR/EDR and the Wi-Fi box names only the advertiser.
NAMES = {"bluetooth_le": {"bluetooth_classic", "ieee802154_oqpsk", "wifi_ofdm_80211ag"},
         "bluetooth_classic": {"bluetooth_le", "ieee802154_oqpsk", "wifi_ofdm_80211ag"},
         "ieee802154_oqpsk": {"bluetooth_le", "wifi_ofdm_80211ag"},
         "wifi_ofdm_80211ag": {"bluetooth_le"}}


def _bursts(x: np.ndarray, fs: float, gap_s: float = 20e-6) -> list[tuple[float, float]]:
    on = np.abs(x) > 1e-6 * np.abs(x).max()
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap_s * fs)
    a = np.r_[idx[0], idx[cuts + 1]]
    b = np.r_[idx[cuts], idx[-1]] + 1
    return [(i / fs, j / fs) for i, j in zip(a, b)]


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(55)
    buf = np.zeros(int(DUR * FS), dtype=np.complex64)
    truth = {}
    p_ref = None
    for w, rec, f, bw, t0 in PLAN:
        sy = registry.synth(w)
        x, tr = sy.frames(rng)
        if w == "bluetooth_le":                            # the advertiser on channel 38: re-draw until it is
            while tr["channel"] != 38:
                x, tr = sy.frames(rng)
        bursts = _bursts(np.asarray(x), sy.fs)
        y = resample_complex(np.asarray(x, dtype=np.complex64), sy.fs, FS)
        y = y * np.sqrt(bw / 1e6 / on_power(np.asarray(x, dtype=np.complex64)))   # every emitter SNR_DB over its own band
        n0 = int(t0 * FS)
        n = min(len(y), len(buf) - n0)
        t = (np.arange(n) + n0) / FS
        buf[n0:n0 + n] += (y[:n] * np.exp(2j * np.pi * (f - FC) * t)).astype(np.complex64)
        truth[w] = {"record": rec, "f": f, "bw": bw, "bursts": [(t0 + a, t0 + b) for a, b in bursts if t0 + b < DUR]}
        p_ref = 1.0
    n0 = p_ref / 10 ** (SNR_DB / 10) * FS / 1e6           # noise density: SNR_DB below 1 per MHz
    noise = (rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))).astype(np.complex64) * np.sqrt(n0 / 2)
    src = SnippetSource(buf + noise, FS, FC)
    return src, truth


def _region(t0, t1, f, bw):
    return Region("scene", f - 0.5 * bw, f + 0.5 * bw, t0, t1 - t0, int(t0 // (512 * ROW)), FS, FC, BIN, ROW, 512 * ROW)


def _track(regs, tid):
    t = Track(tid, regs)
    t.f_lo, t.f_hi = min(r.f_lo for r in regs), max(r.f_hi for r in regs)
    t.fc, t.bw = 0.5 * (t.f_lo + t.f_hi), t.f_hi - t.f_lo
    return t


def _matches(own_record: str) -> list:
    lib = {e["id"]: e for e in load_library()["entries"]}
    order = [r for _, r, _, _, _ in PLAN if r != own_record] + [own_record]      # its own record last
    out = []
    for r in order:
        e = lib[r]
        out.append(Match2(e, Match(e, 0.8, set(), [], True), 0.8, 1.0, 0.0, [], []))
    return out


def _ladder(t, src, own_record, cache, support):
    ms = _matches(own_record)
    return cascade.apply_ladder(t, {"measured": True, "mod": {"snr_db": SNR_DB}}, ms[0], ms, src, max_protocols=12, cache=cache,
                                support=support, skips_use_tries=False)[1]


def test_each_box_takes_its_own_waveform_and_names_the_others(scene):
    src, truth = scene
    cache: dict = {}
    obs = [(0.0, DUR)]
    tid = 0
    for w, info in truth.items():
        boxes = [_region(a, b, info["f"], info["bw"]) for a, b in info["bursts"]]
        assert boxes, w
        # every emitter's boxes as one track, and its first three boxes each alone
        for regs in [boxes] + [[b] for b in boxes[:3]]:
            t = _track(regs, tid)
            tid += 1
            cl = _ladder(t, src, info["record"], cache, Support.of(t, obs))
            assert cl.waveform_id in registry.available("verify") and cl.level >= Level.VERIFIED, (w, len(regs), cl.label, cl.attempts)
            own = cl.waveform_id
            assert own == w or (w == "bluetooth_le" and own in ("bluetooth_le", "ble_beacons_trackers", "bluetooth_le_data")), \
                (w, len(regs), own, cl.attempts, cl.evidence)
            if len(regs) > 1:
                assert cl.level == Level.CONFIRMED, (w, cl.attempts)
            named = {x for x, _ in cl.in_band}
            assert NAMES[w] <= named, (w, len(regs), cl.in_band, cl.attempts)
            assert own not in named or dict(cl.in_band)[own] > cl.level


def test_band_evidence_lets_the_hopper_relabel_the_advertiser(scene):
    """The failure the rule fixes: with support=None the advertiser's boxes take BR/EDR, the first waveform tried that
    confirms on the band; with own evidence they stay BLE (test above)."""
    src, truth = scene
    info = truth["bluetooth_le"]
    t = _track([_region(a, b, info["f"], info["bw"]) for a, b in info["bursts"]], 0)
    cl = _ladder(t, src, "bluetooth_le", {}, None)
    assert cl.waveform_id != "bluetooth_le" and cl.level == Level.CONFIRMED, (cl.waveform_id, cl.attempts)
    cl2 = _ladder(t, src, "bluetooth_le", {}, Support.of(t, [(0.0, DUR)]))
    assert cl2.waveform_id == "bluetooth_le" and cl2.level == Level.CONFIRMED


def test_a_continuous_station_keeps_its_label_and_level():
    sy = registry.synth("fm_broadcast")
    case = sy.case(np.random.default_rng(7), 25.0)
    src = SnippetSource(case.iq, case.fs, case.fc_hz)
    dur = len(case.iq) / case.fs
    frame = 512 * 41.7e-6
    lo, hi = case.fc_hz - 100e3, case.fc_hz + 100e3
    analysed = [k for k in range(int(dur // frame)) if k % 4 == 0]                 # the detector looks at 1 frame in 4
    regs = [Region("fm", lo, hi, k * frame, frame, k, case.fs, case.fc_hz, 480e3 / 1024, 41.7e-6, frame) for k in analysed]
    t = _track(regs, 0)
    lib = {e["id"]: e for e in load_library()["entries"]}
    e = lib["fm_broadcast"]
    ms = [Match2(e, Match(e, 0.8, set(), [], True), 0.8, 1.0, 0.0, [], [])]
    s = {"measured": True, "mod": {"snr_db": 25.0}}
    _, band = cascade.apply_ladder(t, s, ms[0], ms, src, cache={})
    sup = Support.of(t, [(k * frame, (k + 1) * frame) for k in analysed])
    assert sup.always_on and sup.coverage == pytest.approx(1.0)
    _, own = cascade.apply_ladder(t, s, ms[0], ms, src, cache={}, support=sup, skips_use_tries=False)
    assert band.level >= Level.VERIFIED
    assert (own.label, own.level, own.confidence, own.waveform_id) == (band.label, band.level, band.confidence, band.waveform_id)
    assert own.verified_by == band.verified_by and own.in_band == []


def test_file_mode_does_not_skip_a_stage_on_the_stage_1_snr(scene):
    """Phase 6G (item 5): in a busy band stage 1 takes its noise floor beside the box, where another emitter sits, and
    measured 0 dB or less for BR/EDR packets 9-23 dB above the band's floor (100 MSps 2.4 GHz tracks 112 and 211, two
    open BR/EDR | LE ties); the verifiers' SNR gate (BR/EDR 3 dB) then skipped them. File mode no longer gates a stage
    on the stage-1 SNR; the live loop and --band-evidence (support None) keep the gate."""
    src, truth = scene
    hop = truth["bluetooth_classic"]
    t = _track([_region(a, b, hop["f"], hop["bw"]) for a, b in hop["bursts"]], 0)
    e = {x["id"]: x for x in load_library()["entries"]}["bluetooth_classic"]
    ms = [Match2(e, Match(e, 0.8, set(), [], True), 0.8, 1.0, 0.0, [], [])]
    s = {"measured": True, "mod": {"snr_db": -6.0}}                                # what stage 1 measured beside Wi-Fi
    _, own = cascade.apply_ladder(t, s, ms[0], ms, src, cache={}, support=Support.of(t, [(0.0, DUR)]), skips_use_tries=False)
    assert own.waveform_id == "bluetooth_classic" and own.level == Level.CONFIRMED, (own.attempts, own.evidence)
    _, gated = cascade.apply_ladder(t, s, ms[0], ms, src, cache={})
    assert gated.level == Level.CANDIDATE and gated.verify[0].evidence.startswith("skipped (SNR"), gated.verify[0].evidence


def test_a_hopper_crossing_the_advertising_channel_does_not_relabel_the_advertiser(scene):
    """A detector groups boxes by frequency: the advertiser's track on 2426 MHz also holds the boxes of the BR/EDR
    packets that hopped onto that channel. BR/EDR is tried first and confirms on those boxes of its own, but explains
    a minority of the track's boxes: the search goes on, and the advertiser's waveform, which explains most of them,
    labels the track. The BR/EDR result stays in decode_attempts."""
    src, truth = scene
    adv, hop = truth["bluetooth_le"], truth["bluetooth_classic"]
    regs = [_region(a, b, adv["f"], adv["bw"]) for a, b in adv["bursts"]] + [_region(a, b, hop["f"], hop["bw"]) for a, b in hop["bursts"][:4]]
    t = _track(regs, 0)
    sup = Support.of(t, [(0.0, DUR)])
    cl = _ladder(t, src, "bluetooth_le", {}, sup)
    tried = dict(cl.attempts)
    assert tried["bluetooth_classic"] == Level.CONFIRMED and list(tried).index("bluetooth_classic") < list(tried).index("bluetooth_le")
    assert cl.waveform_id == "bluetooth_le" and cl.level == Level.CONFIRMED and cl.label.startswith("Bluetooth_LE")


def test_cli_classify_own_evidence_and_the_band_evidence_switch(scene, tmp_path):
    """`nacw classify` on the scene written as a SigMF recording with one annotation per burst (the advertiser's and the
    hopper's boxes on 2426 MHz form one track, as a detector's would): the default run labels from own evidence and
    writes the in_band / coexist columns; --band-evidence reproduces the ladder before phase 5F (no in_band, no
    coexist) on the same tracks."""
    import csv
    import json

    from nacw import cli
    src, truth = scene
    stem = "scene_2g4"
    (tmp_path / f"{stem}.sigmf-data").write_bytes(np.asarray(src.iq, dtype=np.complex64).tobytes())
    anns = [{"core:sample_start": int(a * FS), "core:sample_count": max(1, int((b - a) * FS)), "core:freq_lower_edge": info["f"] - 0.5 * info["bw"],
             "core:freq_upper_edge": info["f"] + 0.5 * info["bw"], "core:label": "signal"} for info in truth.values() for a, b in info["bursts"]]
    (tmp_path / f"{stem}.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": FS, "core:version": "1.0.0"},
                                                             "captures": [{"core:sample_start": 0, "core:frequency": FC}], "annotations": anns}))
    rows = {}
    for mode, extra in (("own", []), ("band", ["--band-evidence"])):
        assert cli.main(["classify", "--quick", str(tmp_path / f"{stem}.sigmf-meta"), "--attempt-decode", "--no-write", "--quiet",
                         "--report-dir", str(tmp_path / mode)] + extra) == 0
        with open(tmp_path / mode / "lut_regions.csv", newline="") as f:
            rows[mode] = list(csv.DictReader(f))
    assert [r["track"] for r in rows["own"]] == [r["track"] for r in rows["band"]]
    assert all(r["in_band"] == "" and r["coexist"] == "" for r in rows["band"])
    assert all("in_band" in r and "coexist" in r for r in rows["own"])
    wifi = [r for r in rows["own"] if float(r["bw_hz"]) > 10e6]
    assert wifi and wifi[0]["estimate"].startswith("WiFi_2.4GHz") and wifi[0]["level"] == "confirmed", wifi[0]
