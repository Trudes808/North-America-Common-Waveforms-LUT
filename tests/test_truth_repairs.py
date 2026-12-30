"""What the truth run of 2026-12-28 found in stage 1 and in label text (docs/dev/reports/2026-12-29_truth_repairs_guesses.md): a repeat is no cyclic prefix, a channel plan that is a
preference, a record's own text for a waveform."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from nacw.core.library import check_shown_as, entry_by_id, load_library, load_manifest, shown_as
from nacw.core.tracks import Region, build_tracks
from nacw.pipeline.boxes import Pooled, _label_for
from nacw.stage1_lut.band_score import score_entry
from nacw.stage1_lut.decide import ASK_MIN, decide_v2
from nacw.stage1_lut.descriptor_score import cp_ceiling, t_ofdm


@pytest.fixture(scope="module")
def library():
    return load_library()


def peak(scs, height, ratio=100.0):
    return {"tu_s": 1.0 / scs, "scs_hz": scs, "height": height, "excess": height, "ratio": ratio}


def sdw(*peaks):
    return {"measured": True, "ofdm": {"measured": True, "peaks": list(peaks)}, "mod": {"class": "ofdm", "class_conf": 1.0, "snr_db": 20.0}}


# ------------------------------------------------------------------------------------------------ a repeat is no cyclic prefix
@pytest.mark.parametrize("record, peaks, agrees", [
    ("lte_laa_b46", [(400.0, 0.82), (200.0, 0.68), (15e3, 0.207)], False),            # the composed scene's own OFDM: 15 kHz with a prefix of a quarter of the symbol
    ("laa_5g", [(30e3, 0.757), (15e3, 0.754), (7.5e3, 0.752)], False),                # a content that repeats every 33 us
    ("lte_laa_b46", [(15e3, 0.066)], True),
    ("cell_700_ul", [(312.5e3, 0.10), (15e3, 0.064)], True),                          # a narrow uplink: the shape of its band gives the first peak
    ("wifi_2g4", [(556.0, 0.85), (312.5e3, 0.2)], True),                              # a frame sent again and again
    ("wifi_5g", [(312.5e3, 0.42)], True),                                             # short frames: the preamble repeats its symbols
])
def test_the_spacing_agrees_only_where_a_cyclic_prefix_can_have_made_the_peak(library, record, peaks, agrees):
    r = t_ofdm(entry_by_id(library)[record]["descriptor"], sdw(*(peak(*p) for p in peaks)))
    assert r.verified is agrees and (r.membership >= 0.6 if agrees else r.membership == 0.25)


def test_the_ceiling_is_twice_the_share_of_the_longest_prefix():
    assert cp_ceiling(15e3, [4.69e-6]) == pytest.approx(2 * 4.69 / (4.69 + 66.667), rel=1e-3)
    assert cp_ceiling(312.5e3, [0.8e-6, 0.4e-6]) == pytest.approx(0.4) and cp_ceiling(15e3, []) == float("inf")


# ------------------------------------------------------------------------------------------------ a channel plan that is a preference
def lora_track(fc, bw=125e3, rate=2e6):
    regs = [Region("x", fc - bw / 2, fc + bw / 2, 0.1 * k, 0.05, k, rate, 915e6, rate / 1024, 1e-4, 0.1) for k in range(4)]
    return build_tracks(regs, 20)[0]


@pytest.mark.parametrize("fc, on", [(914.9e6, True), (915.0e6, False)])
def test_lora_off_the_lorawan_raster_is_asked_for_and_not_labelled(library, fc, on):
    t, s = lora_track(fc), {"measured": False}
    best, matches, _ = decide_v2(t, s, {}, library, 0.10)
    m = next(m for m in matches if m.entry["id"] == "lora_us915")
    assert ("raster" in m.v1.verified) is on
    assert (m.conf > 0.8) if on else (m.v1.conf < 0.1 and m.conf == ASK_MIN)
    assert best is None or best.entry["id"] != "lora_us915"
    bare = {k: v for k, v in m.entry.items() if k != "grid"}                             # without the mark: as every other record
    assert score_entry(t, bare).free is None and score_entry(t, bare).conf == pytest.approx(m.v1.conf)


def test_the_mark_does_not_lift_what_is_too_wide(library):
    """A box far too wide for LoRa is not scored at all; a contradicted descriptor still counts."""
    e = entry_by_id(library)["lora_us915"]
    assert score_entry(lora_track(915.0e6, 5e6, 20e6), e) is None
    assert [x["id"] for x in library["entries"] if x.get("grid")] == ["lora_us915"]
    assert all("grid" not in x for x in load_manifest()["entries"])


# ------------------------------------------------------------------------------------------------ a record's own text for a waveform
def label(entry, waveform, variant="", ok=False, track=None):
    return _label_for(Pooled(waveform, entry, "ladder", None, None), SimpleNamespace(variant=variant, ok=ok), track)


def test_wifi_on_a_5_mhz_channel_is_a_drones_link_only_with_a_makers_frame(library):
    e = entry_by_id(library)["drone_link_ofdm"]
    assert label(e, "wifi_ofdm_5mhz") == label(e, "wifi_ofdm_5mhz", "5MHz", True) == "WiFi_OFDM_5MHz"
    assert label(e, "wifi_ofdm_5mhz", "DJI_5MHz", True) == "Drone_control_video_OFDM/DJI_5MHz"
    assert label(e, "dji_ocusync_link") == "Drone_control_video_OFDM"
    verified = SimpleNamespace(waveform_id="wifi_ofdm_5mhz", entry_id="drone_link_ofdm", label="Drone_control_video_OFDM")
    confirmed = SimpleNamespace(waveform_id="wifi_ofdm_5mhz", entry_id="drone_link_ofdm", label="Drone_control_video_OFDM/DJI_5MHz")
    assert label(e, "wifi_ofdm_5mhz", track=verified) == "WiFi_OFDM_5MHz"
    assert label(e, "wifi_ofdm_5mhz", track=confirmed) == "Drone_control_video_OFDM/DJI_5MHz"


@pytest.mark.parametrize("record, waveform, text", [("wifi_5g", "wifi_he_80211ax", "WiFi_5GHz/HE_ax"), ("wifi_5g", "wifi_vht_80211ac", "WiFi_5GHz/VHT_ac"),
                                                    ("wifi_5g", "wifi_ht_80211n", "WiFi_5GHz/HT_n"), ("wifi_2g4", "wifi_ht_80211n", "WiFi_2.4GHz/HT_n"),
                                                    ("wifi_6e", "wifi_he_80211ax", "WiFi_6GHz/HE_ax"), ("wifi_6e", "wifi_eht_80211be", "WiFi_6GHz/EHT_be"),
                                                    ("ism_900_generic", "itron_ert", "ISM_900MHz_device/ERT_meter"), ("ism_900_generic", "zwave_lr_912", "ISM_900MHz_device/Z-Wave_LR"),
                                                    ("wifi_5g", "wifi_ofdm_80211ag", "WiFi_5GHz")])
def test_a_verified_format_of_its_own_names_itself(library, record, waveform, text):
    e = entry_by_id(library)[record]
    assert label(e, waveform) == text
    if "/" in text:
        track = SimpleNamespace(waveform_id=waveform, entry_id=record, label=e["label"] + ("/OFDM" if "wifi" in record else ""))      # stage 1 read the non-HT part
        assert label(e, waveform, text.split("/")[1], True) == label(e, waveform, track=track) == text
    tie = SimpleNamespace(waveform_id=waveform, entry_id=record, label="A|B")
    assert label(e, waveform, track=tie) == "A|B"


def test_shown_as_is_checked():
    e = {"id": "x", "label": "L", "waveforms": ["w"], "shown_as": {"w": {"": "T"}}}
    check_shown_as(e)
    assert shown_as(e, "w") == "T" and shown_as(e, "w", "v") == "L/v" and shown_as(e, "u") == "L"
    for bad in ({"u": {"": "T"}}, {"w": "T"}, {"w": {}}):
        with pytest.raises(ValueError):
            check_shown_as(dict(e, shown_as=bad))


def test_a_strict_record_needs_what_it_requires_whatever_the_subcarriers_say(library):
    """The scene's two tracks: 20.7 MHz wide, 3 MHz off the channel, bursts of 17 ms; 15 kHz subcarriers alone made them LAA."""
    e = entry_by_id(library)["lte_laa_b46"]
    assert e["requires_strict"] is True and [x["id"] for x in library["entries"] if x.get("requires_strict")] == ["lte_laa_b46"]
    s = dict(sdw(peak(15e3, 0.066)), frame={}, packet={}, coarse={"n": 0}, fine={}, periods=[], lines={}, fs_hz=61.44e6)
    for fc, bw, want in ((5300e6, 18e6, True), (5302.9e6, 20.7e6, False)):
        regs = [Region("x", fc - bw / 2, fc + bw / 2, 0.1 * k, 0.005, k, 245.76e6, 5250e6, 60e3, 1e-4, 0.02) for k in range(6)]
        _, matches, _ = decide_v2(build_tracks(regs, 20)[0], s, {}, library, 0.10)
        assert any(m.entry["id"] == "lte_laa_b46" and m.eligible for m in matches) is want
