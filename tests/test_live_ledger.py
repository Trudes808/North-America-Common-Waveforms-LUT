"""The channel ledger of the live mode (pipeline.ledger): matching, stacking, joining, ageing, save and reload."""
from __future__ import annotations

import json

from nacw.core.types import Level
from nacw.pipeline.ledger import (Entry, Footprint, Ledger, Params, Tolerances, ceiling_of, compare_params, keep_identity,
                                  merge_params, params_from_sdw, waveform_ceiling)


def _entry(led: Ledger, f_lo, f_hi, bin_hz=24e3, state="settled", level=Level.CONFIRMED, label="FM_broadcast", **kw) -> Entry:
    e = Entry(led.new_id(), [Footprint(f_lo, f_hi, bin_hz)], Params(0.5 * (f_lo + f_hi), f_hi - f_lo, **kw.pop("params", {})),
              state=state, stage="measured", level=level, label=label, **kw)
    return led.add(e)


def test_geometry_match_same_footprint_only():
    led = Ledger()
    e = _entry(led, 98.0e6, 98.2e6)
    assert led.geometry_match(98.0e6 + 24e3, 98.2e6 + 24e3, 24e3) == [e]          # one bin of jitter
    assert led.geometry_match(98.0e6, 98.26e6, 24e3) == [e]                       # a little wider
    assert led.geometry_match(98.05e6, 98.12e6, 24e3) == []                       # a fragment is not the same footprint
    assert led.geometry_match(97.0e6, 99.0e6, 24e3) == []                         # a box spanning it is not either
    assert led.geometry_match(98.0e6, 98.2e6, 24e3, states=("pending",)) == []    # state filter


def test_stack_holds_several_waveforms_at_one_spot():
    led = Ledger()
    ble = _entry(led, 2425.5e6, 2426.5e6, 12e3, label="Bluetooth_LE")
    bredr = _entry(led, 2425.6e6, 2426.4e6, 12e3, label="Bluetooth_BR_EDR", level=Level.VERIFIED)
    wifi = _entry(led, 2417e6, 2437e6, 98e3, label="WiFi_2.4GHz", level=Level.CANDIDATE)
    zig = _entry(led, 2424e6, 2426e6, 12e3, label="Zigbee_802.15.4", level=Level.CANDIDATE)
    _entry(led, 2480e6, 2481e6, 12e3, label="Bluetooth_LE")
    st = led.stack(2426e6)
    assert {e.eid for e in st} == {ble.eid, bredr.eid, wifi.eid, zig.eid}
    assert st[0].level == Level.CONFIRMED and st[-1].level == Level.CANDIDATE
    groups = led.channels()
    assert len(groups) == 2 and len(groups[0]) == 4
    md = led.to_markdown()
    assert md.count("\n") == 2 + 5 and "~Bluetooth_BR_EDR" in md and "| Bluetooth_LE |" in md


def test_novelty_footprint_channel_and_descriptor():
    led = Ledger()
    st = _entry(led, 98.0e6, 98.2e6, params={"mod_class": "fm", "class_conf": 0.7, "snr_db": 25.0, "dev_hz": 60e3})
    st.channel = (98.1e6, 200e3)
    same = Params(98.1e6, 200e3, mod_class="fm", class_conf=0.7, snr_db=22.0, dev_hz=55e3)
    assert led.novelty(98.0e6, 98.2e6, 24e3, same) is st
    frag = Params(98.06e6, 48e3, mod_class="unknown", snr_db=-3.0)                # a weak fragment inside the channel
    assert led.novelty(98.036e6, 98.084e6, 24e3, frag) is st
    other = Params(98.1e6, 200e3, mod_class="ofdm", class_conf=0.8, snr_db=20.0)  # another waveform on the same box
    assert led.novelty(98.0e6, 98.2e6, 24e3, other) is None
    outside = Params(98.4e6, 200e3, mod_class="fm", class_conf=0.7, snr_db=22.0)
    assert led.novelty(98.3e6, 98.5e6, 24e3, outside) is None


def test_wide_fragment_of_a_wifi_channel_is_compared_with_the_waveform_class():
    """Phase 7S round 2: a box 3 MHz or wider inside a verified Wi-Fi channel and narrower than a packet is compared with
    the waveform's class (OFDM: modulation group and sub-carrier spacing), not with what the entry's first box measured."""
    led = Ledger()
    w = _entry(led, 2427e6, 2447e6, 98e3, level=Level.VERIFIED, label="WiFi_2.4GHz", waveform_id="wifi_ofdm_80211ag",
               params={"mod_class": "fm", "class_conf": 0.7, "snr_db": 18.0, "burst_s": 0.9e-3, "duty": 0.2})
    w.channel = (2437e6, 20e6)
    piece = Params(2433e6, 6e6, mod_class="ofdm", class_conf=1.0, snr_db=20.0, ofdm_scs_hz=312.5e3, burst_s=0.1e-3, duty=0.1)
    assert led.novelty(2430e6, 2436e6, 98e3, piece) is w
    off = Ledger(Tolerances(wide_fragment_hz=None))                               # the rule switched off: the first box's
    off.add(w)                                                                    # class ("fm") keeps the OFDM piece apart
    assert off.novelty(2430e6, 2436e6, 98e3, piece) is None
    other = Params(2433e6, 6e6, mod_class="fsk", class_conf=0.8, snr_db=26.0)    # a confident single-carrier box: not this class
    assert led.novelty(2430e6, 2436e6, 98e3, other) is None
    spacing = Params(2433e6, 6e6, mod_class="ofdm", class_conf=1.0, snr_db=20.0, ofdm_scs_hz=892e3)
    assert led.novelty(2430e6, 2436e6, 98e3, spacing) is None
    whole = Params(2437e6, 18e6, mod_class="ofdm", class_conf=1.0, snr_db=20.0, burst_s=0.1e-3, duty=0.1)
    assert led.novelty(2428e6, 2446e6, 98e3, whole) is None                       # a whole packet's box: compared as before
    bt = Params(2433e6, 1e6, mod_class="ofdm", class_conf=1.0, snr_db=20.0)
    assert led.novelty(2432.5e6, 2433.5e6, 98e3, bt) is None                      # narrow (Bluetooth-like) boxes: left alone
    noise = Params(2433e6, 4e6, mod_class="noise", class_conf=0.5, snr_db=19.0)  # no class shown (a wide Bluetooth box on
    assert led.novelty(2431e6, 2435e6, 98e3, noise) is None                       # the real capture): not absorbed
    weak = Params(2433e6, 6e6, mod_class="ofdm", class_conf=1.0, snr_db=6.0)
    assert led.novelty(2430e6, 2436e6, 98e3, weak) is None                        # a class below 10 dB shows nothing
    d = _entry(led, 2452e6, 2472e6, 98e3, level=Level.CONFIRMED, label="WiFi_2.4GHz", waveform_id="wifi_80211b_dsss",
               params={"mod_class": "am", "class_conf": 0.7, "snr_db": 12.0})
    d.channel = (2462e6, 20e6)
    sc = Params(2460e6, 6e6, mod_class="fsk", class_conf=0.8, snr_db=13.0)       # 802.11b: single carrier, 5 MHz or wider
    assert led.novelty(2457e6, 2463e6, 98e3, sc) is d
    ble = Params(2460e6, 3.5e6, mod_class="fsk", class_conf=0.8, snr_db=20.0)    # a Bluetooth-wide box of the same group
    assert led.novelty(2458.3e6, 2461.8e6, 98e3, ble) is None


def test_compare_params_fields():
    tol = Tolerances()
    ble = Params(2426e6, 1e6, mod_class="fsk", class_conf=0.8, snr_db=20, dev_hz=250e3, burst_s=0.3e-3, duty=0.05)
    bredr = Params(2426e6, 1e6, mod_class="fsk", class_conf=0.8, snr_db=20, dev_hz=160e3, burst_s=0.4e-3, duty=0.05)
    assert any("deviation" in c for c in compare_params(ble, bredr, tol))
    assert compare_params(ble, Params(2426e6, 1e6, snr_db=3.0), tol) == []        # unmeasured fields are neutral
    long_ = Params(2426e6, 1e6, burst_s=3e-3, duty=0.2)
    assert any("burst" in c for c in compare_params(Params(2426e6, 1e6, burst_s=0.3e-3, duty=0.05), long_, tol))
    ofdm = Params(2427e6, 20e6, ofdm_scs_hz=312.5e3)
    assert compare_params(ofdm, Params(2427e6, 20e6, ofdm_scs_hz=15e3), tol)
    m = merge_params(ble, Params(2426e6, 1e6, dev_hz=230e3, snr_db=10))
    assert m.n == 2 and 230e3 < m.dev_hz < 250e3 and m.mod_class == "fsk"


def test_params_from_sdw():
    sdw = {"measured": True, "fc_hz": 98.1e6, "mod": {"snr_db": 20.0, "class": "fm", "class_conf": 0.7, "obw99_hz": 180e3, "centroid_hz": 1e3,
                                                     "dev_est_hz": 60e3},
           "lines": {"abs2": [[19e3, 12.0]], "finst": []}, "coarse": {"dur_p50": 0.02, "duty": 1.0}, "ofdm": {}}
    p = params_from_sdw(sdw, 98.0e6, 98.2e6, "continuous")
    assert p.mod_class == "fm" and p.dev_hz == 60e3 and p.obw_hz == 180e3 and p.centroid_hz == 98.101e6 and p.rate_hz == 19e3
    assert params_from_sdw({"measured": False}, 1e6, 2e6).mod_class is None


def test_join_footprints_bounded():
    led = Ledger()
    e = _entry(led, 100e6, 100.2e6)
    e.add_footprint(100e6 + 24e3, 100.2e6 + 24e3, 24e3)                        # same shape: counted, not added
    assert len(e.footprints) == 1 and e.footprints[0].n == 2
    for k in range(20):
        e.add_footprint(100e6 + k * 5e3, 100.03e6 + k * 5e3, 1e3, max_n=4)
    assert len(e.footprints) == 4
    assert e.footprints[0].n == 2                                                # the most seen stays


def test_ageing_and_expiry():
    led = Ledger(stale_after_s=10.0, expire_after_s=None)
    e = _entry(led, 100e6, 100.2e6)
    assert led.touch(e, 1.0) is False                                            # first sighting
    assert led.touch(e, 5.0) is False
    assert led.touch(e, 20.0) is True and e.stale                                # 15 s unseen: stale, re-check cheaply
    assert led.expire(1e6) == []                                                 # expiry off by default
    led.expire_after_s = 100.0
    assert led.expire(500.0) == [e.eid] and len(led) == 0


def test_save_and_reload(tmp_path):
    led = Ledger(stale_after_s=30.0)
    e = _entry(led, 739e6, 749e6, 30e3, label="cellular_downlink_700/LTE", params={"mod_class": "ofdm", "ofdm_scs_hz": 15e3})
    e.identity = keep_identity({"pci": 208, "nid1": 69, "adv_addresses": ["AA:BB"], "names": ["x"], "sfn": 12})
    e.channel = (744e6, 10e6)
    e.attempts.append({"t": 0.1, "window_s": 0.04, "level": "confirmed", "seconds": 1.2})
    p = _entry(led, 2426e6 - 0.5e6, 2426e6 + 0.5e6, 12e3, state="parked", level=Level.CANDIDATE, label="Bluetooth_BR_EDR|Bluetooth_LE")
    p.alternatives = ["Bluetooth_BR_EDR", "Bluetooth_LE"]
    path = led.save(tmp_path / "ledger.json")
    led2 = Ledger.load(path)
    assert len(led2) == 2 and led2.stale_after_s == 30.0
    e2 = led2.entries[e.eid]
    assert e2.identity == {"pci": 208, "nid1": 69} and e2.channel == (744e6, 10e6) and e2.level == Level.CONFIRMED
    assert e2.params.ofdm_scs_hz == 15e3 and e2.attempts[0]["level"] == "confirmed"
    assert led2.entries[p.eid].label_text == "~Bluetooth_BR_EDR|Bluetooth_LE"
    assert led2.new_id() not in (e.eid, p.eid)
    assert json.loads(path.read_text())["version"].startswith("nacw ledger")
    led2.to_csv(tmp_path / "ledger.csv")
    assert (tmp_path / "ledger.csv").read_text().count("\n") == 3


def test_label_text_levels():
    led = Ledger()
    assert _entry(led, 1e6, 2e6, level=Level.CONFIRMED, label="X").label_text == "X"
    assert _entry(led, 1e6, 2e6, level=Level.VERIFIED, label="X").label_text == "~X"
    assert _entry(led, 1e6, 2e6, level=Level.DETECTED, label="signal").label_text == "signal"


def test_waveform_ceiling_declared_or_derived():
    from nacw.core import registry
    assert waveform_ceiling("fm_broadcast") == Level.CONFIRMED                  # has a demodulator
    assert waveform_ceiling("no_such_waveform") == Level.CANDIDATE
    assert ceiling_of([]) == Level.CANDIDATE
    dem = registry.demodulator("fm_broadcast")
    old = getattr(dem, "ceiling", None)
    try:
        dem.ceiling = Level.VERIFIED                                             # a waveform may declare its ceiling
        assert waveform_ceiling("fm_broadcast") == Level.VERIFIED
    finally:
        dem.ceiling = old


def test_a_verified_licensed_carrier_explains_boxes_inside_its_band_only():
    """Phase 7S: a verified LTE carrier keeps its occupied band (Entry.carrier) beside its 1.08 MHz channel; a box inside
    the band is the carrier however narrow and whatever its own descriptor says (carrier_match at the gate, relation
    "carrier" in the novelty test); outside it, or for a waveform that shares its channel (Wi-Fi), the old rules hold."""
    led = Ledger()
    lte = _entry(led, 729.25e6, 733.75e6, 30.5e3, level=Level.VERIFIED, label="cellular_downlink_700/LTE",
                 params={"mod_class": "ofdm", "class_conf": 0.9, "snr_db": 15.0})
    lte.waveform_id, lte.channel, lte.carrier = "lte_downlink", (731.5e6, 1.08e6), (731.5e6, 4.5e6)
    frag = Params(729.85e6, 122e3, mod_class="cw", class_conf=0.9, snr_db=12.0)          # a 122 kHz piece measured "cw"
    assert led.carrier_match(729.79e6, 729.91e6, 30.5e3) == [lte]
    assert lte.relation(729.79e6, 729.91e6, 30.5e3) == "carrier"
    assert led.novelty(729.79e6, 729.91e6, 30.5e3, frag) is lte
    assert led.carrier_match(726.0e6, 726.2e6, 30.5e3) == []                               # outside the band
    lte.level = Level.CANDIDATE
    assert led.carrier_match(729.79e6, 729.91e6, 30.5e3) == []                             # only once verified
    lte.level = Level.VERIFIED
    wifi = _entry(led, 2427e6, 2447e6, 24e3, level=Level.CONFIRMED, label="WiFi_2.4GHz/OFDM")
    wifi.waveform_id, wifi.channel, wifi.carrier = "wifi_ofdm_80211ag", (2437e6, 20e6), (2437e6, 20e6)
    assert led.carrier_match(2436e6, 2437e6, 24e3) == []                                  # Wi-Fi is not a licensed carrier
    d = json.loads(json.dumps(lte.to_dict()))
    assert tuple(Entry.from_dict(d).carrier) == (731.5e6, 4.5e6)
