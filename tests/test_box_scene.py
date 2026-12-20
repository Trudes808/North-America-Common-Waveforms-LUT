"""Every detection box takes its own waveform (phase 6B acceptance), on a recording with ground truth per box.

One 2.4 GHz recording at 20 MSps holds, one after the other: LE advertising on channel 38 (2426 MHz); a BR/EDR piconet
on hop channel 28 (2430 MHz), whose LAP its own packets confirm; ONE packet of the same piconet on hop channel 21
(2423 MHz); 802.15.4 frames on channel 15 (2425 MHz); Wi-Fi non-HT PPDUs on channel 4 (2427 MHz, 16.6 MHz wide); an LE
data connection on one data channel (its AA and CRCInit confirmed by its distinct PDUs); later ONE more PDU of that link
on the same channel; and a detector box over noise. The detector boxes are the ground-truth bursts, one region each;
each emitter's boxes form one track (the single packets and the noise box tracks of their own), laddered with all
four records as stage-1 candidates, its own record last, as in tests/test_own_evidence_scene.py. Then every box is
labelled from its own events (pipeline.boxes.label_boxes):
  * every box of every emitter takes its emitter's waveform, at verified or above;
  * the lone BR/EDR packet is confirmed through the piconet's LAP (identity-linked); without the piconet's channel in
    the pool it is not;
  * the lone LE data PDU is confirmed through the link's AA and CRCInit (identity-linked);
  * the noise box stays `signal`.
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.library import load_library
from nacw.core.tracks import Region, Track
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline import cascade
from nacw.pipeline.attribution import Support
from nacw.stage1_lut.band_score import Match
from nacw.stage1_lut.decide import Match2
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import on_power, resample_complex
from nacw.synth.waveforms.bluetooth_le_data import DATA_CHANNEL_HZ, packet_bits

from tests.test_own_evidence_scene import _bursts

FS, FC = 20e6, 2427e6
ROW, BIN = 51.2e-6, FS / 1024
SNR_DB = 25.0
DUR = 0.66
RECORDS = ["bluetooth_le", "bluetooth_classic", "zigbee_802154", "wifi_2g4"]
OWN_RECORD = {"bluetooth_le": "bluetooth_le", "bluetooth_classic": "bluetooth_classic", "ieee802154_oqpsk": "zigbee_802154",
              "wifi_ofdm_80211ag": "wifi_2g4", "bluetooth_le_data": "bluetooth_le"}


def _add(buf, x, fs, f, t0, bw):
    """x (at fs, clean) into the recording at RF f from t0 s, SNR_DB over its own band; returns its bursts (s)."""
    bursts = _bursts(np.asarray(x), fs)
    y = resample_complex(np.asarray(x, dtype=np.complex64), fs, FS)
    y = y * np.sqrt(bw / 1e6 / on_power(np.asarray(x, dtype=np.complex64)))
    n0 = int(t0 * FS)
    n = min(len(y), len(buf) - n0)
    t = (np.arange(n) + n0) / FS
    buf[n0:n0 + n] += (y[:n] * np.exp(2j * np.pi * (f - FC) * t)).astype(np.complex64)
    return [(t0 + a, t0 + b) for a, b in bursts if t0 + b < DUR]


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(66)
    buf = np.zeros(int(DUR * FS), dtype=np.complex64)
    truth = {}                                           # name -> waveform, f, box width, bursts
    sy = registry.synth("bluetooth_le")
    x, tr = sy.frames(rng)
    while tr["channel"] != 38:
        x, tr = sy.frames(rng)
    truth["adv"] = ("bluetooth_le", 2426e6, 1.0e6, _add(buf, x, sy.fs, 2426e6, 0.005, 1.0e6))
    sy = registry.synth("bluetooth_classic")
    x, tr = sy.frames(rng)
    truth["piconet"] = ("bluetooth_classic", 2430e6, 1.0e6, _add(buf, x, sy.fs, 2430e6, 0.19, 1.0e6))
    a, b = _bursts(np.asarray(x), sy.fs)[1]                                   # one packet of the same piconet
    one = np.asarray(x)[int(a * sy.fs) - 40: int(b * sy.fs) + 40]
    truth["lone_br"] = ("bluetooth_classic", 2423e6, 1.0e6, _add(buf, one, sy.fs, 2423e6, 0.395, 1.0e6))
    sy = registry.synth("ieee802154_oqpsk")
    x, _ = sy.frames(rng)
    truth["zigbee"] = ("ieee802154_oqpsk", 2425e6, 2.0e6, _add(buf, x, sy.fs, 2425e6, 0.400, 2.0e6))
    sy = registry.synth("wifi_ofdm_80211ag")
    x, _ = sy.frames(rng)
    truth["wifi"] = ("wifi_ofdm_80211ag", 2427e6, 16.6e6, _add(buf, x, sy.fs, 2427e6, 0.432, 16.6e6))
    sy = registry.synth("bluetooth_le_data")
    x, tr = sy.frames(rng)
    while not 2419e6 <= DATA_CHANNEL_HZ[tr["channel"]] <= 2435e6:
        x, tr = sy.frames(rng)
    f_le = DATA_CHANNEL_HZ[tr["channel"]]
    bw_le = 2.0e6 if tr["rate"] > 1.5e6 else 1.0e6
    truth["link"] = ("bluetooth_le_data", f_le, bw_le, _add(buf, x, sy.fs, f_le, 0.44, bw_le))
    bits = packet_bits(tr["aa"], tr["crc_init"], tr["channel"], 2, 1, 1, 0, bytes(range(7, 19)), tr["rate"])
    pdu = sm.cpm(bits.astype(np.float64) * 2 - 1, tr["rate"], sy.fs, 0.5, 0.5, 2)
    pdu = np.concatenate([np.zeros(64, np.complex64), np.asarray(pdu, np.complex64), np.zeros(64, np.complex64)])
    truth["lone_le"] = ("bluetooth_le_data", f_le, bw_le, _add(buf, pdu, sy.fs, f_le, 0.645, bw_le))
    truth["noise"] = ("", 2433.5e6, 0.5e6, [(0.30, 0.3005)])
    noise = (rng.standard_normal(len(buf)) + 1j * rng.standard_normal(len(buf))).astype(np.complex64) * np.sqrt(10 ** (-SNR_DB / 10) * FS / 1e6 / 2)
    return SnippetSource(buf + noise, FS, FC), truth


def _region(t0, t1, f, bw):
    return Region("scene", f - 0.5 * bw, f + 0.5 * bw, t0, t1 - t0, int(t0 // (512 * ROW)), FS, FC, BIN, ROW, 512 * ROW)


def _matches(own_record: str) -> list:
    lib = {e["id"]: e for e in load_library()["entries"]}
    return [Match2(lib[r], Match(lib[r], 0.8, set(), [], True), 0.8, 1.0, 0.0, [], []) for r in [x for x in RECORDS if x != own_record] + [own_record]]


@pytest.fixture(scope="module")
def labelled(scene):
    """(tracks by name, the rows, the pool, the box labels): run_capture's file-mode steps on the scene's tracks."""
    src, truth = scene
    obs = [(0.0, DUR)]
    pool, cache = bx.ResultPool(), {}
    tracks, rows, names = [], [], {}
    for name, (w, f, bw, bursts) in truth.items():
        regs = [_region(a, b, f, bw) for a, b in bursts]
        t = Track(len(tracks), regs, core=list(regs), f_lo=f - 0.5 * bw, f_hi=f + 0.5 * bw, fc=f, bw=bw)
        tracks.append(t)
        names[name] = t
        if not w:
            rows.append({"track": t.tid, "level": "detected", "estimate": "signal", "confidence": "", "entry": "", "_class": None})
            continue
        ms = _matches(OWN_RECORD[w])
        _, cl = cascade.apply_ladder(t, {"measured": True, "mod": {"snr_db": SNR_DB}}, ms[0], ms, src, max_protocols=12, cache=cache,
                                     support=Support.of(t, obs), skips_use_tries=False, pool=pool)
        rows.append({"track": t.tid, "level": cl.level.name.lower(), "estimate": cascade.label_text(cl), "confidence": cl.confidence,
                     "entry": cl.entry_id, "_class": cl})
    out = bx.label_boxes(tracks, rows, pool, obs)
    return names, rows, pool, out


def test_every_box_takes_its_own_waveform(scene, labelled):
    _, truth = scene
    names, rows, pool, out = labelled
    for name, (w, _, _, bursts) in truth.items():
        if not w:
            continue
        bs = out[names[name].tid]
        assert len(bs) == len(bursts) and bs, name
        for b in bs:
            assert b.level >= Level.VERIFIED and b.how in (bx.HOW_OWN, bx.HOW_LINKED), (name, b.how, b.level, b.label, b.evidence)
            ok = {w} | ({"ble_beacons_trackers"} if w == "bluetooth_le" else set())
            assert b.waveform in ok, (name, b.waveform, b.label, b.also)


def test_a_lone_brerdr_packet_of_a_known_piconet_is_confirmed(scene, labelled):
    names, rows, pool, out = labelled
    b, = out[names["lone_br"].tid]
    assert b.how == bx.HOW_LINKED and b.level == Level.CONFIRMED and b.waveform == "bluetooth_classic"
    assert b.linked["known"] >= 1 and b.label.startswith("Bluetooth_BR_EDR")
    # without the piconet's channel in the recording, the same packet is evidence of its own only
    alone = bx.ResultPool()
    for it in pool.items:
        if not (it.waveform == "bluetooth_classic" and any(abs(e.fc - 2430e6) < 0.5e6 for e in (it.v.events if it.v and it.v.events else []))):
            alone.add(it.waveform, it.entry, it.v, it.d, it.role)
    t = names["lone_br"]
    b2, = bx.label_boxes([t], [r for r in rows if r["track"] == t.tid], alone, [(0.0, DUR)])[t.tid]
    assert b2.how == bx.HOW_OWN and b2.level < Level.CONFIRMED and b2.waveform == "bluetooth_classic"


def test_a_lone_le_data_pdu_of_a_known_link_is_confirmed(labelled):
    names, rows, pool, out = labelled
    b, = out[names["lone_le"].tid]
    assert b.how == bx.HOW_LINKED and b.level == Level.CONFIRMED and b.waveform == "bluetooth_le_data", (b.how, b.level, b.evidence)
    assert b.linked["events"] == 1 and b.label.startswith("Bluetooth_LE")


def test_the_piconet_and_the_link_boxes_are_confirmed_through_their_identity(labelled):
    """Each box of the piconet and of the link holds one packet: alone it is verified at most; the LAP (AA and
    CRCInit) the OTHER packets confirm makes it confirmed."""
    names, rows, pool, out = labelled
    for name in ("piconet", "link"):
        lv = [b.level for b in out[names[name].tid]]
        how = {b.how for b in out[names[name].tid]}
        assert lv.count(Level.CONFIRMED) >= 0.8 * len(lv) and bx.HOW_LINKED in how, (name, lv, how)


def test_the_noise_box_stays_signal(labelled):
    names, rows, pool, out = labelled
    b, = out[names["noise"].tid]
    assert (b.label, b.level, b.how, b.n_events) == ("signal", Level.DETECTED, bx.HOW_NONE, 0)
