"""The owner's scenario on synthetic signals, real stages (PLAN 3.6): an always-on emitter is decoded once and never
again while it keeps being detected; a new emitter with different parameters appears on the same spot later and
produces exactly one new entry; a retune to a new band produces work; returning to the first band produces none.

Band A (2.4 GHz, 8 MSps around 2425.5 MHz): a BLE advertiser on channel 38 (2426 MHz) every 8-12 ms, from 0.5 s on also
an 802.15.4 network on channel 15 (2425 MHz), boxes from the truth at the resolution of a 1024-column detector at
25 MSps. Band B: an FM station (the fm_broadcast test transmitter) at 98.1 MHz."""
from __future__ import annotations

import numpy as np

from nacw.core.capture import SnippetSource
from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig

FS, FC = 8e6, 2425.5e6
BIN = 25e6 / 1024


def band_a(rng, dur: float, zig_from: float):
    from nacw.synth import modulators as sm
    from nacw.synth.waveforms.bluetooth_le import ble_adv_bits_air, ble_adv_pdu
    from nacw.synth.waveforms.ieee802154_oqpsk import oqpsk_chips_waveform, zigbee_chips, zigbee_frame_bytes, zigbee_ppdu_symbols
    x = np.zeros(int(dur * FS), np.complex64)
    boxes = []
    mac = bytes([0xC3, 0x11, 0x22, 0x33, 0x44, 0x55])
    t = 0.002
    n = np.arange(len(x))
    while t < dur - 0.003:
        sym = ble_adv_bits_air(ble_adv_pdu(mac, 0, "ARGUS", rng, 4), 38).astype(np.float64) * 2 - 1
        y = sm.cpm(sym, 1e6, FS, 0.5, 0.5, 2)
        a = int(t * FS)
        m = min(len(y), len(x) - a)
        x[a: a + m] += y[:m] * np.exp(2j * np.pi * 0.5e6 * n[a: a + m] / FS).astype(np.complex64)
        boxes.append((2426e6, 1.1e6, t, m / FS))
        t += float(rng.uniform(0.008, 0.012))
    t, seq = zig_from + 0.003, 1
    while t < dur - 0.006:
        chips = zigbee_chips(zigbee_ppdu_symbols(zigbee_frame_bytes(bytes(range(20)), seq, 0x1A2B, 0x0001, 0x0042)))
        y = oqpsk_chips_waveform(FS, chips)
        a = int(t * FS)
        m = min(len(y), len(x) - a)
        x[a: a + m] += 0.8 * y[:m] * np.exp(-2j * np.pi * 0.5e6 * n[a: a + m] / FS).astype(np.complex64)
        boxes.append((2425e6, 2.2e6, t, m / FS))
        t += float(rng.uniform(0.006, 0.01))
        seq += 1
    noise = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))).astype(np.complex64) * np.float32(np.sqrt(0.5 * 10 ** (-2.0) * FS / 1e6))
    return x + noise, boxes


def frames_of(boxes, src, src_t0: float, look: str, t_start: float, t_end: float, rate: float, fc: float, frame_s: float = 0.02):
    """Detections per detector frame (boxes quantised to the detector's bins), in time order."""
    out = []
    k0 = int(round(t_start / frame_s))
    for k in range(k0, int(round(t_end / frame_s))):
        a, b = k * frame_s, (k + 1) * frame_s
        dets = []
        for f, w, t0, dur in boxes:
            if a <= t0 < b:
                lo = np.floor((f - w / 2) / BIN) * BIN
                hi = np.ceil((f + w / 2) / BIN) * BIN
                dets.append(Detection(lo, hi, src_t0 + t0, dur, src, src_t0, "recording", k, BIN, 40e-6, frame_s, look, rate, fc))
        out.append((src_t0 + b, dets))
    return out


def play(live, frames, look, budget_fraction=50.0, frame_s=0.02):
    for t, dets in frames:
        live.submit(dets, t, look)
        live.step(budget_fraction * frame_s)


def test_owner_scenario_synthetic():
    rng = np.random.default_rng(7)
    lib = load_library(None, str(DEFAULT_LIBRARY))
    xa, boxes_a = band_a(rng, 1.0, zig_from=0.5)
    src_a = SnippetSource(xa, FS, FC)
    from nacw.synth.waveforms.fm_broadcast import SYNTH as FM
    case = FM.case(np.random.default_rng(3), 25.0, 0.0, 0.0)
    src_b = SnippetSource(case.iq, case.fs, case.fc_hz)
    live = LiveClassifier(lib, config=LiveConfig(split_wide=False))
    # band A, first half: only the BLE advertiser
    play(live, frames_of(boxes_a, src_a, 0.0, "A", 0.0, 0.5, 25e6, FC), "A")
    for _ in range(40):
        live.submit([], live.now + 0.05, "A")
        live.step(2.5)
    ble = [e for e in live.ledger.entries.values() if "Bluetooth_LE" in e.label and e.state == "settled"]
    assert len(ble) == 1 and ble[0].level.name == "CONFIRMED", live.ledger.to_markdown()
    n_att_ble = len(ble[0].attempts)
    entries_before = set(live.ledger.entries)
    # band A, second half: the advertiser goes on; an 802.15.4 network appears on the same spot
    play(live, frames_of(boxes_a, src_a, 0.0, "A", 0.5, 1.0, 25e6, FC), "A")
    for _ in range(40):
        live.submit([], live.now + 0.05, "A")
        live.step(2.5)
    assert len(ble[0].attempts) == n_att_ble                                          # never decoded again
    new = [live.ledger.entries[k] for k in set(live.ledger.entries) - entries_before if live.ledger.entries[k].kind != "sibling"]
    assert len(new) == 1 and "Zigbee" in new[0].label and new[0].level.name in ("VERIFIED", "CONFIRMED"), live.ledger.to_markdown()
    assert {e.eid for e in live.ledger.stack(2425.8e6)} >= {ble[0].eid, new[0].eid}  # a stack at that spot
    # retune to band B: work
    att0 = live.stats["attempts"]
    t0 = live.now
    fm_frames = [(t0 + 0.02 * (k + 1), [Detection(98.0e6, 98.2e6, t0 + 0.02 * k, 0.02, src_b, t0, "recording", k, BIN, 40e-6, 0.02, "B", 25e6, 98.1e6)])
                 for k in range(25)]
    play(live, fm_frames, "B")
    for _ in range(20):
        live.submit([], live.now + 0.05, "B")
        live.step(2.5)
    assert live.stats["attempts"] > att0 and any("FM_broadcast" in e.label for e in live.ledger.entries.values())
    # back to band A (the same recording played as later time): nothing new
    att1, n1, s1 = live.stats["attempts"], len(live.ledger), live.stats["measured"]
    t1 = live.now
    play(live, frames_of(boxes_a, src_a, t1, "A", 0.5, 1.0, 25e6, FC), "A")
    assert live.stats["attempts"] == att1 and len(live.ledger) == n1 and live.stats["measured"] == s1
    labs = [lab for lab in live.labels.values() if lab.t > t1]
    assert labs and all(lab.status == "explained" for lab in labs)


def test_batched_stage1_gives_the_ledger_of_the_legacy_measurement():
    """Stage 1 of the live loop batched (stage1_lut.measure_batch.measure_windows: the new entries of a step measured
    together, each on its own window) labels the band as the legacy per-entry measure_track does: the same entries,
    labels, levels and states. The recording is a Channelizer over the band-A samples (the batched path needs a source
    it can cut windows from: a recording, not a snippet)."""
    from nacw.core.channelizer import Channelizer
    rng = np.random.default_rng(11)
    lib = load_library(None, str(DEFAULT_LIBRARY))
    xa, boxes_a = band_a(rng, 0.6, zig_from=0.3)
    out = {}
    for engine in ("legacy", "batch"):
        src = Channelizer.from_array(xa, FS, FC, xp=np)
        live = LiveClassifier(lib, config=LiveConfig(split_wide=False, measure_engine=engine, sweeps=False))
        play(live, frames_of(boxes_a, src, 0.0, "A", 0.0, 0.6, 25e6, FC), "A")
        for _ in range(40):
            live.submit([], live.now + 0.05, "A")
            live.step(2.5)
        out[engine] = (sorted((round(e.fc / 1e3), e.label_text, e.level.name, e.state, e.kind) for e in live.ledger.entries.values()),
                       live.stats["stage1_batches"], live.stats["measured"])
    assert out["batch"][1] > 0 and out["legacy"][1] == 0
    assert out["batch"][0] == out["legacy"][0]
    assert any("Bluetooth_LE" in x[1] and x[2] == "CONFIRMED" for x in out["batch"][0])
