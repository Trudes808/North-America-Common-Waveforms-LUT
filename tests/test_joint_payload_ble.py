"""The genuine sync around random payload (phase 6B round 3): the null under which a sync is no evidence, for the joint-
form waveforms of Bluetooth LE advertising (bluetooth_le, ble_beacons_trackers).

Frames: the standard preamble and the advertising access address 0x8E89BED6, then a header whose length field is
right (so the receiver checks the CRC where a real one would be) around random payload bytes and a RANDOM CRC-24, all
whitened as on air, LE 1M GFSK, 20 dB, the test transmitter's timing. Only the CRC can tell such a packet from a real
one, and it passes by chance with 3 2^-24 per packet. Asserted: the whole result never confirms, and no packet's own
box (each event in a box of its own, its figures computed without the guard of the whole result) reaches 24 bits.
NACW_JOINT_PAYLOAD=<file> appends one JSON line per case (largest box bits, whole bits, checks that passed).

    python -m pytest -m "slow or not slow" tests/test_joint_payload_ble.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import emission, place
from nacw.synth.waveforms.bluetooth_le import BluetoothLeSynth
from nacw.core.tracks import Region
from nacw.stage3_demod.waveforms.bluetooth_le import BLE_ADV_AA, ble_whitening_seq

WAVEFORMS = ("bluetooth_le", "ble_beacons_trackers")
FAST, SLOW = 3, 25


def _bits(v: bytes) -> np.ndarray:
    return np.array([(b >> k) & 1 for b in v for k in range(8)], dtype=np.uint8)


class RandomPayload(BluetoothLeSynth):
    """The test transmitter's packets with the genuine preamble + access address and random content and CRC."""

    def frames(self, rng):
        dur = 0.2
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        ch = int(rng.choice([37, 38, 39]))
        aa = _bits(BLE_ADV_AA.to_bytes(4, "little"))
        pre = np.array([(i + int(aa[0])) % 2 for i in range(8)], dtype=np.uint8)        # the standard's preamble
        t, n = 0.001, 0
        while t < dur - 0.01:
            L = int(rng.integers(6, 38))
            pdu = bytes([int(rng.integers(0, 16)), L]) + bytes(int(x) for x in rng.integers(0, 256, L))
            body = np.concatenate([_bits(pdu), rng.integers(0, 2, 24).astype(np.uint8)])     # a random CRC
            bits = np.concatenate([pre, aa, body ^ ble_whitening_seq(ch, len(body))])
            place(buf, sm.cpm(bits.astype(np.float64) * 2 - 1, 1e6, self.fs, 0.5, 0.5, 2), self.fs, t)
            t += float(rng.uniform(0.004, 0.02))
            n += 1
        fc = {37: 2402e6, 38: 2426e6, 39: 2480e6}[ch]
        return buf, {"channel": ch, "n_packets": n, "fc_hz": fc}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        c = super().case(rng, snr_db, f_off_hz, t_off_s)
        c.fc_hz = c.truth["fc_hz"]
        return c


def check_case(wid: str, case, what: str) -> dict:
    """Run the waveform on the case (with and without the verifier's result); assert no confirmation, whole or per box."""
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    v = ver.verify(emission(case))
    out = {"waveform": wid, "case": what, "max_box_bits": 0.0, "whole_bits": 0.0, "checks_passed": 0}
    for d in (dem.demod(emission(case), v if v.verified else None), dem.demod(emission(case), None)):
        lvl, _, _ = ladder(0.5, v, d)
        assert lvl < Level.CONFIRMED, f"{wid} confirmed on {what}: {d.evidence}"
        out["whole_bits"] = max(out["whole_bits"], float(d.integrity_bits))
        out["checks_passed"] = max(out["checks_passed"], len(d.events or []))
        dur = len(case.iq) / case.fs
        for e in d.events or []:                       # every passed check in a box of its own, no whole-result guard
            reg = Region("p", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, 1e-5), 0, case.fs, case.fc_hz, 2e4, 5.12e-5, 0.0262)
            sup = bx.box_support(reg, [(0.0, dur)])
            own = [x for x in d.events if sup.owns(x)]
            bits = dem.check_events(own, d.search)[0]
            out["max_box_bits"] = max(out["max_box_bits"], bits)
            assert bits < CONFIRM_MIN_INTEGRITY_BITS, f"{wid} box reached {bits:.1f} bits on {what}"
    path = os.environ.get("NACW_JOINT_PAYLOAD")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(out) + "\n")
    return out


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_genuine_sync_random_payload_fast(wid):
    for s in range(FAST):
        check_case(wid, RandomPayload().case(np.random.default_rng(4100 + s), 20.0), f"seed {4100 + s}")


@pytest.mark.slow
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_genuine_sync_random_payload_many_seeds(wid):
    for s in range(SLOW):
        check_case(wid, RandomPayload().case(np.random.default_rng(4200 + s), 20.0), f"seed {4200 + s}")


def test_the_frames_are_located_by_the_verifier():
    """The stress is real: the verifier finds the genuine access address in these frames (the sync is matched)."""
    case = RandomPayload().case(np.random.default_rng(4100), 20.0)
    v = registry.verifier("bluetooth_le").verify(emission(case))
    assert v.verified and len(v.events) >= 5, v.evidence
