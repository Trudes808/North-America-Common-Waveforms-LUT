"""Genuine sync, random payload (phase 6B round 3): the structured negative of the joint form that the negative sets
lack, for the joint-form waveforms of group g1 (IEEE 802.15.4 O-QPSK, Itron ERT, UAT 978).

Each waveform's test transmitter (nacw/synth/waveforms/<id>.py: its timing, chip / bit rate, carrier offset, noise at
20 dB) sends its GENUINE sync and random bits where the packet's content and its check would be:

  * 802.15.4: preamble + SFD + PHR (the length) as sent, the PSDU (MAC header, payload, FCS) random, 13-71 bytes for the
    data frames and 5 for their imm-ACKs, the transmitter's spacing, as many frames as the 30 ms record holds;
  * ERT: the SCM preamble 0x1F2A60 (21 bits) or the SCM+ sync + protocol id 0x16A31E (24 bits), then random bits to
    96 / 128 bits, OOK Manchester at the meters' own chip rates;
  * UAT: the ADS-B sync (Basic 276 / Long 420 bits) or the uplink sync (4452 bits), then random bits.

Under this null the sync is no evidence: only the check discriminates, and the floor of the joint form
(stage3_demod.base.JOINT_MIN_CHECK_BITS: a packet's sync is credited only when its own check net of its hypotheses
reaches 16 bits) bounds a credited packet at 2^-16 per located packet tried. Through the verifier and the demodulator
(with the verifier's result, and without one), for every seed: (a) the whole result never reaches CONFIRMED
(pipeline.confidence.ladder); (b) no box does: every verifier and demodulator event in a box of its own, plus boxes
tiling the record, and the figure of the demodulator events a box owns, dem.check_events(own, d.search), computed
WITHOUT the whole-result guard, stays below CONFIRM_MIN_INTEGRITY_BITS. The verifier verifies (the syncs are genuine:
that is the point), so its box figures are recorded, not asserted.

NACW_JOINT_PAYLOAD=<file> appends one JSON line per (waveform, seed): the largest box and whole bits, the checks passed
and the located packets tried.

    python -m pytest -q -m "slow or not slow" tests/test_joint_payload_g1.py
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.stage2_verify.waveforms import itron_ert as ert2
from nacw.synth.waveforms._base import emission, place
from nacw.synth.waveforms.ieee802154_oqpsk import Ieee802154Synth, oqpsk_chips_waveform, zigbee_chips, zigbee_ppdu_symbols
from nacw.synth.waveforms.itron_ert import ItronErtSynth, ert_manchester_chips, ook_chips
from nacw.synth.waveforms.uat_978 import UAT_RATE, Uat978Synth, uat_frame_bits, uat_modulate

ROW, BIN, FRAME = 51.2e-6, 20e3, 512 * 51.2e-6
FAST_SEEDS = tuple(range(3))
SLOW_SEEDS = tuple(range(3, 43))                 # 40 seeds


def _random_bytes(rng, n: int) -> bytes:
    return bytes(int(v) for v in rng.integers(0, 256, n))


class _ZigbeeRandom(Ieee802154Synth):
    """The 802.15.4 test transmitter's frame pairs (data frame, imm-ACK 192 us later, 1-4 ms apart) until the record is
    full, every PSDU random: preamble, SFD and PHR as sent."""

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, n = 0.001, 0
        while True:
            x = oqpsk_chips_waveform(self.fs, zigbee_chips(zigbee_ppdu_symbols(_random_bytes(rng, int(rng.integers(13, 72))))))
            xa = oqpsk_chips_waveform(self.fs, zigbee_chips(zigbee_ppdu_symbols(_random_bytes(rng, 5))))
            t_ack = t + len(x) / self.fs + 192e-6
            if t_ack + len(xa) / self.fs > self.duration_s - 1e-4:
                break
            place(buf, x, self.fs, t)
            place(buf, xa, self.fs, t_ack)
            n += 2
            t = t_ack + len(xa) / self.fs + float(rng.uniform(0.001, 0.004))
        return buf, {"n_frames": n}


class _ErtRandom(ItronErtSynth):
    """The ERT test transmitter's packets (meters SCM or SCM+, 8-40 ms apart, chip rate within +-1.2 %), every packet
    its sync followed by random bits."""

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        kinds = ["SCM" if rng.random() < 0.6 else "SCM+" for _ in range(int(rng.integers(1, 4)))]
        t, sent = 0.005, []
        while t < self.duration_s - 0.012:
            kind = kinds[int(rng.integers(0, len(kinds)))]
            sync, n_bits = (ert2.SCM_SYNC, ert2.SCM_BITS) if kind == "SCM" else (ert2.SCMPLUS_SYNC, ert2.SCMPLUS_BITS)
            bits = np.concatenate([sync, rng.integers(0, 2, n_bits - len(sync)).astype(np.uint8)])
            x = ook_chips(ert_manchester_chips(bits), ert2.ERT_CHIP_RATE * (1 + float(rng.uniform(-0.012, 0.012))), self.fs)
            n0 = int(t * self.fs)
            m = min(len(x), len(buf) - n0)
            buf[n0: n0 + m] += x[:m] * np.complex64(np.exp(2j * np.pi * rng.random()))
            sent.append(kind)
            t += len(x) / self.fs + float(rng.uniform(0.008, 0.04))
        return buf, {"sent": sent, "n_packets": len(sent)}


class _UatRandom(Uat978Synth):
    """The UAT test transmitter's traffic (an uplink in half the cases, 2-4 aircraft of 1-3 Basic or Long messages,
    0.3-2 ms apart), every frame its sync followed by random bits."""

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        frames = [uat_frame_bits(True, 4452, rng)] if rng.random() < 0.5 else []
        for _ in range(int(rng.integers(2, 5))):
            for _k in range(int(rng.integers(1, 4))):
                frames.append(uat_frame_bits(False, 420 if rng.random() < 0.5 else 276, rng))
        t, n = 0.001, 0
        for j in rng.permutation(len(frames)):
            b = frames[int(j)]
            if t + len(b) / UAT_RATE > self.duration_s - 0.0005:
                break
            place(buf, uat_modulate(b, self.fs), self.fs, t)
            n += 1
            t += len(b) / UAT_RATE + float(rng.uniform(0.0003, 0.002))
        return buf, {"n_frames": n}


SOURCES = {"ieee802154_oqpsk": _ZigbeeRandom(), "itron_ert": _ErtRandom(), "uat_978": _UatRandom()}


def test_the_group_waveforms_in_the_joint_form():
    assert all(registry.demodulator(w).joint_form for w in SOURCES)
    assert not registry.demodulator("dect").joint_form          # DECT: not in the joint form, nothing to test here


def _boxes(case, events) -> list:
    """A box around every event, plus boxes tiling the record (2 ms each)."""
    dur = len(case.iq) / case.fs
    regs = [Region("neg", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, ROW), int(e.t0 // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME)
            for e in events]
    lo, hi = case.fc_hz - 0.5 * case.bw_hz, case.fc_hz + 0.5 * case.bw_hz
    t = 0.0
    while t < dur:
        regs.append(Region("neg", lo, hi, t, min(2e-3, dur - t), int(t // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
        t += 2e-3
    return regs


def _check(wid: str, seed: int):
    case = SOURCES[wid].case(np.random.default_rng(zlib.crc32(f"payload:{wid}:{seed}".encode())), 20.0)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    v = ver.verify(emission(case))
    assert v.verified, f"{wid} seed {seed}: the genuine syncs were not located ({v.evidence})"
    obs = [(0.0, len(case.iq) / case.fs)]
    rec = {"waveform": wid, "seed": seed, "max_box_bits": 0.0, "whole_bits": 0.0, "checks_passed": 0, "tried": 0,
           "located": int(v.score), "min_box_log10_pfa": 0.0}
    bad = []
    for how, d in (("handoff", dem.demod(emission(case), v)), ("no verifier result", dem.demod(emission(case), None))):
        for lvl in (ladder(0.5, v, d)[0], ladder(0.5, None, d)[0]):
            if lvl == Level.CONFIRMED:
                bad.append((how, "whole", round(d.integrity_bits, 2), d.n_ok))
        rec["whole_bits"] = max(rec["whole_bits"], round(float(d.integrity_bits), 2))
        rec["checks_passed"] = max(rec["checks_passed"], int(d.n_ok))
        rec["tried"] = max(rec["tried"], int(d.n_tried))
        d_ev = d.events or []
        for r in _boxes(case, (v.events or []) + d_ev):          # every event in a box of its own: no whole-result guard
            sup = bx.box_support(r, obs)
            od = [e for e in d_ev if sup.owns(e)]
            ov = [e for e in (v.events or []) if sup.owns(e)]
            bits = dem.check_events(od, d.search)[0] if od else 0.0
            p = ver.bound_events(ov, v.search) if ov else None
            rec["max_box_bits"] = max(rec["max_box_bits"], round(float(bits), 2))
            if p is not None:
                rec["min_box_log10_pfa"] = min(rec["min_box_log10_pfa"], round(float(p), 2))
            if bits >= CONFIRM_MIN_INTEGRITY_BITS:
                bad.append((how, round(r.t0, 6), len(od), round(bits, 2)))
    path = os.environ.get("NACW_JOINT_PAYLOAD")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    assert not bad, f"{wid} seed {seed}: genuine sync + random payload confirmed: {bad[:3]} ({rec})"


@pytest.mark.parametrize("wid", tuple(SOURCES))
@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_genuine_sync_random_payload_never_confirms(wid, seed):
    _check(wid, seed)


@pytest.mark.slow
@pytest.mark.parametrize("wid", tuple(SOURCES))
@pytest.mark.parametrize("seed", SLOW_SEEDS)
def test_genuine_sync_random_payload_never_confirms_many_seeds(wid, seed):
    _check(wid, seed)
