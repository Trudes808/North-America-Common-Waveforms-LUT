"""Genuine sync, random payload (phase 6B round 3, the structured negative of the joint form) for lora_us915.

The LoRa test transmitter (nacw/synth/waveforms/lora_us915.py: its BW / SF draw, carrier and timing offsets, noise at
20 dB) sends a GENUINE LoRa preamble (8 or 16 up-chirps), sync word (0x34 / 0x12 / 0x2B) and the 2.25 down-chirps, then
20-80 chirp symbols of uniformly random value where the coded header and payload would be. The verifier locates them (they
are LoRa chirps: that is the point); only the demodulator's checks can tell, and the floor of the joint form
(stage3_demod.base.JOINT_MIN_CHECK_BITS: a packet's run term is credited only when its own check net of its hypotheses
reaches 16 bits) bounds a credited packet at 2^-16. For every seed, through the verifier and the demodulator (with the
verifier's result and without one): (a) the whole result never reaches CONFIRMED (pipeline.confidence.ladder); (b) no
box does: every event in a box of its own plus boxes tiling the record, the bits of the demodulator events a box owns,
dem.check_events(own, d.search), computed without the whole-result guard, stay below CONFIRM_MIN_INTEGRITY_BITS.

NACW_JOINT_PAYLOAD=<file> appends one JSON line per seed (largest box and whole bits, checks passed, packets tried).

    python -m pytest -q -m "slow or not slow" tests/test_joint_payload_lora.py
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
from nacw.synth.waveforms._base import emission
from nacw.synth.waveforms.lora_us915 import SYNC_WORDS, LoraSynth, chirp

ROW, BIN, FRAME = 51.2e-6, 20e3, 512 * 51.2e-6
FAST_SEEDS = tuple(range(3))
SLOW_SEEDS = tuple(range(3, 43))                 # 40 seeds
WID = "lora_us915"


class _LoraRandom(LoraSynth):
    """A genuine LoRa preamble, sync word and SFD, then random symbol values."""

    def frames(self, rng, bw=None, sf=None):
        if bw is None:
            bw, sf = self.draw(rng)
        os_ = int(round(self.fs / bw))
        M = 1 << sf
        sw = int(rng.choice(list(SYNC_WORDS)))
        n_pre = int(rng.choice([8, 16]))
        n_sym = int(rng.integers(20, 81))
        parts = [chirp(sf, 0, os_) for _ in range(n_pre)]
        parts += [chirp(sf, ((sw >> 4) & 15) << 3, os_), chirp(sf, (sw & 15) << 3, os_)]
        parts += [chirp(sf, 0, os_, down=True), chirp(sf, 0, os_, down=True), chirp(sf, 0, os_, down=True)[: M * os_ // 4]]
        parts += [chirp(sf, int(v), os_) for v in rng.integers(0, M, n_sym)]
        x = np.concatenate(parts).astype(np.complex64)
        lead = np.zeros(int(rng.uniform(0.01, 0.05) * self.fs), dtype=np.complex64)
        tail = np.zeros(int(0.02 * self.fs), dtype=np.complex64)
        return np.concatenate([lead, x, tail]), {"bw": bw, "sf": sf, "sync_word": sw, "preamble": n_pre, "symbols": n_sym}


SOURCE = _LoraRandom()


def _boxes(case, events) -> list:
    dur = len(case.iq) / case.fs
    regs = [Region("neg", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, ROW), int(e.t0 // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME)
            for e in events]
    lo, hi = case.fc_hz - 0.5 * case.bw_hz, case.fc_hz + 0.5 * case.bw_hz
    t = 0.0
    while t < dur:
        regs.append(Region("neg", lo, hi, t, min(2e-3, dur - t), int(t // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
        t += 2e-3
    return regs


def test_lora_is_in_the_joint_form():
    assert registry.demodulator(WID).joint_form


def _check(seed: int):
    case = SOURCE.case(np.random.default_rng(zlib.crc32(f"payload:{WID}:{seed}".encode())), 20.0)
    ver, dem = registry.verifier(WID), registry.demodulator(WID)
    v = ver.verify(emission(case))
    assert v.verified, f"seed {seed}: the genuine preamble was not located ({v.evidence})"
    obs = [(0.0, len(case.iq) / case.fs)]
    rec = {"waveform": WID, "seed": seed, "max_box_bits": 0.0, "whole_bits": 0.0, "checks_passed": 0, "tried": 0,
           "min_box_log10_pfa": 0.0}
    bad = []
    for how, d in (("handoff", dem.demod(emission(case), v)), ("no verifier result", dem.demod(emission(case), None))):
        for lvl in (ladder(0.5, v, d)[0], ladder(0.5, None, d)[0]):
            if lvl == Level.CONFIRMED:
                bad.append((how, "whole", round(d.integrity_bits, 2), d.n_ok))
        rec["whole_bits"] = max(rec["whole_bits"], round(float(d.integrity_bits), 2))
        rec["checks_passed"] = max(rec["checks_passed"], int(d.n_ok))
        rec["tried"] = max(rec["tried"], int(d.n_tried))
        d_ev = d.events or []
        for r in _boxes(case, (v.events or []) + d_ev):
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
    assert not bad, f"seed {seed}: genuine sync + random payload confirmed: {bad[:3]} ({rec})"


@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_genuine_sync_random_payload_never_confirms(seed):
    _check(seed)


@pytest.mark.slow
@pytest.mark.parametrize("seed", SLOW_SEEDS)
def test_genuine_sync_random_payload_never_confirms_many_seeds(seed):
    _check(seed)
