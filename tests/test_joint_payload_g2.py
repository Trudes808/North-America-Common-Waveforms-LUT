"""Random payload behind the GENUINE sync (phase 6B round 3): the structured negative of the joint form for Mode S /
ADS-B 1090ES, POCSAG and FLEX, the null the negative sets lack ("a transmitter sends the genuine sync around content
that is not a valid packet": the sync then passes every time and only the check discriminates; stage3_demod.base, "Two
nulls, and the floor").

Each waveform's test transmitter, with its sync exactly as it sends it and RANDOM bits where the packet's content and
check would be:
  * Mode S: the four-pulse preamble and PPM at the transmitter's timing and amplitudes; the 5-bit format DF17 (80 %) or
    DF11 kept, so that every frame is handed to its parity check (the worst case), the other 107 / 51 bits random;
  * POCSAG: the 576-bit preamble and 2-6 batches (more checks per case than the transmitter's 1-2), each its sync
    codeword 0x7CD215D8 and 16 random 32-bit words;
  * FLEX: bit sync 1, A word, marker, ~A, the ~A6C6 tail and Sync 2 of a random mode as flex_frame_levels sends them;
    the FIW and the three blocks of data random symbols.
At 20 dB, through the verifier and the demodulator, with the verifier's result and without it (the demodulator's own
search). (a) The whole result never reaches CONFIRMED (pipeline.confidence.ladder). (b) No box does: every verifier
and demodulator event is given a box of its own (tests/test_box_negative._boxes, plus boxes tiling the case), and the
demodulator's figure of the events each box owns, check_events(own, d.search) WITHOUT the guard of the whole result,
stays below CONFIRM_MIN_INTEGRITY_BITS; so does every demodulator event alone.

Then the largest chance pass that stays BELOW the floor of the joint form (stage3_demod.base.JOINT_MIN_CHECK_BITS):
the same random payload with, planted, two valid POCSAG codewords in one batch (22 - log2 C(16, 2) = 15.1 check bits)
or a valid FLEX FIW (15 - log2 n_f): the sync term is not credited, the words count alone net of the checks tried, and
neither the whole result nor any box confirms. (Mode S has no such case: every parity it accepts is 17 or 24 bits.)

NACW_JOINT_PAYLOAD=<file> appends one JSON line per case: {waveform, seed, max_box_bits, whole_bits, checks_passed,
verified, planted}.

    python -m pytest -q tests/test_joint_payload_g2.py -m "slow or not slow"
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.bits import int_to_bits
from nacw.core.fec.bch import bch3121_codeword
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.stage3_demod.base import JOINT_MIN_CHECK_BITS, integrity_from
from nacw.stage2_verify.waveforms.pocsag import POCSAG_SYNC
from nacw.synth import modulators as sm
from nacw.synth.waveforms._base import emission, place
from nacw.synth.waveforms.flex import FLEX_MODES, FlexSynth, flex_frame_levels, flex_waveform
from nacw.synth.waveforms.mode_s_adsb_1090 import ModeSSynth, modes_ppm_waveform
from nacw.synth.waveforms.pocsag import PocsagSynth

from tests.test_box_negative import _boxes

SNR_DB = 20.0
FAST_SEEDS, SLOW_SEEDS = 3, 30


class ModeSRandomPayload(ModeSSynth):
    """ModeSSynth's timing and amplitudes; DF17 (80 %) / DF11 format bits, then random bits (address, content, parity)."""

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        n, t = 0, 0.002
        while t < self.duration_s - 0.002:
            long = rng.random() < 0.8
            bits = np.concatenate([int_to_bits(17 if long else 11, 5),
                                   rng.integers(0, 2, (112 if long else 56) - 5)]).astype(np.uint8)
            place(buf, modes_ppm_waveform(self.fs, bits) * float(rng.uniform(0.4, 1.0)), self.fs, t)
            n += 1
            t += float(rng.uniform(0.002, 0.006))
        return buf, {"frames": n}


class PocsagRandomPayload(PocsagSynth):
    """PocsagSynth's rate, FSK and lead-in; the preamble and 2-6 batches of the sync codeword + 16 random words
    (`planted` valid codewords at random places of the first batch)."""

    planted = 0

    def frames(self, rng):
        rate = float(rng.choice([512.0, 1200.0, 2400.0]))
        n_batches = int(rng.integers(2, 7))
        words = []
        for _ in range(n_batches):
            words += [POCSAG_SYNC] + [int(w) for w in rng.integers(0, 2 ** 32, 16)]
        for j in rng.choice(16, self.planted, replace=False):
            words[1 + int(j)] = bch3121_codeword(int(rng.integers(1, 2 ** 21 - 1)))
        bits = np.concatenate([np.array([(i + 1) % 2 for i in range(576)], dtype=np.uint8)]
                              + [int_to_bits(w, 32) for w in words])
        x = sm.cpm(1.0 - 2.0 * bits.astype(np.float64), rate, self.fs, 2 * 4.5e3 / rate, None, 2)
        lead = np.zeros(int(rng.uniform(0.02, 0.1) * self.fs), dtype=np.complex64)
        tail = np.zeros(int(0.05 * self.fs), dtype=np.complex64)
        return np.concatenate([lead, x, tail]), {"rate": rate, "n_batches": n_batches}


class FlexRandomPayload(FlexSynth):
    """FlexSynth's modes and waveform; Sync 1 (with the ~A6C6 tail) and Sync 2 as sent, the FIW and the blocks random
    (a valid FIW of a random cycle and frame when `planted`)."""

    planted = 0

    def frames(self, rng):
        code = int(rng.choice([0x870C, 0xB068, 0x7B18, 0xDEA0]))
        _, R, L = FLEX_MODES[code]
        head, data = flex_frame_levels(code, int(rng.integers(0, 15)), int(rng.integers(0, 128)), {}, self.N_BLOCKS)
        lv = np.array([-3.0, 3.0]) if L == 2 else np.array([-3.0, -1.0, 1.0, 3.0])
        head, data = head.copy(), data.copy()
        if not self.planted:
            head[-32:] = rng.choice([-3.0, 3.0], 32)                 # the FIW: 32 random bits at 1600 bit/s
        n_sync2 = 40 * (R // 1600)                                   # Sync 2 kept, the blocks random
        data[n_sync2:] = rng.choice(lv, len(data) - n_sync2)
        tail = rng.choice(lv, int(rng.uniform(0.05, 0.25) * R))
        x = flex_waveform(self.fs, [(tail, float(R)), (head, 1600.0), (data, float(R))])
        return x, {"mode": f"{code:04X}"}


PAYLOAD = {"mode_s_adsb_1090": ModeSRandomPayload(), "pocsag": PocsagRandomPayload(), "flex": FlexRandomPayload()}


def test_the_joint_waveforms_of_the_group():
    assert all(registry.demodulator(w).joint_form for w in PAYLOAD)


def _box_figures(case, v, d, dem) -> float:
    """The largest figure of a box's own demodulator events, no guard: every event alone, every box of _boxes."""
    ev = list(d.events or [])
    if not ev:
        return 0.0
    worst = max(dem.check_events([e], d.search)[0] for e in ev)
    obs = [(0.0, len(case.iq) / case.fs)]
    for r in _boxes(case, v, d):
        sup = bx.box_support(r, obs)
        own = [e for e in ev if sup.owns(e)]
        if own:
            worst = max(worst, dem.check_events(own, d.search)[0])
    return worst


def _record(wid: str, seed: int, box_bits: float, whole: float, n_checks: int, verified: bool, planted: int = 0):
    path = os.environ.get("NACW_JOINT_PAYLOAD")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"waveform": wid, "seed": seed, "max_box_bits": round(box_bits, 2),
                                "whole_bits": round(whole, 2), "checks_passed": n_checks, "verified": verified,
                                "planted": planted}) + "\n")


def _check(wid: str, seed: int, synth=None, planted: int = 0):
    case = (synth or PAYLOAD[wid]).case(np.random.default_rng(seed), SNR_DB)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    v = ver.verify(emission(case))
    assert v.verified, f"{wid} seed {seed}: the genuine sync was not verified ({v.evidence}): the case tests nothing"
    box_bits = whole = 0.0
    n_checks = 0
    for d in (dem.demod(emission(case), v), dem.demod(emission(case), None)):    # the handoff, then its own search
        lvl = ladder(0.5, v, d)[0]
        assert lvl < Level.CONFIRMED, f"{wid} seed {seed} confirmed on random payload: {d.evidence}"
        b = _box_figures(case, v, d, dem)
        assert b < CONFIRM_MIN_INTEGRITY_BITS, f"{wid} seed {seed}: a box reaches {b:.1f} bits on random payload"
        box_bits, whole = max(box_bits, b), max(whole, float(d.integrity_bits))
        n_checks = max(n_checks, len(d.events or []))
        if planted:                                              # below the floor: no sync term, the words alone
            assert len(d.events) >= planted, (wid, seed, d.evidence)
            assert dem.check_events(d.events, d.search)[0] == pytest.approx(
                integrity_from([e.bits for e in d.events], d.search["tried"]), abs=1e-9)
    _record(wid, seed, box_bits, whole, n_checks, bool(v.verified), planted)
    return box_bits, whole


def _seed(wid: str, i: int) -> int:
    return zlib.crc32(f"payload:{wid}:{i}".encode())


@pytest.mark.parametrize("wid", sorted(PAYLOAD))
def test_random_payload_behind_the_genuine_sync_fast(wid):
    for i in range(FAST_SEEDS):
        _check(wid, _seed(wid, i))


@pytest.mark.slow
@pytest.mark.parametrize("wid", sorted(PAYLOAD))
def test_random_payload_behind_the_genuine_sync_many_seeds(wid):
    for i in range(FAST_SEEDS, FAST_SEEDS + SLOW_SEEDS):
        _check(wid, _seed(wid, i))


class _Planted2(PocsagRandomPayload):
    planted = 2


class _PlantedFiw(FlexRandomPayload):
    planted = 1


PLANTED = {"pocsag": _Planted2(), "flex": _PlantedFiw()}


@pytest.mark.parametrize("wid", sorted(PLANTED))
def test_a_chance_pass_just_below_the_floor_does_not_confirm(wid):
    """Two valid POCSAG codewords of one batch (15.1 check bits) or a valid FLEX FIW (15 - log2 n_f) behind the genuine
    sync, the rest random: below JOINT_MIN_CHECK_BITS, so counted alone net of the checks tried; never confirmed."""
    assert JOINT_MIN_CHECK_BITS == 16.0
    for i in range(FAST_SEEDS):
        box_bits, whole = _check(wid, _seed(wid + ":planted", i), PLANTED[wid], PLANTED[wid].planted)
        assert whole > 0.0                                       # the planted checks did pass
