"""The genuine sync around random payload (phase 6B round 3): the null under which a sync is no evidence, for the joint-
form waveforms of group 3, DMR and P25 phase 1 (nacw/core/lmr_joint.py, the floor JOINT_MIN_CHECK_BITS of
nacw/stage3_demod/base.py).

Frames, with the test transmitters' modulation, timing, channel and offsets:
  * DMR: the 48-bit burst sync of a data / control burst (BS_data for a repeater, MS_data, DM_TS1 / TS2_data), so the
    slot type and the block checks are tried on every burst, around 216 RANDOM bits (slot type and BPTC block: the
    content and both checks), and for a repeater 24 random CACH bits before each burst (the TACT check): every 30 ms
    (repeater, both slots, continuous) or every 60 ms (subscriber, direct mode), 0.45 s.
  * P25 phase 1: the frame sync 5575F5FF77FF, then RANDOM dibits where the NID and the data unit would be (status
    dibits every 36th as the transmitter's outbound ones), in data units of the transmitter's lengths: a control channel
    (TSDUs of 180 / 288 / 360 dibits back to back for 0.46 s) or a voice transmission (HDU 396, LDU1 864, LDU2 864,
    TDU 72), C4FM.
Only the checks can tell such a packet from a real one. A packet is credited with its sync only when its own checks
reach the floor of 16 bits; random content does that with about 2^-18 per DMR data burst (a CRC-CCITT, or an RS(12,9)
with a slot type of <= 2 corrections or a TACT) and 2^-22.9 per P25 frame (a NID: BCH(63,16) + parity with <= 6
corrections and a defined DUID). Asserted at 20 dB, through the verifier and the demodulator with and without the
verifier's result: the whole result never reaches CONFIRMED, and no box does: every demodulator event and every verifier
event in a box of its own, the demodulator figure of the box's own events (dem.check_events, without the guard of the
whole result) below 24. NACW_JOINT_PAYLOAD=<file> appends one JSON line per case: largest box bits, whole bits, checks
passed, packets located and credited, the whole figure without the floor (min_check_bits 0), the smallest box log10 Pfa.

    python -m pytest -m "slow or not slow" tests/test_joint_payload_g3.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from nacw.core import lmr_joint, registry
from nacw.core.bits import int_to_bits
from nacw.core.fec import p25_fec as pf
from nacw.core.tracks import Region
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS, ladder
from nacw.stage2_verify.waveforms.p25_phase1 import FS_DIBITS, P25_SYMBOL_RATE, STATUS_PERIOD
from nacw.stage3_demod.base import JOINT_MIN_CHECK_BITS
from nacw.stage3_demod.waveforms.dmr import DMR_SYNCS
from nacw.synth.waveforms._base import emission
from nacw.synth.waveforms.dmr import DmrSynth, bits_to_symbols, fsk4_rrc
from nacw.synth.waveforms.p25_phase1 import P25Phase1Synth, c4fm

WAVEFORMS = ("dmr", "p25_phase1")
KEY = {"dmr": "burst", "p25_phase1": "frame"}
FAST, SLOW = 3, 25
ROW, BIN, FRAME = 51.2e-6, 20e3, 512 * 51.2e-6


class DmrRandomPayload(DmrSynth):
    """The DMR test transmitter's bursts with a genuine data sync and random slot type, BPTC block and CACH."""

    def frames(self, rng):
        dur = self.duration_s
        fs = self.fs
        kind = str(rng.choice(["BS", "MS", "DM_TS1", "DM_TS2"], p=[0.5, 0.25, 0.125, 0.125]))
        sync = int_to_bits(DMR_SYNCS[f"{kind}_data"], 48)

        def burst():
            return np.concatenate([rng.integers(0, 2, 108), sync, rng.integers(0, 2, 108)]).astype(np.uint8)
        buf = np.zeros(int(dur * fs), dtype=np.complex64)
        if kind == "BS":                                                # CACH + burst every 30 ms, continuous
            n = int(dur / 0.030)
            bits = np.concatenate([np.concatenate([rng.integers(0, 2, 24).astype(np.uint8), burst()]) for _ in range(n)])
            x = fsk4_rrc(bits_to_symbols(bits), fs)
            buf[: min(len(x), len(buf))] = x[: len(buf)]
        else:                                                           # one 27.5 ms burst per 60 ms frame
            n = int(dur / 0.060)
            for i in range(n):
                x = fsk4_rrc(bits_to_symbols(burst()), fs)
                n0 = int(round(i * 0.060 * fs))
                k = min(len(x), len(buf) - n0)
                if k > 0:
                    buf[n0: n0 + k] = x[:k]
        return buf, {"kind": kind, "n_bursts": n}


class P25RandomPayload(P25Phase1Synth):
    """The P25 test transmitter's data units with the genuine frame sync and random dibits after it."""

    def frames(self, rng):
        st = rng.choice([1, 3], 32)                                     # outbound status dibits, as the transmitter
        control = bool(rng.random() < 0.5)
        lengths = [] if control else [396, 864, 864, 72]                # a voice transmission: HDU, LDU1, LDU2, TDU
        while control and sum(lengths) < 0.46 * P25_SYMBOL_RATE:        # a control channel: TSDUs back to back
            lengths.append(int(rng.choice([180, 288, 360])))
        dus = []
        for total in lengths:
            data = np.concatenate([FS_DIBITS, rng.integers(0, 4, total)])
            out = np.zeros(total, dtype=np.int64)
            i = 0
            for j in range(total):
                if j % STATUS_PERIOD == STATUS_PERIOD - 1:
                    out[j] = st[(j // STATUS_PERIOD) % len(st)]
                else:
                    out[j] = data[i]
                    i += 1
            dus.append(pf.DIBIT_LEVEL[out])
        x = c4fm(np.concatenate(dus), self.fs)
        truth = {"kind": "control" if control else "voice", "n_frames": len(dus)}
        return np.concatenate([x, np.zeros(int(0.01 * self.fs), dtype=np.complex64)]), truth


SYNTHS = {"dmr": DmrRandomPayload(), "p25_phase1": P25RandomPayload()}


def _box(case, e) -> Region:
    return Region("p", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, ROW), int(e.t0 // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME)


def check_case(wid: str, case, seed: int) -> dict:
    """Run the waveform on the case (with and without the verifier's result); assert no confirmation, whole or per box."""
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    v = ver.verify(emission(case))
    dur = len(case.iq) / case.fs
    out = {"waveform": wid, "seed": seed, "kind": case.truth.get("kind"), "max_box_bits": 0.0, "whole_bits": 0.0,
           "checks_passed": 0, "located": len(v.events or []), "credited": 0, "whole_bits_no_floor": 0.0,
           "min_box_log10_pfa": 0.0}
    for d in (dem.demod(emission(case), v if v.verified else None), dem.demod(emission(case), None)):
        lvl, _, _ = ladder(0.5, v, d)
        assert lvl < Level.CONFIRMED, f"{wid} confirmed on seed {seed}: {d.evidence}"
        evs = d.events or []
        out["whole_bits"] = max(out["whole_bits"], float(d.integrity_bits))
        out["checks_passed"] = max(out["checks_passed"], len(evs))
        out["whole_bits_no_floor"] = max(out["whole_bits_no_floor"], lmr_joint.packet_joint_bits(evs, d.search, KEY[wid], 0.0))
        out["credited"] = max(out["credited"], sum(1 for p in lmr_joint.packets(evs, KEY[wid])
                                                   if lmr_joint.packet_sync_bits(p) is not None
                                                   and lmr_joint.packet_check_bits(p) >= JOINT_MIN_CHECK_BITS))
        for e in evs + list(v.events or []):          # every passed check and every sync in a box of its own, no guard
            sup = bx.box_support(_box(case, e), [(0.0, dur)])
            own = [x for x in evs if sup.owns(x)]
            bits = dem.check_events(own, d.search)[0] if own else 0.0
            out["max_box_bits"] = max(out["max_box_bits"], bits)
            assert bits < CONFIRM_MIN_INTEGRITY_BITS, f"{wid} box reached {bits:.1f} bits on seed {seed}"
            own_v = [x for x in (v.events or []) if sup.owns(x)]
            p = ver.bound_events(own_v, v.search) if own_v else None
            if p is not None:
                out["min_box_log10_pfa"] = min(out["min_box_log10_pfa"], float(p))
    out = {k: (round(x, 2) if isinstance(x, float) else x) for k, x in out.items()}
    path = os.environ.get("NACW_JOINT_PAYLOAD")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(out) + "\n")
    return out


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_genuine_sync_random_payload_fast(wid):
    for s in range(FAST):
        check_case(wid, SYNTHS[wid].case(np.random.default_rng(5100 + s), 20.0), 5100 + s)


@pytest.mark.slow
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_genuine_sync_random_payload_many_seeds(wid):
    for s in range(SLOW):
        check_case(wid, SYNTHS[wid].case(np.random.default_rng(5200 + s), 20.0), 5200 + s)


@pytest.mark.parametrize("wid,seed", [("dmr", 5100), ("dmr", 5101), ("p25_phase1", 5100)])
def test_the_frames_are_located_by_the_verifier(wid, seed):
    """The stress is real: the verifier finds the genuine syncs in these frames, and for DMR random slot types pass."""
    case = SYNTHS[wid].case(np.random.default_rng(seed), 20.0)
    v = registry.verifier(wid).verify(emission(case))
    n = case.truth.get("n_bursts", case.truth.get("n_frames"))
    assert v.verified and len(v.events) >= n - 2, v.evidence
    d = registry.demodulator(wid).demod(emission(case), v)
    if wid == "dmr":
        assert d.n_tried >= len(v.events) and d.events             # every burst checked; some random slot types pass
