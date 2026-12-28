"""Negative sets at the box level (phase 6B) for the waveforms whose single packets can now reach verified or confirmed
on their own: the joint form (stage3_demod.base.joint_from: a passed check counted with the sync term of the packet the
verifier located) and the identity-linked scoring (Bluetooth BR/EDR, LE data).

For each such waveform, its verifier and demodulator run on noise and on every other waveform's frames (as
tests/test_negative_sets.py), and every event the negative search placed is given a detector box of its own (the worst
case for ownership: a box around exactly that event), plus boxes tiling the case in time. For every box the figures of
its own events are computed WITHOUT the guard of the whole result (restrict_verify / restrict_demod keep a subset from
verifying when the whole search did not; a real recording can hold the waveform elsewhere, so the guard is lifted
here): the verifier's bound of the box's events must stay above VERIFY_MAX_LOG10_PFA and the demodulator's bits below
CONFIRM_MIN_INTEGRITY_BITS. A pair whose frames share the target's signature by design (`rides_on`) may verify, never
confirm. For the identity-linked waveforms a GENUINE result of the same waveform (its own test transmitter, moved
100 MHz away) is pooled beside the negative one, so identities are known and the linked path runs too, through
pipeline.boxes.label_boxes.

NACW_BOX_MARGINS=<file> appends one JSON line per case: the largest box bits and the smallest box log10 Pfa seen.

    python -m pytest -m slow tests/test_box_negative.py
"""
from __future__ import annotations

import json
import os
import zlib
from dataclasses import replace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.tracks import Region, Track
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.pipeline.confidence import CONFIRM_MIN_INTEGRITY_BITS
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.synth.waveforms._base import emission

from tests._stages import WAVEFORMS, foreign_case, noise_case, rides_on
from tests.test_negative_sets import NOISE_FAST, NOISE_SLOW, _also, overlap

LINKED = tuple(w for w in WAVEFORMS if getattr(registry.demodulator(w), "identity_linked", False))
JOINT = tuple(w for w in WAVEFORMS if getattr(registry.demodulator(w), "joint_form", False))
COVERED = tuple(sorted(set(LINKED) | set(JOINT)))
ROW, BIN, FRAME = 51.2e-6, 20e3, 512 * 51.2e-6


def test_the_covered_waveforms():
    assert set(LINKED) == {"bluetooth_classic", "bluetooth_le_data", "ism900_fhss_beacon_a", "nordic_esb_2g4_gfsk"}
    assert {"bluetooth_le", "ble_beacons_trackers"} <= set(JOINT)


def _genuine(wid: str):
    """A genuine result of the waveform (confirmed), its events moved 100 MHz up: identities known, nothing near."""
    v = d = None
    for seed in range(60, 80):
        case = registry.synth(wid).case(np.random.default_rng(seed), 25.0)
        em = emission(case)
        v = registry.verifier(wid).verify(em)
        d = registry.demodulator(wid).demod(emission(case), v if v.verified else None)
        if d.ok:
            break
    assert d is not None and d.ok, wid

    def far(r):
        return replace(r, events=[replace(e, f_lo=e.f_lo + 100e6, f_hi=e.f_hi + 100e6) for e in r.events])
    return far(v), far(d)


_GENUINE: dict = {}


def _boxes(case, v, d) -> list:
    dur = len(case.iq) / case.fs
    regs = []
    for e in (v.events or []) + ((d.events or []) if d is not None else []):
        regs.append(Region("neg", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, ROW), int(e.t0 // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
    lo, hi = case.fc_hz - 0.5 * case.bw_hz, case.fc_hz + 0.5 * case.bw_hz
    t = 0.0
    while t < dur:                                                  # boxes tiling the case, 2 ms each
        regs.append(Region("neg", lo, hi, t, min(2e-3, dur - t), int(t // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
        t += 2e-3
    return regs


def _check_boxes(wid: str, case, what: str, shared: bool = False):
    em = emission(case)
    ver, dem = registry.verifier(wid), registry.demodulator(wid)
    v = ver.verify(em)
    d = dem.demod(emission(case), None)
    dur = len(case.iq) / case.fs
    obs = [(0.0, dur)]
    regs = _boxes(case, v, d)
    worst_bits, worst_p = 0.0, 0.0
    bad = []
    for r in regs:                                                  # the figures of each box's own events, no guard
        sup = bx.box_support(r, obs)
        ov = [e for e in (v.events or []) if sup.owns(e)]
        od = [e for e in ((d.events or []) if d is not None else []) if sup.owns(e)]
        p = ver.bound_events(ov, v.search) if ov else None
        bits = dem.check_events(od, d.search)[0] if od else 0.0
        worst_bits = max(worst_bits, bits)
        if p is not None:
            worst_p = min(worst_p, p)
        if bits >= CONFIRM_MIN_INTEGRITY_BITS or (not shared and p is not None and p <= VERIFY_MAX_LOG10_PFA):
            bad.append((round(r.t0, 6), len(ov), len(od), p, bits))
    _record(wid, what, worst_bits, worst_p, len(regs))
    assert not bad, f"{wid} box verified or confirmed on {what}: {bad[:3]}"
    if wid in LINKED:                                               # identities known elsewhere: the linked path
        if wid not in _GENUINE:
            _GENUINE[wid] = _genuine(wid)
        pool = bx.ResultPool()
        gv, gd = _GENUINE[wid]
        pool.add(wid, {"id": "rec", "label": "X"}, gv, gd)
        pool.add(wid, {"id": "rec", "label": "X"}, v, d)
        assert bx.Identities(pool).n(wid) >= 1, "no identity known: the linked path would not run"
        tracks = [Track(k, [r], core=[r], f_lo=r.f_lo, f_hi=r.f_hi, fc=r.fc, bw=r.bw) for k, r in enumerate(regs)]
        rows = [{"track": tr.tid, "level": "detected", "estimate": "signal", "confidence": "", "entry": "", "_class": None} for tr in tracks]
        out = bx.label_boxes(tracks, rows, pool, obs)
        bad = [(b.how, b.level.name, b.evidence) for bs in out.values() for b in bs if b.level >= Level.VERIFIED]
        assert not bad, f"{wid} box verified on {what} (identity-linked): {bad[:3]}"


def _record(wid, what, bits, p, n_boxes):
    path = os.environ.get("NACW_BOX_MARGINS")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"waveform": wid, "case": what, "max_bits": round(bits, 2), "min_log10_pfa": round(p, 2),
                                "boxes": n_boxes}) + "\n")


@pytest.mark.parametrize("wid", COVERED)
def test_box_noise_fast(wid):
    for i in range(NOISE_FAST):
        _check_boxes(wid, noise_case(wid, np.random.default_rng(500 + i)), f"noise seed {500 + i}")


@pytest.mark.slow
@pytest.mark.parametrize("wid", COVERED)
def test_box_noise_many_seeds(wid):
    for i in range(NOISE_SLOW):
        _check_boxes(wid, noise_case(wid, np.random.default_rng(900 + i)), f"noise seed {900 + i}")


def _sources(wid):
    return [s for s in WAVEFORMS if s != wid and not overlap(wid, s) and wid not in _also(s) and not rides_on(s, wid)]


@pytest.mark.parametrize("wid", COVERED)
def test_box_other_waveforms_fast(wid):
    srcs = _sources(wid)
    src = srcs[WAVEFORMS.index(wid) % len(srcs)]
    _check_boxes(wid, foreign_case(wid, src, np.random.default_rng(77), 20.0), f"{src} frames at 20 dB", rides_on(wid, src))


@pytest.mark.slow
@pytest.mark.parametrize("target,source", [(t, s) for t in COVERED for s in _sources(t)])
def test_box_other_waveforms(target, source):
    rng = np.random.default_rng(zlib.crc32(f"box:{target}<{source}".encode()))
    _check_boxes(target, foreign_case(target, source, rng, 20.0), f"{source} frames at 20 dB", rides_on(target, source))
