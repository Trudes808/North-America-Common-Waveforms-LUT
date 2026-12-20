"""Negative sets at the box level for the waveforms with identity-linked scoring (phase 6B: Bluetooth BR/EDR, LE data).

For each such waveform: its verifier and demodulator run on noise and on every other waveform's frames (as
tests/test_negative_sets.py), and the result is put in a pool beside a GENUINE result of the same waveform (its own
test transmitter, moved 100 MHz away), so that identities are known in the recording and identity-linked scoring is
live. Every event the negative search placed is given a detector box of its own (the worst case for ownership: a box
around exactly that event), plus boxes tiling the case in time. No box may reach verified or confirmed, through its own
events or linked to the known identities.

    python -m pytest -m slow tests/test_box_negative.py
"""
from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.tracks import Region, Track
from nacw.core.types import Level
from nacw.pipeline import boxes as bx
from nacw.synth.waveforms._base import emission

from tests._stages import WAVEFORMS, foreign_case, noise_case, rides_on
from tests.test_negative_sets import NOISE_FAST, NOISE_SLOW, _also, overlap

LINKED = tuple(w for w in WAVEFORMS if getattr(registry.demodulator(w), "identity_linked", False))
ROW, BIN, FRAME = 51.2e-6, 20e3, 512 * 51.2e-6


def test_the_identity_linked_waveforms():
    assert set(LINKED) == {"bluetooth_classic", "bluetooth_le_data"}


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


def _check_boxes(wid: str, case, what: str):
    if wid not in _GENUINE:
        _GENUINE[wid] = _genuine(wid)
    em = emission(case)
    v = registry.verifier(wid).verify(em)
    d = registry.demodulator(wid).demod(emission(case), None)
    pool = bx.ResultPool()
    gv, gd = _GENUINE[wid]
    pool.add(wid, {"id": "rec", "label": "X"}, gv, gd)
    pool.add(wid, {"id": "rec", "label": "X"}, v, d)
    assert bx.Identities(pool).n(wid) >= 1, "no identity known: the linked path would not run"
    dur = len(case.iq) / case.fs
    regs = []
    for e in (v.events or []) + (d.events or []):
        regs.append(Region("neg", e.f_lo, e.f_hi, e.t0, max(e.t1 - e.t0, ROW), int(e.t0 // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
    lo, hi = case.fc_hz - 0.5 * case.bw_hz, case.fc_hz + 0.5 * case.bw_hz
    t = 0.0
    while t < dur:                                                  # boxes tiling the case, 2 ms each
        regs.append(Region("neg", lo, hi, t, min(2e-3, dur - t), int(t // FRAME), case.fs, case.fc_hz, BIN, ROW, FRAME))
        t += 2e-3
    tracks = []
    for k, r in enumerate(regs):
        tr = Track(k, [r], core=[r], f_lo=r.f_lo, f_hi=r.f_hi, fc=r.fc, bw=r.bw)
        tracks.append(tr)
    rows = [{"track": tr.tid, "level": "detected", "estimate": "signal", "confidence": "", "entry": "", "_class": None} for tr in tracks]
    out = bx.label_boxes(tracks, rows, pool, [(0.0, dur)])
    bad = [(b.how, b.level.name, b.evidence) for bs in out.values() for b in bs if b.level >= Level.VERIFIED]
    assert not bad, f"{wid} box verified on {what}: {bad[:3]}"


@pytest.mark.parametrize("wid", LINKED)
def test_box_noise_fast(wid):
    for i in range(NOISE_FAST):
        _check_boxes(wid, noise_case(wid, np.random.default_rng(500 + i)), f"noise seed {500 + i}")


@pytest.mark.slow
@pytest.mark.parametrize("wid", LINKED)
def test_box_noise_many_seeds(wid):
    for i in range(NOISE_SLOW):
        _check_boxes(wid, noise_case(wid, np.random.default_rng(900 + i)), f"noise seed {900 + i}")


def _sources(wid):
    return [s for s in WAVEFORMS if s != wid and not overlap(wid, s) and wid not in _also(s) and not rides_on(s, wid)]


@pytest.mark.parametrize("wid", LINKED)
def test_box_other_waveforms_fast(wid):
    srcs = _sources(wid)
    src = srcs[WAVEFORMS.index(wid) % len(srcs)]
    _check_boxes(wid, foreign_case(wid, src, np.random.default_rng(77), 20.0), f"{src} frames at 20 dB")


@pytest.mark.slow
@pytest.mark.parametrize("target,source", [(t, s) for t in LINKED for s in _sources(t)])
def test_box_other_waveforms(target, source):
    rng = np.random.default_rng(zlib.crc32(f"box:{target}<{source}".encode()))
    _check_boxes(target, foreign_case(target, source, rng, 20.0), f"{source} frames at 20 dB")
