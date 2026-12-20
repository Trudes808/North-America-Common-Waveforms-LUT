"""Helpers of the stage tests: run a waveform's verifier and demodulator on a test case, build the negative sets.

Every waveform with a `SYNTH` test transmitter (nacw/synth/waveforms/<id>.py) is covered automatically: the cases
are its frames with random carrier and timing offsets and noise; the negative sets are noise and every other
waveform's frames, moved onto this waveform's channel at a rate that holds its band.
"""
from __future__ import annotations

import math

import numpy as np

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import Case, emission, noise_only, resample_complex

WAVEFORMS = tuple(w for w in registry.available("synth") if registry.synth(w) is not None)


def run_stages(wid: str, case: Case, verifier: bool = True):
    """(VerifyResult | None, DemodResult | None, level, confidence) as the cascade would reach them (candidate
    confidence 0.5): the verifier, then the demodulator when the verifier verified (or when there is none)."""
    ver_obj, dem_obj = registry.verifier(wid), registry.demodulator(wid)
    em = emission(case)
    v = ver_obj.verify(em) if (verifier and ver_obj is not None) else None
    d = None
    if dem_obj is not None and (v is None or v.verified):
        d = dem_obj.demod(em, v)
    lvl, conf, _ = ladder(0.5, v, d)
    return v, d, lvl, conf


def target_rate(wid: str, fs_source: float) -> float:
    """A sample rate at least the source's and wide enough for the target waveform's band."""
    need = 1.0
    for obj in (registry.verifier(wid), registry.demodulator(wid)):
        if obj is not None:
            need = max(need, obj.bandwidth_hz * obj.oversample)
    return max(fs_source, need * 1.05)


def foreign_case(target: str, source: str, rng, snr_db: float = 20.0) -> Case:
    """The frames of `source` at snr_db, centred on `target`'s nominal channel (its worst case: a foreign emission
    exactly where it looks)."""
    s = registry.synth(source).case(rng, snr_db)
    fs = target_rate(target, s.fs)
    iq = resample_complex(s.iq, s.fs, fs)
    return Case(iq, fs, registry.synth(target).fc_hz, registry.synth(target).bw_hz, {"source": source}, snr_db)


def noise_case(target: str, rng, duration_s: float | None = None) -> Case:
    sy = registry.synth(target)
    fs = target_rate(target, sy.fs)
    n = int((duration_s or sy.duration_s) * fs)
    return Case(noise_only(n, rng), fs, sy.fc_hz, sy.bw_hz, {"source": "noise"}, -math.inf)


def rides_on(child: str, parent: str) -> bool:
    """True when `child` is a format carried inside `parent`'s packets (its verifier declares `rides_on`): the
    parent's signature is the child's, so the child verifies on the parent's frames by design (only its demodulator
    can tell them apart), and the child's frames are the parent's waveform."""
    v = registry.verifier(child)
    return v is not None and getattr(v, "rides_on", None) == parent


def confirmed(level) -> bool:
    return level == Level.CONFIRMED


def verified_or_better(level) -> bool:
    return level >= Level.VERIFIED


def seeds(n: int, base: int = 1000) -> list[np.random.Generator]:
    return [np.random.default_rng(base + i) for i in range(n)]
