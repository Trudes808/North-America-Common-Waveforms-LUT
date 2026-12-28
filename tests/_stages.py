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


MAX_FOREIGN_SAMPLES = 6_000_000


def test_seconds(wid: str, fs: float) -> float:
    """A piece long enough for the target's stages to run: 1.3 x what its verifier says it needs, and the length of the
    target's own test signal where that is affordable (MAX_FOREIGN_SAMPLES at rate fs)."""
    need = max([1.3 * float(o.min_duration_s) for o in (registry.verifier(wid), registry.demodulator(wid)) if o is not None] + [0.02])
    return max(need, min(registry.synth(wid).duration_s, MAX_FOREIGN_SAMPLES / fs))


test_seconds.__test__ = False              # a helper, not a test


def foreign_case(target: str, source: str, rng, snr_db: float = 20.0) -> Case:
    """The frames of `source` at snr_db, centred on `target`'s nominal channel (its worst case: a foreign emission
    exactly where it looks). A case shorter than the target needs (test_seconds) is followed by further cases of the
    source, different frames with their own carrier and timing offsets, until it is long enough (phase 17V: one case in
    fifteen used to be too short for the verifier it was shown to, which then counted as a pass)."""
    s = registry.synth(source).case(rng, snr_db)
    fs = target_rate(target, s.fs)
    parts, want = [s.iq], int(math.ceil(test_seconds(target, fs) * s.fs)) + 1
    while sum(len(x) for x in parts) < want:
        parts.append(registry.synth(source).case(rng, snr_db).iq if len(parts) < 8 else parts[len(parts) % 8])
    iq = resample_complex(np.concatenate(parts) if len(parts) > 1 else s.iq, s.fs, fs)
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


def shows(wid: str, v) -> bool:
    """The verifier found its signature: verified, or, for a waveform that stops at candidate (its ceiling), reported with every condition met."""
    return bool(v.verified or (registry.verifier(wid).ceiling == Level.CANDIDATE and v.events))


def confirmed(level) -> bool:
    return level == Level.CONFIRMED


def verified_or_better(level) -> bool:
    return level >= Level.VERIFIED


def seeds(n: int, base: int = 1000) -> list[np.random.Generator]:
    return [np.random.default_rng(base + i) for i in range(n)]
