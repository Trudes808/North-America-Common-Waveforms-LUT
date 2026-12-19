"""Find the per-waveform code of each stage by waveform id.

A waveform is one id used as a file name in every stage folder:

    nacw/stage1_lut/waveforms/<id>.yaml        library entry (what an emission of it looks like from outside)
    nacw/stage2_verify/waveforms/<id>.py       VERIFIER     (its signature)
    nacw/stage3_demod/waveforms/<id>.py        DEMODULATOR  (its receiver)
    nacw/synth/waveforms/<id>.py               reference transmitter used by the tests

Modules are imported on first use, so a missing optional dependency in one waveform never breaks another.
"""
from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache

_STAGES = {"verify": ("nacw.stage2_verify.waveforms", "VERIFIER"),
           "demod": ("nacw.stage3_demod.waveforms", "DEMODULATOR"),
           "synth": ("nacw.synth.waveforms", "SYNTH")}


@lru_cache(maxsize=None)
def available(stage: str) -> tuple[str, ...]:
    """Waveform ids that have a module in this stage ("verify", "demod" or "synth")."""
    pkg = importlib.import_module(_STAGES[stage][0])
    return tuple(sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if not m.name.startswith("_")))


@lru_cache(maxsize=None)
def get(stage: str, waveform_id: str):
    """The stage object of one waveform, or None when that waveform has no module in this stage."""
    if waveform_id not in available(stage):
        return None
    pkg, attr = _STAGES[stage]
    return getattr(importlib.import_module(f"{pkg}.{waveform_id}"), attr, None)


def verifier(waveform_id: str):
    return get("verify", waveform_id)


def demodulator(waveform_id: str):
    return get("demod", waveform_id)


def synth(waveform_id: str):
    return get("synth", waveform_id)


def coverage() -> dict[str, dict[str, bool]]:
    """{waveform id: {"verify": bool, "demod": bool, "synth": bool}} for the status table in the docs."""
    ids = sorted(set(available("verify")) | set(available("demod")) | set(available("synth")))
    return {i: {s: i in available(s) for s in _STAGES} for i in ids}
