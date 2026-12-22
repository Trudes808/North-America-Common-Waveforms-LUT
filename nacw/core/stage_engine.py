"""Which arrays stages 2 and 3 are handed: host (NumPy, the reference) or device (the backend's own arrays, CuPy).

Stage 1 has its engine switch (stage1_lut.measure_batch: legacy | batch). Stages 2 and 3 have this one:

    host     every band a stage cuts is a NumPy array (the channelizer computes on the GPU and copies the cut back).
             The exact reference: what the pinned rows were made with, and what NumPy runs.
    device   inside a stage-2/3 call (`stage_scope()`), a recording on the CuPy backend (core.capture.CaptureIQ, and the
             live loop's WindowSource over one) serves its cuts as the channelizer's own CuPy arrays, and an in-memory
             snippet (SnippetSource) uploads its cut: the stage code, written against xp_of(array), runs on the GPU.
             Compared with the host engine under the agreed tolerance (tests/_helpers.device_diff).

Default: `device` when the library's default backend is CuPy (backend.default_xp), else `host`; $NACW_STAGES
(host | device), the CLI's `--stages`, or an `engine()` block override it. With the NumPy backend or the legacy stage-1
extraction (CaptureIQ backend None) the device engine hands NumPy arrays: the two engines are then the same.

The switch acts only inside `stage_scope()`, which the pipeline enters around every stage-2/3 call
(pipeline.cascade.run_stages, the live loop's direct verifier and demodulator calls): stage 1, the splitter's
spectrograms and every other user of `CaptureIQ.extract` keep getting NumPy arrays. Caches that keep cuts or results
across calls are keyed by `array_kind()` (Emission.extract_cached, core.memo.source_memo, the cascade's per-capture
stage cache, the Bluetooth and Wi-Fi band caches), so a host result is never served to the device engine or the
reverse.
"""
from __future__ import annotations

import contextlib
import os
import threading

ENGINES = ("host", "device")

_OVERRIDE: list[str] = []
_LOCAL = threading.local()


def default_engine() -> str:
    """`device` when the library's default array namespace is CuPy (a usable GPU, NACW_BACKEND not numpy), else `host`."""
    from .backend import default_xp
    import numpy as np
    return "host" if default_xp() is np else "device"


def current_engine() -> str:
    """`host` or `device`: an `engine()` block, else $NACW_STAGES, else default_engine()."""
    if _OVERRIDE:
        return _OVERRIDE[-1]
    v = os.environ.get("NACW_STAGES", "").strip().lower()
    if not v:
        return default_engine()
    if v not in ENGINES:
        raise ValueError(f"NACW_STAGES={v!r}: use one of {', '.join(ENGINES)}")
    return v


@contextlib.contextmanager
def engine(name: str | None):
    """Use stage engine `name` (host | device) inside the block; None keeps the current one."""
    if name is None:
        yield
        return
    if name not in ENGINES:
        raise ValueError(f"stage engine {name!r}: use one of {', '.join(ENGINES)}")
    _OVERRIDE.append(name)
    try:
        yield
    finally:
        _OVERRIDE.pop()


def _depth() -> int:
    return getattr(_LOCAL, "depth", 0)


@contextlib.contextmanager
def stage_scope():
    """Around a stage-2/3 call: inside it, sources serve the stages the arrays of the current engine."""
    _LOCAL.depth = _depth() + 1
    try:
        yield
    finally:
        _LOCAL.depth = _depth() - 1


def in_scope() -> bool:
    return _depth() > 0


def device_arrays() -> bool:
    """Should a source hand the calling stage device arrays now (inside a stage scope, device engine)?"""
    return _depth() > 0 and current_engine() == "device"


def array_kind() -> str:
    """The key part of every cache of cuts or stage results: the engine whose arrays they were computed from."""
    return current_engine()
