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


# =========================================================================================== failures are counted, never silent
# A stage that raises used to become an "error ..." result that nothing counted: on the device engine a path that fails
# would look like a verifier that found nothing. Now every exception that leaves a waveform's verify_iq / demod_iq (or a
# batched verify_rows / demod_rows) is recorded here, as stage 1's measure_batch.FALLBACKS records its batches:
#   * a device call (a CuPy array) that raises is re-run once on host arrays and the host result is used (rerun "host
#     ok"; "host failed" when that raises too, and the exception goes on to the caller's handler as before);
#   * a host call that raises is recorded and goes on to the caller's handler (the "error ..." result, unchanged);
#   * a batch (verify_rows / demod_rows) that raises is re-run row by row through verify_iq / demod_iq on host arrays,
#     every row recorded;
#   * an "error ..." result made by a waveform's own loop outside verify_iq (pipeline.cascade.run_stages checks every
#     result) is recorded, and on the device engine the waveform is run again on the host engine for that emission.
# NACW_STAGE_STRICT=1 (or `strict()`) re-raises instead, as StageFailure: a BaseException, so the waveforms' own
# `except Exception` handlers let it through and the run stops at the failing call. The end-to-end tests and
# tools/bench_ladder.py require fallback_count() == 0 on the device engine.
FALLBACKS: dict = {"events": 0, "rows": 0, "reruns": 0, "log": []}
_STRICT: list[bool] = []
MAX_LOG = 500


class StageFailure(BaseException):
    """A stage call that raised, in strict mode (NACW_STAGE_STRICT=1): not an Exception, so no handler hides it."""


def reset_fallbacks() -> None:
    FALLBACKS.update(events=0, rows=0, reruns=0, log=[])


def fallback_count() -> int:
    """Stage calls that raised (or returned an "error ..." result) since the last reset_fallbacks()."""
    return int(FALLBACKS["events"])


def fallback_events() -> list[dict]:
    return list(FALLBACKS["log"])


def strict_mode() -> bool:
    if _STRICT:
        return _STRICT[-1]
    return os.environ.get("NACW_STAGE_STRICT", "").strip() not in ("", "0", "false", "no")


@contextlib.contextmanager
def strict(on: bool = True):
    """Inside the block a stage call that raises stops the run (StageFailure) instead of being recorded and handled."""
    _STRICT.append(bool(on))
    try:
        yield
    finally:
        _STRICT.pop()


def record(site: str, waveform_id: str, n_rows: int, ex: BaseException | str, rerun: str = "") -> None:
    """Count one failure: `site` (verify_iq, demod_iq, verify_rows, demod_rows, error result), the waveform, the rows it
    covered, what was raised, and what was done about it (rerun: "host ok", "host failed: ...", "")."""
    FALLBACKS["events"] += 1
    FALLBACKS["rows"] += int(n_rows)
    FALLBACKS["reruns"] += 1 if rerun.startswith("host") else 0
    if len(FALLBACKS["log"]) < MAX_LOG:
        err = ex if isinstance(ex, str) else f"{type(ex).__name__}: {str(ex)[:200]}"
        FALLBACKS["log"].append({"site": site, "waveform": waveform_id, "rows": int(n_rows), "engine": current_engine(),
                                 "error": err, "rerun": rerun})


def _guard_depth() -> int:
    return getattr(_LOCAL, "guard", 0)


def guarded(fn, site: str):
    """Wrap a waveform's verify_iq / demod_iq (fn(self, iq, ...)) so that an exception leaving it is recorded, and a
    device call that raises is re-run once on host arrays (see above). Only the outermost guarded call records (a
    waveform's verify_iq that calls its parent class's, or another waveform's, is one call)."""
    import functools

    @functools.wraps(fn)
    def call(self, iq, *a, **k):
        if _guard_depth() > 0:
            return fn(self, iq, *a, **k)
        _LOCAL.guard = 1
        try:
            return fn(self, iq, *a, **k)
        except Exception as ex:  # noqa: BLE001  counted here, handled by the caller as before
            wid = getattr(self, "waveform_id", "") or type(self).__name__
            if strict_mode():
                raise StageFailure(f"{wid} {site}: {type(ex).__name__}: {str(ex)[:200]}") from ex
            from .backend import on_gpu, to_host
            if not on_gpu(iq):
                record(site, wid, 1, ex)
                raise
            try:
                r = fn(self, to_host(iq), *a, **k)
            except Exception as ex2:  # noqa: BLE001
                record(site, wid, 1, ex, rerun=f"host failed: {type(ex2).__name__}: {str(ex2)[:120]}")
                raise
            record(site, wid, 1, ex, rerun="host ok")
            return r
        finally:
            _LOCAL.guard = 0

    call._stage_guarded = True
    return call


def is_error(r) -> bool:
    """A result a stage's own exception handler made ("error <Exception>: ...")."""
    return r is not None and str(getattr(r, "evidence", "") or "").startswith("error ")
