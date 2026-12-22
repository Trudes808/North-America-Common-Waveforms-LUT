"""Batching helpers of the cellular family's native stages (phase 8F2: LTE, LTE-M, NR, NB-IoT, LTE and NR uplink).

These waveforms find their carriers (or segments, or anchors) themselves, so each keeps its own verify() / demod() for
one emission and gets its own verify_many() / demod_many() for many: on the host engine those call verify() / demod()
on each emission (the exact reference, unchanged); on the device engine they cut every emission, group the rows that
can share one batched call (`groups`: same rate, same length, same shape parameters, so each row's arithmetic is the
one it gets alone: a Fourier resampling or a CP fold depends on the row's length, never on padding), and run each
group through the waveform's native batched entry point in calls of at most max_rows rows and MAX_BATCH_BYTES
(`chunks`). A batched call that raises is re-run row by row on host arrays, every row recorded
(core.stage_engine.FALLBACKS, site "verify_rows" / "demod_rows"), exactly as the base classes' run_rows does; a whole
*_many call that raises elsewhere is re-run item by item on the host engine, every item recorded (guarded_many).

`stack` builds the (R, N) device array of a group (rows of one length: no padding).
"""
from __future__ import annotations

from ..backend import xp_of


def groups(keys: list) -> list[list[int]]:
    """Indices of equal keys, in first-appearance order (each list in index order)."""
    out: dict = {}
    for i, k in enumerate(keys):
        out.setdefault(k, []).append(i)
    return list(out.values())


def chunks(stage, idx: list[int], n_samples: int, factor: float | None = None) -> list[list[int]]:
    """`idx` split into calls of at most stage.max_rows rows and MAX_BATCH_BYTES of device memory (rows of n_samples
    complex64 samples x the stage's row_bytes_factor, or `factor`)."""
    from ...stage2_verify.base import MAX_BATCH_BYTES
    per = max(1, int(n_samples)) * 8 * max(float(factor if factor is not None else getattr(stage, "row_bytes_factor", 1.0)
                                                 or 1.0), 1e-6)
    n = max(1, min(int(getattr(stage, "max_rows", 64) or 64), int(MAX_BATCH_BYTES // per)))
    return [idx[i: i + n] for i in range(0, len(idx), n)]


def stack(arrays: list):
    """(R, N) array of R one-dimensional rows of one length, on their backend (one copy)."""
    xp = xp_of(arrays[0])
    if len(arrays) == 1:
        return arrays[0][None, :]
    return xp.stack(arrays)


def run_batch(stage, site: str, n_rows: int, batched, per_row):
    """batched() -> a list of n_rows results; when it raises (or returns another count): per_row(r, host=True) for
    every row on host arrays, each recorded as a fallback (strict mode: StageFailure). Returns the list."""
    from .. import stage_engine
    try:
        res = batched()
        if len(res) != n_rows:
            raise RuntimeError(f"{site} returned {len(res)} results for {n_rows} rows")
        return res
    except Exception as ex:  # noqa: BLE001  re-run row by row on host arrays, every row recorded
        if stage_engine.strict_mode():
            raise stage_engine.StageFailure(f"{stage.waveform_id} {site}: {type(ex).__name__}: {str(ex)[:200]}") from ex
        out = []
        for r in range(n_rows):
            out.append(per_row(r))
            stage_engine.record(site, stage.waveform_id, 1, ex, rerun="host ok" if not stage_engine.is_error(out[-1]) else
                                f"host failed: {out[-1].evidence[:120]}")
        return out


def guarded_many(stage, site: str, n: int, batched, one):
    """A whole device-engine *_many call: batched() -> n results; when it raises, every item is re-run alone on the
    host engine (one(i) inside stage_engine.engine("host")) and recorded as a fallback (strict mode: StageFailure), so
    a failure of the batched path is counted and never turns silently into "nothing found"."""
    from .. import stage_engine
    try:
        res = batched()
        if len(res) != n:
            raise RuntimeError(f"{site} returned {len(res)} results for {n} items")
        return res
    except Exception as ex:  # noqa: BLE001
        if stage_engine.strict_mode():
            raise stage_engine.StageFailure(f"{stage.waveform_id} {site}: {type(ex).__name__}: {str(ex)[:200]}") from ex
        out = []
        for i in range(n):
            with stage_engine.engine("host"):
                out.append(one(i))
            stage_engine.record(site, stage.waveform_id, 1, ex, rerun="host ok" if not stage_engine.is_error(out[-1]) else
                                f"host failed: {out[-1].evidence[:120]}")
        return out


def device_engine() -> bool:
    """Native batches run on the device engine only (the host engine is the exact reference: NumPy's FFT over several
    rows is not bit for bit the FFT of each row alone, phase 8P)."""
    from .. import stage_engine
    return stage_engine.current_engine() == "device"
