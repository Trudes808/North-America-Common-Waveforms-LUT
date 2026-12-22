"""Batching helpers of the cellular family's native stages (phase 8F2: LTE, LTE-M, NR, NB-IoT, LTE and NR uplink).

These waveforms find their carriers (or segments, or anchors) themselves, so each keeps its own verify() / demod() for
one emission and gets its own verify_many() / demod_many() for many: on the host engine those call verify() / demod()
on each emission (the exact reference, unchanged); on the device engine they cut every emission, group the rows that
can share one batched call (`groups`: same rate, same length, same shape parameters, so each row's arithmetic is the
one it gets alone: a Fourier resampling or a CP fold depends on the row's length, never on padding), and run each
group through the waveform's native batched entry point (the base classes' run_rows: calls of at most max_rows rows
and MAX_BATCH_BYTES; a batched call that raises is re-run row by row on host arrays, every row recorded). A whole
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


def stack(arrays: list):
    """(R, N) array of R one-dimensional rows of one length, on their backend (one copy)."""
    xp = xp_of(arrays[0])
    if len(arrays) == 1:
        return arrays[0][None, :]
    return xp.stack(arrays)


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
