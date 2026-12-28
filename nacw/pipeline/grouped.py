"""The grouped ladder (phase 8P): the stage-2/3 work of every track of a capture asked for together, a round per waveform.

The evidence ladder of one track (pipeline.cascade.ladder_steps) is a generator: it decides which waveform to try next
from what the earlier ones gave, yields a stage request (cascade.StageRequest) and is sent the result. The per-track
ladder (cascade.apply_ladder) serves each request on its own. Here every track's ladder runs in lockstep:

  1. every track's ladder is started (its first request: the first waveform of its plan);
  2. a round takes the pending request of every track still open, serves the ones the per-capture cache already holds,
     and groups the others by waveform: one run_stages_many call per waveform, which cuts every band of the round
     (on the device engine one Channelizer.extract_many per recording) and makes one Verifier.run_rows and one
     Demodulator.run_rows call per pass over the carriers and decimation class (Verifier.verify_many,
     Demodulator.demod_many; a waveform with its own verify() / demod() is called per emission);
  3. each track's ladder takes its result and asks for its next waveform, or ends; the next round starts.

The results are those of the per-track ladder, request for request:
  * a fixed-channel waveform's result is cached per capture (cascade.cache_key) and computed on the box of the FIRST
    track, in track order, that asks for it (the per-track ladder runs track after track): a request waits while an
    earlier track that is still open may still ask for the same key (its possible keys: every waveform of every record
    it could try, and their coexisting ones);
  * the result pool (pipeline.boxes.ResultPool) is filled in the per-track order afterwards: track after track, each in
    the order of its requests;
  * each emission's result is a function of its own rows (a row's result depends on that row alone: Verifier.verify_rows),
    and on the host engine every row is cut and verified alone, as the per-track ladder does.
tests/test_grouped_ladder.py runs both ladders on the same captures and compares every row and box.

`--ladder grouped|per-track` (classify), $NACW_LADDER, or ladder() select it; grouped is the default.
"""
from __future__ import annotations

import contextlib
import os

from ..core import registry, stage_engine
from ..core.blas import blas_threads
from .asks import note_result

LADDERS = ("grouped", "per-track")
GROUP_BYTES = 512 << 20          # cuts held at once by one run_stages_many chunk (estimated: window x rate / q x 8 bytes)
_OVERRIDE: list[str] = []


def current_ladder() -> str:
    """`grouped` or `per-track`: a ladder() block, else $NACW_LADDER, else grouped."""
    if _OVERRIDE:
        return _OVERRIDE[-1]
    v = os.environ.get("NACW_LADDER", "").strip().lower() or "grouped"
    if v not in LADDERS:
        raise ValueError(f"NACW_LADDER={v!r}: use one of {', '.join(LADDERS)}")
    return v


@contextlib.contextmanager
def ladder(name: str | None):
    """Use ladder `name` (grouped | per-track) inside the block; None keeps the current one."""
    if name is None:
        yield
        return
    if name not in LADDERS:
        raise ValueError(f"ladder {name!r}: use one of {', '.join(LADDERS)}")
    _OVERRIDE.append(name)
    try:
        yield
    finally:
        _OVERRIDE.pop()


# =========================================================================================== stages 2 / 3 of many emissions
def _custom(pr: str) -> bool:
    """A waveform whose verify() or demod() is its own (not the base carrier loop) and that has no verify_many() /
    demod_many() of its own for it: run per emission. (Phase 8F2: a waveform that finds its carriers itself, LTE, NR,
    NB-IoT, the uplinks, keeps its verify() for one emission and gives its own verify_many() / demod_many() for many.)"""
    from ..stage2_verify.base import Verifier
    from ..stage3_demod.base import Demodulator
    ver, dem = registry.verifier(pr), registry.demodulator(pr)
    v_custom = ver is not None and type(ver).verify is not Verifier.verify and type(ver).verify_many is Verifier.verify_many
    d_custom = dem is not None and type(dem).demod is not Demodulator.demod and type(dem).demod_many is Demodulator.demod_many
    return v_custom or d_custom


def _est_bytes(pr: str, em) -> int:
    """The bytes of one emission's cut (its window at the waveform's decimated rate), for the chunks of run_stages_many;
    a verifier that cuts less than the window says how much (est_cut_bytes(em), phase 8F2)."""
    from ..core.channelizer import decimation
    st = registry.verifier(pr) or registry.demodulator(pr)
    if st is not None and callable(getattr(st, "est_cut_bytes", None)):
        return int(st.est_cut_bytes(em))
    src = em.source
    rate = float(getattr(src, "rate", 0.0) or 0.0)
    if rate <= 0 or st is None:
        return 0
    dur = (em.t1 - em.t0) if em.t1 is not None else float(getattr(src, "duration", 0.0) or 0.0)
    dur = max(dur, float(getattr(st, "min_duration_s", 0.0) or 0.0))
    q = decimation(rate, float(getattr(st, "bandwidth_hz", 0.0) or rate), float(getattr(st, "oversample", 2.0) or 2.0))
    return int(dur * rate / q) * 8


def run_stages_many(pr: str, ems: list, cands: list | None = None) -> list[tuple]:
    """[(v, d)] of one waveform on many emissions, each equal to cascade.run_stages(pr, em, cand): the verifier on every
    emission (Verifier.verify_many), the demodulator on the verified ones (or on all, without a verifier), the in-process
    handoff entries dropped afterwards. In chunks of at most GROUP_BYTES of cuts. A waveform with its own verify() or
    demod() goes through run_stages per emission (its failure checks included)."""
    from . import cascade
    cands = list(cands) if cands is not None else [None] * len(ems)
    if _custom(pr) or len(ems) <= 1:
        return [cascade.run_stages(pr, em, c) for em, c in zip(ems, cands)]
    ver, dem = registry.verifier(pr), registry.demodulator(pr)
    out: list = []
    i = 0
    while i < len(ems):
        j, held = i, 0
        while j < len(ems) and (j == i or held + _est_bytes(pr, ems[j]) <= GROUP_BYTES):
            held += _est_bytes(pr, ems[j])
            j += 1
        chunk, cc = ems[i:j], cands[i:j]
        with blas_threads(1), stage_engine.stage_scope():
            vs = ver.verify_many(chunk, cc) if ver is not None else [None] * len(chunk)
            ds: list = [None] * len(chunk)
            need = [k for k in range(len(chunk)) if dem is not None and (vs[k] is None or vs[k].verified)]
            if need:
                for k, d in zip(need, dem.demod_many([chunk[k] for k in need], [vs[k] for k in need])):
                    ds[k] = d
        for em, v, d in zip(chunk, vs, ds):
            note_result(pr, em, v, d)
            if v is not None:
                for key in [key for key in v.handoff if key.startswith("_")]:
                    del v.handoff[key]
            out.append((v, d))
        i = j
    return out


# =========================================================================================== the lockstep driver
def possible_keys(t, capiq, matches: list, best=None, alternatives: list | None = None) -> set:
    """Every per-capture cache key a track's ladder could ask for: the fixed-channel waveforms of every record it could
    try (its stage-1 match, the runners-up, the fixed-channel records, a tie's alternatives) and their coexisting ones."""
    from . import cascade
    entries = [m.entry for m in list(matches or []) + list(alternatives or []) + ([best] if best is not None else [])]
    ws = set()
    for e in entries:
        ws.update(cascade.protocols_for_entry(e.get("id", ""), e))
        ws.update(cascade.protocols_for_entry(e.get("id", ""), {"waveforms": list(e.get("coexist") or [])}))
    keys = set()
    for w in ws:
        k = cascade.cache_key(w, t, capiq)
        if k is not None:
            keys.add(k)
    return keys


def run_ladders(jobs: list) -> dict:
    """Run many ladders (cascade.ladder_steps generators) in lockstep. `jobs`: [(index, steps, possible keys, first
    request)] in track order, each generator already started (its first request given). Returns {index: (best,
    Classification)}. See the module docstring for why the results are the per-track ladder's."""
    from . import cascade
    results: dict = {}
    active: dict = {}                       # index -> [steps, request, key]
    possible: dict = {}
    adds: dict = {}                         # index -> [(pool, waveform, entry, v, d, role)], in request order
    for i, steps, keys, req in jobs:
        active[i] = [steps, req, None]
        possible[i] = set(keys)
        adds[i] = []
    while active:
        order = sorted(active)
        hits, runs = [], []
        for n, i in enumerate(order):
            steps, req, _ = active[i]
            cache, capiq, t = req[6], req[5], req[3]
            key = cascade.cache_key(req[0], t, capiq) if cache is not None else None
            active[i][2] = key
            if key is not None and key in cache:
                hits.append(i)
            elif key is None or not any(key in possible[j] for j in order[:n]):
                runs.append(i)
        computed: dict = {}
        by_wf: dict = {}
        for i in runs:
            by_wf.setdefault(active[i][1][0], []).append(i)
        for pr, ids in by_wf.items():
            pairs = [cascade.stage_emission(*_emission_args(active[i][1])) for i in ids]
            res = run_stages_many(pr, [p[0] for p in pairs], [p[1] for p in pairs])
            for i, (v, d) in zip(ids, res):
                computed[i] = (v, d)
                key, cache = active[i][2], active[i][1][6]
                if key is not None and cascade.cacheable(v, d):
                    cache[key] = (v, d)
        for i in order:
            if i in computed:
                v, d = computed[i]
            elif i in hits:
                v, d = active[i][1][6][active[i][2]]
            else:
                continue                                    # waits for an earlier track (same cache key)
            steps, req, key = active[i]
            possible[i].discard(key)
            pr, e, pool, role = req[0], req[1], req[8], req[9]
            if pool is not None:
                adds[i].append((pool, pr, e, v, d, role))
            ran = (v is not None and v.attempted) or (d is not None and d.attempted)
            try:
                active[i][1] = steps.send((v, d, ran))
            except StopIteration as stop:
                results[i] = stop.value
                del active[i]
                possible.pop(i, None)
    for i in sorted(adds):                                  # the pool in the per-track order
        for pool, pr, e, v, d, role in adds[i]:
            pool.add(pr, e, v, d, role)
    return results


def _emission_args(req) -> tuple:
    """The arguments of cascade.stage_emission from a StageRequest (pr, e, m, t, snr, capiq, cache, support, pool, role, boxes)."""
    return (req[0], req[1], req[2], req[3], req[4], req[5], req[7], req[10])
