"""Replay a recording through the live loop in time order (PLAN 3.6): live behaviour measured without the radio.

The detector regions of frame k arrive at the end of frame k (`submit`), and the scheduler gets a budget for the
stream time since the previous frame: `budget_fraction` x that time (`step`). Costs are wall-clock. A capture may be
looped (`loops`: the same recording played again as continuing time) and several captures played in sequence as
retunes (band A, band B, band A again): stream time keeps counting, each play cuts its IQ from its own recording
(`Detection.src_t0` = the stream time the play started), and the ledger carries over.

What the replay re-uses that a live receiver would have to do again: nothing of stage 1 or of the stages (every
measurement and attempt is made again in each loop; the chunk-FFT cache of the recording is cleared at the start of
every play and loop). A looped capture does present the same IQ again, so stage-2 / 3 results on a loop are the
results of the first play on the same samples: a looped replay shows the cost of the gate and of spot checks, not new
signal. The masks cover one detector frame in three to five (the ARGUS stress-matrix detector runs on a subset of
frames); the IQ between them is there and attempts may use it.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

from ..core.capture import CaptureIQ
from .scheduler import Detection, LiveClassifier


@dataclass
class Play:
    """One capture to play: its name, the regions and geometry of `core.sigmf_io` (regions_from_masks / ...)."""

    stem: str
    cap: dict
    loops: int = 1


@dataclass
class ReplayResult:
    frames: list = field(default_factory=list)       # one row per frame: time, detections, explained, backlog, work
    plays: list = field(default_factory=list)        # one row per play (capture x loop): totals
    wall_s: float = 0.0
    warm_up_s: float = 0.0


def frames_of(cap: dict) -> tuple[list[tuple[int, float, list]], float, float]:
    """[(frame index, frame end time in the capture, regions)], frame_s, the capture's duration (s)."""
    regs = cap["regions"]
    geo = cap.get("geometry") or {}
    frame_s = float(geo.get("frame_s") or (regs[0].frame_s if regs else 0.02))
    by: dict[int, list] = {}
    for r in regs:
        by.setdefault(int(r.frame), []).append(r)
    idx = sorted(by)
    if "frame_index" in cap:
        idx = sorted(set(idx) | {int(i) for i in cap["frame_index"]})
    dur = None
    if cap.get("data_path"):
        dur = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"]).duration
    if dur is None:
        dur = (max(idx) + 1) * frame_s if idx else 0.0
    return [(i, (i + 1) * frame_s, by.get(i, [])) for i in idx if (i + 1) * frame_s <= dur + 1e-9], frame_s, dur


def detections_of(regions: list, src, src_t0: float, look: str, cap: dict) -> list[Detection]:
    return [Detection(r.f_lo, r.f_hi, src_t0 + r.t0, r.dur, src, src_t0, "recording", int(r.frame), r.bin_hz, r.row_s, r.frame_s,
                      look, r.rate, r.fc_cap, cap.get("data_path"), cap.get("dtype", ""), meta={"capture": r.capture})
            for r in regions]


def _backend(live: LiveClassifier) -> str | None:
    """The CaptureIQ backend of a play: the channelizer's ("numpy" / "cupy") with the batch engine, legacy otherwise."""
    from ..stage1_lut.measure_batch import engine, extract_backend
    with engine(live._engine()):
        return extract_backend()


def replay(live: LiveClassifier, plays: list[Play], budget_fraction: float, t_start: float | None = None, quiet: bool = True,
           drain_s: float = 0.0, warm_up: bool = True) -> ReplayResult:
    """Play the captures in order (each `loops` times) through `live`. `drain_s`: after the last play, keep stepping
    for this many more stream seconds without detections (the backlog after the band goes quiet). `warm_up`: compile
    the device code of the batched stage 1 on the first recording before the stream starts (LiveClassifier.warm_up,
    as a receiver does at start-up; its seconds are in `ReplayResult.warm_up_s`, outside the budget)."""
    res = ReplayResult()
    if warm_up and plays and plays[0].cap.get("data_path"):
        c = plays[0].cap
        w = CaptureIQ(c["data_path"], c["dtype"], c["rate"], c["fc"], backend=_backend(live))      # as the plays cut their bands
        res.warm_up_s = live.warm_up(w)
        w.free()
    t_all = time.perf_counter()
    now = live.now if t_start is None else t_start
    for pi, p in enumerate(plays):
        cap = p.cap
        # the batch engine cuts every band (stage 1 and stages 2 / 3) from the recording's channelizer, as the file pipeline
        # does (one chunk-spectrum cache, on the GPU with CuPy); the legacy engine keeps the legacy extraction
        capiq = CaptureIQ(cap["data_path"], cap["dtype"], cap["rate"], cap["fc"], backend=_backend(live)) if cap.get("data_path") else None
        frames, frame_s, dur = frames_of(cap)
        for loop in range(p.loops):
            if capiq is not None:
                capiq.free()                            # no chunk FFT carried from an earlier play or loop (legacy or channelizer)
            offset = now
            before = dict(live.stats), dict(live.seconds)
            t_play = time.perf_counter()
            n_det = n_expl = 0
            prev = offset
            for fidx, t_end, regs in frames:
                t_now = offset + t_end
                dets = detections_of(regs, capiq, offset, p.stem, cap)
                labs = live.submit(dets, t_now, p.stem)
                n_det += len(dets)
                ex = sum(lab.status == "explained" for lab in labs)
                n_expl += ex
                st = live.step(budget_fraction * max(t_now - prev, 0.0))
                prev = t_now
                bl = live.backlog()
                res.frames.append({"play": pi, "capture": p.stem, "loop": loop, "frame": fidx, "t": round(t_now, 4), "detections": len(dets),
                                   "explained": ex, "pending_unmeasured": bl["unmeasured"], "pending_measured": bl["measured"],
                                   "waiting": bl["waiting"], "spots": bl["spots"], "splits": bl["splits"], "items": st["items"],
                                   "intake_s": round(st["intake_s"], 4), "backlog_s": round(st["backlog_s"], 4), "split_s": round(st["split_s"], 4),
                                   "deferred": st["deferred"], "overrun": int(st["overrun"]), "credit_s": round(live.credit, 4),
                                   "entries": len(live.ledger), "settled": sum(e.state == "settled" for e in live.ledger.entries.values()),
                                   "attempts": live.stats["attempts"], "stage1_s": round(live.seconds["stage1"], 3),
                                   "stage23_s": round(live.seconds["stage23"], 3)})
            # the rest of the recording after the last masked frame is stream time too
            t_now = offset + dur
            if t_now > prev:
                live.submit([], t_now, p.stem)
                live.step(budget_fraction * (t_now - prev))
            now = max(t_now, live.now)
            after = live.stats, live.seconds
            res.plays.append({"play": pi, "capture": p.stem, "loop": loop, "t0": round(offset, 4), "t1": round(now, 4), "detections": n_det,
                              "explained_at_submit": n_expl, "explained_frac": round(n_expl / max(n_det, 1), 4),
                              "attempts": after[0]["attempts"] - before[0]["attempts"], "measured": after[0]["measured"] - before[0]["measured"],
                              "spot_checks": after[0]["spot_checks"] - before[0]["spot_checks"],
                              "new_entries": after[0]["new_entries"] - before[0]["new_entries"],
                              "stage1_s": round(after[1]["stage1"] - before[1]["stage1"], 3),
                              "stage23_s": round(after[1]["stage23"] - before[1]["stage23"], 3),
                              "spot_s": round(after[1]["spot"] - before[1]["spot"], 3), "split_s": round(after[1]["split"] - before[1]["split"], 3),
                              "children_s": round(after[1]["children"] - before[1]["children"], 3),
                              "deferred": after[0]["deferred"] - before[0]["deferred"], "overruns": after[0]["overruns"] - before[0]["overruns"],
                              "wall_s": round(time.perf_counter() - t_play, 2), "backlog_end": live.backlog()})
            if not quiet:
                r = res.plays[-1]
                print(f"   {p.stem} loop {loop}: {r['detections']} detections, {100 * r['explained_frac']:.0f} % explained at once, "
                      f"{r['attempts']} attempts, stage 1 {r['stage1_s']:.1f} s, stages 2/3 {r['stage23_s']:.1f} s, wall {r['wall_s']:.0f} s; "
                      f"ledger {len(live.ledger)} entries, backlog {r['backlog_end']}", flush=True)
    if drain_s > 0:                                     # the band goes quiet: keep working what is left
        t_end = now + drain_s
        while now < t_end - 1e-9 and any(e.state == "pending" for e in live.ledger.entries.values()):
            now = min(t_end, now + 0.1)
            live.submit([], now)
            live.step(budget_fraction * 0.1)
    res.wall_s = time.perf_counter() - t_all
    return res


def summary_counts(live: LiveClassifier) -> dict:
    """Ledger totals by state and level (for the reports)."""
    c = Counter((e.state, e.level.name.lower()) for e in live.ledger.entries.values())
    return {f"{s}/{lv}": n for (s, lv), n in sorted(c.items())}
