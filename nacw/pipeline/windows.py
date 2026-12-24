"""The whole of a long recording in file mode (phase 11A): windows through it, one in memory at a time.

core.capture analyses the first MAX_SAMPLES (64 Mi) samples of a recording: 0.137 s of a second at 491.52 MSps, 0.34 s at
200 MSps. A burst after that kept its box and got no evidence. File mode has no clock to keep, so run_capture goes on after its first pass:

  * `plan` cuts the rest of the recording into windows of whole detector frames (a box never crosses a frame), PAD_S of recording
    added at both ends so that a packet whose box begins a frame is cut whole; frames without a box are not read;
  * each window is a recording of its own (CaptureIQ.window: its sample 0 and its time 0 are the window's), so every
    measurement, verifier and demodulator runs on it as on a short look, unchanged. The tracks are those of the whole recording,
    each with its boxes inside the window; stage 1 measures them there and the ladder climbs from what it measured;
  * what the stages found moves back to the recording's time and into the one result pool, from which every box is
    labelled (pipeline.boxes); a track takes the best of its windows (`choose`).

A track the first pass confirmed as an always-on emitter is not run again: its later boxes are slices of it.

The search is paid for as a whole: with K windows every bound of a window's result gains log10 K and every count of integrity bits
loses log2 K, for tracks (attribution.Support.looks) and boxes (boxes.Pooled.looks) alike, the first window included: K searches were made,
and any of them may have found it. An identity that helps boxes elsewhere (boxes.Identities) needs the same log2 K bits more. A recording that fits the first pass has K = 1 and nothing changes for it.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from ..core.types import Level

PAD_S = 0.004                     # recording kept before and after a window's frames (the longest PPDU is 5.5 ms; most of it is inside)


@dataclass
class Window:
    """Frames [core_t0, core_t1) of the recording; the samples [start, start + count) hold them and the padding."""

    start: int
    count: int
    core_t0: float
    core_t1: float

    def holds(self, region) -> bool:
        return self.core_t0 <= region.t0 + 0.5 * region.dur < self.core_t1


def plan(regions: list, observed: list | None, rate: float, n_total: int, n_first: int, max_samples: int) -> list[Window]:
    """The windows after the first pass's n_first samples (module docstring). `observed`: the analysed frames, or longer intervals."""
    if n_total <= n_first or not regions:
        return []
    t_first, longest = n_first / rate, max_samples / rate - 2 * PAD_S
    frame = max(float(regions[0].frame_s), 1e-6)
    cells = []
    for a, b in sorted(observed) if observed else [(r.frame * frame, (r.frame + 1) * frame) for r in regions]:
        n = max(1, int(math.ceil((b - a) / longest - 1e-9)))          # an interval longer than a window (annotations of a whole file)
        if n > 1:
            n = max(n, int(round((b - a) / frame)))
        cells += [(a + k * (b - a) / n, a + (k + 1) * (b - a) / n) for k in range(n)]
    mid = sorted(r.t0 + 0.5 * r.dur for r in regions)
    import bisect
    cells = [c for c in sorted(set(cells)) if c[1] > t_first + 1e-9 and bisect.bisect_left(mid, c[1]) > bisect.bisect_left(mid, c[0])]
    groups: list[list[float]] = []
    for a, b in cells:
        if groups and b - groups[-1][0] <= longest:
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    out = []
    for a, b in groups:
        s = max(0, int((a - PAD_S) * rate))
        e = min(n_total, int(math.ceil((b + PAD_S) * rate)))
        if e - s > 4096:
            out.append(Window(s, e - s, a, b))
    return out


def tracks_in(tracks: list, w: Window, rate: float) -> list[tuple]:
    """[(track, the same track with the boxes this window holds in the recording's time, ... in the window's)] of the tracks that have
    any. Its statistics (duty, persistence, temporal class) stay those of the whole recording."""
    off = w.start / rate
    out = []
    for t in tracks:
        regs = [r for r in t.regions if w.holds(r)]
        if not regs or t.forced_label:
            continue
        ids = {id(r) for r in regs}
        core = [r for r in t.core if id(r) in ids] or regs
        here = copy.copy(t)
        here.regions, here.core = regs, core
        moved = {id(r): replace(r, t0=r.t0 - off) for r in regs}
        there = copy.copy(here)
        there.regions, there.core = [moved[id(r)] for r in regs], [moved[id(r)] for r in core]
        out.append((t, here, there))
    return out


def observed_in(observed: list | None, w: Window, rate: float) -> list | None:
    """The analysed time inside the window's frames, in the window's time."""
    if observed is None:
        return None
    off = w.start / rate
    return [(max(a, w.core_t0) - off, min(b, w.core_t1) - off) for a, b in observed if min(b, w.core_t1) > max(a, w.core_t0)]


def to_recording(r, dt: float):
    """A stage result with its events moved from the window's time to the recording's."""
    if r is None or not (r.events or getattr(r, "places", None)):
        return r
    more = {"places": [e.shifted(dt) for e in r.places]} if getattr(r, "places", None) else {}
    return replace(r, events=None if r.events is None else [e.shifted(dt) for e in r.events], **more)


def pay(v, d, looks: int):
    """(v, d) with a search over `looks` windows paid for: log10 of it on the bound, log2 of it off the integrity bits."""
    if looks <= 1:
        return v, d
    from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
    if v is not None and v.log10_pfa is not None:
        p = min(0.0, float(v.log10_pfa) + math.log10(looks))
        v = replace(v, log10_pfa=p, verified=bool(v.verified) and p <= VERIFY_MAX_LOG10_PFA)
    if d is not None and d.integrity_bits > 0:
        d = replace(d, integrity_bits=max(0.0, float(d.integrity_bits) - math.log2(looks)))
    return v, d


def choose(passes: list[tuple]) -> int:
    """Which of a track's passes [(level, confidence, label, seconds of its boxes in the window, measured)] speaks for the track: the best
    level; among verified ones the best confidence; among candidates the label with the most airtime times confidence; among
    passes that found nothing the one with the most airtime. A pass that held none of the track's boxes only when there is no other."""
    idx = [i for i, p in enumerate(passes) if p[3] > 0] or list(range(len(passes)))
    top = max(passes[i][0] for i in idx)
    idx = [i for i in idx if passes[i][0] == top]
    if top >= Level.VERIFIED:
        return max(idx, key=lambda i: (passes[i][1], -i))
    if top == Level.CANDIDATE:
        votes: dict = {}
        for i in idx:
            votes[passes[i][2]] = votes.get(passes[i][2], 0.0) + passes[i][1] * passes[i][3]
        idx = [i for i in idx if votes[passes[i][2]] == max(votes.values())]
        return max(idx, key=lambda i: (passes[i][1], -i))
    return max(idx, key=lambda i: (bool(passes[i][4]), passes[i][3], -i))
