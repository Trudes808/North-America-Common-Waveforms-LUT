"""The NR block averaged over a second of stream, for the live loop (phase 19L): file mode's `emitters._nr_averaged` as live work.

A carrier whose SS/PBCH block does not stand out by itself in 0.1 s is found by averaging the block over every period of AVERAGE_S seconds
(core.nr.accumulate). The same function, the same bound and the same payment as in file mode, for the records of `emitters.NR_AVERAGED` only (3700-3980 and
2496-2690 MHz): nothing is averaged in any other band. It verifies and never confirms: there is no decode.

  * *When.* A band whose boxes cover the raster positions, once AVERAGE_S of it are there and the ordinary windows (live_emitters) have been looked at; a position again after
    AGAIN_S, then after twice as long. A stretch in which boxes cover band that no held carrier explains competes with every other work, by what it is expected to label per second
    (1 and one per MHz nothing explains, at a chance of P_CARRIER); any other goes behind them, before descriptions and repeated probes.
  * *What.* The positions of one stretch (emitters.NR_SPAN) share one cut of the band, kept on the device until they are done (0.4 GB for a second);
    the stretch boxes cover most comes first. An item is the cut, or as many positions as the credit pays for, at most SLICE.
  * *Paid for.* Every position listed so far in the band, times the looks, in the bound (emitters._judge).
  * *From snippets* (ARGUS) a position is averaged when one delivered snippet at a time held the whole block for HELD_MIN of the second; the rest is noise at the measured floor,
    which adds nothing to an average in phase.
  * *Found*: an entry on its own channel. The carriers of the band get their edges again (`_nr_apart`), and what had been given to a neighbour that reached over the new carrier is
    given to it: box shapes and the labels already written (`_avg_reassign`).
  * Its entry is not spot-checked: the ordinary verifier does not see such a carrier, that is why it was averaged."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..core import registry, stage_engine
from ..core.backend import to_host
from ..core.blas import blas_threads
from ..core.channelizer import CHUNK
from ..core.nr import accumulate as A
from ..core.nr.ssb import SSB_SC
from ..core.types import Level
from .confidence import CANDIDATE_CONF_CAP
from .emitters import HOW_AVERAGED, NR_AVERAGED, NR_SPAN, PSD_FRAMES, PSD_N, SWING_HZ, _inside, _judge

W = "nr_fr1_dl"
AVERAGE_S = 1.0                    # of stream (at most A.MAX_SECONDS); a recording shorter than that is averaged whole
HELD_MIN = 0.25                    # of it in which a block must have been delivered whole (ARGUS's snippets)
AGAIN_S = 60.0                     # stream time before a position is averaged again (a stretch costs about a second of work)
P_CARRIER = 0.1                    # chance that a stretch holds a carrier the ordinary windows missed
RECOUNT_S = 0.25                   # the list of what is due is made again this often
SLICE = 8                          # positions of one item, at most
BLOCK = SSB_SC * A.SCS             # an SS/PBCH block's width: no other carrier's block lies closer


@dataclass
class Job:
    """One stretch in work."""

    centres: list                                          # positions left
    y: object
    fs: float
    fc: float                                              # where the cut really lies
    t0: float                                              # its first sample, source time
    d: object                                              # the detection whose source it was cut from
    view: tuple                                            # (first, last second) of the source
    looks: int
    value: float = 1.0                                     # `_avg_value` of the stretch
    finds: list = field(default_factory=list)
    spent: float = 0.0
    at: float = math.inf                                   # stream time the stretch was due at (pipeline.due)


def guard_spectrum(sp, src, w0: float, w1: float):
    """The scan's spectrum with its power from frame to frame as file mode takes it (emitters.Spectrum: PSD_FRAMES windowed transforms spread over the stretch): the chunk
    spectra of a scan have no window, and what a strong burst leaks hides the quiet guard beside it. Frames that were not delivered whole (snippets) are left out; where fewer
    than eight are left the scan's own stands."""
    n = min(PSD_N, 1 << int(math.floor(math.log2(max((w1 - w0) * src.rate, 1024)))))
    if not hasattr(src, "read_rows") or (w1 - w0) * src.rate < n:
        return sp
    at = np.linspace(w0 * src.rate, w1 * src.rate - n, PSD_FRAMES).astype(int)
    if hasattr(src, "held_runs"):
        runs = [(a, b) for a, b in src.held_runs(int(w0 * src.rate), int(w1 * src.rate)) if b - a >= n]
        at = np.unique([min(max(int(s), a), b - n) for s in at for a, b in [min(runs, key=lambda r: max(r[0] - s, s + n - r[1], 0))]]) if runs else np.zeros(0, int)
    if len(at) < 8:
        return sp
    from ..core.dsp._util import fft_of
    from ..core.stage_engine import current_engine
    xp = np
    if current_engine() == "device" and src.backend == "cupy":
        import cupy as xp
    c = min(n, 1 << max(0, int(round(math.log2(SWING_HZ / (src.rate / n))))))
    win, steps = xp.asarray(np.hanning(n).astype(np.float32)), []
    for s in at:
        X = fft_of(win).fft(src.read_rows([int(s)], [n], n, xp)[0] * win)
        steps.append((X.real ** 2 + X.imag ** 2).reshape(-1, c).mean(axis=1))
    steps = np.maximum(np.fft.fftshift(to_host(xp.stack(steps)).astype(np.float64), axes=1), 1e-30)
    out = copy.copy(sp)
    out.swing = 10 * np.log10(steps.max(axis=0) / steps.min(axis=0))
    out.frames, out.swing_hz, out.lo = len(at), c * src.rate / n, src.fc - 0.5 * src.rate
    return out


class LiveAverage:
    """The part of LiveClassifier that averages NR blocks (mixed into it; module docstring)."""

    def _init_average(self) -> None:
        self._avg_cost = {"cut": 0.15, "position": 0.04}   # seconds before any was timed
        self.average_s = 0.0                               # seconds spent (part of stage23)
        for k in ("average_cuts", "average_positions", "average_found", "average_boxes"):      # stretches cut, positions searched, carriers found, boxes given to them
            self.stats.setdefault(k, 0)

    # ------------------------------------------------------------------ what is due
    @staticmethod
    def _avg_ranges(b) -> list[tuple]:
        """The bands of this look in which blocks are averaged."""
        lo, hi = b.cover.lo, b.cover.lo + (b.last.rate if b.last is not None else 0.0)
        return [(max(a, lo), min(z, hi)) for e in b.records.get(W, ()) if e.get("id") in NR_AVERAGED for a, z in e["freq_ranges_hz"] if min(z, hi) > max(a, lo)]

    def _avg_view(self, b) -> tuple | None:
        """(detection, start, end) of the second to average, or None: not there yet, or not delivered."""
        d = b.last
        if d is None or d.source.duration < A.MIN_SECONDS:
            return None
        v = self._emit_view(b, min(AVERAGE_S, d.source.duration))
        return v if v is not None and hasattr(v[0].source, "channelizer") else None

    def _avg_centres(self, b) -> list[float]:
        """The raster positions due now: the whole block in covered columns, beside no carrier held, not looked at lately (remembered for RECOUNT_S)."""
        key = (b.version, len(b.averaged), int(self.now / RECOUNT_S))
        if b.avg_centres[0] == key:
            return b.avg_centres[1]
        half = 0.5 * b.last.rate - 0.5 * A.FS
        held = [e.fc for e, _ in b.emitters if e.waveform == W]
        out = {f for lo, hi in _inside(b.cover.runs(), self._avg_ranges(b)) for f in A.band_centres(lo, hi)
               if abs(f - b.last.fc_cap) <= half and not any(abs(f - g) < BLOCK for g in held)}
        fs = sorted(f for f in out if f not in b.averaged or self.now - b.averaged[f][1] >= AGAIN_S * 2 ** (b.averaged[f][0] - 1))
        if fs and hasattr(b.last.source, "covered"):       # snippets: only where the block was delivered
            v = self._avg_view(b)
            fs = [f for f, c in zip(fs, v[0].source.covered([(f - 0.5 * BLOCK, f + 0.5 * BLOCK) for f in fs], v[1], v[2])) if c >= HELD_MIN] if v is not None else []
        b.avg_centres = key, fs
        return fs

    def _avg_due(self, b) -> bool:
        if not self.cfg.nr_average or b is None or b.last is None or not b.scans:
            return False
        if b.avg_job is not None:
            return True
        if not self._avg_ranges(b) or any(s.first and not s.done for s in b.spots.get(W, ())):      # the ordinary windows first
            return False
        return self._avg_view(b) is not None and bool(self._avg_centres(b))

    def _avg_stretch(self, b) -> tuple[float, list]:
        """(value, positions) of the stretch to cut next: the most band nothing explains, then the one boxes cover most."""
        groups: list[list[float]] = []
        for f in self._avg_centres(b):
            if groups and f - groups[-1][0] <= NR_SPAN:
                groups[-1].append(f)
            else:
                groups.append([f])
        on = lambda g: float(np.mean([b.cover.weight(f - 0.5 * BLOCK, f + 0.5 * BLOCK) for f in g]))                    # noqa: E731
        return max(((self._avg_value(b, g), g) for g in groups), key=lambda x: (round(x[0]), on(x[1])))

    @staticmethod
    def _avg_value(b, g: list) -> float:
        """What a find in the stretch is expected to label: one, and one more per MHz of covered band in it that no held carrier explains."""
        c = b.cover
        f = c.lo + (np.flatnonzero(c.on) + 0.5) * c.df
        f = f[(f > g[0] - 0.5 * BLOCK) & (f < g[-1] + 0.5 * BLOCK)]
        for e, _ in b.emitters:
            f = f[(f < e.f_lo) | (f > e.f_hi)]
        return 1.0 + len(f) * c.df / 1e6

    def _avg_items(self) -> list[tuple]:
        """[(class, -score, "average", look)] (module docstring: when)."""
        out, c = [], self._avg_cost
        for look, b in self._ebands.items():
            if self._avg_due(b):
                j = b.avg_job
                value, g = (j.value, j.centres) if j is not None else self._avg_stretch(b)
                cost = (c["cut"] if j is None else 0.0) + c["position"] * len(g)
                out.append((0 if value >= 2.0 else 1.05, -value * P_CARRIER / max(cost, 1e-3), "average", look))
        return out

    def _avg_estimate(self, look: str) -> float:
        b, c = self._ebands[look], self._avg_cost
        return c["cut"] if b.avg_job is None else c["position"] * min(SLICE // 2, len(b.avg_job.centres))

    # ------------------------------------------------------------------ the work
    def _avg_work(self, look: str) -> int:
        """The cut of a stretch, or some of its positions. Returns the positions."""
        b = self._ebands[look]
        with self._at(b.avg_job.at if b.avg_job is not None else self._first_time(max(b.scanned_t, b.first_t), lambda: self._avg_due(b))):
            return self._avg_do(b)

    def _avg_do(self, b) -> int:
        t0 = time.perf_counter()
        n = 0
        if b.avg_job is None:
            b.avg_job = self._avg_cut(b)
        else:
            j = b.avg_job
            n = max(1, min(SLICE, len(j.centres), int(max(self.credit, 0.0) / max(self._avg_cost["position"], 1e-4))))
            fs, j.centres = j.centres[:n], j.centres[n:]
            with blas_threads(1), stage_engine.stage_scope():
                j.finds += [(f, v) for f, v in zip(fs, registry.verifier(W).verify_band(j.y, j.fs, j.fc, fs, j.t0)) if v.verified]
            self.stats["average_positions"] += n
        dt = time.perf_counter() - t0
        k = "position" if n else "cut"
        self._avg_cost[k] = 0.7 * self._avg_cost[k] + 0.3 * dt / max(n, 1)
        if b.avg_job is not None:
            b.avg_job.spent += dt
            if not b.avg_job.centres:
                j, b.avg_job = b.avg_job, None
                self._avg_done(b, j)
        self.average_s += time.perf_counter() - t0
        return n

    def _avg_cut(self, b) -> Job | None:
        d, w0, w1 = self._avg_view(b)
        value, g = self._avg_stretch(b)
        src = d.source
        mid = 0.5 * (g[0] + g[-1])
        with blas_threads(1), stage_engine.stage_scope():
            y, rate, t0 = self._emit_channelizer(src).extract_many([(mid, g[-1] - g[0] + A.FS, 1.0, w0, min(w1, w0 + A.MAX_SECONDS))])[0]
        fc = src.fc + round((mid - src.fc) / src.rate * CHUNK) * src.rate / CHUNK
        looks = 1 + max(b.averaged.get(f, (0,))[0] for f in g)
        for f in g:
            b.averaged[f] = (looks, d.src_t0 + w1)
        self.stats["average_cuts"] += 1
        return Job(list(g), y if stage_engine.current_engine() == "device" else to_host(y), rate, fc, float(t0 or 0.0) - w0, d, (w0, w1), looks, value, at=self.now)

    def _avg_done(self, b, j: Job) -> None:
        """A stretch is searched: its finds, the best first, each a carrier of its own."""
        from .live_emitters import Spot
        from .scheduler import WindowSource
        view = WindowSource(j.d.source, *j.view)
        view.src_t0 = j.d.src_t0
        tried = max(len(b.averaged), len(set(self._avg_centres(b)) | set(b.averaged))) * j.looks
        es = [e for f, v in j.finds if (e := _judge(W, v, None, tried, b.record_at(W, f), f, HOW_AVERAGED)) is not None]
        for em in sorted(es, key=lambda e: e.log10_pfa):
            if any(e.waveform == W and abs(e.fc - em.fc) < BLOCK for e, _ in b.emitters):
                continue
            if j.finds:                                    # (once a stretch) a TDD carrier's edge is where the power changes least from frame to frame: a scan's few frames miss it
                j.finds = []
                b.guard_sp = guard_spectrum(b.sp, j.d.source, *j.view)
            s = Spot(W, em.fc, em.entry, em.f_lo, em.f_hi, 0.0, first=False, done=True)
            self._emit_found(b, s, em, view, j.spent)
            self.stats["average_found"] += 1
            e = self.ledger.entries.get(s.eid)
            if e is not None:
                if e.state == "pending":
                    self._settle(e, "verified by its averaged block; there is no decode")
                self._avg_reassign(b, e)
        self._emit_resolve(b)

    # ------------------------------------------------------------------ what a neighbour had taken
    def _avg_note(self, dets: list) -> None:
        """Remember a frame's boxes where a carrier may be found later."""
        if not self.cfg.keep_labels:
            return
        for look in {d.look for d in dets}:
            b = self._ebands.get(look)
            if b is not None and (rs := self._avg_ranges(b)):
                b.pieces.extend((d.det_id, d.f_lo, d.f_hi, d.bin_hz) for d in dets if d.look == look and any(d.f_lo < hi and d.f_hi > lo for lo, hi in rs))

    def _avg_reassign(self, b, new) -> None:
        """The box shapes and the boxes that the gate would give to the new carrier now, and that another one of the band holds, are given to it."""
        led = self.ledger

        def is_new(lo: float, hi: float, df: float) -> bool:
            """All of the box in the new carrier's band, or (a frame-long box that runs past its edge) most of it."""
            if m := led.carrier_match(lo, hi, df):
                return m[0] is new
            k = self._emit_hits(b, lo, hi)
            return k is not None and k[1] == "piece" and k[0][:1] == [new.eid]
        for e in led.entries.values():
            if e is new or not e.carrier or e.waveform_id != W:
                continue
            for fp in [fp for fp in e.footprints if is_new(fp.f_lo, fp.f_hi, fp.bin_hz)]:
                e.footprints.remove(fp)
                e.__dict__["_fpv"] = e.__dict__.get("_fpv", 0) + 1
                new.add_footprint(fp.f_lo, fp.f_hi, fp.bin_hz, tol=led.tol)
                e.detections, new.detections = max(0, e.detections - fp.n), new.detections + fp.n
        for o in list(led.entries.values()):               # stage 1's guess at a piece of it is the carrier now that it is known (what named nothing _absorb_fragments took in)
            if o is not new and o.kind == "detection" and not o.waveform_id and o.stage_level == Level.CANDIDATE and o.stage_entry == new.library_entry \
                    and all(is_new(fp.f_lo, fp.f_hi, fp.bin_hz) for fp in o.footprints):
                self._fold(o, new, "merged_into_carrier")
        known: dict = {}
        for i, lo, hi, df in b.pieces:
            lab = self.labels.get(i)
            if lab is None or lab.status == "own_decode" or lab.explained_by[:1] == [new.eid]:
                continue
            k = (lo, hi)
            if k not in known:
                known[k] = is_new(lo, hi, df)
            if known[k]:
                lab.label, lab.status, lab.entry_level = "~" + new.label, "explained", new.level.name.lower()
                lab.confidence, lab.explained_by, lab.library_entry, lab.coresident = min(new.confidence, CANDIDATE_CONF_CAP), [new.eid], new.library_entry, []
                self._guess_moved.append(i)
                self.stats["average_boxes"] += 1


__all__ = ["AVERAGE_S", "LiveAverage"]
