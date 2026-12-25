"""A wide recording put together from snippets: the source the live loop reads when there is no recording.

The loop (pipeline.scheduler) searches channels, scans spectra and measures boxes on a `CaptureIQ`: any band, any window. ARGUS hands over
cutouts. `SnippetStream` is a CaptureIQ whose chunk spectra are computed from the snippets held: each is put back at its place in
time and frequency, on the wide band's own grid, so frames of one emitter join in phase and one search may read many snippets.

**What was not delivered is noise, never zeros.** A channel search, or a decoder, that runs over a gap filled with zeros finds perfect
frames in them (an all-zero word passes most CRCs), which is why the loop never joined snippets before. The gaps get Gaussian noise at the
floor the snippets show: exactly the "nothing there" that every verifier's false-alarm bound is computed for. **It depends on what was delivered and on nothing else**
(phase 19M): the samples come from one table, by the chunk's place in time and the bin's place in the band, and the floor is fixed for each frame when its snippets arrive, from
that frame and the FLOOR_FRAMES - 1 before it. It used to be learnt from each chunk made, in the order in which searches asked for them, so one more waveform looked for
moved the noise under every other search, and results close to their limits with it.

**What folded is left out.** The snipper's low-pass is far wider than a narrow box (integrations.argus.snipper), so a snippet also holds
what lies beside its box, folded in. Where another detection of the same frame lies on an image that the low-pass let through at more than
`fold_db` (-25 dB) of the snippet's own power, those frequencies of the snippet are not used while it is on: a neighbour's control channel would
be decoded, correctly, at the wrong frequency. An isolated box keeps its samples; what folds in there is noise, and costs SNR.

Memory: the stream refers to the caller's buffers, without a copy, until they are `hold_s` old or `hold_bytes` are held; then it waits for the
device work that reads them, drops them (and their `owner`), and calls `on_release(ref)`.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from functools import lru_cache

import numpy as np

from ...core.backend import default_xp, on_gpu, to_host
from ...core.capture import CaptureIQ
from ...core.channelizer import CHUNK, GUARD, HOP, Channelizer, fft_row
from .snipper import Fir, SnipperConfig, mixer_offset, mixer_phase

PTS = 65                                     # points across a snippet's pass band at which its use is decided
HOLE_MAX = 0.2                               # a box that would lose more of its band than this to a neighbour's image is left out while that is on
SEG = COLS = 1 << 10                         # a tile of the noise that fills the gaps: SEG samples by 1 / COLS of the band (a detector row is no shorter,
                                             # a detector column no narrower: no box is smaller than a tile)
FOREVER_S = 1.0e7
FLOOR_FRAMES = 32                            # frames whose snippets say how high the floor is (0.7 to 1 s): which channels a frame shows changes, the floor does not
FLOOR_SNIPS = 16                             # snippets of a frame that are asked, the longest first (short ones show it badly)
LEAST = 1.77                                 # the least of 16 normal values lies this many standard deviations below their mean
FLOOR_N = 1 << 14                            # samples read of each (of one at the full rate: four times as many)


class Snip:
    """One snippet as the stream holds it. Times in full-rate samples from the stream's start, frequencies in cycles per sample."""

    __slots__ = ("s0", "n", "D", "nu", "half", "lo", "hi", "t1", "iq", "eq", "fold", "ref", "nbytes", "parts", "whole", "power")

    def __init__(self, s0, iq, D, nu, half, lo, hi, eq, fold, ref):
        self.s0, self.iq, self.D, self.nu, self.half, self.lo, self.hi = int(s0), iq, int(D), float(nu), float(half), float(lo), float(hi)
        self.n = len(iq)
        self.t1 = self.s0 + self.n * self.D
        self.eq, self.fold, self.ref = eq, fold, ref
        self.nbytes = int(iq.nbytes)
        self.power = None                                          # mean power per sample, once somebody asked (SnippetStream._powers)
        self.whole = False                                         # certainly the whole band as it was received (add)
        self.parts = [(0, self.n, np.ones(PTS, bool))]             # [(first sample, last + 1, which frequencies are used)]

    def pts(self) -> np.ndarray:
        return self.nu + np.linspace(-self.half, self.half, PTS)

    def without(self, t0: int, t1: int, bad: np.ndarray) -> None:
        """Between these full-rate samples the frequencies `bad` are not used."""
        a, b = (min(self.n, max(0, -(-(t - self.s0) // self.D))) for t in (t0, t1))
        if b <= a or not bad.any():
            return
        out = []
        for x, y, use in self.parts:
            u, v = max(x, a), min(y, b)
            if v <= u or not (use & bad).any():
                out.append((x, y, use))
                continue
            out += [q for q in ((x, u, use), (u, v, use & ~bad), (v, y, use)) if q[1] > q[0]]
        self.parts = out

    def used(self) -> float:
        return sum((b - a) * float(u.mean()) for a, b, u in self.parts) / max(self.n, 1)


class _Shape:
    """What the low-pass of one box width does to its snippet (box widths repeat: they are whole detector columns)."""

    def __init__(self, keep_hz: float, rate: float, taps: int, D: int):
        fir = Fir(keep_hz, rate, taps)
        self.half = min(0.5 * keep_hz / rate, 0.49 / D)                    # the pass band used, one-sided
        f = np.linspace(-self.half, self.half, PTS)
        self.eq = 1.0 / np.maximum(fir.gain(f), 0.25)
        reach = fir.c + 2.2 / fir.taps                                     # beyond this the low-pass is at its stop band (-50 dB and less)
        K = min(int(math.ceil((reach + self.half) * D)), D // 2 + 1) if D > 1 else 0
        ks = np.concatenate([np.arange(-K, 0), np.arange(1, K + 1)]) / D
        src = f[:, None] + ks[None, :]
        g2 = (fir.gain(src) * self.eq[:, None]) ** 2
        on = g2 > 1e-5
        self.images = np.nonzero(on)[0], src[on], g2[on]                   # (point of the pass band, where its image lies, how strongly it comes in)
        mid = (np.arange(16) + 0.5) / 8.0 * self.half - self.half
        self.noise = (fir.gain(mid[:, None] + np.arange(-K, K + 1)[None, :] / D) ** 2).sum(axis=1) / D       # noise power per sample in each
                                                                           # sixteenth of the pass band, over the stream's, images included


_shape = lru_cache(maxsize=4096)(_Shape)


class SnippetStream(CaptureIQ):
    """The snippets of one tuned band as an IQ source. Time 0 is the first sample of the first frame added (`origin`, full-rate index)."""

    def __init__(self, rate: float, fc: float, backend: str | None = None, hold_s: float = 5.0, hold_bytes: int = 2 << 30,
                 snipper: SnipperConfig | None = None, fold_db: float = -25.0, cache_bytes: int = 1 << 30, on_release=None, origin: int = 0):
        self.backend = backend or default_xp().__name__            # (no CaptureIQ.__init__: there is no file)
        self.rate, self.fc = float(rate), float(fc)
        self.path, self.dtype, self.start = None, "cf32_le", 0
        self.n = self.n_total = self.max_samples = int(FOREVER_S * self.rate)
        self.n_chunks, self.hop = max(1, self.n // HOP), HOP
        self._ffts, self._whole, self._cache_bytes = {}, None, cache_bytes
        self.cfg = snipper or SnipperConfig()
        self.hold_s, self.hold_bytes, self.fold_db = float(hold_s), int(hold_bytes), float(fold_db)
        self.on_release, self.origin = on_release, int(origin)
        self.snips: deque[Snip] = deque()
        self.added: list = []
        self.held_bytes = 0
        self.newest = 0                                            # end of the newest snippet, full-rate samples
        self.stats = {"snippets": 0, "geometry_only": 0, "folded_share": 0.0, "released": 0}
        self._floor_at: list[int] = []                             # first sample of every frame with samples, in the order they came ...
        self._floor_is: list[float] = []                           # ... and the floor from there on (floor)
        self._shown: deque = deque(maxlen=FLOOR_FRAMES)            # what the snippets of the last frames showed
        self._runs: tuple | None = None
        self._held_index: tuple | None = None                      # (integrations.argus.mirror)
        self._ch = _SnippetChannelizer(self)
        self._channelizers = {self._ch.xp.__name__: self._ch}

    # ------------------------------------------------------------------ CaptureIQ's own, where there is a file
    def channelizer(self, xp=None):
        """The one channelizer (the chunk spectra are made on the stream's backend whatever is asked for)."""
        return self._ch

    def whole(self) -> "SnippetStream":
        return self

    def window(self, start: int, count: int):
        raise NotImplementedError("a snippet stream has no windows of its own: it is read by time")

    def read(self, start: int, count: int):
        raise NotImplementedError("a snippet stream has no full-rate samples: use extract()")

    # samples of the whole band exist only where a snippet of the whole band was delivered (time-only mode): nothing else is ever read
    def held_runs(self, start: int, stop: int) -> list[tuple[int, int]]:
        """The runs [first, last + 1) of [start, stop) that whole-band snippets cover without a gap."""
        key = (self.stats["snippets"], self.stats["released"])
        if self._runs is None or self._runs[0] != key:
            runs: list = []
            for a, b in sorted((s.s0, s.t1) for s in self.snips if s.whole):
                if runs and a <= runs[-1][1]:
                    runs[-1][1] = max(runs[-1][1], b)
                else:
                    runs.append([a, b])
            self._runs = (key, [r[0] for r in runs], runs)
        _, firsts, runs = self._runs
        out = []
        for a, b in runs[max(0, bisect.bisect_right(firsts, start) - 1):]:
            if a >= stop:
                break
            if min(b, stop) > max(a, start):
                out.append((max(a, start), min(b, stop)))
        return out

    def holds(self, start: int, n: int) -> bool:
        return start >= 0 and self.held_runs(start, start + n) == [(start, start + n)]

    def read_rows(self, starts, counts, width: int, xp=np):
        """CaptureIQ.read_rows, of samples that were delivered; a piece that was not is an error, never zeros and never the noise the chunk spectra are
        filled with."""
        out = xp.zeros((len(starts), width), dtype=xp.complex64)
        wide = [s for s in self.snips if s.whole]
        for r, (a, n) in enumerate(zip(starts, counts)):
            a, n = int(a), int(n)
            if not self.holds(a, n):
                raise ValueError(f"samples {a} to {a + n} were not delivered")
            for s in wide:
                x, y = max(a, s.s0), min(a + n, s.t1)
                if y > x:
                    out[r, x - a: y - a] = xp.asarray(s.iq[x - s.s0: y - s.s0])
        return out

    def mirrored(self, places: list, until: list | None = None, missing: set | None = None) -> list:
        """pipeline.images.compare on what was delivered: samples of the whole band where they are held, else (frequency mode) the snippets at the two places
        (integrations.argus.mirror)."""
        from ...pipeline.images import compare_band
        from .mirror import compare
        if self.whole_only():
            return compare_band(self, places)
        wide = [self.holds(int(math.ceil(p[0] * self.rate)), max(1, int((p[1] - p[0]) * self.rate))) for p in places]
        out: list = [None] * len(places)
        a, b = [i for i, w in enumerate(wide) if w], [i for i, w in enumerate(wide) if not w]
        gone: set = set()
        for ids, got in ((a, compare_band(self, [places[i] for i in a]) if a else []),
                         (b, compare(self, [places[i] for i in b], None if until is None else [until[i] for i in b], gone) if b else [])):
            for i, m in zip(ids, got):
                out[i] = m
        if missing is not None:
            missing.update(b[i] for i in gone)
        return out

    def covered(self, bands: list[tuple[float, float]], start: float, stop: float) -> np.ndarray:
        """For each band (absolute Hz) the share of [start, stop) seconds in which one delivered snippet holds all of it."""
        a, b = start * self.rate, stop * self.rate
        near = [s for s in self.snips if s.s0 < b and s.t1 > a]
        out = np.zeros(len(bands))
        if not near or b <= a:
            return out
        t0, t1 = np.array([max(s.s0, a) for s in near]), np.array([min(s.t1, b) for s in near])
        lo, hi = np.array([s.nu - s.half for s in near]), np.array([s.nu + s.half for s in near])
        o = np.argsort(t0)
        for i, (x, y) in enumerate(bands):
            at = -math.inf
            for k in o[(lo[o] <= (x - self.fc) / self.rate + 1e-9) & (hi[o] >= (y - self.fc) / self.rate - 1e-9)]:
                out[i] += max(0.0, t1[k] - max(t0[k], at))
                at = max(at, t1[k])
        return out / (b - a)

    def whole_only(self) -> bool:
        """Has every snippet held come with the whole band (time-only mode)?"""
        return all(s.whole for s in self.snips)

    def free(self) -> None:
        self._ch.free()

    @property
    def held_s(self) -> float:
        """Seconds of stream whose samples are held now."""
        return (self.newest - self.snips[0].s0) / self.rate if self.snips else 0.0

    # ------------------------------------------------------------------ in
    def add(self, frame: list) -> list[float]:
        """One detector frame of snippets [(orig start, samples or None, own rate, own centre Hz, [(f_lo, f_hi)], ref)]. Returns the share of each
        snippet's band that is used (1: all of it; 0: everything in it may be a neighbour's)."""
        new = []
        out = [0.0] * len(frame)
        for i, (s0, iq, r, fc, boxes, ref) in enumerate(frame):
            if iq is None or not len(iq):
                self.stats["geometry_only"] += 1
                continue
            D = max(1, int(round(self.rate / r)))
            lo, hi = ((min(b[0] for b in boxes) - self.fc) / self.rate, (max(b[1] for b in boxes) - self.fc) / self.rate) if boxes else (-0.5, 0.5)
            if D == 1 and abs(fc - self.fc) < 1e-6 * self.rate:    # time-only: the band as it came
                s = Snip(s0 - self.origin, iq, 1, 0.0, 0.5, -0.5, 0.5, np.ones(PTS), None, ref)
                # one box in the middle of the band may be a frequency-mode snippet too wide to be decimated: it was low-passed
                s.whole = len(boxes) != 1 or abs(0.5 * (boxes[0][0] + boxes[0][1]) - fc) > 1.0
            else:
                nu = mixer_offset(fc - self.fc, self.rate) if self.cfg.mixer_float32 else (fc - self.fc) / self.rate
                bw = round((hi - lo) * self.rate, 3)
                sh = _shape(self.cfg.keep_hz(bw, self.rate, D), self.rate, self.cfg.taps(bw, self.rate), D)
                s = Snip(s0 - self.origin, iq, D, nu, sh.half, lo, hi, sh.eq, sh, ref)
            new.append((i, s))
        self._decide([s for _, s in new])
        self.added = [None] * len(frame)                           # this frame's snippets, one for each that came with samples
        for i, s in new:
            self.added[i] = s
        dirty = set()
        for i, s in new:
            out[i] = s.used()
            self.snips.append(s)
            self.held_bytes += s.nbytes
            self.newest = max(self.newest, s.t1)
            dirty.update(range(max(0, (s.s0 + GUARD - CHUNK) // HOP), (s.t1 + GUARD) // HOP + 1))
        self._ch.drop(dirty)
        if new:
            self._frame_floor([s for _, s in new])
        k = self.stats["snippets"]
        self.stats["snippets"] = k + len(new)
        if new:
            self.stats["folded_share"] = (k * self.stats["folded_share"] + sum(1.0 - out[i] for i, _ in new)) / (k + len(new))
        self._prune()
        return out

    def _decide(self, new: list) -> None:
        """Which frequencies of each snippet of a frame are used, and when: not those a neighbour folds into while it is on, and every piece of
        the band once where boxes overlap (the wider one keeps it)."""
        if len(new) < 2:
            return
        lo, hi = np.array([s.lo for s in new]), np.array([s.hi for s in new])
        t0, t1 = np.array([s.s0 for s in new]), np.array([s.t1 for s in new])
        thr = 10.0 ** (self.fold_db / 10.0)
        power = None
        for i, s in enumerate(new):
            if s.fold is None or s.D == 1:                         # nothing folds without a decimation
                continue
            other = (t0 < s.t1) & (t1 > s.s0) & ((lo < s.lo - 1e-12) | (hi > s.hi + 1e-12))
            other[i] = False
            if not other.any():
                continue
            row, src, g2 = s.fold.images
            if not len(row):
                continue
            if power is None:
                power = self._powers(new)
            at = (s.nu + src + 0.5) % 1.0 - 0.5
            js = np.flatnonzero(other)
            hits = (at[:, None] >= lo[js]) & (at[:, None] <= hi[js]) & (g2[:, None] * power[js] > thr * power[i])
            for b in np.flatnonzero(hits.any(axis=0)):
                bad = np.zeros(PTS, bool)
                bad[row[hits[:, b]]] = True
                if bad.mean() > HOLE_MAX:                          # a signal with a large hole in it is not that signal any more: a packet can
                    bad[:] = True                                  # pass for another one's
                s.without(int(t0[js[b]]), int(t1[js[b]]), bad)
        order = sorted(range(len(new)), key=lambda i: -new[i].half)
        for a, i in enumerate(order):
            s = new[i]
            for j in order[:a]:
                w = new[j]
                if min(s.t1, w.t1) <= max(s.s0, w.s0) or (w.fold is not None and abs((s.nu - w.nu + 0.5) % 1.0 - 0.5) >= s.half + w.half):
                    continue
                x = ((s.pts() - w.nu + 0.5) % 1.0 - 0.5) / max(w.half, 1e-12)
                inside = np.abs(x) <= 1.0 if w.fold is not None else np.ones(PTS, bool)
                at = np.clip(np.round((x + 1.0) * 0.5 * (PTS - 1)), 0, PTS - 1).astype(int)
                for u, v, use in w.parts:
                    s.without(w.s0 + u * w.D, w.s0 + v * w.D, inside & (use[at] if w.fold is not None else True))

    # ------------------------------------------------------------------ the floor
    def _frame_floor(self, new: list) -> None:
        """Fix the floor from this frame's first sample on. Nothing that is read later changes it, and it changes nothing before: chunks made ahead of the frame that
        reach past its start are made again."""
        d = self._densities(new)
        if d:
            self._shown.append(d)
        if self._shown:
            f = float(np.percentile(np.concatenate(self._shown), 20))
        elif self._floor_is:
            f = self._floor_is[-1]
        else:                                                      # snippets too short to show a floor: the quietest one's own power, which is no lower than it
            f = min((float(p) / (float(np.mean(s.fold.noise)) if s.fold is not None else 1.0) for s, p in zip(new, self._powers(new)) if p > 1e-30), default=1.0)
        at = min(s.s0 for s in new)
        i = bisect.bisect_right(self._floor_at, at)                # (a frame that comes late takes its place in time)
        self._floor_at.insert(i, at)
        self._floor_is.insert(i, f)
        self._ch.drop([k for k in self._ch._ffts if k * HOP - GUARD + CHUNK > at])
        if len(self._floor_at) > 1 << 14 and self.snips:           # frames nobody can ask for any more
            j = max(0, bisect.bisect_right(self._floor_at, self.snips[0].s0 - CHUNK) - 1)
            del self._floor_at[:j], self._floor_is[:j]

    def floor(self, stop: int) -> float:
        """Noise power per full-rate sample under what ends at full-rate sample `stop`: that of the last frame that began before."""
        if not self._floor_is:
            return 1.0
        return self._floor_is[max(0, bisect.bisect_left(self._floor_at, stop) - 1)]

    def _densities(self, new: list) -> list[float]:
        """The noise power per full-rate sample that the longest snippets of a frame show, from the first samples of each: the quietest sixteenth of the pass band, over what
        the low-pass and the decimation make of white noise there (_Shape.noise); at the full rate the 20th percentile of 256 cells of its band. The least of sixteen means of K
        bins lies below the mean: LEAST standard deviations of such a mean, which is given back. Below K = 32 that is no measurement."""
        xp = self._ch.xp
        pick = sorted((s for s in new if s.n >= 256), key=lambda s: (-s.n, s.s0, s.nu))[:FLOOR_SNIPS]
        out: list[float] = []
        by: dict = {}
        for s in pick:
            by.setdefault(1 << int(math.log2(min(s.n, FLOOR_N * (4 if s.D == 1 else 1)))), []).append(s)
        for m, ss in by.items():
            A = xp.stack([xp.asarray(s.iq[:m]) for s in ss])
            w = np.hanning(m).astype(np.float32)
            X = fft_row(A * xp.asarray(w)[None, :], xp)
            P = X.real ** 2 + X.imag ** 2
            cells = 256
            C = to_host(xp.fft.fftshift(P, axes=1).reshape(len(ss), cells, -1).mean(axis=2)).astype(np.float64) / float((w.astype(np.float64) ** 2).sum())
            f = (np.arange(cells) + 0.5) / cells - 0.5
            for s, c in zip(ss, C):
                if s.D == 1:
                    v = float(np.percentile(c[np.abs(f) <= 0.8 * s.half], 20))
                else:
                    q = np.floor((f / (s.half * s.D) + 1.0) * 8.0).astype(int)
                    K = m * 2.0 * s.half * s.D / 16.0                  # (a Hann window leaves 1 / 1.5 of the bins independent)
                    if K < 32.0:
                        continue
                    v = min(float(c[q == i].mean()) / float(s.fold.noise[i]) for i in range(16) if (q == i).any()) / (1.0 - LEAST * math.sqrt(1.5 / K))
                if v > 0.0:
                    out.append(v)
        return out

    def _powers(self, new: list) -> np.ndarray:
        """Mean power of each snippet (of some 4,000 of its samples: one short reduction each, one transfer for all)."""
        cut = [s.iq[:: max(1, s.n // 4096)][:4096] for s in new]
        if any(on_gpu(c) for c in cut):
            xp, n = self._ch.xp, np.array([len(c) for c in cut])
            A = xp.zeros((len(cut), int(n.max())), xp.complex64)
            for r, c in enumerate(cut):
                A[r, : len(c)] = xp.asarray(c)
            p = to_host((A.real ** 2 + A.imag ** 2).sum(axis=1)) / n
        else:
            p = np.array([np.vdot(c, c).real / len(c) for c in cut])
        p = np.maximum(p, 1e-30).astype(np.float64)
        for s, x in zip(new, p):
            s.power = float(x)
        return p

    def energies(self, snips: list) -> np.ndarray:
        """Energy of each snippet in full-rate samples x power (by _powers)."""
        todo = [s for s in snips if s.power is None]
        if todo:
            self._powers(todo)
        return np.array([s.power * s.n * s.D for s in snips])

    # ------------------------------------------------------------------ out
    def _prune(self) -> None:
        gone = []
        while self.snips and (self.snips[0].t1 < self.newest - self.hold_s * self.rate or self.held_bytes > self.hold_bytes):
            s = self.snips.popleft()
            self.held_bytes -= s.nbytes
            gone.append(s)
        self._let_go(gone)

    def _let_go(self, gone: list) -> None:
        if any(on_gpu(s.iq) for s in gone):                        # nothing on the device may still read a buffer that goes back
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()
        for s in gone:
            s.iq = None
            self.stats["released"] += 1
            if self.on_release is not None and s.ref is not None:
                self.on_release(s.ref)

    def release_all(self) -> None:
        """Drop every buffer (the stream ends, or the band changed)."""
        gone, self.snips, self.held_bytes = list(self.snips), deque(), 0
        self._let_go(gone)


class _SnippetChannelizer(Channelizer):
    """The channelizer of a SnippetStream: only where a chunk's spectrum comes from differs."""

    def __init__(self, st: SnippetStream):
        if st.backend == "cupy":
            import cupy as xp
        else:
            xp = np
        super().__init__(np.zeros(0, np.complex64), st.rate, st.fc, 1, xp=xp, cache_bytes=st._cache_bytes, dtype="snippets")
        self.st = st
        self.n = self.n_total = st.n
        self.n_chunks = st.n_chunks
        self.stats.update(built=0, rows=0, noise_only=0)
        self._bank = None

    def drop(self, ks) -> None:
        for k in ks:
            self._ffts.pop(k, None)

    chunk_run = 1

    def make_spectra(self, k: int, n: int) -> list:
        """core.channelizer's seam: chunk k is built from the snippets held."""
        return [self._build(j) for j in range(k, k + n)]

    # ------------------------------------------------------------------ one chunk
    def _build(self, k: int):
        xp = self.xp
        c = k * HOP - GUARD
        here = []                                                  # (snippet, first sample, last + 1, frequencies used), in this chunk
        for s in self.st.snips:
            if s.t1 <= c or s.s0 >= c + CHUNK:
                continue
            for a, b, use in s.parts:
                m0, m1 = max(a, -(-(c - s.s0) // s.D)), min(b, -(-(c + CHUNK - s.s0) // s.D))
                if m1 > m0 and use.any():
                    here.append((s, m0, m1, use))
        self.stats["built"] += 1
        self.stats["noise_only"] += not here
        wide = [h for h in here if h[0].D == 1]
        by: dict = {}
        for s, m0, m1, use in here:
            if s.D == 1:
                continue
            b0 = int(math.ceil((s.nu - s.half) * CHUNK))
            nb = int(math.floor((s.nu + s.half) * CHUNK)) - b0 + 1
            L = 1 << int(math.ceil(math.log2(max(m1 - m0 + nb, 16))))
            if self.xp is not np and L < CHUNK:                    # on the device launches cost more than samples: few lengths
                L = max(1 << 12, 1 << (int(math.log2(L)) + 1) // 2 * 2)
            by.setdefault(L, []).append((s, m0, m1, b0, nb, use))
        parts = []
        for L, js in by.items():
            for i in range(0, len(js), max(1, (1 << 25) // L)):
                parts.append(self._czt(js[i: i + max(1, (1 << 25) // L)], L, c))
        self.stats["rows"] += len(here) - len(wide)
        x = xp.zeros(CHUNK, dtype=xp.complex64)
        boxed = []
        for s, m0, m1, use in wide:
            y = x if s.fold is None else xp.zeros(CHUNK, dtype=xp.complex64)
            self._wide(y, s, m0, m1, c)
            if s.fold is not None:
                boxed.append((s, use, y))
        self._fill(x, here, c, k)
        X = fft_row(x, xp)
        for s, use, y in boxed:                                         # not decimated, but low-passed to its box like any other
            side = (xp.fft.fftfreq(CHUNK) - s.nu + 0.5) % 1.0 - 0.5
            tab = xp.asarray(np.where(use, s.eq, 0.0).astype(np.float32))
            at = xp.clip(xp.rint((side / s.half + 1.0) * 0.5 * (PTS - 1)), 0, PTS - 1).astype(xp.int32)
            X += fft_row(y, xp) * (tab[at] * (xp.abs(side) <= s.half)).astype(xp.float32)
        for idx, val in parts:
            if xp is np:
                np.add.at(X, idx, val)
            else:                                                  # (CuPy adds at indices for real types only)
                v = X.view(xp.float32)
                xp.add.at(v, 2 * idx, val.real)
                xp.add.at(v, 2 * idx + 1, val.imag)
        return X

    def _wide(self, x, s: Snip, a: int, b: int, c: int) -> None:
        """Samples [a, b) of a snippet at the full rate go back one by one (its mixer undone, rounding included: in a box 316 MHz wide an LTE uplink at 780 MHz had images at
        675 and 841 MHz that passed for uplinks, phase 19L)."""
        xp = self.xp
        y = xp.asarray(s.iq[a:b])
        if s.nu:
            ph = mixer_phase(s.nu, a, b, xp) if self.st.cfg.mixer_float32 else 2.0 * np.pi * ((s.nu * xp.arange(a, b)) % 1.0)
            y = y * xp.exp(1j * ph).astype(xp.complex64)
        x[s.s0 + a - c: s.s0 + b - c] += y

    def spectra(self, js: list, L: int, spans: list):
        """The spectra of pieces of snippets [(snippet, first sample, last + 1, first bin, bins, frequencies used)], all with as many bins, on the band's bins
        (CHUNK of them), each under a Hann window over its span (first full-rate sample, length), which is also where its phase counts from. (rows, bins)"""
        return self._czt(js, L, [a for a, _ in spans], spans)

    def _czt(self, js: list, L: int, c, spans: list | None = None):
        """The spectrum of snippets on the chunk's own bins (chirp z-transform, one batch of transforms of length L):
        (bin indices, values). `spans`: see spectra; `c` is then one start a row, and the values come back by row."""
        xp, N = self.xp, CHUNK
        R = len(js) if xp is np else 1 << (len(js) - 1).bit_length()             # (cuFFT plans are kept per shape: few shapes)
        nm, nb = max(j[2] - j[1] for j in js), max(j[4] for j in js)
        L = max(L, 1 << (nm + nb - 2).bit_length())             # (the longest cut and the most bins of the batch may be two cuts')
        host = not any(on_gpu(j[0].iq) for j in js)
        A = np.zeros((R, L), np.complex64) if host else xp.zeros((R, L), xp.complex64)
        for r, (s, m0, m1, _, _, _) in enumerate(js):
            A[r, : m1 - m0] = s.iq[m0:m1]
        A = xp.asarray(A)
        pad = lambda v, t: xp.asarray(np.array(list(v) + [0] * (R - len(js)), dtype=t)[:, None])                      # noqa: E731
        D = pad([j[0].D for j in js], np.int64)
        step = pad([(j[0].nu - j[3] / N) * j[0].D for j in js], np.float64)      # cycles per snippet sample, first bin at 0
        lead = pad([(j[0].nu * j[1] * j[0].D) % 1.0 for j in js], np.float64)
        p0 = pad([j[0].s0 + j[1] * j[0].D - (c if spans is None else c[r]) for r, j in enumerate(js)], np.int64)
        B, cnt = pad([j[3] for j in js], np.int64), pad([j[4] for j in js], np.int64)
        tab = np.zeros((R, PTS), np.float32)
        tab[: len(js)] = [np.where(j[5], j[0].eq, 0.0) for j in js]
        i, l = xp.arange(nb, dtype=xp.int64)[None, :], xp.arange(L, dtype=xp.int64)[None, :]
        if spans is not None:
            A *= (0.5 - 0.5 * xp.cos((p0 + l * D) * pad([2 * np.pi / max(n - 1, 1) for _, n in spans], np.float64))).astype(xp.float32)
        if xp is np:
            from scipy.fft import fft, ifft
            cis = lambda cyc: np.exp(2j * np.pi * cyc).astype(np.complex64)      # noqa: E731
            a = A * cis((step * l) % 1.0 - ((l * l * D) % (2 * N)) / (2.0 * N))
            lag = np.where(l < nb, l, L - l)                                     # the chirp for lags -(nm-1) .. nb-1, wrapped
            b = np.where((l < nb) | (l > L - nm), cis(((lag * lag * D) % (2 * N)) / (2.0 * N)), 0).astype(np.complex64)
            y = ifft(fft(a, axis=-1) * fft(b, axis=-1), axis=-1)[:, :nb]
            y = y * cis(lead - (((B + i) * p0) % N) / float(N) - ((i * i * D) % (2 * N)) / (2.0 * N))
            at = np.minimum((i * (PTS - 1) + cnt // 2) // np.maximum(cnt - 1, 1), PTS - 1)
            w = np.take_along_axis(tab, at, axis=1) * (i < cnt)
            idx, out = (B + i) % N, y * w * D.astype(np.float32)
        else:
            from cupyx.scipy.fft import fft, ifft
            k_in, k_chirp, k_out = _kernels()
            a = k_in(A, l, step, D)
            b = k_chirp(l, D, nb, L, nm)
            y = ifft(fft(a, axis=-1, overwrite_x=True) * fft(b, axis=-1, overwrite_x=True), axis=-1, overwrite_x=True)[:, :nb]
            out, idx = k_out(y, i, B, p0, D, lead, cnt, xp.arange(R, dtype=xp.int64)[:, None], xp.asarray(tab))
        if spans is not None:
            return out[: len(js)]
        return idx.reshape(-1), out.reshape(-1)

    def _fill(self, x, here: list, c: int, k: int) -> None:
        """Noise at the floor wherever no snippet is used: tiles of SEG samples by 1 / COLS of the band. Its samples are those of one table from a place that chunk k alone
        gives, its power that of the frames up to the chunk's end."""
        xp = self.xp
        nseg = CHUNK // SEG
        gap = np.ones((nseg, COLS), dtype=bool)
        for s, m0, m1, use in here:
            a, b = int(round((s.s0 + m0 * s.D - c) / SEG)), int(round((s.s0 + m1 * s.D - c) / SEG))
            if b <= a:
                continue
            if s.fold is None:
                gap[max(a, 0): max(b, 0)] = False
                continue
            p = s.pts()[use]
            w = 1.0 / COLS
            n0, n1 = int(math.floor((s.nu - s.half) / w)), int(math.ceil((s.nu + s.half) / w))
            q = (np.arange(n0, n1) + 0.5) * w
            q = q[np.abs(q[:, None] - p[None, :]).min(axis=1) <= max(0.5 * w, 1.1 * s.half / (PTS - 1))] if len(p) else q[:0]
            gap[max(a, 0): max(b, 0), np.floor(q * COLS).astype(int) % COLS] = False
        if not gap.any():
            return
        if self._bank is None:
            if xp is np:
                g = np.random.Generator(np.random.SFC64(20261222))
                self._bank = (g.standard_normal(2 * (CHUNK + (1 << 22)), dtype=np.float32) * np.float32(math.sqrt(0.5))).view(np.complex64)
            else:
                self._bank = (xp.random.RandomState(20261222).standard_normal(2 * (CHUNK + (1 << 22)), dtype=xp.float32) * np.float32(math.sqrt(0.5))).view(xp.complex64)
        o = (k * 2654435761 + 12345) % (1 << 22)
        S = self._bank[o: o + CHUNK].reshape(nseg, SEG) * xp.asarray(gap)
        if xp is np:
            from scipy.fft import ifft
        else:
            from cupyx.scipy.fft import ifft
        x += (ifft(S, axis=1).reshape(-1) * np.float32(math.sqrt(self.st.floor(c + CHUNK) * SEG))).astype(xp.complex64)


@lru_cache(maxsize=1)
def _kernels() -> tuple:
    """The three element-wise steps of _SnippetChannelizer._czt as one CUDA kernel each (the NumPy lines beside their call are the reference)."""
    import cupy as cp
    pre = "const double cyc = {}; float sn, cs; sincospif((float)(2.0 * (cyc - rint(cyc))), &sn, &cs);"      # the phase in double, its sine not
    mod = f"{2 * CHUNK}LL"
    k_in = cp.ElementwiseKernel("complex64 x, int64 m, float64 step, int64 D", "complex64 y",
                                pre.format(f"fmod(step * (double)m, 1.0) - (double)((m * m * D) % {mod}) / {2 * CHUNK}.0")
                                + "y = x * complex<float>(cs, sn);", "nacw_snip_in")
    k_chirp = cp.ElementwiseKernel("int64 l, int64 D, int64 nb, int64 L, int64 nm", "complex64 y",
                                   "const long long g = l < nb ? l : L - l; "
                                   + pre.format(f"(double)((g * g * D) % {mod}) / {2 * CHUNK}.0")
                                   + "y = (l < nb || l > L - nm) ? complex<float>(cs, sn) : complex<float>(0.0f, 0.0f);", "nacw_snip_chirp")
    k_out = cp.ElementwiseKernel(
        "complex64 x, int64 b, int64 B, int64 p0, int64 D, float64 lead, int64 cnt, int64 r, raw float32 tab", "complex64 y, int64 k",
        pre.format(f"lead - (double)(((B + b) * p0) % {CHUNK}LL) / {CHUNK}.0 - (double)((b * b * D) % {mod}) / {2 * CHUNK}.0")
        + f"""long long at = (b * {PTS - 1} + cnt / 2) / (cnt > 1 ? cnt - 1 : 1);
              if (at > {PTS - 1}) at = {PTS - 1};
              const float w = b < cnt ? tab[r * {PTS} + at] * (float)D : 0.0f;
              y = x * complex<float>(cs * w, sn * w);
              k = ((B + b) % {CHUNK}LL + {CHUNK}LL) % {CHUNK}LL;""", "nacw_snip_out")
    return k_in, k_chirp, k_out


__all__ = ["SnippetStream", "SnipperConfig"]
