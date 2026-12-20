"""Signal descriptor words of every track of a capture at once, on NumPy or on the GPU (CuPy).

`measure_tracks(tracks, cap)` returns, for every track, the dict `measure.measure_track(track, cap)` returns: same
keys, same rounding, same meaning, so the matcher (`descriptor_score`, `decide`) is untouched. The legacy function
stays the reference (`NACW_MEASURE=legacy`, `--measure legacy`).

How the work is organised:

* every track asks for two bands, wide (2.5 x the box) and tight (1.15 x the box); one `Channelizer.extract_many`
  pass per batch over the capture's cached chunk spectra cuts them all;
* tracks are grouped by the decimation of both bands: inside a capture the extraction window is the whole
  recording, so equal decimation means equal output rate AND equal length, and a group is a dense `(B, N)` batch
  with no padding (the legacy length-dependent rules, Welch segment length, percentiles and means, then hold row by
  row); a group is cut into batches of at most `max_batch_samples` wide-band samples to bound device memory;
* every measurement runs once per batch on the `(B, N)` arrays (nacw.core.dsp: spectral, bursts, burst_scales,
  ofdm, cyclo, fm, envelope, finst, intervals, ragged);
* the four burst scales share work (burst_scales): one cumulative sum per row for every smoothing width; packet and
  frame always share the smoothing, threshold, hysteresis and edge refinement, coarse too below 375 kHz;
* the noise PSD of the wide band also serves the HD sidebands, and the modulation PSD when the on-mask keeps the
  whole band; the discriminator is computed once for the deviation, level, chirp and transition features;
* the host gets padded burst tables and per-row scalars once per batch and builds the dicts (`classify` and the
  level and timing peak rankings are scalar logic and run there).

    sdws = measure_tracks(tracks, cap)                 # {track id: sdw}
    sdws = measure_tracks(tracks, cap, xp=numpy)       # force the CPU path
    with engine("legacy"): ...                         # what measure_all / the cascade use

`cap` is a `core.capture.CaptureIQ` (its channelizer on the requested backend) or a `core.channelizer.Channelizer`.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import time

import numpy as np

from ..core.backend import default_xp, to_host
from ..core.capture import CaptureIQ
from ..core.channelizer import Channelizer
from ..core.dsp import burst_scales, envelope, finst, intervals
from ..core.dsp import fm as dfm
from ..core.dsp.cyclo import rate_spectra
from ..core.dsp.ofdm import cp_autocorr
from ..core.dsp.segments import compact, row_percentiles
from ..core.dsp.spectral import legacy_nperseg, psd_freqs, psd_welch
from ..core.tracks import Track
from . import measure as legacy

VERSION = legacy.VERSION
ENGINES = ("legacy", "batch")
MAX_BATCH_SAMPLES = 1 << 24          # wide-band samples per batch (complex64: 128 MB; the work arrays are a few times that)

FINE = dict(smooth_s=0.1e-6, merge_gap_s=0.2e-6, min_len_s=0.2e-6, min_margin_db=8.0, min_len_samples=2, peak_margin_db=11.0)


def tight_scales(fst: float) -> dict:
    """The legacy coarse / packet / frame parameters of `measure_track` at the tight-band rate fst."""
    return {"coarse": dict(smooth_s=max(4e-6, 3.0 / fst), merge_gap_s=6e-6, min_len_s=2e-6, min_len_samples=4, peak_margin_db=7.0),
            "packet": dict(smooth_s=max(8e-6, 3.0 / fst), merge_gap_s=100e-6, min_len_s=20e-6, min_len_samples=4, peak_margin_db=7.0),
            "frame": dict(smooth_s=max(8e-6, 3.0 / fst), merge_gap_s=2e-3, min_len_s=0.5e-3, min_len_samples=4, peak_margin_db=7.0)}


# =========================================================================================== fallbacks
# A batch that raises is measured track by track with the legacy measure_track (production default: fall back and
# warn on stderr). Every fallback is counted here so that tests and the benchmark can require that none happened;
# NACW_MEASURE_STRICT=1 (or `strict()`) makes both fallback sites re-raise instead.
FALLBACKS: dict = {"batches": 0, "tracks": 0, "events": []}
_STRICT: list[bool] = []


def reset_fallbacks() -> None:
    FALLBACKS["batches"], FALLBACKS["tracks"] = 0, 0
    FALLBACKS["events"] = []


def fallback_count() -> int:
    """Batches measured by the legacy fallback since the last `reset_fallbacks()`."""
    return int(FALLBACKS["batches"])


def strict_mode() -> bool:
    if _STRICT:
        return _STRICT[-1]
    return os.environ.get("NACW_MEASURE_STRICT", "").strip() not in ("", "0", "false", "no")


@contextlib.contextmanager
def strict(on: bool = True):
    """Inside the block a failing batch raises instead of falling back to measure_track."""
    _STRICT.append(bool(on))
    try:
        yield
    finally:
        _STRICT.pop()


def _record_fallback(site: str, n_tracks: int, ex: Exception, stem: str = "") -> None:
    FALLBACKS["batches"] += 1
    FALLBACKS["tracks"] += int(n_tracks)
    FALLBACKS["events"].append({"site": site, "stem": stem, "tracks": int(n_tracks), "error": f"{type(ex).__name__}: {str(ex)[:200]}"})


# =========================================================================================== engine selection
_OVERRIDE: list[str] = []


def current_engine() -> str:
    """`legacy` or `batch`: an `engine()` block, else $NACW_MEASURE, else batch."""
    if _OVERRIDE:
        return _OVERRIDE[-1]
    v = os.environ.get("NACW_MEASURE", "batch").strip().lower() or "batch"
    if v not in ENGINES:
        raise ValueError(f"NACW_MEASURE={v!r}: use one of {', '.join(ENGINES)}")
    return v


@contextlib.contextmanager
def engine(name: str | None):
    """Use measurement engine `name` (legacy | batch) inside the block; None keeps the current one."""
    if name is None:
        yield
        return
    if name not in ENGINES:
        raise ValueError(f"measurement engine {name!r}: use one of {', '.join(ENGINES)}")
    _OVERRIDE.append(name)
    try:
        yield
    finally:
        _OVERRIDE.pop()


def extract_backend() -> str | None:
    """The CaptureIQ backend that goes with the current engine: None (legacy extraction) or "numpy" / "cupy"."""
    if current_engine() == "legacy":
        return None
    return "cupy" if on_gpu_xp(default_xp()) else "numpy"


def on_gpu_xp(xp) -> bool:
    return xp is not np


def measure_all(tracks: list[Track], cap, quiet: bool = True, stem: str = "", t_start: float | None = None,
                timings: dict | None = None) -> dict[int, dict]:
    """The SDW of every track with the current engine. legacy: `measure_track` one track at a time (an exception
    gives that track `{"measured": False, "error": ...}`); batch: `measure_tracks`."""
    t_start = time.time() if t_start is None else t_start
    sdws: dict[int, dict] = {}
    if current_engine() == "legacy":
        for i, t in enumerate(tracks):
            try:
                sdws[t.tid] = legacy.measure_track(t, cap)
            except Exception as ex:  # noqa: BLE001
                sdws[t.tid] = {"measured": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            if not quiet and (i + 1) % 50 == 0:
                print(f"   {stem}: measured {i + 1}/{len(tracks)} tracks ({time.time() - t_start:.0f} s)", flush=True)
        return sdws
    try:
        sdws = measure_tracks(tracks, cap, timings=timings, stem=stem)
    except Exception as ex:  # noqa: BLE001  (a failure outside the batches: measure the legacy way)
        if strict_mode():
            raise
        _record_fallback("measure_all", len(tracks), ex, stem)
        print(f"measure_all: batch measurement failed ({type(ex).__name__}: {str(ex)[:200]}); using measure_track",
              file=sys.stderr)
        with engine("legacy"):
            return measure_all(tracks, cap, quiet, stem, t_start)
    if not quiet:
        print(f"   {stem}: measured {len(tracks)} tracks (batch, {time.time() - t_start:.0f} s)", flush=True)
    return sdws


# =========================================================================================== timing
class _Timer:
    """Wall time per measurement part, the device synchronised before every reading when asked."""

    def __init__(self, sink: dict | None, xp):
        self.sink = sink
        self.gpu = sink is not None and on_gpu_xp(xp)
        self.sync = (lambda: xp.cuda.Device().synchronize()) if (sink is not None and on_gpu_xp(xp)) else (lambda: None)

    @contextlib.contextmanager
    def __call__(self, name: str):
        if self.sink is None:
            yield
            return
        self.sync()
        nvtx = None
        if self.gpu:
            from cupy.cuda import nvtx
            nvtx.RangePush(name)
        t = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            if nvtx is not None:
                nvtx.RangePop()
            self.sink[name] = self.sink.get(name, 0.0) + time.perf_counter() - t


# =========================================================================================== entry point
def _channelizer(cap, xp) -> Channelizer:
    if isinstance(cap, Channelizer):
        return cap
    if isinstance(cap, CaptureIQ):
        return cap.channelizer(xp)
    raise TypeError(f"measure_tracks needs a CaptureIQ or a Channelizer, not {type(cap).__name__}")


def _band(track: Track) -> tuple[float, float]:
    bw = max(track.bw, 2 * track.bin_hz)
    fc = track.fc
    if track.cut == "lo":
        fc = track.f_hi - 0.5 * bw
    elif track.cut == "hi":
        fc = track.f_lo + 0.5 * bw
    return fc, bw


def measure_tracks(tracks: list[Track], cap, want_fm: bool = True, xp=None, max_batch_samples: int = MAX_BATCH_SAMPLES,
                   timings: dict | None = None, fallback: bool = True, stem: str = "") -> dict[int, dict]:
    """The SDW of every track (see the module docstring), `{tid: sdw}` in track order. `xp` is the backend (default:
    the capture's, else `default_xp()`); `timings` (a dict) receives seconds per measurement part, the device
    synchronised around every part. A batch that raises falls back to `measure_track` for its tracks (with a
    warning on stderr, counted in FALLBACKS) unless `fallback=False` or strict mode (NACW_MEASURE_STRICT=1)."""
    if xp is None:
        if isinstance(cap, Channelizer):
            xp = cap.xp
        elif isinstance(cap, CaptureIQ) and cap.backend not in (None, "legacy"):
            xp = cap.channelizer().xp
        else:
            xp = default_xp()
    ch = _channelizer(cap, xp)
    xp = ch.xp
    T = _Timer(timings, xp)
    plans = []
    for t in tracks:
        fc, bw = _band(t)
        pw_, pt_ = ch.plan(fc, bw, 2.5), ch.plan(fc, bw, 1.15)
        plans.append((t, fc, bw, pw_, pt_))
    groups: dict[tuple, list] = {}
    for item in plans:
        groups.setdefault((item[3].q, item[4].q, item[3].n_out, item[4].n_out), []).append(item)
    out: dict[int, dict] = {}
    for key, items in groups.items():
        n_w = max(1, key[2])
        step = max(1, int(max_batch_samples // n_w))
        for i in range(0, len(items), step):
            part = items[i: i + step]
            t0 = time.time()
            try:
                res = _measure_batch(part, ch, cap_rate=ch.rate, cap_fc=ch.fc, want_fm=want_fm, xp=xp, T=T)
            except Exception as ex:  # noqa: BLE001
                if not fallback or strict_mode():
                    raise
                _record_fallback("measure_tracks", len(part), ex, stem)
                print(f"measure_tracks: batch of {len(part)} tracks failed ({type(ex).__name__}: {str(ex)[:200]}); "
                      f"measuring them one by one with measure_track", file=sys.stderr)
                res = []
                src = cap if isinstance(cap, CaptureIQ) else ch
                for t, *_ in part:
                    try:
                        res.append(legacy.measure_track(t, src, want_fm))
                    except Exception as ex2:  # noqa: BLE001
                        res.append({"measured": False, "error": f"{type(ex2).__name__}: {str(ex2)[:120]}"})
            dt = round((time.time() - t0) / max(len(part), 1), 2)
            for (t, *_), s in zip(part, res):
                if "seconds" in s or s.get("measured"):
                    s["seconds"] = dt
                out[t.tid] = s
    return {t.tid: out[t.tid] for t in tracks}


SMALL_ROWS = 2                 # measure_windows: a group of at most this many windows ...
SMALL_SAMPLES = 1 << 17        # ... of at most this many wide-band samples in all is measured on NumPy (see below)


class HostBands:
    """A channelizer seen from NumPy: plans as `ch`, its bands cut by `ch` (on the device, from its cached chunk
    spectra) and handed over as host arrays, so a batch can be measured with the NumPy code without a second chunk
    cache on the host."""

    def __init__(self, ch: Channelizer):
        self.ch, self.xp, self.rate, self.fc = ch, np, ch.rate, ch.fc

    def plan(self, *a, **k):
        return self.ch.plan(*a, **k)

    def extract_many(self, requests, strict: bool = False) -> list:
        return [(to_host(y), fs, ts) for y, fs, ts in self.ch.extract_many(requests, strict=strict)]


_PLAN_CACHE: list = []


def _plan_cache(xp, size: int = 256) -> None:
    """Keep more cuFFT plans (CuPy's default is 16): one batch of live windows uses a few dozen FFT shapes, and a batch of
    another length evicted them all (measured on the 100 MSps capture: 5-10 % of a batch's time was plan creation)."""
    if _PLAN_CACHE or not on_gpu_xp(xp):
        return
    try:
        c = xp.fft.config.get_plan_cache()
        if c.get_size() < size:
            c.set_size(size)
    except Exception:  # noqa: BLE001
        pass
    _PLAN_CACHE.append(True)


def measure_windows(items: list, ch: Channelizer, want_fm: bool = True, max_batch_samples: int = MAX_BATCH_SAMPLES,
                    timings: dict | None = None, fallback=None, stem: str = "", small_on_host: bool = True) -> list[dict]:
    """The SDW of tracks measured each on its own time window of one source (the live loop: every new entry over the
    few detections it was seen in). `items` is a list of `(track, w0, w1)`: the window [w0, w1) in the channelizer's
    seconds, the track's regions in window time (0 = w0). Each result is what `measure.measure_track(track,
    WindowSource(source, w0, w1))` returns (pipeline.scheduler.WindowSource: the window seen as a source of its own,
    `t0_s` and the burst times local to it). Windows of equal decimations and lengths share one batch; the others are
    batches of their own. A batch that raises is measured with `fallback(i)` (the legacy measurement of item i) when
    given, else re-raises; fallbacks are counted in FALLBACKS as for measure_tracks.

    On CuPy a batch costs some 45 ms of kernel launches and host round trips whatever its size, the NumPy code about
    12 ms per window plus 0.4 us per sample (GB10, phase 7S): with `small_on_host` a group of at most SMALL_ROWS
    windows and SMALL_SAMPLES wide-band samples is measured with the NumPy code on bands the device cut (HostBands)."""
    xp = ch.xp
    _plan_cache(xp)
    T = _Timer(timings, xp)
    host = HostBands(ch) if (small_on_host and on_gpu_xp(xp)) else None
    plans = []
    for i, (t, w0, w1) in enumerate(items):
        fc, bw = _band(t)
        plans.append((t, fc, bw, ch.plan(fc, bw, 2.5, w0, w1), ch.plan(fc, bw, 1.15, w0, w1), float(w0), float(w1), i))
    groups: dict[tuple, list] = {}
    for item in plans:
        groups.setdefault((item[3].q, item[4].q, item[3].n_out, item[4].n_out), []).append(item)
    out: list = [None] * len(items)
    for key, its in groups.items():
        step = max(1, int(max_batch_samples // max(1, key[2])))
        for k in range(0, len(its), step):
            part = its[k: k + step]
            small = host is not None and len(part) <= SMALL_ROWS and len(part) * key[2] <= SMALL_SAMPLES
            c, x = (host, np) if small else (ch, xp)
            t0 = time.time()
            try:
                res = _measure_batch(part, c, cap_rate=ch.rate, cap_fc=ch.fc, want_fm=want_fm, xp=x, T=_Timer(timings, x) if small else T)
            except Exception as ex:  # noqa: BLE001
                if fallback is None or strict_mode():
                    raise
                _record_fallback("measure_windows", len(part), ex, stem)
                print(f"measure_windows: batch of {len(part)} windows failed ({type(ex).__name__}: {str(ex)[:200]}); "
                      f"measuring them one by one with measure_track", file=sys.stderr)
                res = [fallback(it[7]) for it in part]
            dt = round((time.time() - t0) / max(len(part), 1), 2)
            for it, s in zip(part, res):
                if "seconds" in s or s.get("measured"):
                    s["seconds"] = dt
                out[it[7]] = s
    return out


# =========================================================================================== one batch
def _stacked(views, xp):
    """The rows returned by extract_many as one (B, n) array: the shared buffer itself when the rows are
    consecutive rows of it (no copy), else a stack."""
    y0 = views[0]
    base = getattr(y0, "base", None)
    B = len(views)
    if base is not None and getattr(base, "ndim", 0) == 2 and base.shape[1] == y0.shape[0] and all(getattr(v, "base", None) is base for v in views):
        ptr = (lambda a: a.data.ptr) if on_gpu_xp(xp) else (lambda a: a.__array_interface__["data"][0])
        rb = base.strides[0]
        r0 = (ptr(y0) - ptr(base)) // rb
        if all((ptr(v) - ptr(base)) == (r0 + k) * rb for k, v in enumerate(views)) and r0 + B <= base.shape[0]:
            return base[r0: r0 + B]
    return xp.stack(views)


def _h(a):
    """Host copy (NumPy) of a device or host array."""
    return to_host(a)


def _npround(x, nd):
    """`round(np.float64(x), nd)`: NumPy's rounding (rint(x * 10^nd) / 10^nd), as the legacy line lists use."""
    return float(np.round(np.float64(x), nd))


def _lines_list(freq, snr, cnt, i) -> list:
    """The legacy `_lines` list of row i: [[f, round(snr, 1)], ...] with NumPy's rounding of the float64 height."""
    return [[float(freq[i, k]), _npround(snr[i, k], 1)] for k in range(int(cnt[i]))]


class _FlatTable:
    """One burst scale of a batch on the host, flat and grouped by row (no padding to the longest row): gates,
    per-row legacy timing statistics, the legacy burst lists and on-times."""

    def __init__(self, b, B: int):
        self.row, self.st, self.du, self.mn, self.pk = (np.asarray(_h(v)) for v in b.flat)
        self.duty, self.thr_db = _h(b.duty), _h(b.thr_db)
        self.B = B
        self._index()

    def _index(self):
        self.count = np.bincount(self.row, minlength=self.B).astype(np.int64) if self.row.size else np.zeros(self.B, dtype=np.int64)
        self.off = np.cumsum(self.count) - self.count

    def keep(self, mask: np.ndarray) -> None:
        self.row, self.st, self.du, self.mn, self.pk = (a[mask] for a in (self.row, self.st, self.du, self.mn, self.pk))
        self._index()

    def _sl(self, i: int, limit: int | None = None) -> slice:
        n = int(self.count[i]) if limit is None else min(int(self.count[i]), limit)
        return slice(int(self.off[i]), int(self.off[i]) + n)

    def timing(self, max_lag: float) -> list[dict]:
        """The legacy timing_stats of every row, one call per row on the host. The tables are small and ragged
        (most tracks have a handful of bursts, a few have thousands): this is exact and measured faster than the
        padded batch primitive `dsp.bursts.timing_stats` (30-250x slower on these tables, because every row is
        padded to the longest list; bucketed by length it is still about 2x slower)."""
        out = []
        for i in range(self.B):
            sl = self._sl(i)
            n = sl.stop - sl.start
            out.append(legacy.timing_stats(np.stack([self.st[sl], self.du[sl]], axis=1).tolist() if n else [], max_lag=max_lag))
        return out

    def burst_list(self, i: int, limit: int) -> list:
        sl = self._sl(i, limit)
        return [[float(a), float(b), round(float(c), 1), round(float(d), 1)]
                for a, b, c, d in zip(self.st[sl], self.du[sl], self.mn[sl], self.pk[sl])]

    def on_s(self, i: int) -> float:
        return round(float(sum(float(v) for v in self.du[self._sl(i)])), 6)

    def padded(self, limit: int):
        """(start_s, dur_s) of the first `limit` bursts of every row, NaN padded (B, K)."""
        K = max(1, min(int(self.count.max()) if self.B else 1, limit))
        st = np.full((self.B, K), np.nan)
        du = np.full((self.B, K), np.nan)
        if self.row.size:
            j = np.arange(self.row.size) - self.off[self.row]
            m = j < K
            st[self.row[m], j[m]] = self.st[m]
            du[self.row[m], j[m]] = self.du[m]
        return st, du


def _measure_batch(items, ch: Channelizer, cap_rate: float, cap_fc: float, want_fm: bool, xp, T) -> list[dict]:
    """The SDWs of one batch of tracks whose wide and tight bands have equal rates and lengths. An item is
    (track, fc, bw, wide plan, tight plan[, w0, w1, ...]): with a window, the band is cut from [w0, w1) of the source and
    times are local to the window (t0 of row i = its cut's start - w0), as measure_track sees a WindowSource."""
    B = len(items)
    tr = [it[0] for it in items]
    fcs = [it[1] for it in items]
    bws = [it[2] for it in items]
    wins = [(it[5], it[6]) if len(it) > 5 else (0.0, None) for it in items]
    pw0, pt0 = items[0][3], items[0][4]
    fs, fst, N, Nt = pw0.fs, pt0.fs, pw0.n_out, pt0.n_out
    t0s = np.array([it[3].t_start - w0 for it, (w0, _) in zip(items, wins)], dtype=np.float64)   # per row (whole capture: all equal)
    sdws = [{"version": VERSION, "fc_hz": fc, "bw_box_hz": t.bw, "fs_hz": fs, "t0_s": float(t0s[i]), "n_samples": int(N)}
            for i, (t, fc) in enumerate(zip(tr, fcs))]
    if N < 1024:
        for s in sdws:
            s["measured"] = False
        return sdws
    bw_h = np.array(bws, dtype=np.float64)
    bw_d = xp.asarray(bw_h)

    # ---------------------------------------------------------------- extraction (one pass over the chunk spectra)
    with T("extraction"):
        res = ch.extract_many([(fc, bw, 2.5, w0, w1) for fc, bw, (w0, w1) in zip(fcs, bws, wins)]
                              + [(fc, bw, 1.15, w0, w1) for fc, bw, (w0, w1) in zip(fcs, bws, wins)])
        Y = _stacked([r[0] for r in res[:B]], xp)
        Yt = _stacked([r[0] for r in res[B:]], xp)
        del res

    # ---------------------------------------------------------------- noise floor from the wide-band PSD
    with T("psd"):
        f, P = psd_welch(Y, fs, db=True)
        fh = psd_freqs(legacy_nperseg(N), fs, False)
        outer = (np.abs(fh) >= 0.62 * fs / 2 * 0.95) & (np.abs(fh) <= 0.95 * fs / 2)
        p5_rows = (bw_h >= 0.7 * cap_rate) | (outer.sum() <= 8)
        p5 = _h(row_percentiles(P, (5,))[0]) if p5_rows.any() else None
        p30 = _h(row_percentiles(P[:, xp.asarray(np.flatnonzero(outer))], (30,))[0]) if (~p5_rows).any() else None
    noise_db = [float(p5[i]) if p5_rows[i] else float(p30[i]) for i in range(B)]
    noise_lin = [10 ** (v / 10) for v in noise_db]
    nl_w = xp.asarray(np.array([v * fs for v in noise_lin]))
    nl_t = xp.asarray(np.array([v * fst for v in noise_lin]))
    nl_psd = xp.asarray(np.array(noise_lin))
    for i, s in enumerate(sdws):
        s["measured"] = True
        s["t1_s"] = float(t0s[i]) + N / fs
        s["noise_from"] = "p5" if p5_rows[i] else "outer"
        s["noise_psd_db"] = round(noise_db[i], 1)
        s["fc_cap_hz"] = cap_fc
        s["rate_hz"] = cap_rate

    # ---------------------------------------------------------------- bursts at four scales, own-region gates
    with T("bursts"):
        toff = xp.asarray(t0s)
        pw = dfm.power(Y)
        p = dfm.power(Yt)
        fine = burst_scales.detect_burst_scales(pw, fs, nl_w, {"fine": FINE}, t_offset=toff)["fine"]
        tight = burst_scales.detect_burst_scales(p, fst, nl_t, tight_scales(fst), t_offset=toff, masks=("coarse",))
        coarse, packet, frame = tight["coarse"], tight["packet"], tight["frame"]
        on_band = coarse.on
        own = np.array([(t.persistence < 0.75 or t.duty < 0.5) and bw <= 5e6 for t, bw in zip(tr, bws)])
        on_c = on_band
        duty_c = _h(coarse.duty)
        # the burst tables are small: gates and timing statistics run on the host (NumPy, batched), where they cost
        # microseconds per operation instead of a kernel launch each
        Hf, Hc, Hp, Hfr = (_FlatTable(b, B) for b in (fine, coarse, packet, frame))
        if own.any():
            iv_row, iv_lo, iv_hi, m_row, m_i0, m_i1 = [], [], [], [], [], []
            for i in np.flatnonzero(own):
                iv = legacy._region_intervals(tr[i], margin_s=2.0 * tr[i].row_s)
                for a, b in iv:
                    iv_row.append(i)
                    iv_lo.append(a)
                    iv_hi.append(b)
                    i0, i1 = int(max((a - t0s[i]) * fst, 0)), int(min((b - t0s[i]) * fst, Nt))
                    if i1 > i0:
                        m_row.append(i)
                        m_i0.append(i0)
                        m_i1.append(i1)
            ivr = np.array(iv_row, dtype=np.int64)
            ivl = np.array(iv_lo, dtype=np.float64)
            ivh = np.array(iv_hi, dtype=np.float64)
            gate = intervals.interval_mask(xp.asarray(np.array(m_row, dtype=np.int64)), xp.asarray(np.array(m_i0, dtype=np.int64)),
                                           xp.asarray(np.array(m_i1, dtype=np.int64)), (B, Nt), xp)
            on_c = on_band & (gate | ~xp.asarray(own)[:, None])
            for H in (Hf, Hc, Hp, Hfr):
                H.keep(intervals.bursts_in_flat(H.row, H.st, H.du, ivr, ivl, ivh, B) | ~own[H.row])
            duty_c = np.where(own, _h(on_c.mean(axis=1)), duty_c)
        Tf = Hf.timing(0.05)
        Tc, Tp, Tfr = Hc.timing(0.5), Hp.timing(0.5), Hfr.timing(0.5)
        sums = envelope.SegmentSums(pw)
        f_st, f_du = (xp.asarray(a) for a in Hf.padded(3000))   # gap depth / on-CV look at the first 3000 / 2000 bursts
        f_n = xp.asarray(Hf.count)
        gd, ga, n_gd, n_ga = envelope.gap_depth(pw, fs, f_st, f_du, f_n, toff, nl_w, sums=sums)
        ocv, n_ocv = envelope.on_cv(pw, fs, f_st, f_du, f_n, toff)
        del f_st, f_du, f_n
        gd, ga, n_gd, n_ga, ocv, n_ocv = (_h(v) for v in (gd, ga, n_gd, n_ga, ocv, n_ocv))
        per, per_h, per_n = (_h(v) for v in envelope.envelope_periods(on_band, fst, p))
        # the coarse gate at the wide rate (nearest earlier tight sample) and the fallbacks of the legacy code
        idx = xp.minimum((xp.arange(N, dtype=xp.float64) * (fst / fs)).astype(xp.int64), Nt - 1)
        on_w = on_c[:, idx]
        on_w = xp.where((on_w.sum(axis=1) < 256)[:, None], True, on_w)
        on_t = xp.where((on_c.sum(axis=1) < 128)[:, None], True, on_c)
    for i, s in enumerate(sdws):
        s["own_regions_only"] = bool(own[i])
        s["fine"] = {"duty": round(float(Hf.duty[i]), 4), "thr_db": round(float(Hf.thr_db[i]), 1), "fs_hz": fs,
                     "on_s": Hf.on_s(i), **Tf[i]}
        s["coarse"] = {"duty": round(float(duty_c[i]), 4), "thr_db": round(float(Hc.thr_db[i]), 1), "fs_hz": fst,
                       "on_s": Hc.on_s(i), **Tc[i]}
        s["frame"] = {"duty": round(float(Hfr.duty[i]), 4), "on_s": Hfr.on_s(i), **Tfr[i]}
        s["packet"] = {"duty": round(float(Hp.duty[i]), 4), "on_s": Hp.on_s(i), **Tp[i]}
        fw = s["fine"]
        if int(Hf.count[i]) < 3 or n_gd[i] == 0:
            fw["gap_depth_db"], fw["gap_above_noise_db"] = 0.0, 99.0
        else:
            fw["gap_depth_db"] = round(float(gd[i]), 1)
            fw["gap_above_noise_db"] = round(float(ga[i]), 1) if n_ga[i] > 0 else 99.0
        width_ratio = (fw["dur_p90"] / max(fw["dur_p10"], 1e-9)) if fw.get("dur_p10") else 99.0
        fw["width_ratio"] = round(float(width_ratio), 2)
        fw["on_cv"] = round(float(ocv[i]), 3) if n_ocv[i] > 0 else 99.0
        fw["is_pulse_structure"] = int(Hf.count[i]) >= 3 and fw.get("dur_p50", 1.0) < 20e-6 and fw["gap_depth_db"] >= 5.0 and \
            fw["gap_above_noise_db"] <= 5.0 and width_ratio <= 3.5 and fw["on_cv"] <= 0.3
        s["cut"] = tr[i].cut
        fw["bursts"] = Hf.burst_list(i, 4000)
        s["coarse"]["bursts"] = Hc.burst_list(i, 4000)
        s["periods"] = [[round(float(per[i, k]), 7), round(float(per_h[i, k]), 3)] for k in range(int(per_n[i]))]
    del Hf, Hc, Hp, Hfr, Tf, Tc, Tp, Tfr

    # ---------------------------------------------------------------- OFDM cyclic prefix
    with T("ofdm"):
        own_d = xp.asarray(own)
        Yo = xp.where(on_w | ~own_d[:, None], Y, xp.complex64(0)) if own.any() else Y
        oc = cp_autocorr(Yo, fs, bw_d)
        del Yo
        O = {"measured": _h(oc.measured), "n": _h(oc.peaks["n"]), "tu_s": _h(oc.tu_s), "scs_hz": _h(oc.scs_hz), "ts_s": _h(oc.ts_s),
             "cp_s": _h(oc.cp_s), "cp_snr_db": _h(oc.cp_snr_db), "pk": {k: _h(v) for k, v in oc.peaks.items() if k != "n"}}
    for i, s in enumerate(sdws):
        s["ofdm"] = _ofdm_dict(O, i)

    # ---------------------------------------------------------------- symbol-rate lines
    with T("rate_lines"):
        rl = rate_spectra(Y, fs, bw_d, on=on_w)
        RL = {k: ((_h(v.freq), _h(v.snr_db), _h(v.count)) if hasattr(v, "freq") else _h(v)) for k, v in rl.items()}
        del rl
    for i, s in enumerate(sdws):
        if not bool(np.asarray(RL["measured"]).reshape(-1)[i]):
            s["lines"] = {"measured": False}
            continue
        d = {"measured": True}
        for k in ("abs2", "sq", "quad"):
            d[k] = _lines_list(*RL[k], i)
        for k in ("sq", "quad"):
            if len(d[k]) >= 2:
                d[f"{k}_spacing_hz"] = round(abs(d[k][0][0] - d[k][1][0]), 1)
        s["lines"] = d

    # ---------------------------------------------------------------- modulation features (wide band, on-samples)
    with T("modulation"):
        a = xp.abs(Y).astype(xp.float32)
        mm = envelope.modulation_moments(a, pw, on_w)
        del a
        sel, n_sel = mm["sel"], _h(mm["n"])
        MM = {k: _h(mm[k]) for k in ("env_cv", "env_kurt", "papr_db")}
        shape = [None] * B
        nps = np.array([legacy_nperseg(int(v)) for v in n_sel])
        full = n_sel == N
        if full.any():                                   # the on-mask keeps the whole band: the noise PSD is its PSD
            rows = np.flatnonzero(full)
            sh = envelope.spectral_shape(f, P[xp.asarray(rows)], bw_d[xp.asarray(rows)], nl_psd[xp.asarray(rows)])
            _scatter_shape(shape, rows, sh)
        part_rows = np.flatnonzero(~full & (n_sel >= 256))
        if part_rows.size:
            sel_p = sel[xp.asarray(part_rows)]
            Yc, cnt = compact(Y[xp.asarray(part_rows)], sel_p, fill=np.complex64(0))
            del sel_p
            for npg in np.unique(nps[part_rows]):
                g = np.flatnonzero(nps[part_rows] == npg)
                gi = xp.asarray(g)
                fg, Pg = psd_welch(Yc[gi], fs, nperseg=int(npg), n_valid=cnt[gi], db=True)
                rows = part_rows[g]
                sh = envelope.spectral_shape(fg, Pg, bw_d[xp.asarray(rows)], nl_psd[xp.asarray(rows)])
                _scatter_shape(shape, rows, sh)
            del Yc
        del sel, mm
    for i, s in enumerate(sdws):
        m = {"measured": False}
        if n_sel[i] >= 256:
            m = {"measured": True, "env_cv": round(float(MM["env_cv"][i]), 4), "env_kurt": round(float(MM["env_kurt"][i]), 2),
                 "papr_db": round(float(MM["papr_db"][i]), 2)}
            sh = shape[i]
            if sh is not None and sh["ok"]:
                m["edge_drop_db"] = round(float(sh["edge_drop_db"]), 1)
                m["carrier_line_db"] = round(float(sh["carrier_line_db"]), 1)
                m["carrier_offset_hz"] = round(float(sh["carrier_offset_hz"]), 1)
                m["psd_flatness_db"] = round(float(sh["psd_flatness_db"]), 2)
                if noise_lin[i] > 0:
                    m["snr_median_db"] = round(float(float(sh["med_in_db"]) - legacy._db(noise_lin[i])), 1)
                    mean_in = float(np.float32(sh["mean_in_lin"]))
                    m["snr_db"] = round(float(legacy._db(max(mean_in - noise_lin[i], 1e-30)) - legacy._db(noise_lin[i])), 1)
                if np.isfinite(sh["obw99_hz"]):
                    m["obw99_hz"] = round(float(sh["obw99_hz"]), 1)
                    m["centroid_hz"] = round(float(sh["centroid_hz"]), 1)
        s["mod"] = m

    # ---------------------------------------------------------------- tight band: envelope statistics, discriminator
    with T("modulation"):
        at = xp.abs(Yt).astype(xp.float32)
        es = envelope.envelope_stats(at, p, on_t, nl_t)
        del at
        ES = {k: _h(v) for k, v in es.items()}
        fx = finst.finst_features(Yt, fst, bw_d, on_t)
        FX = {k: _h(fx[k]) for k in ("measured", "dev_std", "p90", "p99", "chirp_rate", "chirp_consistency", "has_chirp")}
        lim = []
        dev = {}
        for i in range(B):
            if FX["measured"][i]:
                d = {"dev_std_hz": round(float(FX["dev_std"][i]), 1), "dev_p90_hz": round(float(FX["p90"][i]), 1),
                     "dev_p99_hz": round(float(FX["p99"][i]), 1)}
                dev[i] = d
                lim.append(max(d["dev_p99_hz"] * 1.3, 1.0))
            else:
                lim.append(1.0)
        if dev:
            edges, peaks = finst.level_histogram(fx["fsm"], fx["inrun"], lim)
        fl = fx["lines"]
        FL = (_h(fl.freq), _h(fl.snr_db), _h(fl.count))
        del fx
    for i, s in enumerate(sdws):
        m = s["mod"]
        if ES["n"][i] > 0:
            m.update({"env_cv_tight": round(float(ES["cv"][i]), 4), "env_cv_corr": round(float(ES["cv_corr"][i]), 4),
                      "env_kurt_burst": round(float(ES["kurt"][i]), 2), "papr_burst_db": round(float(ES["papr_db"][i]), 2),
                      "snr_tight_db": round(float(10 * math.log10(float(ES["rho_median"][i]))), 1),
                      "snr_tight_max_db": round(float(10 * math.log10(float(ES["rho_max"][i]))), 1),
                      "n_bursts_stats": int(ES["n"][i])})
        if i in dev:
            d = dict(dev[i])
            d.update(finst.levels_row(edges[i], peaks[i]))
            d["dev_est_hz"] = d.get("dev_levels_hz", d["dev_p90_hz"])
            if FX["has_chirp"][i]:
                d["chirp_rate_hz_s"] = float(FX["chirp_rate"][i])
                d["chirp_consistency"] = round(float(FX["chirp_consistency"][i]), 3)
            s["lines"]["finst"] = _lines_list(*FL, i)
            m.update(d)
        else:
            s["lines"]["finst"] = []
        cls, conf = legacy.classify(m, s["ofdm"], s["lines"], s["fine"], s["coarse"])
        m["class"], m["class_conf"] = cls, round(conf, 2)

    # ---------------------------------------------------------------- demodulated tones, HD sidebands
    with T("tones"):
        fm_rows = np.array([want_fm and s["mod"].get("env_cv", 1.0) < 0.5 for s in sdws])
        FM = None
        if fm_rows.any():
            r = xp.asarray(np.flatnonzero(fm_rows))
            FM = tuple(_h(v) for v in dfm.fm_demod_lines(Yt[r], fst, on_t[r]))
            fm_idx = {int(k): j for j, k in enumerate(np.flatnonzero(fm_rows))}
        AM = tuple(_h(v) for v in dfm.am_env_lines(Y, fs))
        hd_rows = bw_h <= 600e3
        HD = None
        if hd_rows.any():
            r = xp.asarray(np.flatnonzero(hd_rows))
            hd = envelope.hd_sidebands(f, P[r], fs)
            if hd is not None:
                HD = tuple(_h(v) for v in hd)
                hd_idx = {int(k): j for j, k in enumerate(np.flatnonzero(hd_rows))}
    for i, s in enumerate(sdws):
        if fm_rows[i]:
            j = fm_idx[i]
            s["fm"] = {"measured": Nt - 1 >= 64, **({"lines": _lines_list(*FM, j)} if Nt - 1 >= 64 else {})}
        s["am"] = {"measured": True, "lines": _lines_list(*AM, i)}
        if hd_rows[i] and HD is not None:
            j = hd_idx[i]
            s["hd"] = {"measured": True, "sideband_db": round(float(HD[0][j]), 1), "sideband_flatness_db": round(float(HD[1][j]), 2),
                       "analog_db": round(float(HD[2][j]), 1)}
        else:
            s["hd"] = {"measured": False}
        s["seconds"] = 0.0
    return sdws


def _scatter_shape(shape: list, rows: np.ndarray, sh: dict) -> None:
    H = {k: _h(v) for k, v in sh.items()}
    for j, i in enumerate(rows):
        shape[int(i)] = {k: v[j] for k, v in H.items()}


def _ofdm_dict(O: dict, i: int) -> dict:
    """The legacy ofdm_cp dict of row i (cp_snr_db with NumPy's rounding, as `_lines` gives it)."""
    if not bool(O["measured"][i]):
        return {"measured": False}
    out = {"measured": True, "peaks": []}
    n = int(O["n"][i])
    pk = O["pk"]
    for j in range(n):
        out["peaks"].append({"tu_s": float(pk["tu_s"][i, j]), "scs_hz": float(pk["scs_hz"][i, j]),
                             "height": round(float(pk["height"][i, j]), 4), "excess": round(float(pk["excess"][i, j]), 4),
                             "ratio": round(float(pk["ratio"][i, j]), 1)})
    if n == 0:
        return out
    if out["peaks"][0]["ratio"] < 4.0:
        return out
    if np.isfinite(O["ts_s"][i]):
        out.update({"tu_s": float(O["tu_s"][i]), "scs_hz": float(O["scs_hz"][i]), "ts_s": float(O["ts_s"][i]),
                    "cp_s": float(O["cp_s"][i]), "cp_snr_db": _npround(O["cp_snr_db"][i], 1)})
    else:
        out.update({"tu_s": float(O["tu_s"][i]), "scs_hz": float(O["scs_hz"][i])})
    return out
