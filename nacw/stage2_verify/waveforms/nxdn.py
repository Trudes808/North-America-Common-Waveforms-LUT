"""NXDN (NXDN TS 1-A: Kenwood NEXEDGE, Icom IDAS), signature: the 20-bit frame sync word and the eight outer symbols of the
LICH behind it, every 192 symbols, on 4-level FSK at 2400 or 4800 sym/s.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; siblings: dmr.py, p25_phase1.py):

  front_ends(iq, fs)  resample to 48 kHz, bursts against the floor, carrier centring on the bursts (no channel filter before
                      it, as DMR: a detector box may be off the carrier); then once per mode: channel filter, discriminator,
                      the receive filter of the standard (root raised cosine alpha 0.2 with the inverse sinc of 3.5), the DC of
                      every burst removed (midpoint of its 5th / 95th percentiles)
  search(fe, mode)    hard decisions per symbol at 10 phases: sign, and "outer" (|f| inside 2/3 .. 4/3 of the nominal outer
                      deviation); windows inside the bursts within FSW_MAX_ERR of the 20 bits of the frame sync word; of these
                      the whole frame is read (192 symbols, one transfer) and judged on the host (frames_of_windows)
  frames_of_windows   the 28 fixed bits of a frame: the sync word's 10 signs and 10 magnitudes, and the 8 magnitudes of the
                      LICH, whose every bit is sent as a dibit x1, an outer symbol whatever it says and whatever the scrambler
                      does to its sign (TS 1-A 4.5.3, 4.6); at most MAX_ERR errors; one frame per 10 symbols; the outer
                      deviation of the sync within DEV_TOL of the nominal one (a gate, not counted)
  VERIFIER            verified when frames of one mode on one 192-symbol grid are too many for chance

False alarm. One window = the 28 fixed bits at one symbol position and one of the 10 phases, in one of the two modes: N of them
inside the bursts. With e errors allowed (three tiers, e = 1, 2, 3, the best one times 3) a window of random bits passes with
p_e (window_p). k frames on one grid: an anchor anywhere, the k - 1 others among the M = (frames the record holds) x (2 x 4 + 1)
places of that grid (+-0.4 symbol):
        P <= 3 (N p_e) (M p_e)^(k - 1) / (k - 1)!
What the bits are worth is measured on the signal, not assumed (phase 17V): a magnitude bit of an outer symbol matches with
q = the share of outer symbols among 20 payload symbols around every sync (less one standard error, at least 1/2; the inner ones with
1 - q, at least 1/2), a sign with the larger of the payload's sign shares. 4-level data give 1/2; a 2-level signal gives about 1,
and its windows are then worth 12 bits instead of 28.
Frames that repeat one another are one frame: a window whose 174 payload signs equal an earlier one's of its grid in 95 % is a
copy and is dropped (noise repeated at the frame period brings its one chance match back in every period). Frames of one
transmission differ at least in the SACCH, which steps through four parts.
Numbers: 0.5 s of 4800 bit/s, 6 frames without an error: 10^-31; two clean frames 10^-7.6; one frame never verifies.
Minimum distance of the 28 bits from what the family always sends, over every place (tests/test_wf_nxdn.py): DMR syncs and
P25 frame sync + NID have only outer symbols where the sync word has two inner ones.

Sources: NXDN TS 1-A v1.3 table 3.3-1 (mapping, deviation +-1050 / +-350 Hz and +-2400 / +-800 Hz), 3.4, 3.5 (filters),
4.3 (frames of 80 / 40 ms), 4.4.4 (frame sync word CDF59), 4.5.3, 4.6; MMDVMHost NXDNDefines.h (the sync word).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.correlate import hard_pattern_search
from ...core.dsp.filters import fir_filter
from ...core.dsp.fm import inst_freq
from ...core.dsp.fsk import FskFront, fsk_front_end, in_bursts, lowpass, n_windows, phases_soft
from ...core.events import span_event
from ...core.extent import DECODED, FRAMES, Extent
from ...core.fec import nxdn as fec
from ..base import Verifier

WAVEFORM_ID = "nxdn"

FS = 48000.0
PRE_CUT_HZ = 24e3
FRONT = dict(smooth_s=0.5e-3, min_len_s=0.03, gap_s=1e-3, post_cut=None, dc="none")
PHASES = 10
# mode -> symbol rate, samples per symbol, channel filter, outer deviation, occupied bandwidth (emission 4K00F1E / 8K30F1E)
MODES = {"4800": dict(rate=2400.0, sps=20, cut=3.0e3, dev=1050.0, width=4.0e3), "9600": dict(rate=4800.0, sps=10, cut=6.0e3, dev=2400.0, width=8.3e3)}
FSW_SIGN = (fec.FSW_SYMBOLS < 0).astype(np.uint8)
FSW_OUTER = (np.abs(fec.FSW_SYMBOLS) == 3).astype(np.uint8)
FSW_LEN, LICH_LEN, FRAME = fec.FSW_LEN, fec.LICH_LEN, fec.FRAME_SYMBOLS
FSW_MAX_ERR = 2                       # of the 20 bits of the sync word: what the device search asks
MAX_ERR = 3                           # of the 28 fixed bits
DEV_TOL = (0.83, 1.2)                 # outer deviation of the sync / nominal (DMR's is 0.81 of the 9600 mode's, P25's 0.75)
GRID_TOL = 4                          # tenths of a symbol
MIN_FRAMES = 2
COPY_SHARE = 0.95
MAX_WINDOWS = 4096                    # windows judged per record and mode, fewest errors first
NEAR = (8, 12)                        # payload symbols before the sync and after the LICH whose levels tell 4 from 2


@lru_cache(maxsize=None)
def rx_taps(sps: int, span: int = 8) -> np.ndarray:
    """The receive filter of TS 1-A 3.5, unit DC gain: root raised cosine (alpha 0.2) x inverse sinc, sampled in frequency, and the inverse of
    the mean over the middle half of a symbol that follows it (fsk.phases_soft), so that a symbol's value is its level."""
    n = 2 * span * sps + 1
    L = 1 << 14
    u = np.abs(np.fft.fftfreq(L, 1.0 / sps))              # frequency in symbol rates
    a = 0.2
    H = np.where(u <= (1 - a) / 2, 1.0, np.where(u >= (1 + a) / 2, 0.0, np.cos(np.pi / (4 * a) * (2 * u - (1 - a)))))
    D = np.where(u > 0, np.pi * u / np.maximum(np.sin(np.pi * np.minimum(u, 0.75)), 1e-9), 1.0)
    m = sps - 2 * (sps // 4)
    v = np.minimum(u, 0.75)
    A = np.where(u > 0, m * np.sin(np.pi * v / sps) / np.maximum(np.sin(np.pi * v * m / sps), 1e-9), 1.0)
    h = np.fft.fftshift(np.fft.ifft(H * D * A).real)[L // 2 - n // 2: L // 2 + n // 2 + 1]
    h = (h / h.sum()).astype(np.float64)
    h.setflags(write=False)
    return h


def _midrange(x):
    xp = xp_of(x)
    q = xp.percentile(x, xp.asarray([5.0, 95.0]))
    return 0.5 * (q[0] + q[1])


def front_ends(iq, fs: float) -> dict[str, FskFront]:
    """{mode: the front end of the module docstring} of one record (shared bursts and centring)."""
    fe = fsk_front_end(iq, fs, FS, pre_cut=PRE_CUT_HZ, **FRONT)
    xp = xp_of(fe.f)
    out = {}
    for name, m in MODES.items():
        y = lowpass(fe.y, FS, m["cut"])
        f1 = fir_filter(inst_freq(y, FS, same_length=True), xp.asarray(rx_taps(m["sps"])), mode="same").astype(xp.float32)
        dcs = [_midrange(f1[a:b]) for a, b in zip(fe.start, fe.end)]
        f = xp.zeros_like(f1)
        for a, b, d in zip(fe.start, fe.end, dcs):
            f[a:b] = f1[a:b] - d
        out[name] = FskFront(y, fe.fs, f, fe.start, fe.end, fe.f_off, np.array([float(to_host(v)) for v in dcs], dtype=np.float64), fe.whole)
    return out


def front_end_rows(X, nv, fs: float) -> dict[str, "fr.FskRows"]:
    """front_ends over rows of lengths nv on the device."""
    b = fr.front_end_rows(X, nv, fs, FS, pre_cut=PRE_CUT_HZ, **FRONT)
    out = {}
    for name, m in MODES.items():
        y = fr.lowpass_rows(b.y, b.n, b.fs, m["cut"])
        f = fr.fir_rows(fr.inst_freq_rows(y, b.fs), rx_taps(m["sps"]), b.n, b.n, key=("nxdn rx", m["sps"]))
        c = fr.FskRows(y, f, b.n, b.fs, b.bt, b.f_off, b.dc)
        lo, hi = c.burst_quantiles([5.0, 95.0])
        c.subtract((0.5 * (lo + hi)).astype(np.float32))
        out[name] = c
    return out


# ------------------------------------------------------------------------------------------ the search
def _limits(m: dict) -> tuple[float, float]:
    return 2.0 / 3.0 * m["dev"], 4.0 / 3.0 * m["dev"]


def _cap(err: np.ndarray) -> np.ndarray:
    """At most MAX_WINDOWS of the windows, fewest errors first, in their order."""
    if len(err) <= MAX_WINDOWS:
        return np.arange(len(err))
    return np.sort(np.argsort(err, kind="stable")[:MAX_WINDOWS])


def search(fe: FskFront, name: str) -> tuple[list[dict], int]:
    """(frames of one mode, windows searched) of one record."""
    m = MODES[name]
    sps, step = m["sps"], m["sps"] // PHASES
    n_win = n_windows(fe.start, fe.end, sps, PHASES, FSW_LEN + LICH_LEN)
    soft = phases_soft(fe.f, sps, step)
    n_sym = int(soft.shape[1])
    if n_sym < FSW_LEN + LICH_LEN:
        return [], n_win
    xp = xp_of(soft)
    a, (lo, hi) = xp.abs(soft), _limits(m)
    _, es = hard_pattern_search((soft < 0).astype(xp.uint8), xp.asarray(FSW_SIGN))
    _, em = hard_pattern_search(((a > lo) & (a < hi)).astype(xp.uint8), xp.asarray(FSW_OUTER))
    tot = es.astype(xp.int32) + em.astype(xp.int32)
    ph, sym = (to_host(v).astype(np.int64) for v in xp.nonzero(tot <= FSW_MAX_ERR))
    if not len(ph):
        return [], n_win
    err = to_host(tot[xp.asarray(ph), xp.asarray(sym)]).astype(np.int64)
    ok = in_bursts(sym * sps + ph * step, (FSW_LEN + LICH_LEN) * sps, fe.start, fe.end)
    ph, sym, err = ph[ok], sym[ok], err[ok]
    k = _cap(err)
    ph, sym, err = ph[k], sym[k], err[k]
    if not len(ph):
        return [], n_win
    at = sym[:, None] + np.arange(-NEAR[0], FRAME)[None, :]
    blk = to_host(soft[xp.asarray(ph)[:, None], xp.asarray(np.clip(at, 0, n_sym - 1))])
    blk = np.where((at >= 0) & (at < n_sym), blk, np.nan)
    return frames_of_windows(name, ph, sym, blk, fe.start, fe.end), n_win


def search_rows(b: "fr.FskRows", name: str) -> list[tuple[list[dict], int]]:
    """search of every row of a device front end: one packed search of the two bit planes, one read of the frames."""
    m = MODES[name]
    sps, step = m["sps"], m["sps"] // PHASES
    s = fr.soft_rows(b.f, b.n, sps, step)
    tab = fr.sync_hits(s, [s.plane("neg"), s.plane("band", *_limits(m))], np.stack([FSW_SIGN, FSW_OUTER])[None], FSW_MAX_ERR)
    sel = []
    for i in range(b.B):
        t = tab.of(i)
        ok = in_bursts(t.sym * sps + t.phase * step, (FSW_LEN + LICH_LEN) * sps, b.bt.start[i], b.bt.end[i])
        ph, sym, err = t.phase[ok], t.sym[ok], t.err[ok]
        k = _cap(err)
        sel.append((ph[k], sym[k]))
    n = np.array([len(p) for p, _ in sel])
    blk = np.zeros((0, NEAR[0] + FRAME))
    if n.sum():
        blk = fr.fetch(s.windows(np.repeat(np.arange(b.B), n), np.concatenate([p for p, _ in sel]), np.concatenate([q for _, q in sel]) - NEAR[0], NEAR[0] + FRAME))[0]
    out, c = [], np.concatenate([[0], np.cumsum(n)])
    for i, (ph, sym) in enumerate(sel):
        st, en = b.bt.start[i], b.bt.end[i]
        n_win = n_windows(st, en, sps, PHASES, FSW_LEN + LICH_LEN)
        out.append((frames_of_windows(name, ph, sym, blk[c[i]: c[i + 1]], st, en) if n[i] else [], n_win))
    return out


def frames_of_windows(name: str, ph, sym, blk, start, end) -> list[dict]:
    """The frames among the windows that hold the sync word (host): blk (H, NEAR[0] + 192) soft symbols (Hz), from NEAR[0] symbols before
    each. One dict per frame: place, errors, deviation, payload statistics, and its 192 symbols under "_soft" (NaN outside the burst)."""
    m = MODES[name]
    sps, step = m["sps"], m["sps"] // PHASES
    sample = sym * sps + ph * step
    bi = np.maximum(np.searchsorted(start, sample, side="right") - 1, 0)
    t = sample[:, None] + sps * np.arange(-NEAR[0], FRAME)[None, :]
    blk = np.where((t >= np.asarray(start)[bi][:, None]) & (t + sps <= np.asarray(end)[bi][:, None]), blk, np.nan).astype(np.float64)
    body = blk[:, NEAR[0]:]
    lo, hi = _limits(m)
    a = np.abs(body[:, : FSW_LEN + LICH_LEN])
    outer = (a > lo) & (a < hi)
    e_fsw = ((body[:, :FSW_LEN] < 0) != (FSW_SIGN[None, :] > 0)).sum(axis=1) + (outer[:, :FSW_LEN] != (FSW_OUTER[None, :] > 0)).sum(axis=1)
    err = e_fsw + (~outer[:, FSW_LEN:]).sum(axis=1)
    p = fec.FSW_SYMBOLS.astype(np.float64)
    unit = (body[:, :FSW_LEN] * p[None, :]).sum(axis=1) / (p * p).sum()        # Hz of a +1 symbol
    good = np.flatnonzero((err <= MAX_ERR) & (e_fsw <= FSW_MAX_ERR) & (3 * unit >= DEV_TOL[0] * m["dev"]) & (3 * unit <= DEV_TOL[1] * m["dev"]))
    out: list[dict] = []
    group: list[int] = []
    for j in list(good[np.argsort(sample[good], kind="stable")]) + [-1]:
        if group and (j < 0 or sample[j] - sample[group[0]] >= FSW_LEN * sps):
            g = np.asarray(group)
            best = g[err[g] == err[g].min()]
            i = int(best[len(best) // 2])
            near = np.r_[blk[i, : NEAR[0]], body[i, FSW_LEN + LICH_LEN: FSW_LEN + LICH_LEN + NEAR[1]]]
            near = near[~np.isnan(near)]
            pay = body[i, FSW_LEN + LICH_LEN:]
            pay = pay[~np.isnan(pay)]
            out.append({"mode": name, "sample": int(sample[i]), "tenth": int(sym[i] * PHASES + ph[i]), "burst": int(bi[i]), "n_err": int(err[i]),
                        "unit_hz": float(unit[i]), "n_near": len(near), "n_out": int((np.abs(near) >= 2.0 * unit[i]).sum()), "n_pay": len(pay),
                        "n_neg": int((pay < 0).sum()), "_soft": body[i]})
            group = []
        if j >= 0:
            group.append(int(j))
    return _drop_copies(out)


def _drop_copies(frames: list[dict]) -> list[dict]:
    """Without the frames whose payload signs repeat an earlier frame's (COPY_SHARE of the symbols both have)."""
    kept: list[dict] = []
    signs: list[np.ndarray] = []
    for h in frames:
        x = h["_soft"][FSW_LEN + LICH_LEN:]
        s = np.where(np.isnan(x), 0.0, np.sign(x))
        copy = False
        if signs:
            S = np.stack(signs)
            both = (S != 0) & (s[None, :] != 0)
            n = both.sum(axis=1)
            copy = bool(((n >= 40) & (((S == s[None, :]) & both).sum(axis=1) >= COPY_SHARE * n)).any())
        if not copy:
            kept.append(h)
            signs.append(s)
    return kept


# ------------------------------------------------------------------------------------------ the bound
def levels_of(frames: list[dict]) -> tuple[float, float]:
    """(q, r): what an outer magnitude and a sign match with by chance in these frames' own payload (module docstring)."""
    n, k = sum(h["n_near"] for h in frames), sum(h["n_out"] for h in frames)
    q = 1.0 if n < 16 else min(max(k / n - 0.5 / math.sqrt(n), 0.5), 1.0)
    n, k = sum(h["n_pay"] for h in frames), sum(h["n_neg"] for h in frames)
    r = 1.0 if n < 16 else min(max(max(k / n, 1 - k / n) - 0.5 / math.sqrt(n), 0.5), 1.0)
    return q, r


@lru_cache(maxsize=4096)
def window_log10_p(max_err: int, q: float = 0.5, r: float = 0.5) -> float:
    """log10 P(a window's 28 fixed bits have at most max_err errors, at most FSW_MAX_ERR of them in the sync word): 10 signs that match with
    r, 16 outer magnitudes with q (8 of them the LICH's), 2 inner ones with max(1 - q, 1/2)."""
    def dist(groups):
        d = np.array([1.0])
        for n, p in groups:
            d = np.convolve(d, [math.comb(n, e) * (1 - p) ** e * p ** (n - e) for e in range(n + 1)])
        return d
    w, lich = dist([(10, r), (8, q), (2, max(1 - q, 0.5))]), dist([(8, q)])
    tot = sum(float(w[a]) * float(lich[: max_err - a + 1].sum()) for a in range(min(max_err, FSW_MAX_ERR) + 1))
    return math.log10(max(tot, 1e-300))


def grid(frames: list[dict]) -> list[int]:
    """Indices of the largest set of frames of one mode on one grid of 192 symbols (+-GRID_TOL tenths)."""
    best: list[int] = []
    P = FRAME * PHASES
    for a in frames:
        d = [(b["tenth"] - a["tenth"]) if b["mode"] == a["mode"] else None for b in frames]
        mem = [i for i, x in enumerate(d) if x is not None and abs(x - P * round(x / P)) <= GRID_TOL]
        if len(mem) > len(best):
            best = mem
    return best


def bound_of(frames: list[dict], search: dict) -> float | None:
    """The bound of the module docstring over these frames (dicts with mode, tenth, n_err) and a search of this size; None below MIN_FRAMES
    on a grid."""
    best = None
    q, r = float(search.get("q", 1.0)), float(search.get("r", 1.0))
    ln = math.log10(max(float(search.get("n", 1)), 1.0))
    for e in range(1, MAX_ERR + 1):
        fs = [h for h in frames if h["n_err"] <= e]
        g = grid(fs)
        k = len(g)
        if k < MIN_FRAMES:
            continue
        lp = window_log10_p(e, q, r)
        slots = max(1.0, math.ceil(float(search.get("tenths_" + fs[g[0]]["mode"], 0)) / (FRAME * PHASES)))
        v = ln + lp + (k - 1) * (math.log10(slots * (2 * GRID_TOL + 1)) + lp) - math.lgamma(k) / math.log(10) + math.log10(MAX_ERR)
        best = v if best is None else min(best, v)
    return None if best is None else min(0.0, best)


# ------------------------------------------------------------------------------------------ events
def frame_event(fe: FskFront, h: dict, fc: float, **kw):
    """The event of one frame: its 192 symbols (to the end of its burst), on its burst's carrier."""
    m = MODES[h["mode"]]
    a = h["sample"]
    b = min(a + FRAME * m["sps"], int(fe.end[h["burst"]]) if h["burst"] < len(fe.end) else fe.n)
    f = fc + float(fe.f_off) + (float(fe.dc[h["burst"]]) if h["burst"] < len(fe.dc) else 0.0)
    return span_event(a / fe.fs, max(b, a + 1) / fe.fs, f, m["width"], kw.pop("kind", "frame"), **kw)


class NxdnVerifier(fr.DeviceRows, Verifier):
    """NXDN: frame sync word and LICH fill bits on the 192-symbol frame, 4-level FSK at 2400 or 4800 sym/s."""

    waveform_id = WAVEFORM_ID
    name = "NXDN (4800 / 9600 bit/s 4-level FSK)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.1
    signature = (f"frame sync word CDF59 (<= {FSW_MAX_ERR} of 20 bit errors) with the 8 outer symbols of the LICH (<= {MAX_ERR} of 28 in all) every 192 symbols at 2400 or "
                 "4800 sym/s, 4-level FSK of outer deviation 1050 or 2400 Hz")
    false_alarm = ("union bound over the 18-symbol windows inside the bursts x 10 phases x 2 rates: 3 (N p) (M p)^(k-1) / (k-1)! for k >= 2 frames on one "
                   "192-symbol grid (+-0.4 symbol), p from the outer share and the sign share measured in the frames' own payload (10^-8.0 a window at <= 1 "
                   "error, 4 levels); frames whose payload repeats an earlier one count once")
    sources = ("NXDN TS 1-A v1.3 3.3, 3.5, 4.3, 4.4.4, 4.5.3, 4.6", "MMDVMHost NXDNDefines.h", "dsd-fme nxdn_frame.c")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the symbol rate: 4K00F1E at 2400, 8K30F1E at 4800 sym/s", FRAMES, "frames of 40 or 80 ms", join_s=0.085)
    occupied_hz = 8.3e3
    search_constants = ("q", "r")
    row_bytes_factor = 12.0
    extra_try = True                  # it shares its records with P25 and DMR: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        return bound_of([dict(e.stats) for e in events], search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        bs = front_end_rows(X, nv, fs)
        found = {name: search_rows(b, name) for name, b in bs.items()}
        return [self._result({name: b.row(i) for name, b in bs.items()}, {name: f[i] for name, f in found.items()}, rows[i].fc) for i in range(len(rows))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fes = front_ends(iq, fs)
        return self._result(fes, {name: search(fe, name) for name, fe in fes.items()}, fc)

    def _result(self, fes: dict, found: dict, fc: float):
        frames = [h for name in MODES for h in found[name][0]]
        q, r = levels_of(frames)
        size = {"n": int(sum(n for _, n in found.values())), "q": round(q, 4), "r": round(r, 4),
                **{"tenths_" + name: int(fes[name].n * PHASES // m["sps"]) for name, m in MODES.items()}}
        lp = window_log10_p(MAX_ERR, size["q"], size["r"])
        g = grid(frames)
        on = [frames[i] for i in g]
        events = [frame_event(fes[h["mode"]], h, fc, log10_p=lp, stats={k: h[k] for k in ("mode", "tenth", "n_err")}) for h in frames]
        pfa = self.bound_events(events, size)
        mode = on[0]["mode"] if on else None
        meas = {"frames": len(frames), "on_grid": len(on), "mode": mode, "windows": size["n"], "outer_fraction": size["q"], "sign_share": size["r"],
                "window_log10_p": round(lp, 2), "sync_errors": [h["n_err"] for h in on[:16]]}
        if on:
            fe = fes[mode]
            meas["carrier_offset_hz"] = round(float(fe.f_off) + float(np.mean([fe.dc[h["burst"]] for h in on])))
            meas["deviation_hz"] = round(3 * float(np.median([h["unit_hz"] for h in on])))
            d = (on[-1]["tenth"] - on[0]["tenth"]) / PHASES
            if d:
                meas["symbol_rate_hz"] = round(MODES[mode]["rate"] * round(d / FRAME) * FRAME / d, 1)
        if len(on) >= MIN_FRAMES:
            ev = (f"{len(on)} NXDN frames of {MODES[mode]['rate']:.0f} sym/s on one 192-symbol grid (sync word and LICH fill, <= {MAX_ERR} of 28 bits wrong), deviation "
                  f"{meas['deviation_hz']} Hz, {size['n']} windows, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no two NXDN frames on one grid ({len(frames)} single syncs in {size['n']} windows)"
        return self.result(pfa, score=float(len(on)), evidence=ev, measurements=meas,
                           handoff={"mode": mode, "windows": size["n"], "hit_log10_p": lp, "_frames": on, "_fronts": fes}, events=events, search=size)


VERIFIER = NxdnVerifier()
