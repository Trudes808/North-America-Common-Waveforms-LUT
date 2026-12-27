"""Short 2-level FSK packets of several rates in one channel cut (Z-Wave, IEEE 802.15.4 SUN FSK), on NumPy or CuPy.

    st = state(X, nv, fs, plan)                      # rows X of lengths nv: bursts, each on its own carrier; soft symbols per mode
    hits = find(st, patterns)                        # per row: windows that hold a known bit pattern, inside the bursts
    vals = read(st, [(row, mode, sample, n), ...])   # soft symbols of packets, one transfer

What differs from `fsk.fsk_front_end`: devices of one band hop or have crystals of their own, so every burst is brought to its own carrier (the phase of
its lag-1 product) before the narrow filter of a mode, instead of all bursts to one; and one record is read at several symbol rates (`Mode`), whose common multiple is the
rate of the front end. Soft symbols are means of the discriminator over a whole symbol, at `phases` places a symbol, minus the midpoint of the
burst's 5th and 95th percentiles; positive = the higher tone.

`read` follows the sender's clock in long packets: the places of the symbols are laid out for the clock errors DRIFTS and the one with the widest eye in its second
half is kept (a choice made on magnitudes; it costs the check nothing).

The device path is one pass over all rows (the kernels of `fsk_rows`), the host path the same steps row by row; both end in the same host tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..backend import on_gpu, to_host, xp_of
from . import fsk_rows as fr
from .bursts import find_segments
from .correlate import hard_pattern_search
from .fm import inst_freq
from .fsk import in_bursts, lowpass
from .resample import resample_to

DRIFT_FROM = 1200                                   # symbols from which a packet's clock error is looked for
DRIFTS = tuple(v * 1e-6 for v in (0, 20, -20, 40, -40, 60, -60))
MAX_HITS = 4096


@dataclass(frozen=True)
class Mode:
    name: str
    sps: int                       # samples per symbol at the plan's rate
    phases: int                    # places per symbol searched (divides sps)
    cut: float                     # channel filter (Hz, one side)

    @property
    def step(self) -> int:
        return self.sps // self.phases


@dataclass(frozen=True)
class Plan:
    fs: float
    modes: tuple
    pre_cut: float
    smooth_s: float = 0.1e-3
    min_len_s: float = 1.5e-3
    gap_s: float = 0.5e-3          # frames of one exchange are at least 1 ms apart
    margin_db: float = 5.0
    lag_piece: int = 0             # samples of a burst summed by one GPU thread for its carrier (0: all of it; a line that is always on makes a burst of a second)

    def mode(self, name: str) -> Mode:
        return next(m for m in self.modes if m.name == name)


PREAMBLE_S = 10e-3                  # no longer preamble than this is taken for a frame's own


@dataclass
class State:
    plan: Plan
    fs: float
    n: np.ndarray                  # samples per row
    start: list                    # per row, host
    end: list
    f0: list                       # per row: each burst's carrier (Hz from the cut's centre)
    soft: dict                     # mode -> (B, P, S) soft symbols (Hz)
    n_sym: dict                    # mode -> (B,)
    dc: dict = field(default_factory=dict)      # mode -> per row: the midpoint removed from each burst

    def carrier(self, row: int, mode: str, burst: int) -> float:
        return float(self.f0[row][burst]) + float(self.dc[mode][row][burst])

    def on_air(self, row: int, burst: int, t0: float, t1: float, f: float, width_hz: float) -> tuple:
        """Event.emission of a frame known from t0 to t1 (s): from the start of its burst, its whole preamble as well, to the burst's end; where the burst reaches PREAMBLE_S
        beyond the frame it is more than this frame (a line that is always on, a row of beams), and the frame's own edge stands."""
        a, b = int(self.start[row][burst]) / self.fs, int(self.end[row][burst]) / self.fs
        return (a if 0 <= t0 - a <= PREAMBLE_S else t0, b if 0 <= b - t1 <= PREAMBLE_S else t1, f - 0.5 * width_hz, f + 0.5 * width_hz)

    def windows(self, row: int, mode: Mode, n: int) -> int:
        """Windows of n symbols inside the row's bursts, over the phases of a mode."""
        return int(np.maximum((self.end[row] - self.start[row]) // mode.sps - n + 1, 0).sum()) * mode.phases


# ------------------------------------------------------------------------------------------ front end
_MIX = r"""
    long long b = i / N, n = i - b * N;
    long long k = nacw_last_le(s, br[b], br[b + 1], n);
    if (k < br[b] || n >= e[k]) { z = complex<float>(0.0f, 0.0f); }
    else {
        double t = f[k] * (double)(n - s[k]);
        t -= floor(t);
        const double a = -6.283185307179586 * t;
        const complex<double> v = complex<double>(y[i].real(), y[i].imag()) * complex<double>(cos(a), sin(a));
        z = complex<float>((float)v.real(), (float)v.imag());
    }"""


def _device_state(X, nv, fs: float, plan: Plan) -> State:
    import cupy as cp
    y, n, fs1 = fr.resample_rows(X, nv, fs, plan.fs)
    y = fr.lowpass_rows(y, n, fs1, plan.pre_cut)
    bt = fr.segments_rows(y, n, fs1, plan.smooth_s, plan.min_len_s, margin_db=plan.margin_db, gap_s=plan.gap_s)
    B, N, K = len(n), int(y.shape[1]), len(bt.s)
    s, e, pieces = bt.row * N + bt.s, bt.row * N + bt.e, None
    if plan.lag_piece and K:
        k = np.maximum(-(-(e - s) // plan.lag_piece), 1)
        pieces = np.concatenate([[0], np.cumsum(k)])[:-1]
        s = np.repeat(s, k) + (np.arange(int(k.sum())) - np.repeat(pieces, k)) * plan.lag_piece
        e = np.minimum(s + plan.lag_piece + 1, np.repeat(e, k))                # products of neighbours: each piece reaches one sample into the next
    Z = len(s)
    z = cp.empty(Z, dtype=cp.complex128)
    fr.kernel("packet_lag1", "raw complex64 y, raw int64 t, int64 K", "complex128 z", """
        double re = 0.0, im = 0.0;
        for (long long j = t[i]; j + 1 < t[K + i]; ++j) {
            const complex<float> u = y[j + 1], v = y[j];
            re += (double)(u.real() * v.real() + u.imag() * v.imag());
            im += (double)(u.imag() * v.real() - u.real() * v.imag());
        }
        z = complex<double>(re, im);""")(y, fr._i64(s, e), Z, z)
    z = cp.asnumpy(z)
    f0 = np.angle(z if pieces is None else np.add.reduceat(z, pieces)) / (2 * np.pi)
    br = np.searchsorted(bt.row, np.arange(B + 1)).astype(np.int64)
    ym = cp.empty((B, N), dtype=cp.complex64)
    fr.kernel("packet_mix", "raw complex64 y, raw int64 s, raw int64 e, raw int64 br, raw float64 f, int64 N", "complex64 z", _MIX, fr._LAST_LE)(
        y, fr._i64(bt.s), fr._i64(bt.e), fr._i64(br), cp.asarray(f0), N, ym)
    split = lambda v: [np.asarray(v[br[b]: br[b + 1]]) for b in range(B)]  # noqa: E731
    st = State(plan, fs1, n, bt.start, bt.end, split(f0 * fs1), {}, {})
    for m in plan.modes:
        c = fr.FskRows(None, fr.inst_freq_rows(fr.lowpass_rows(ym, n, fs1, m.cut), fs1), n, fs1, bt, np.zeros(B), [])
        c.y = ym
        lo, hi = c.burst_quantiles([5.0, 95.0])
        c.subtract((0.5 * (lo + hi)).astype(np.float32))
        s = fr.soft_rows(c.f, n, m.sps, m.step, whole=True)
        st.soft[m.name], st.n_sym[m.name], st.dc[m.name] = s.v, s.n_sym, c.dc
    return st


def _host_soft(f: np.ndarray, m: Mode) -> np.ndarray:
    """fsk_rows.soft_rows(whole=True) of one row: (phases, n_sym)."""
    c = np.concatenate([[0.0], np.cumsum(f, dtype=np.float64)])
    S = max((len(f) - m.sps) // m.sps, 0)
    at = np.arange(0, m.sps, m.step)[:, None] + m.sps * np.arange(S)[None, :]
    return ((c[at + m.sps] - c[at]) / m.sps).astype(np.float32)


def _host_state(x, fs: float, plan: Plan) -> State:
    y, fs1 = resample_to(np.asarray(x), fs, plan.fs, method="poly")
    y = lowpass(y, fs1, plan.pre_cut)
    s, e, k = find_segments(y, fs1, plan.smooth_s, plan.min_len_s, margin_db=plan.margin_db, gap_s=plan.gap_s)
    s, e = np.asarray(s)[: int(k)].astype(np.int64), np.asarray(e)[: int(k)].astype(np.int64)
    ym, f0 = np.zeros(len(y), dtype=np.complex64), np.zeros(len(s))
    for i, (a, b) in enumerate(zip(s, e)):
        z = (y[a + 1: b].astype(np.complex128) * np.conj(y[a: b - 1])).sum()
        f0[i] = np.angle(z) / (2 * np.pi)
        ym[a:b] = y[a:b] * np.exp(-2j * np.pi * f0[i] * np.arange(b - a))
    st = State(plan, fs1, np.array([len(y)]), [s], [e], [f0 * fs1], {}, {})
    for m in plan.modes:
        f = inst_freq(lowpass(ym, fs1, m.cut), fs1, same_length=True)
        g, dc = np.zeros(len(f), dtype=np.float32), np.zeros(len(s))
        for i, (a, b) in enumerate(zip(s, e)):
            q = np.percentile(f[a:b], [5.0, 95.0])
            dc[i] = np.float32(0.5 * (q[0] + q[1]))
            g[a:b] = f[a:b] - np.float32(dc[i])
        v = _host_soft(g, m)
        st.soft[m.name], st.n_sym[m.name], st.dc[m.name] = v[None], np.array([v.shape[1]]), [dc]
    return st


def state(X, nv, fs: float, plan: Plan) -> State:
    """The front end over rows (device arrays: all of them in one pass; host arrays: one row)."""
    if on_gpu(X[0]):
        return _device_state(X, np.asarray(nv, dtype=np.int64), fs, plan)
    if len(X) != 1:
        raise ValueError("the host path takes one row at a time")
    return _host_state(X[0][: int(nv[0])], fs, plan)


# ------------------------------------------------------------------------------------------ search
def find(st: State, patterns: dict, sep: int = 16) -> list[list[dict]]:
    """Per row, the windows inside a burst that hold a pattern: patterns {mode name: (bank (K, m) bits (1: the higher tone), most errors)}. One hit per `sep` symbols of a mode (the
    fewest errors, then the middle place). Host dicts {mode, sample, burst, pat, n_err} sorted by sample."""
    B = len(st.n)
    out: list[list[dict]] = [[] for _ in range(B)]
    for name, (bank, max_err) in patterns.items():
        m, v, ns = st.plan.mode(name), st.soft[name], st.n_sym[name]
        bank = np.asarray(bank, dtype=np.uint8)
        L = bank.shape[1]
        if int(ns.max(initial=0)) < L:
            continue
        if on_gpu(v):
            s = fr.SoftRows(v, ns, m.sps, m.step)
            t = fr.sync_hits(s, [s.plane("pos")], bank, max_err)
            rows = [(u.phase, u.sym, u.pat, u.err) for u in (t.of(b) for b in range(B))]
        else:
            hit, err = hard_pattern_search((v[0] > 0).astype(np.uint8), bank, max_err=max_err)
            ph, pt, sy = np.nonzero(hit)
            rows = [(ph, sy, pt, err[ph, pt, sy].astype(np.int64))]
        for b, (ph, sy, pt, err) in enumerate(rows):
            at = np.asarray(sy, dtype=np.int64) * m.sps + np.asarray(ph, dtype=np.int64) * m.step
            ok = in_bursts(at, L * m.sps, st.start[b], st.end[b])
            at, pt, err = at[ok], np.asarray(pt)[ok], np.asarray(err)[ok]
            if len(at) > MAX_HITS:
                k = np.sort(np.argsort(err, kind="stable")[:MAX_HITS])
                at, pt, err = at[k], pt[k], err[k]
            group: list[int] = []
            for j in list(np.argsort(at, kind="stable")) + [-1]:
                if group and (j < 0 or at[j] - at[group[0]] >= sep * m.sps):
                    g = np.asarray(group)
                    best = g[err[g] == err[g].min()]
                    i = int(best[len(best) // 2])
                    out[b].append({"mode": name, "sample": int(at[i]), "pat": int(pt[i]), "n_err": int(err[i]),
                                   "burst": int(np.searchsorted(st.start[b], at[i], side="right") - 1)})
                    group = []
                if j >= 0:
                    group.append(int(j))
    for h in out:
        h.sort(key=lambda x: (x["sample"], x["mode"]))
    return out


def _places(st: State, asks: list, drift: float) -> tuple[np.ndarray, np.ndarray]:
    """(flat index into the concatenated soft arrays, valid) of every asked symbol with a sender's clock off by `drift`."""
    base, c = {}, 0
    for name, v in st.soft.items():
        base[name] = c
        c += int(np.prod(v.shape))
    idx, ok = [], []
    for row, name, sample, n in asks:
        m, (_, P, S) = st.plan.mode(name), st.soft[name].shape
        k = np.arange(n, dtype=np.int64)
        t = int(sample) // m.step + k * m.phases + np.rint(k * m.phases * drift).astype(np.int64)      # in steps
        sy, ph = t // m.phases, t % m.phases
        good = (t >= 0) & (sy < int(st.n_sym[name][row]))
        idx.append(base[name] + (row * P + ph) * S + np.where(good, sy, 0))
        ok.append(good)
    return np.concatenate(idx), np.concatenate(ok)


def read(st: State, asks: list) -> list[np.ndarray]:
    """The soft symbols of [(row, mode, first sample, how many)] (float64 Hz, NaN outside the row), in one transfer."""
    if not asks:
        return []
    v0 = next(iter(st.soft.values()))
    xp = xp_of(v0)
    drifts = DRIFTS if any(a[3] >= DRIFT_FROM for a in asks) else DRIFTS[:1]
    I = [_places(st, asks, d) for d in drifts]
    flat = xp.concatenate([v.reshape(-1) for v in st.soft.values()]) if len(st.soft) > 1 else v0.reshape(-1)
    vals = to_host(flat[xp.asarray(np.stack([i for i, _ in I]))]).astype(np.float64)
    vals = np.where(np.stack([o for _, o in I]), vals, np.nan)
    out, c = [], 0
    for _, _, _, n in asks:
        w = vals[:, c: c + n]
        c += n
        j = 0
        if n >= DRIFT_FROM:
            e = np.nan_to_num(np.abs(w[:, n // 2:])).mean(axis=1)
            j = int(np.argmax(e > 0.999 * e.max()))           # the smallest clock error among equals
        out.append(w[j])
    return out
