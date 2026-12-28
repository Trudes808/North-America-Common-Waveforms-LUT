"""Satellite digital audio radio, 2320-2345 MHz: the frequency plan, the published numerologies, and the search for what repeats in them.

There is no public air-interface document. Every constant is one a public source states:
  [P]  US 8,260,192 B2 / WO 2008/121413 (Sirius XM, "interoperable satellite radio receivers"): text and figures 5-8, 10, 12
  [O]  US 9,036,720 B2 (Sirius XM, overlay modulation): 1275 physical frames of 1024 symbols, 2.878676471 transmission frames a second
  [D]  arXiv 2609.09393 (Defence R&D Canada, 2026), table I: symbol rates, excess bandwidth, preamble rate, and the XM preamble's rate MEASURED on a satellite
  [F]  FCC 10-82 par. 5 and FCC 07-215 (repeater blocks), FCC public notice DOC-288552A1 (Sirius carriers 2320.0-2324.5 and 2328.0-2332.5 MHz, 4M50G7E), FCC DA 01-699
       as quoted by a survey (XM centres), NAB statement of 2007-03-16 (widths)

Terrestrial repeaters (multicarrier, differential QPSK), a cyclic prefix in front of every symbol:
  Sirius  2326.25 MHz: 1002 carriers of 4.0001 kHz, Tu = 250.0 us, guard 22.46 us, 1275 symbols a transmission frame of 347.4 ms         [P]; symbol rate also [O]
  XM      2337.490 and 2340.020 MHz: 637 carriers of 3.8938 kHz each, Tu = 256.82 us, guard 53.55 us, 23 symbols and a synchronisation
          sequence of 61.54 us in 7.2 ms                                                                                                   [P] alone
Satellites (single carrier, QPSK, root raised cosine), a training sequence that comes back at a fixed interval:
  Sirius  2322.293 and 2330.207 MHz: 3.7584 Msym/s, excess 0.20, 24 symbols in every 1024                                                 [P] [O] [D]
  XM      2333.465, 2335.305, 2342.205, 2344.045 MHz: 1.64 Msym/s, excess 0.15, 32 symbols in every 3456 (205 in 432 ms)                  [P] [D]

search(x, fs, f)   the products y(n) y*(n + lag) of a row (whitened, at the published rate), summed over the repeated part of every symbol or frame and
divided by the energies of its two stretches: r_j, one number of size <= 1 a symbol, so one loud burst is one symbol and counts as one. From each r_j goes the mean
of the same sums taken elsewhere in that symbol, b_j: what repeats after `lag` everywhere (a tone, noise of that period) cancels. Without a common repeated part they point
anywhere: P(|sum (r - b)|^2 / sum (|r|^2 + |b|^2) > e) = exp(-e), times every start of the grid (every sample of one period). Nothing else is chosen: place, rate and lag are published.
That takes the symbols for independent. A signal that comes back every few milliseconds shows them the same chance again and again, so a figure that would count is divided by what the same sums
give on this very row at 32 other distances (`beside`, core.dsp.elsewhere): 1 for noise and for a station.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atsc3.bootstrap import whitened
from .backend import to_host, xp_of
from .dsp import elsewhere

WINDOW_S = 0.25                                     # one stretch: 20 ppm of clock move the grid by 41 of Sirius' 184 guard samples
LOG10_FLOOR = -300.0                                # no smaller figure is stated
FLAT = 0.1                                          # the line needs a flat band: its median step of 2 kHz holds this much of the mean (0.8 for a carrier; lines of a comb leave less)
SURROUND_HZ = 10e3                                  # of the symbol-rate line: holds the neighbours of a comb of 3670 Hz (a signal that repeats with the frame)
DOUBT = 1.0                                         # log10: a figure below this is held against other distances
LAGS = elsewhere.lags(32, 40, 900)                  # samples from the format's own
FAINT = 1e-7                                        # as core.atsc3.body: one narrow line alone in the band is no multicarrier signal


@dataclass(frozen=True)
class Format:
    """One published numerology. Lengths in samples of `rate`."""
    name: str
    rate: float
    lag: int                                        # from a sample to its copy
    part: int                                       # length of what is repeated
    period: int                                     # symbol (frame of the single carriers)
    band_hz: float                                  # what the signal occupies
    group: int = 1                                  # symbols between two insertions ...
    insert: float = 0.0                             # ... of this many samples
    symbol_rate_hz: float = 0.0                     # single carriers
    elsewhere: int = 4                              # places in a symbol taken for the background

    @property
    def cycle(self) -> float:
        """Samples after which the grid is itself again."""
        return self.group * self.period + self.insert


RATE_S, RATE_X = 8_192_137.5, 7_974_405.577         # [P]: 2048 samples in Tu
SIRIUS_T = Format("Sirius terrestrial", RATE_S, 2048, 184, 2232, 1003 * RATE_S / 2048, elsewhere=8)
XM_T = Format("XM terrestrial", RATE_X, 2048, 427, 2475, 637 * RATE_X / 2048, 23, 7.2e-3 * RATE_X - 23 * 2475)
SIRIUS_S = Format("Sirius satellite", 2 * 3.7584e6, 2048, 48, 2048, 1.20 * 3.7584e6, symbol_rate_hz=3.7584e6, elsewhere=16)
XM_S = Format("XM satellite", 2 * 1.64e6, 6912, 64, 6912, 1.15 * 1.64e6, symbol_rate_hz=1.64e6, elsewhere=32)

TERRESTRIAL = ((2326.25e6, SIRIUS_T), (2337.49e6, XM_T), (2340.02e6, XM_T))
SATELLITE = ((2322.293e6, SIRIUS_S), (2330.207e6, SIRIUS_S), (2333.465e6, XM_S), (2335.305e6, XM_S), (2342.205e6, XM_S), (2344.045e6, XM_S))
NEAR_HZ = 100e3                                     # a cut whose centre lies this close to a planned one is that channel


def formats_at(fc: float, plan) -> list[Format]:
    """The numerology of the channel at fc; both where fc is on none (a cut from outside the plan pays for two)."""
    near = [f for c, f in plan if abs(c - fc) <= NEAR_HZ]
    return near[:1] or list(dict.fromkeys(f for _, f in plan))


def centres_in(em, plan) -> list[float]:
    """The channels a detector's box covers by half, or that hold at least half of a box of 1 MHz or more; nearest first."""
    lo, hi = em.fc - 0.5 * em.bw, em.fc + 0.5 * em.bw
    out = []
    for c, f in plan:
        both = min(hi, c + 0.5 * f.band_hz) - max(lo, c - 0.5 * f.band_hz)
        if both >= 0.5 * f.band_hz or (em.bw >= 1e6 and both >= 0.5 * em.bw):
            out.append(c)
    return sorted(out, key=lambda c: abs(c - em.fc))


def least_s(f: Format) -> float:
    """The shortest cut the search says anything about: 24 symbols."""
    return (24 * f.period + f.lag + f.insert * (24 // f.group)) / f.rate


def _grid(y, e, lag: int, f: Format, k: float, cycles: int, xp, every: int = 1):
    """The sums of `search` at one distance: (step, w = |sum (r - b)|^2, the sum, its spread), the last three functions of a slice of grid starts; and the number of starts."""
    n = y.shape[1]
    L = n - lag - f.part
    p = y[:, : n - lag] * xp.conj(y[:, lag:])
    c = xp.concatenate([xp.zeros((len(y), 1)), xp.cumsum(p.astype(xp.complex128), axis=1)], axis=1)
    step = max(1, f.part // 16)
    at = xp.arange(0, L, step)
    r = (c[:, at + f.part] - c[:, at]) / xp.sqrt(xp.maximum((e[:, at + f.part] - e[:, at]) * (e[:, at + lag + f.part] - e[:, at + lag]), 1e-30))
    m = r.shape[1]
    turn = int(round(f.period * k / step))
    back = xp.zeros_like(r)
    for q in range(1, f.elsewhere + 1):                                          # the same symbol on; a symbol back at the end of the row
        s = int(round(f.period * k * q / (f.elsewhere + 1) / step))
        back[:, : m - s] += r[:, s:]
        back[:, m - s:] += r[:, m - s - turn + s: m - turn + s]
    back /= f.elsewhere
    size = xp.abs(r) ** 2 + xp.abs(back) ** 2                                     # what the difference spreads by when neither has a direction; near 2 where all repeats
    raw, r = r, r - back
    j = xp.asarray(np.round((np.arange(cycles)[:, None] * f.cycle + np.arange(f.group)[None] * f.period).ravel() * k / step).astype(np.int64))
    starts = xp.arange(0, int(f.cycle * k / step), every)

    def sums(part_of: slice):
        o = starts[part_of]
        i = xp.minimum(o[None] + j[:, None], m - 1)
        s = r[:, i].sum(axis=1)
        return o, s, size[:, i].sum(axis=1)

    def bare(part_of: slice):
        """(sum r, sum |r|^2), nothing taken off."""
        q = raw[:, xp.minimum(starts[part_of][None] + j[:, None], m - 1)]
        return q.sum(axis=1), (xp.abs(q) ** 2).sum(axis=1)
    sums.bare, sums.starts = bare, starts
    return step, len(starts), sums


def beside(y, e, f: Format, k: float, cycles: int, found):
    """(B,) what the figure of `search` has to be divided by for each row: the same figure at LAGS other distances, and at its own away from the grid start `found` (B,) (core.dsp.elsewhere)."""
    xp = xp_of(y)
    figures = []
    for d in LAGS:
        lag = f.lag + d
        fit = min(cycles, int((y.shape[1] - lag - f.part - (f.group - 1) * f.period * k) / (f.cycle * k)))
        every = max(1, int(f.cycle * k / max(1, f.part // 16)) // 512)
        step, count, sums = _grid(y, e, lag, f, k, fit, xp, every)
        parts = [sums(slice(a, a + 256)) for a in range(0, count, 256)]
        figures.append(xp.concatenate([xp.abs(s) ** 2 / xp.maximum(spread, 1e-30) for _, s, spread in parts], axis=1))
    step, count, sums = _grid(y, e, f.lag, f, k, cycles, xp, every)
    own, spread = (xp.concatenate(v, axis=1) for v in zip(*[sums.bare(slice(a, a + 256)) for a in range(0, count, 256)]))
    # places a grid start shares symbols with the one found: every symbol of a group that is not evenly spaced
    period = f.period * k / step
    away = elsewhere.away_from(sums.starts, found, 1.5 * f.part / step + 1, period if f.group == 1 else f.cycle * k / step)
    for q in range(1, f.group):
        for sign in (1, -1):
            away &= elsewhere.away_from(sums.starts, found + sign * q * period, 1.5 * f.part / step + 1, f.cycle * k / step)
    return elsewhere.divisor(figures, math.log(f.cycle * len(LAGS)), (own, spread, away, 0.7 * f.period / f.part))


def search(x, fs: float, f: Format) -> list[dict]:
    """Every row of (B, N): {"log10_p" (grid starts counted), "symbols", "coherence" (mean r: signal over signal and noise), "t0_s" (start of the grid),
    "cfo_hz" (modulo 1 / lag), "span_s", "log10_hyp", "dependent" (what the figure was divided by: 1 for independent samples, None where nothing was found)}."""
    xp = xp_of(x)
    y, rate, part = whitened(x[:, : int(WINDOW_S * fs)], fs, f.band_hz, f.rate, background=True)
    B, n = y.shape
    k = rate / f.rate                                                            # 1 to some parts in a million (the transform lengths)
    L = n - f.lag - f.part
    cycles = int((L - (f.group - 1) * f.period * k) / (f.cycle * k))
    hyp = math.log10(f.cycle)
    if cycles * f.group < 16:
        return [{"log10_p": 0.0, "log10_hyp": hyp, "symbols": 0} for _ in range(B)]
    e = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(xp.abs(y).astype(xp.float64) ** 2, axis=1)], axis=1)
    step, count, sums = _grid(y, e, f.lag, f, k, cycles, xp)
    best = xp.zeros(B) - 1.0
    keep = xp.zeros((B, 3), dtype=xp.complex128)                                  # (start, sum, spread)
    b = xp.arange(B)
    for part_of in range(0, count, 256):
        o, s, spread = sums(slice(part_of, part_of + 256))
        w = xp.abs(s) ** 2
        a = xp.argmax(w, axis=1)                                                 # the largest sum: where the background alone meets the copy the ratio is as good and the sum is not
        better = w[b, a] > best
        keep = xp.where(better[:, None], xp.stack([o[a].astype(xp.complex128), s[b, a], spread[b, a].astype(xp.complex128)], axis=1), keep)
        best = xp.where(better, w[b, a], best)
    best = best / xp.maximum(keep[:, 2].real, 1e-30)
    best = xp.where(part >= FAINT, best, 0.0)
    top = to_host(xp.concatenate([best[:, None].astype(xp.complex128), keep], axis=1))
    by = np.ones(B)
    ask = np.flatnonzero(-top[:, 0].real / math.log(10) + hyp < -DOUBT)          # what might be shown is held against the row's own figure at other distances
    if len(ask):
        by[ask] = beside(y[xp.asarray(ask)], e[xp.asarray(ask)], f, k, cycles, keep[xp.asarray(ask), 0].real)
    out = []
    for i, (e1, o1, s1, _) in enumerate(top):
        out.append({"log10_p": min(0.0, max(-float(e1.real) / float(by[i]) / math.log(10) + hyp, LOG10_FLOOR)), "log10_hyp": hyp, "symbols": cycles * f.group, "coherence": float(abs(s1)) / (cycles * f.group),
                    "t0_s": float(o1.real) * step / rate, "cfo_hz": -float(np.angle(s1)) / (2 * math.pi * f.lag / rate), "span_s": n / rate,
                    "dependent": round(float(by[i]), 2) if i in ask else None})
    return out


def line(x, fs: float, f: Format, width_hz: float = 100.0) -> list[dict]:
    """The symbol-rate line of a single carrier: the spectrum of |y|^2 at the published rate +-width_hz (40 ppm), over the mean of the 20 kHz around it (the line's own
    cells left out). {"log10_p", "ratio", "offset_hz"}: exp(-ratio) times the cells looked at, doubled for the taper-free transform's half cells."""
    import scipy.fft as sf
    xp = xp_of(x)
    if xp is not np:
        import cupyx.scipy.fft as sf                 # noqa: F811
    y, rate, part = whitened(x[:, : int(WINDOW_S * fs)], fs, f.band_hz, 1.5 * f.rate, background=True)
    n = y.shape[1]
    z = xp.abs(y) ** 2
    t = (xp.arange(n) + 0.5) / n
    z = (z - z.mean(axis=1, keepdims=True)) * (0.5 - 0.5 * xp.cos(2 * math.pi * t))
    Z = xp.abs(sf.fft(z.astype(xp.complex64), axis=1)) ** 2
    c, h, w = int(round(f.symbol_rate_hz / rate * n)), int(SURROUND_HZ / rate * n), max(1, int(width_hz / rate * n))
    if h < 8 * w or c + h >= n // 2:
        return [{"log10_p": 0.0, "ratio": 0.0} for _ in range(len(x))]
    S = to_host(Z[:, c - h: c + h + 1] * (part >= FLAT)[:, None]).astype(np.float64)
    out = []
    for s in S:
        rest = np.concatenate([s[: h - w - 3], s[h + w + 4:]])
        k = int(np.argmax(s[h - w: h + w + 1]))
        q = float(s[h - w + k] / max(rest.mean(), 1e-30))
        q = min(q, float(s[h - w + k] / max(rest.max(), 1e-30)) * math.log(len(rest)))       # other lines as high beside it: a comb, not a symbol rate
        out.append({"log10_p": min(0.0, max(-q / math.log(10) + math.log10(2 * (2 * w + 1)), LOG10_FLOOR)), "ratio": q, "offset_hz": (k - w + c) * rate / n - f.symbol_rate_hz})
    return out


class PlanRows:
    """What the two verifiers of the band share (mixed into stage2_verify.base.Verifier): the channels a box covers, one search a row at the numerology of its channel,
    the bound, the result. Each sets `plan` and `what`, and may add to `look`."""

    plan: tuple = ()
    what = ""

    def centres(self, em, cand=None):
        return centres_in(em, self.plan)

    def channel_summary(self, r):
        return {k: (r.measurements or {}).get(k) for k in ("system", "snr_db")}

    def bound_events(self, events, search):
        """The best channel's bound, the channels tried paid for."""
        ps = [e.log10_p for e in events if e.log10_p is not None]
        return min(0.0, min(ps) + math.log10(max(float(search.get("channels", 1)), 1.0))) if ps else None

    def verify_iq(self, iq, fs, fc):
        return self.rows_of(iq[None], fs, [fc])[0]

    def verify_rows(self, X, fs, rows):
        out: list = [None] * len(rows)
        groups: dict = {}
        cap = int(WINDOW_S * fs)
        for i, row in enumerate(rows):
            n = min(int(row.n_valid or len(X[i])), cap)
            groups.setdefault((n, tuple(formats_at(row.fc, self.plan))), []).append(i)
        for (n, _), ids in groups.items():
            xp = xp_of(X[ids[0]])
            for i, r in zip(ids, self.rows_of(xp.stack([X[i][:n] for i in ids]), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def rows_of(self, x, fs, fcs):
        """Rows whose channels share their numerologies."""
        tries = [(f, self.look(x, fs, f)) for f in formats_at(fcs[0], self.plan)]
        out = []
        for i, fc in enumerate(fcs):
            f, r = min(((f, rs[i]) for f, rs in tries), key=lambda t: t[1]["log10_p"])
            out.append(self.report(f, r, fc, min(0.0, r["log10_p"] + math.log10(len(tries)))))
        return out

    def look(self, x, fs, f):
        return search(x, fs, f)

    def report(self, f, r, fc, lp):
        c = min(r.get("coherence", 0.0), 0.999)
        m = {"system": f.name, "symbols": r["symbols"], "coherence": round(c, 4), "log10_hypotheses": round(r["log10_hyp"], 2), **{k: r[k] for k in ("log10_line", "log10_training") if k in r}}
        if lp <= -4.0:
            if r.get("log10_training", lp) <= -4.0:                                  # (only the repeated part measures these)
                m.update({"snr_db": round(10 * math.log10(max(c, 1e-6) / (1 - c)), 1), "cfo_hz": round(r["cfo_hz"], 1)})
            m.update({"symbol_us": round(f.period / f.rate * 1e6, 3),
                      "useful_us": round(f.lag / f.rate * 1e6, 3), **{k: r[k] for k in ("how", "rate_offset_hz") if k in r}})
        text = (f"{f.name}: {r.get('how', self.what)}, {r['symbols']} symbols or frames, coherence {c:.3f}" if lp <= -4.0 else f"no {self.what} of {f.name}") + f", log10 Pfa {lp:.1f}"
        ev = self.window_event(fc, 0.0, r.get("span_s", 0.0), log10_p=lp)
        ev.f_lo, ev.f_hi = fc - 0.5 * f.band_hz, fc + 0.5 * f.band_hz
        return self.result(lp, score=float(np.clip(-lp, 0, 400)), evidence=text, measurements=m, events=[ev], search={"channels": 1},
                           handoff={"system": f.name, "t0_s": r.get("t0_s"), "cfo_hz": r.get("cfo_hz")})

