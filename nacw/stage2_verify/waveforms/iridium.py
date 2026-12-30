"""Iridium downlink, signature: a burst at 25,000 symbols/s that begins with an unmodulated carrier (16 symbols at least) and the twelve symbols of the unique word on that carrier's own phase,
and goes on in QPSK.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); core/dsp/lead_word.py searches lead-in and word coherently. One row is one channel of the 41.667 kHz raster and is searched
over every carrier within half a channel of its centre: a satellite's Doppler (37 kHz at most) is nearly a channel, so rows side by side cover every carrier there can be, and the channel
number of a duplex burst is known to one only. The ring alert's is known: its neighbours are guard channels.

Bound: a hit must beat two alternatives, and the worse one counts.
    noise                              (1 - rho^2)^27 over samples x carriers searched: rho^2 is the share of the 28 known symbols' energy that lead-in and word explain
    another burst with a lead-in       its tone fixes carrier, phase and place; the twelve symbols behind it are four-valued by chance: C(12, e) 3^e / 4^12 with e of them wrong (one
                                       at most), over four places a lead-in and one lead-in every 5 ms
Bursts with the same symbols count once: a chance match sent again is no second one.
Any other QPSK of this rate would have to send the lead-in too: 4^-27, below both. Polarity: none is free, the lead-in gives it.
Held against what is not QPSK: the symbols behind the word lie on the four phases of the lead-in's carrier and use all four (a carrier keyed in two phases, an RFID reader's, falls into the word
by 2^-12 and not 4^-12: a fifth of the changes at least must be quarter turns, half are in QPSK data), they are not one tone, and the word fits as well as the lead-in's own noise lets it.
Kinds by form: 64 symbols of lead-in are a simplex burst, 16 a duplex one; the fixed words that open a paging or a time and location burst name those two (one source, so they add nothing to the
bound). Paging is counted and never read. Uplink bursts (another lead-in and word) are not searched for.
Sources: the "Iridium AMS(R)S technical specification" for ICAO, draft 1.1, 2.3.1 (90 ms frame, 20.32 and 8.28 ms), 2.3.2-2.3.4 (channels), 2.4.1 (25 ksym/s, root raised cosine 0.4, 31.5 kHz,
BPSK as a case of QPSK), 2.6 (414 channel bits a burst: preamble, unique word, link control word, payload); arXiv 2603.29766 (64 symbols of preamble, unique word 0x789 in BPSK);
muccc/gr-iridium (16 symbols on duplex channels, longest and shortest bursts; one source, a cross-check only).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import lead_word as lw
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "iridium"
RATE, ROLLOFF = 25000.0, 0.4
CHANNEL_HZ, FIRST_HZ, CHANNELS = 1e7 / 240, 1616e6 + 0.5e7 / 240, 252
SIMPLEX_HZ, RING_HZ = 1626e6, FIRST_HZ + 246 * 1e7 / 240             # 1626.270833 MHz
WIDTH_HZ = 31.5e3
REACH_HZ = 0.5 * CHANNEL_HZ + 500.0
WORD = np.array([(0x789 >> (11 - i)) & 1 for i in range(12)]) * 2      # quarter turns from the lead-in: 0 or 180 degrees
SHORT, LONG = 16, 64
KNOWN = np.concatenate([np.zeros(SHORT, int), WORD])
DATA_SHORT, DATA_LONG = 207 - 28, 508 - 76                            # symbols behind the word of 8.28 ms and 20.32 ms
DATA_MIN = 60
RHO2_MIN, GRID_MIN, LEAD_MIN = 0.65, 0.25, 0.5
AGREE_MIN, QUARTERS_MIN = 0.8, 0.2
LEADS_S = 5e-3
PAGING = np.array([0, 2, 0, 2, 2, 2, 0, 2, 0, 2, 0, 2, 2, 2, 0, 2])   # phase changes behind the word, quarter turns
TIME_LOCATION = np.array([2] + [0] * 47)


def log10_word(errors: int) -> float:
    return math.log10(sum(math.comb(12, i) * 3 ** i for i in range(errors + 1))) - 24 * LOG10_2


def channel_of(f_hz: float) -> int:
    """1 .. 240 duplex, 241 .. 252 the twelve simplex ones: the nearest."""
    return int(np.clip(round((f_hz - FIRST_HZ) / CHANNEL_HZ), 0, CHANNELS - 1)) + 1


def settle(s: np.ndarray, start: float) -> tuple:
    """(phases in quarter turns to the nearest, how well they lie on the four phases 0 .. 1) of the symbols behind the word: the carrier's phase is followed through their fourth power."""
    u = s / np.maximum(np.abs(s), 1e-12)
    q = u ** 4
    n = min(17, len(q) | 1)
    m = np.convolve(q, np.ones(n), mode="full")[n // 2: n // 2 + len(q)]
    ph = np.unwrap(np.concatenate([[4 * start], np.angle(m)]))[1:] / 4
    a = np.angle(u * np.exp(-1j * ph)) / (np.pi / 2)
    k = np.round(a)
    return k.astype(int) % 4, float(np.mean(np.cos(2 * np.pi * (a - k))))


def read(sy: lw.Symbols, h: int):
    """What one place holds (dict), or None: the tests of the module docstring."""
    b = LONG - SHORT
    s, inside = sy.s[h], sy.inside[h]
    if sy.rho2[h] < RHO2_MIN or not inside[b: b + 28 + DATA_MIN].all():
        return None
    tone = s[b: b + SHORT]
    ref = tone.mean()
    level = abs(ref) ** 2
    noise = max(float(np.mean(np.abs(tone) ** 2)) - level, 0.0) * SHORT / (SHORT - 1)
    if level < LEAD_MIN * (level + noise) or sy.rho2[h] < AGREE_MIN * level / (level + noise):
        return None
    turns = np.round(np.angle(s[b + SHORT: b + 28] * np.conj(ref)) / (np.pi / 2)).astype(int) % 4
    errors = int((turns != WORD).sum())
    if errors > 1:
        return None
    lead = s[:b]
    long = bool(inside[:b].all() and abs(lead.mean()) ** 2 >= LEAD_MIN * np.mean(np.abs(lead) ** 2) and np.mean(np.abs(lead) ** 2) >= 0.4 * level)
    # where it ends: the power over 24 symbols falls to two fifths of the burst's (the symbols past the cut count as silent)
    d = s[b + 28: b + 28 + (DATA_LONG if long else DATA_SHORT)]
    d = d[: int(inside[b + 28: b + 28 + len(d)].sum())]
    p = np.convolve(np.concatenate([np.abs(d) ** 2, np.full(24, noise)]), np.ones(24) / 24, mode="valid") < noise + 0.4 * level
    n = min(int(p.argmax()) + 10, len(d))
    if n < DATA_MIN:
        return None
    start = float(np.angle((s[b: b + 28] * np.conj(1j ** KNOWN)).sum()))
    k, grid = settle(d[:n], start)
    changes = np.diff(np.concatenate([[int(WORD[-1])], k])) % 4
    if grid < GRID_MIN or np.bincount(changes, minlength=4).max() > 0.9 * n:
        return None
    kind, said = "simplex" if long else "duplex", 0
    if long and (changes[:16] != PAGING).sum() <= 2:
        kind, said = "paging", 16
    elif long and (changes[:48] != TIME_LOCATION).sum() <= 8:
        kind, said = "time and location", 48
    if (changes[said:] % 2).mean() < QUARTERS_MIN:
        return None
    return {"h": h, "kind": kind, "long": long, "errors": errors, "rho2": float(sy.rho2[h]), "symbols": n, "grid": grid, "changes": changes[:48], "same": hash(changes[: 112 if n >= 120 else DATA_MIN].tobytes()), "level_db": 10 * math.log10(level),
            "snr_db": 10 * math.log10(level / max(noise, 1e-4 * level)), "f_hz": float(sy.f_hz[h]), "t0": float(sy.t0[h]) - (LONG - SHORT + 0.5 if long else 0.5) / RATE,
            "t1": float(sy.t0[h]) + (27.5 + n) / RATE}


def distinct(events: list) -> list:
    """Of bursts whose symbols are the same one: a chance match that a generator or a loop sends again and again is one match (Event.group: a hash, in memory only)."""
    best: dict = {}
    for i, e in enumerate(events):
        k = ("alone", i) if e.group is None else e.group
        if k not in best or (e.bits, -(e.log10_p or 0.0)) > (best[k].bits, -(best[k].log10_p or 0.0)):
            best[k] = e
    return list(best.values())


def search(X, fs: float) -> tuple:
    """(samples x carriers searched in each row, the bursts of each row as `read` has them, with their symbol rate) of X (B, N), one channel a row."""
    y, fy = lw.front(X, fs, RATE, 39e3, 8e3)
    known = 1j ** KNOWN
    c = lw.find(y, fy, RATE, known, ROLLOFF, REACH_HZ, 70)
    per = [[] for _ in range(len(X))]
    if not len(c.row):
        return c.windows, per
    sy = lw.symbols(y, fy, RATE, c, known, ROLLOFF, LONG - SHORT, DATA_LONG)
    good = [x for x in (read(sy, h) for h in range(len(c.row))) if x is not None and abs(x["f_hz"]) <= REACH_HZ]
    if good:
        n = np.zeros(len(c.row), int)
        n[[x["h"] for x in good]] = [x["symbols"] for x in good]
        rate = lw.clock(sy, np.full(len(n), LONG + 12), n, RATE)
        for x in good:
            per[int(c.row[x["h"]])].append(dict(x, rate=float(rate[x["h"]])))
    return c.windows, per


class IridiumVerifier(Verifier):
    """Bursts of the Iridium satellites: lead-in, unique word, QPSK behind them."""

    waveform_id = WAVEFORM_ID
    name = "Iridium downlink"
    bandwidth_hz = 94e3
    oversample = 1.5
    centre_rule = f"raster:{CHANNEL_HZ:.4f}:{FIRST_HZ:.4f}"
    min_duration_s = 5e-3
    signature = "unmodulated lead-in of 16 symbols and the unique word 0x789 on its phase at 25,000 symbols/s (root raised cosine 0.4), QPSK on the same carrier behind them"
    false_alarm = "larger of (1 - rho^2)^27 over samples x carriers within half a channel (noise) and C(12,e) 3^e / 4^12 over four places a lead-in, one lead-in every 5 ms (another burst); Poisson form"
    sources = ("Iridium AMS(R)S technical specification for ICAO, draft 1.1, 2.3-2.6", "arXiv 2603.29766", "muccc/gr-iridium lib/iridium.h (the duplex lead-in; cross-check)")
    evidence_form = "events"
    same_within_hz = 25.2e3            # a carrier on the border of two channels answers on both: one emitter (pipeline.emitters._pulsed)
    extent = Extent(STANDARD, WIDTH_HZ, "ICAO specification 2.4.1, figure 2-6", BURST, "lead-in to the last symbol, whose power is measured; 8.28 or 20.32 ms at most (2.3.1)")
    occupied_hz = WIDTH_HZ
    all_channels = True
    rows_native = True
    row_bytes_factor = 24.0

    def centres(self, em, cand=None):
        """Every channel whose half channel on either side meets the box."""
        lo, hi = em.fc - 0.5 * em.bw, em.fc + 0.5 * em.bw
        a, b = math.ceil((lo - FIRST_HZ) / CHANNEL_HZ), math.floor((hi - FIRST_HZ) / CHANNEL_HZ)
        k = sorted({*range(a, b + 1), round((em.fc - FIRST_HZ) / CHANNEL_HZ)}, key=lambda i: (abs(FIRST_HZ + i * CHANNEL_HZ - em.fc), i))
        return [FIRST_HZ + i * CHANNEL_HZ for i in k if 0 <= i < CHANNELS]

    def bound_events(self, events, search):
        if not events:
            return None
        events = distinct(events)
        return max(poisson_bound([e.stats["noise"] for e in events], search.get("n", 1.0)), poisson_bound([e.stats["word"] for e in events], search.get("leads", 1.0)))

    def channel_summary(self, r):
        return {k: r.measurements[k] for k in ("channel", "bursts") if k in r.measurements}

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        windows, per = search(X, fs)
        dur = X.shape[1] / fs
        return [self._row(q, fc, dur, {"n": max(float(windows[b]), 1.0), "leads": 4 * max(1.0, dur / LEADS_S)}) for b, (q, fc) in enumerate(zip(per, fcs))]

    def _row(self, q, fc, dur, size):
        if not q:
            return self.result(None, evidence="no lead-in with the unique word and QPSK behind it", events=[], search=size, handoff={"_hits": []})
        ev = []
        for x in q:
            noise, word = 27 * math.log10(max(1 - x["rho2"], 1e-12)), log10_word(x["errors"])
            ev.append(span_event(max(x["t0"], 0.0), min(x["t1"], dur), fc + x["f_hz"], WIDTH_HZ, x["kind"], log10_p=max(noise, word), group=x["same"], stats={"noise": noise, "word": word}))
        pfa = self.bound_events(ev, size)
        kinds = {k: sum(x["kind"] == k for x in q) for k in dict.fromkeys(x["kind"] for x in q)}
        w = np.array([x["symbols"] ** 1.5 if np.isfinite(x["rate"]) else 0.0 for x in q])
        f = fc + float(np.median([x["f_hz"] for x in q]))
        meas = {"channel": channel_of(fc), "carrier_mhz": round(f / 1e6, 5), "bursts": len(q), "kinds": kinds, "snr_db": round(float(np.median([x["snr_db"] for x in q])), 1),
                "level_db": round(float(np.median([x["level_db"] for x in q])), 1), "burst_ms": [round(1e3 * f_([x["t1"] - x["t0"] for x in q]), 2) for f_ in (min, max)]}
        if w.sum():
            meas["symbol_rate_hz"] = round(float(np.sum(w * np.nan_to_num([x["rate"] for x in q])) / w.sum()), 1)
        return self.result(pfa, score=len(q), evidence=f"{len(q)} bursts with lead-in and unique word near {f / 1e6:.4f} MHz (" + ", ".join(f"{n} {k}" for k, n in kinds.items())
                           + f"), log10 Pfa {pfa:.1f}", measurements=meas, handoff={"_hits": q}, events=ev, search=size)


VERIFIER = IridiumVerifier()
