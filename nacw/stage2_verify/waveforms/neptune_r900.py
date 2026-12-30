"""Neptune R900 water-meter endpoint, signature: on-off keying at 32.768 kchip/s, a 64-chip preamble (32 Manchester bits 0x0000E564, one is on-off), then 42 words of four chips that are on
for exactly two, every pair of them a legal symbol. One message is 232 chips, 7.08 ms.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py).

  front end      resample to 524288 Sa/s (16 samples a chip), 65 kHz channel filter, bursts, centring, 45 kHz filter, envelope (nacw.core.dsp.fsk / fsk_rows)
  search         every 2nd sample of every burst: the 16 bits 0xE564 at the nominal rate with at most SYNC_ERR errors; what is left at RATES (host): at most PRE_ERR errors in the 16
                 bits before it, at most MAX_BAD of the 42 words not on for exactly two chips (against the mean of the whole message, which is on for exactly half its chips), every
                 pair legal, and at least MIN_OWN words of the two that Manchester chips never make (0011, 1100)
  bound          the weaker of
    random chips           N x RATES x p(preamble) x P(>= 42 - MAX_BAD of 42 words on for two): a word of independent chips is on for two with 6 p^2 q^2 <= 3/8, whatever the threshold; k
                           messages (N p)^k / k!
    another on-off radio   whose alternating preamble fits for free: 0xE564 once (two alignments to its chips); for every message the words, at 1/2 each, and the legal pairs (8/9)^21.
                           1/2 is the best a line code of two chips a bit does (biphase mark or space, Manchester read a chip late: a word is on for two chips when its two bits agree);
                           Manchester read in step is on for two in every word, but makes neither 0011 nor 1100, and MIN_OWN of those are asked for
  A constant message (its data one or two symbols over and over) is refused: zeros pass the format's check.

Sources: rtlamr r900/r900.go (rate, preamble, words) and rtl_433 src/devices/neptune_r900.c (30 us chips, the same preamble and words). FCC ID P2SNTGR900IV3 (on-off keying, 50 channels,
911.0815 to 919.0769 MHz); Neptune's RF emissions FAQ (05-19): one message every 14 s, seven milliseconds each. The channels: `CHANNELS_HZ`.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import fsk_front_end
from ...core.events import alike, span_event
from ...core.extent import BURST, STANDARD, Extent
from ...core.fec import r900
from ..base import LOG10_2, Verifier, log10_pattern_p, poisson_bound

WAVEFORM_ID = "neptune_r900"
CHIP_RATE, FS, SPC = 32768.0, 524288.0, 16
PREAMBLE = np.array([int(c) for c in f"{0xE564:032b}"], dtype=np.uint8)
PRE_CHIPS, CHIPS = 64, 64 + 4 * r900.DIGITS
STEP = 2                                      # samples between places searched
RATES = (1.0, 1.002, 0.998, 1.004, 0.996)     # the sender's clock; the eye closes 0.25 % off over 232 chips
SYNC_ERR, PRE_ERR, MAX_BAD, MIN_OWN = 1, 2, 8, 4
REACH_HZ = 70e3                               # half the raster and a little: farther off, a message belongs to the next channel
OCCUPIED_HZ = 4 * CHIP_RATE                   # to the second nulls
FRONT = dict(fs_out=FS, pre_cut=65e3, smooth_s=0.4e-3, min_len_s=4e-3, gap_s=0.6e-3, post_cut=45e3, margin_db=3.0, envelope=True)
# 911.081472 MHz + k 131.072 kHz (four times the chip rate), k = 0 to 61 without the twelve about 914 MHz: the ends and the count are the FCC filing's, the raster and the gap
# r900_esphome's (measured on one meter's hops)
CHANNELS_HZ = tuple(911.081472e6 + 131.072e3 * k for k in (*range(17), *range(29, 62)))
LOG10_PRE = log10_pattern_p(16, SYNC_ERR) + log10_pattern_p(16, PRE_ERR) + math.log10(len(RATES))      # one place: the preamble, at any of the rates


def _words(p: float) -> float:
    """log10 P(at most MAX_BAD of the 42 words are not on for two chips) where one is with probability p."""
    return math.log10(sum(math.comb(42, b) * (1 - p) ** b * p ** (42 - b) for b in range(MAX_BAD + 1)))


LOG10_WORDS, LOG10_WORDS_OTHER = _words(3 / 8), _words(1 / 2)
LOG10_LEGAL = -r900.LEGAL_BITS * LOG10_2
LOG10_OTHER = log10_pattern_p(16, SYNC_ERR) + LOG10_2
PLACES, READ = 1 << 20, 1 << 13               # places searched, and messages read, in one pass


def _starts(n: int, start, end) -> np.ndarray:
    """The samples at which a message may begin: inside the bursts of a row of n, with room for all of it."""
    out = [np.arange(max(int(a) - 4 * SPC, 0), min(int(b) + 8 * SPC, n) - CHIPS * SPC + 1, STEP) for a, b in zip(start, end)]
    out = [o for o in out if len(o)]
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def search(e, n, starts: list, ends: list) -> tuple[list[list[dict]], np.ndarray]:
    """Messages in the envelopes e (B, N) of rows of n samples with these bursts: (per row, by time, {sample, rate, digits, n_err, bad, eye}, places searched per row)."""
    xp, B, N = xp_of(e), int(e.shape[0]), int(e.shape[1])
    at = [_starts(int(n[b]), starts[b], ends[b]) for b in range(B)]
    places = np.array([len(a) for a in at], dtype=np.int64)
    out: list[list[dict]] = [[] for _ in range(B)]
    if not places.sum():
        return out, places
    c = xp.concatenate([xp.zeros((B, 1), dtype=xp.float64), xp.cumsum(e, axis=1, dtype=xp.float64)], axis=1).reshape(-1)      # each row's own running sum
    flat = np.concatenate([a + b * (N + 1) for b, a in enumerate(at)])
    left = []
    for i in range(0, len(flat), PLACES):
        t = xp.asarray(flat[i: i + PLACES])
        err = xp.zeros(t.shape, dtype=xp.int32)
        for k in range(16, 32):
            j = t + 2 * SPC * k
            err += (2 * c[j + SPC] - c[j] - c[j + 2 * SPC] > 0) != bool(PREAMBLE[k])
        left.append(to_host(t[err <= SYNC_ERR]))
    left = np.concatenate(left)
    if not len(left):
        return out, places
    edges = np.stack([np.rint(np.arange(CHIPS + 1) * SPC * r).astype(np.int64) for r in RATES])                                 # (rates, chips + 1)
    hits: list = []
    for i in range(0, len(left), READ):
        here = left[i: i + READ]
        row = here // (N + 1)
        last = row * (N + 1) + np.asarray(n, dtype=np.int64)[row]
        j = np.minimum(here[:, None, None] + edges[None], last[:, None, None])
        chips = np.diff(to_host(c[xp.asarray(j)]), axis=-1) / np.diff(edges, axis=-1)[None]                                         # (hits, rates, chips)
        pre = chips[..., 0:PRE_CHIPS:2] - chips[..., 1:PRE_CHIPS:2]
        wrong = (pre > 0) != PREAMBLE.astype(bool)
        e0, e1 = wrong[..., :16].sum(-1), wrong[..., 16:].sum(-1)
        pay = chips[..., PRE_CHIPS:]
        bad = ((pay > chips.mean(-1, keepdims=True)).reshape(*pay.shape[:-1], -1, 4).sum(-1) != 2).sum(-1)
        dig = r900.digits_of(pay)
        ok = (e0 <= PRE_ERR) & (e1 <= SYNC_ERR) & (bad <= MAX_BAD) & (r900.symbols_of(dig) < 32).all(-1) & (np.isin(dig, (0, 3)).sum(-1) >= MIN_OWN)
        eye = np.abs(pre).mean(-1) / np.maximum(chips.mean(-1), 1e-30)
        hits += [(int(row[h]), {"sample": int(here[h] - row[h] * (N + 1)), "rate": RATES[r], "digits": dig[h, r].copy(), "n_err": int(e0[h, r] + e1[h, r]), "bad": int(bad[h, r]), "eye": float(eye[h, r])})
                for h, r in zip(*np.nonzero(ok))]
    for r, h in sorted(hits, key=lambda x: (x[1]["bad"] + x[1]["n_err"], -x[1]["eye"])):                                         # one message per place, the cleanest reading
        if all(abs(x["sample"] - h["sample"]) >= CHIPS * SPC // 2 for x in out[r]):
            out[r].append(h)
    return [sorted((h for h in hs if not r900.constant(r900.symbols_of(h["digits"]))), key=lambda h: h["sample"]) for hs in out], places      # a constant one keeps its place from a worse reading


def length(h: dict) -> int:
    return int(round(CHIPS * SPC * h["rate"]))


def carriers(X, fs: float, hits: list[list[dict]]) -> list[list[dict]]:
    """The messages whose carrier lies within REACH_HZ of their cut's centre, each with it (`f_hz`). A strong message is read from its sidebands in the cut of the next channel too, so the
    carrier is measured before any filter: the message's own chips, +1 where it is on and -1 where it is off, turn it into a line and spread everything else."""
    hs = [(r, h) for r, row in enumerate(hits) for h in row]
    if not hs:
        return hits
    xp = xp_of(X[0])
    m = int(CHIPS / CHIP_RATE * fs)
    nfft = 1 << int(math.ceil(math.log2(2 * m)))
    z = xp.zeros((len(hs), m), dtype=xp.complex64)
    for i, (r, h) in enumerate(hs):
        a = int(round(h["sample"] / FS * fs))
        v = X[r][a: a + m]
        on = np.concatenate([np.stack([PREAMBLE, 1 - PREAMBLE], axis=1).reshape(-1), r900.WORDS[h["digits"]].reshape(-1)])
        k = np.minimum((np.arange(len(v)) / fs * CHIP_RATE / h["rate"]).astype(np.int64), CHIPS - 1)
        z[i, : len(v)] = v * xp.asarray(2.0 * on[k] - 1.0, dtype=xp.float32)
    f = to_host(xp.argmax(xp.abs(xp.fft.fft(z, nfft, axis=1)), axis=1))
    out: list[list[dict]] = [[] for _ in hits]
    for (r, h), k in zip(hs, f):
        h["f_hz"] = (int(k) - nfft * (int(k) >= nfft // 2)) * fs / nfft
        if abs(h["f_hz"]) <= REACH_HZ:
            out[r].append(h)
    return out


def message_event(h: dict, fc: float, kind: str = "message", **kw):
    t0 = h["sample"] / FS
    return span_event(t0, t0 + length(h) / FS, fc + h["f_hz"], OCCUPIED_HZ, kind, group=hash(h["digits"].tobytes()), stats={"n_err": h["n_err"], "bad": h["bad"]}, **kw)


def distinct(events: list) -> list:
    """The same message twice says no more than once."""
    return list({e.group if e.group is not None else id(e): e for e in events}.values())


class R900Verifier(fr.DeviceRows, Verifier):
    """R900 consumption messages: preamble, balanced words, legal pairs."""

    waveform_id = WAVEFORM_ID
    name = "Neptune R900"
    bandwidth_hz = 150e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    signature = (f"on-off keying at 32.768 kchip/s: the 32 Manchester bits 0x0000E564 (<= {PRE_ERR} errors in the first 16, <= {SYNC_ERR} in the last), then 42 four-chip words on for exactly two chips "
                 f"(<= {MAX_BAD} not), all 21 pairs legal, >= {MIN_OWN} words Manchester chips never make")
    false_alarm = ("the weaker of (N p)^k / k! for random chips (p: the preamble at 5 rates times the binomial tail of the balanced words at 3/8) and, for another on-off radio with an alternating "
                   "preamble, the 16 bits 0xE564 once at two alignments and for each message the tail of its words at 1/2 (the best line code but Manchester in step, which the words 0011 and 1100 "
                   "rule out) and (8/9)^21 for its pairs; messages of equal content, but for a fifth of their chips, count once")
    sources = ("bemasher/rtlamr r900/r900.go", "merbanan/rtl_433 src/devices/neptune_r900.c", "FCC ID P2SNTGR900IV3", "Neptune Technology Group, R900 RF emissions FAQ, 05-19")
    evidence_form = "events"
    extent = Extent(STANDARD, OCCUPIED_HZ, "on-off keyed 32.768 kchip/s: to the second nulls", BURST, "a message: 232 chips from the preamble's first")
    occupied_hz = OCCUPIED_HZ
    row_bytes_factor = 8.0
    extra_try = True                   # it shares the ISM 900 record with Itron ERT: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        es = distinct(events)
        if not es:
            return None
        return max(poisson_bound([LOG10_PRE + LOG10_WORDS] * len(es), float(search.get("n", 1))), LOG10_OTHER + len(es) * (LOG10_WORDS_OTHER + LOG10_LEGAL))

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, **FRONT)
        hits, n = search(b.f, b.n, b.bt.start, b.bt.end)
        hits = carriers(X, fs, hits)
        return [self._result(hits[r], int(n[r]), len(b.bt.start[r]), rows[r].fc) for r in range(b.B)]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = fsk_front_end(iq, fs, **FRONT)
        hits, n = search(fe.f[None, :], [fe.n], [fe.start], [fe.end])
        return self._result(carriers([iq], fs, hits)[0], int(n[0]), len(fe.start), fc)

    def _result(self, hits, n, bursts, fc):
        same = alike([r900.WORDS[h["digits"]].reshape(-1) for h in hits])
        events = [replace(message_event(h, fc, log10_p=LOG10_PRE + LOG10_WORDS), group=k) for h, k in zip(hits, same)]
        size = {"n": max(n, 1)}
        pfa = self.bound_events(events, size)
        meas = {"messages": len(hits), "places": n, "bursts": bursts, "preamble_errors": [h["n_err"] for h in hits[:12]], "unbalanced_words": [h["bad"] for h in hits[:12]]}
        if hits:
            meas["chip_rate_hz"] = CHIP_RATE / float(np.median([h["rate"] for h in hits]))
            ev = f"{len(hits)} R900 messages: preamble 0x0000E564, 42 balanced four-chip words (at most {max(h['bad'] for h in hits)} not), legal pairs, in {n} places, log10 Pfa {pfa:.1f}"
        else:
            ev = f"no R900 message in {bursts} bursts"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"windows": size["n"], "_hits": hits}, events=events, search=size)


VERIFIER = R900Verifier()
