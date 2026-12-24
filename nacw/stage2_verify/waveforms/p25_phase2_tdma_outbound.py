"""APCO P25 phase 2 TDMA, outbound (site transmit), signature: the 40-bit inter-slot sync S-ISCH and the coded I-ISCH words on the 30 ms
timeslot grid, H-DQPSK at 6000 sym/s.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; siblings: dmr.py, p25_phase1.py, nxdn.py):

  front_end(iq, fs)   resample to 48 kHz (8 samples per symbol), bursts against the floor, carrier centring, CHANNEL_CUT_HZ filter. No matched filter:
                      the transmit filter of the standard was not available in an open source (sdrtrunk uses a flat one too)
  soft_symbols(..)    the phase change over one symbol at every sample phase; +-45 and +-135 degrees for the dibits 00 / 10 and 01 / 11.
                      Its fourth power is the same for all four: that gives the remaining carrier offset (one per record, at the phase where the
                      fourth powers agree best), which is taken out
  search(fe, soft)    hard decisions as two bit planes (sign; outer = more than 90 degrees); windows inside the bursts within SYNC_MAX_ERR of the
                      40 bits of S-ISCH; one hit per 10 symbols; the largest set of hits on one grid of 180 symbols that also keeps the pattern of
                      the frame (S-ISCH before two of every four slots, I-ISCH before the other two); then every timeslot of that grid is
                      read once (180 symbols), its I-ISCH decoded
  VERIFIER            verified when the ISCH words on one grid are too many for chance

False alarm. N = 20-symbol windows inside the bursts x 8 phases. A window of random bits is within e = 4 of S-ISCH with p_S = V(40, 4) / 2^40 = 10^-7.0,
and the 20 symbols at one place of the grid within 4 of one of the 384 I-ISCH words with p_I = 384 p_S = 10^-4.4. For k S words and j I words on
one grid of M timeslots, the anchor anywhere, the other S words within +-3 samples:
        P <= (N p_S) (7 M p_S)^(k - 1) / (k - 1)!  x  C(M, j) p_I^j          (without an S word: (N p_I) C(M, j - 1) p_I^(j - 1))
S-ISCH has outer phase changes only. What its 20 outer bits are worth is measured on the timeslots themselves (phase 17V), by the share q of
outer changes among their 160 burst symbols: 1/2 for the scrambled data of a burst, about 1 for a signal of two phase changes; the sign bits likewise by the share r of the
more frequent sign. A timeslot whose burst repeats an earlier one's is not counted. At least two words, and a condition that is not in the
number: every timeslot has its word, so of the slots from the first word found to the last at least MIN_SHARE must hold theirs, and where four or more places
for a coded word were read one of them must be there (a repeated chirp matched S-ISCH twice and no coded word in 5 of 850 records).
0.5 s without errors: 10^-80 and less.

Sources: op25 lib/frame_sync_magics.h, p25p2_isch.cc, p25p2_sync.cc (order of the words); sdrtrunk P25P2SuperFrameDetector.java, P25P2DecoderHDQPSK.java (6000
sym/s, flat 6.5 kHz filter), ISCHDecoder.java; dsd-fme dsd.h (the sync as symbols). TIA-102.BBAB / BBAC were not available.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp import fsk_rows as fr
from ...core.dsp.correlate import hard_pattern_search
from ...core.dsp.fsk import FskFront, fsk_front_end, in_bursts, n_windows
from ...core.dsp.sync import segments_mask
from ...core.events import span_event
from ...core.fec import p25p2 as fec
from ..base import Verifier

WAVEFORM_ID = "p25_phase2_tdma_outbound"

FS, SPS, RATE = 48000.0, 8, 6000.0
PRE_CUT_HZ = 24e3
CHANNEL_CUT_HZ = 3.8e3                 # tried 3.6 to 6.5 kHz on transmit roll-offs 0.2, 0.35 and 1.0: at 7 dB all three decode at 3.6 to 4.2 only
FRONT = dict(smooth_s=0.5e-3, min_len_s=0.03, gap_s=1e-3, post_cut=CHANNEL_CUT_HZ, dc="none")
SYNC_BITS = int_to_bits(fec.S_ISCH, 40)
SYNC_SIGN, SYNC_OUTER = SYNC_BITS[0::2], SYNC_BITS[1::2]
assert SYNC_OUTER.all()
ISCH, SLOT = fec.ISCH_DIBITS, fec.SLOT_DIBITS
SYNC_MAX_ERR = 4
ISCH_MAX_ERR = 4                       # of an I-ISCH word that counts here
N_ISCH = 384                           # I-ISCH words with a location that exists (0, 1, 2)
GRID_TOL = 3                           # samples (3/8 symbol)
MIN_WORDS = 2
MIN_SHARE = 0.3                        # of the timeslots from the first word to the last that hold their word
MAX_WINDOWS = 4096
COPY_SHARE = 0.95
OCCUPIED_HZ = 9.8e3                    # emission designator 9K80D7W


def front_end(iq, fs: float) -> FskFront:
    return fsk_front_end(iq, fs, FS, pre_cut=PRE_CUT_HZ, **FRONT)


def soft_symbols(y, n, on):
    """(soft (B, P, S) float32 rad, n_sym (B,), offset (B,) rad per symbol, coherence (B,)) of rows y (B, N) of lengths n; on (B, N) bool: inside a burst. Symbol k
    of phase p is the phase change from sample 8 k + p to 8 (k + 1) + p, the row's carrier offset removed."""
    xp = xp_of(y)
    B, N = y.shape
    n = np.asarray(n, dtype=np.int64)
    ns = np.maximum(n // SPS - 2, 0)
    S = max(int(ns.max()), 1)
    if N < (S + 2) * SPS:                                    # a record shorter than one symbol period
        y = xp.concatenate([y, xp.zeros((B, (S + 2) * SPS - N), dtype=y.dtype)], axis=1)
        on = xp.concatenate([on, xp.zeros((B, (S + 2) * SPS - N), dtype=bool)], axis=1)
    Y = y[:, : (S + 1) * SPS].reshape(B, S + 1, SPS)
    d = Y[:, 1:] * xp.conj(Y[:, :-1])                        # (B, S, P)
    s = xp.arctan2(d.imag, d.real).astype(xp.float32)
    O = on[:, : (S + 1) * SPS].reshape(B, S + 1, SPS)
    use = O[:, 1:] & O[:, :-1] & (xp.arange(S)[None, :, None] < xp.asarray(ns)[:, None, None])
    c = xp.where(use, xp.cos(4 * s), 0).sum(axis=1, dtype=xp.float64)
    q = xp.where(use, xp.sin(4 * s), 0).sum(axis=1, dtype=xp.float64)
    m = to_host(xp.stack([c, q, use.sum(axis=1).astype(xp.float64)]))
    z = (m[0] + 1j * m[1]) / np.maximum(m[2], 1)
    p = np.abs(z).argmax(axis=1)
    z = z[np.arange(B), p]
    off = np.where(np.abs(z) > 0, np.angle(-z) / 4, 0.0)
    s = s - xp.asarray(off.astype(np.float32))[:, None, None]
    s = xp.where(s > np.pi, s - np.float32(2 * np.pi), xp.where(s < -np.pi, s + np.float32(2 * np.pi), s)).astype(xp.float32)
    return xp.ascontiguousarray(s.transpose(0, 2, 1)), ns, off, np.abs(z)


# ------------------------------------------------------------------------------------------ the search
def _merge(ph, sym, err) -> list[dict]:
    """One hit per 10 symbols from the matching windows of a record (host): the fewest errors, then the middle phase."""
    pos = sym * SPS + ph
    order = np.argsort(pos, kind="stable")
    out, group = [], []
    for j in list(order) + [-1]:
        if group and (j < 0 or pos[j] - pos[group[0]] >= 10 * SPS):
            g = np.asarray(group)
            best = g[err[g] == err[g].min()]
            i = int(best[len(best) // 2])
            out.append({"pos": int(pos[i]), "n_err": int(err[i])})
            group = []
        if j >= 0:
            group.append(int(j))
    return out


def grid_of(hits: list[dict]) -> list[tuple[int, dict]]:
    """The largest set of hits on one 180-symbol grid that lie before slots c and c + 1 of every four: [(slot counted from the first, hit)]."""
    best: list = []
    P = SLOT * SPS
    for a in hits:
        on = []
        for h in hits:
            d = h["pos"] - a["pos"]
            k = round(d / P)
            if abs(d - k * P) <= GRID_TOL:
                on.append((k, h))
        if len(on) <= len(best):
            continue
        for c in range(4):
            sel = [(k, h) for k, h in on if (k - c) % 4 < 2]
            if len(sel) > len(best):
                best = sel
    return [(k - best[0][0], h) for k, h in best]


def slot_places(hits: list[dict], start, end, n_sym: int) -> list[tuple[int, int]]:
    """[(slot, first sample of its ISCH)] of every timeslot of the hits' grid whose ISCH lies in a burst and in the record; slot 0: the first hit's.
    Each is placed from the hit nearest to it."""
    g = grid_of(hits)
    if not g:
        return []
    P, ks = SLOT * SPS, np.array([k for k, _ in g])
    ps = np.array([h["pos"] for _, h in g])
    lo, hi = -(ps[0] // P) - 1, (n_sym * SPS - ps[0]) // P + 1
    out = []
    for k in range(int(lo), int(hi) + 1):
        i = int(np.abs(ks - k).argmin())
        p = int(ps[i] + (k - ks[i]) * P)
        if p >= 0 and p // SPS + ISCH <= n_sym:
            out.append((k, p))
    p = np.array([q for _, q in out], dtype=np.int64)
    ok = in_bursts(p, ISCH * SPS, start, end) if len(p) else []
    return [x for x, y in zip(out, ok) if y]


def judge(places: list[tuple[int, int]], blk: np.ndarray, start, end) -> list[dict]:
    """The timeslots of a grid from their symbols blk (n, 180) (rad, NaN outside the record): what stands in the ISCH, burst statistics, "_soft". The order S S I I
    is the one with the fewest errors in the S words (slot 0 is a sync word)."""
    if not places:
        return []
    pos = np.array([p for _, p in places], dtype=np.int64)
    bi = np.maximum(np.searchsorted(start, pos, side="right") - 1, 0)
    t = pos[:, None] + SPS * np.arange(SLOT)[None, :]
    blk = np.where(t + SPS <= np.asarray(end)[bi][:, None], blk, np.nan).astype(np.float64)
    head = blk[:, :ISCH]
    w = np.empty((len(blk), 2 * ISCH), dtype=np.uint8)
    w[:, 0::2], w[:, 1::2] = head < 0, np.abs(head) > np.pi / 2
    es = (w != SYNC_BITS[None, :]).sum(axis=1)
    v, ei = fec.isch_decode(w, ISCH_MAX_ERR)
    k = np.array([a for a, _ in places])
    c = min((0, 3), key=lambda c: (es[(k - c) % 4 < 2].mean(), c))      # slot 0 is the first or the second of its pair
    out: list[dict] = []
    signs: list[np.ndarray] = []
    for i, (slot, p) in enumerate(places):
        s_slot = (slot - c) % 4 < 2
        pay = blk[i, ISCH:]
        ok = ~np.isnan(pay)
        r = {"slot": int(slot), "pos": int(p), "burst": int(bi[i]), "pair": int((slot - c) % 4), "sync": bool(s_slot), "n_pay": int(ok.sum()),
             "n_out": int((np.abs(pay[ok]) > np.pi / 2).sum()), "n_neg": int((pay[ok] < 0).sum()), "n_err": int(es[i] if s_slot else ei[i]),
             "value": -1 if s_slot else int(v[i]), "_soft": blk[i]}
        r["word"] = bool(es[i] <= SYNC_MAX_ERR) if s_slot else bool(v[i] >= 0 and v[i] >> 3 & 3 != 3)
        sg = np.where(ok, np.sign(pay), 0.0)
        if signs:
            A = np.stack(signs)
            both = (A != 0) & (sg[None, :] != 0)
            n = both.sum(axis=1)
            r["copy"] = bool(((n >= 40) & (((A == sg[None, :]) & both).sum(axis=1) >= COPY_SHARE * n)).any())
        else:
            r["copy"] = False
        if not r["copy"]:
            signs.append(sg)
        out.append(r)
    return out


def search(fe: FskFront) -> tuple[list[dict], dict]:
    """(timeslots of the best grid, {windows, offset_hz, coherence}) of one record."""
    xp = xp_of(fe.y)
    k = len(fe.start)
    on = segments_mask(xp.asarray(fe.start)[None, :], xp.asarray(fe.end)[None, :], xp.asarray(np.array([k])), fe.n)
    soft, ns, off, coh = soft_symbols(fe.y[None, :], [fe.n], on)
    soft, n_sym = soft[0, :, : int(ns[0])], int(ns[0])
    info = {"windows": n_windows(fe.start, fe.end, SPS, SPS, ISCH), "offset_hz": float(off[0]) * RATE / (2 * np.pi), "coherence": float(coh[0]), "n_sym": n_sym}
    if n_sym < ISCH + 1:
        return [], info
    _, es = hard_pattern_search((soft < 0).astype(xp.uint8), xp.asarray(SYNC_SIGN))
    _, em = hard_pattern_search((xp.abs(soft) > np.pi / 2).astype(xp.uint8), xp.asarray(SYNC_OUTER))
    tot = es.astype(xp.int32) + em.astype(xp.int32)
    ph, sym = (to_host(v).astype(np.int64) for v in xp.nonzero(tot <= SYNC_MAX_ERR))
    if not len(ph):
        return [], info
    places = slot_places(_hits(ph, sym, to_host(tot[xp.asarray(ph), xp.asarray(sym)]), fe.start, fe.end), fe.start, fe.end, n_sym)
    if not places:
        return [], info
    pos = np.array([p for _, p in places])
    at = (pos // SPS)[:, None] + np.arange(SLOT)[None, :]
    blk = to_host(soft[xp.asarray(pos % SPS)[:, None], xp.asarray(np.minimum(at, n_sym - 1))])
    return judge(places, np.where(at < n_sym, blk, np.nan), fe.start, fe.end), info


def _hits(ph, sym, err, start, end) -> list[dict]:
    ok = in_bursts(sym * SPS + ph, ISCH * SPS, start, end)
    ph, sym, err = ph[ok], sym[ok], np.asarray(err)[ok].astype(np.int64)
    if len(err) > MAX_WINDOWS:
        k = np.sort(np.argsort(err, kind="stable")[:MAX_WINDOWS])
        ph, sym, err = ph[k], sym[k], err[k]
    return _merge(ph, sym, err)


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], dict]]:
    """search of every row of a device front end: one packed search, one read of every row's timeslots."""
    cp = xp_of(b.y)
    k = np.diff(b.ranges())
    se = np.zeros((2, b.B, max(int(k.max()), 1)), dtype=np.int64)
    for i in range(b.B):
        se[0, i, : k[i]], se[1, i, : k[i]] = b.bt.start[i], b.bt.end[i]
    se = cp.asarray(se)
    on = segments_mask(se[0], se[1], cp.asarray(k), b.N)
    soft, ns, off, coh = soft_symbols(b.y, b.n, on)
    s = fr.SoftRows(soft, ns, SPS, 1)
    tab = fr.sync_hits(s, [s.plane("neg"), s.plane("band", np.pi / 2, 100.0)], np.stack([SYNC_SIGN, SYNC_OUTER])[None], SYNC_MAX_ERR)
    places = []
    for i in range(b.B):
        t = tab.of(i)
        places.append(slot_places(_hits(t.phase, t.sym, t.err, b.bt.start[i], b.bt.end[i]), b.bt.start[i], b.bt.end[i], int(ns[i])) if len(t) else [])
    n = [len(p) for p in places]
    pos = np.array([p for q in places for _, p in q], dtype=np.int64)
    blk = fr.fetch(s.windows(np.repeat(np.arange(b.B), n), pos % SPS, pos // SPS, SLOT))[0] if len(pos) else np.zeros((0, SLOT))
    c = np.concatenate([[0], np.cumsum(n)]).astype(int)
    return [(judge(places[i], blk[c[i]: c[i + 1]], b.bt.start[i], b.bt.end[i]),
             {"windows": n_windows(b.bt.start[i], b.bt.end[i], SPS, SPS, ISCH), "offset_hz": float(off[i]) * RATE / (2 * np.pi), "coherence": float(coh[i]),
              "n_sym": int(ns[i])}) for i in range(b.B)]


# ------------------------------------------------------------------------------------------ the bound
@lru_cache(maxsize=4096)
def word_log10_p(max_err: int, q: float = 0.5, r: float = 0.5) -> float:
    """log10 P(40 bits are within max_err of a given word): 20 signs that match with r, 20 outer bits with q."""
    b = lambda p: [math.comb(20, e) * (1 - p) ** e * p ** (20 - e) for e in range(21)]  # noqa: E731
    return math.log10(max(float(np.convolve(b(r), b(q))[: max_err + 1].sum()), 1e-300))


def levels_of(slots: list[dict]) -> tuple[float, float]:
    """(q, r): the share of outer phase changes and of the more frequent sign in these timeslots' bursts, less one standard error, at least 1/2."""
    n = sum(h["n_pay"] for h in slots)
    if n < 40:
        return 1.0, 1.0
    low = 0.5 / math.sqrt(n)
    q, r = sum(h["n_out"] for h in slots) / n, sum(h["n_neg"] for h in slots) / n
    return min(max(q - low, 0.5), 1.0), min(max(max(r, 1 - r) - low, 0.5), 1.0)


def bound_of(words: list[dict], search: dict) -> float | None:
    """The bound of the module docstring over ISCH words (dicts with "sync") of one grid."""
    k, j = sum(1 for w in words if w["sync"]), sum(1 for w in words if not w["sync"])
    if k + j < MIN_WORDS:
        return None
    if float(search.get("share", 1.0)) < MIN_SHARE:              # (0: no coded word where there should be some)
        return 0.0
    q, r = float(search.get("q", 1.0)), float(search.get("r", 1.0))
    ps = word_log10_p(SYNC_MAX_ERR, q, r)
    pi = min(0.0, word_log10_p(ISCH_MAX_ERR, q, r) + math.log10(N_ISCH))
    M = max(int(search.get("slots", 1)), k + j)
    lg = lambda n: math.lgamma(n + 1) / math.log(10)  # noqa: E731
    v = math.log10(max(float(search.get("n", 1)), 1.0))
    if k:
        v += ps + (k - 1) * (math.log10(M * (2 * GRID_TOL + 1)) + ps) - lg(k - 1)
    else:
        v += pi
        j -= 1
    return min(0.0, v + (lg(M) - lg(j) - lg(M - j)) + j * pi)


# ------------------------------------------------------------------------------------------ events
def slot_event(fe: FskFront, h: dict, info: dict, fc: float, **kw):
    """The event of one timeslot: its ISCH and burst (to the end of the transmission), OCCUPIED_HZ about the carrier."""
    a = h["pos"]
    b = min(a + SLOT * SPS, int(fe.end[h["burst"]]))
    return span_event(a / fe.fs, max(b, a + 1) / fe.fs, fc + float(fe.f_off) + info["offset_hz"], OCCUPIED_HZ, kw.pop("kind", "timeslot"), **kw)


class P25Phase2Verifier(fr.DeviceRows, Verifier):
    """P25 phase 2 outbound: S-ISCH and I-ISCH words on the 180-symbol grid of H-DQPSK at 6000 sym/s."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 2 TDMA, outbound (H-DQPSK)"
    bandwidth_hz = 15e3
    oversample = 3.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.1
    signature = (f"inter-slot sync 575D57F7FF (<= {SYNC_MAX_ERR} of 40 bits wrong) before two of every four 30 ms timeslots and a word of the (40, 9, 16) I-ISCH code (<= "
                 f"{ISCH_MAX_ERR}) before the other two, differential QPSK at 6000 sym/s")
    false_alarm = ("union bound over the 20-symbol windows inside the bursts x 8 phases: (N p_S) (7 M p_S)^(k-1) / (k-1)! C(M, j) p_I^j for k sync and j coded words on one "
                   "180-symbol grid of M slots, at least two words; the outer and the sign bits at the shares measured in the bursts (10^-7.0 a window at 1/2)")
    sources = ("op25 frame_sync_magics.h, p25p2_isch.cc, p25p2_sync.cc", "sdrtrunk P25P2SuperFrameDetector.java, P25P2DecoderHDQPSK.java, ISCHDecoder.java",
               "dsd-fme dsd.h")
    evidence_form = "events"
    occupied_hz = OCCUPIED_HZ
    search_constants = ("q", "r", "share")
    row_bytes_factor = 12.0
    extra_try = True                   # it shares its records with P25 phase 1 and DMR: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        return bound_of([dict(e.stats) for e in events], search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, FS, pre_cut=PRE_CUT_HZ, **FRONT)
        return [self._result(b.row(i), *f, rows[i].fc) for i, f in enumerate(search_rows(b))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, slots, info, fc):
        words = [h for h in slots if h["word"] and not h["copy"]]
        q, r = levels_of(words)
        at = [i for i, h in enumerate(slots) if h["word"] and not h["copy"]]
        share = len(at) / (at[-1] - at[0] + 1) if at else 0.0
        if sum(1 for h in slots if not h["sync"]) >= 4 and all(h["sync"] for h in words):
            share = 0.0
        size = {"n": int(info["windows"]), "slots": len(slots), "q": round(q, 4), "r": round(r, 4), "share": round(share, 3)}
        ps, pi = word_log10_p(SYNC_MAX_ERR, size["q"], size["r"]), word_log10_p(ISCH_MAX_ERR, size["q"], size["r"]) + math.log10(N_ISCH)
        events = [slot_event(fe, h, info, fc, kind="S-ISCH" if h["sync"] else "I-ISCH", log10_p=ps if h["sync"] else min(0.0, pi),
                             stats={"slot": h["slot"], "sync": h["sync"], "n_err": h["n_err"]}) for h in words]
        pfa = self.bound_events(events, size)
        k = sum(1 for h in words if h["sync"])
        meas = {"carrier_offset_hz": round(float(fe.f_off) + info["offset_hz"]), "sync_words": k, "coded_words": len(words) - k, "timeslots": len(slots),
                "windows": size["n"], "word_share": size["share"], "outer_fraction": size["q"], "sign_share": size["r"], "phase_coherence": round(info["coherence"], 3),
                "sync_errors": [h["n_err"] for h in words if h["sync"]][:16]}
        s = [h for h in words if h["sync"]]
        if len(s) >= 2 and s[-1]["slot"] > s[0]["slot"]:
            meas["symbol_rate_hz"] = round(RATE * (s[-1]["slot"] - s[0]["slot"]) * SLOT * SPS / (s[-1]["pos"] - s[0]["pos"]), 1)
        if pfa is not None:
            ev = (f"{k} S-ISCH and {len(words) - k} I-ISCH words (<= {SYNC_MAX_ERR} of 40 bits wrong) in {len(slots)} timeslots on one 30 ms grid, differential QPSK at 6000 "
                  f"sym/s, {size['n']} windows, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no two P25 phase 2 inter-slot words on one grid ({len(words)} in {size['n']} windows)"
        if pfa is not None and size["share"] < MIN_SHARE:
            ev += f"; too few of the timeslots beside them hold their word: not verified"
        return self.result(pfa, score=float(len(words)), evidence=ev, measurements=meas, handoff={"windows": size["n"], "_slots": slots, "_front": fe, "_info": info},
                           events=events, search=size)


VERIFIER = P25Phase2Verifier()
