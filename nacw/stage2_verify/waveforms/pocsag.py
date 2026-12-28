"""POCSAG (ITU-R M.584-2 Annex 1), signature: the 32-bit sync codeword 0x7CD215D8 at 512 / 1200 / 2400 bit/s, with
the batch structure (the next sync codeword exactly 544 bits later) and the bit-reversal preamble as coincidences.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; pattern: waveforms/bluetooth_le.py):

  front_end(iq, fs)   76.8 kHz discriminator, bursts, per-burst DC (nacw.core.dsp.paging_fe), NumPy or CuPy
  search(fe)          at each rate, every bit phase (step sps / 8) and both polarities: the sync codeword with at most
                      2 errors (the anchor); then, at the anchor's phase and polarity, the 64 bits before it against
                      the alternating preamble and the positions k x 544 bits after it (k = 1 .. 16) against the sync
                      codeword again. One chain per transmission. Returns (chains, windows searched).
  VERIFIER            PocsagVerifier: verified when the best chain's bound is below 1e-4; handoff = the verified chains,
                      the front end and `windows` (N, for stage 3's joint form)
  chain_events(..)    the events of the chains (phase 5F): one per sync codeword of a chain, the anchor over the 64
                      preamble bits checked + its batch, a later sync over its batch (544 bits), on the burst's carrier,
                      OCCUPIED_HZ wide, grouped by chain; stats = role, k, errors and the chain's preamble errors / M,
                      so bound_events recomputes chain_log10_pfa for the syncs of a subset

False alarm (random bits; every term a fixed threshold, so their product bounds the joint event):
  log10 Pfa = log10(N p(32, 2))                         anchor: N = 32-bit windows of the record, summed over the three
                                                        rates x bit phases x 2 polarities; p(n, e) = ball(n, e) / 2^n
            + log10(2 p(64, 8))          if present     preamble: the 64 bits before the anchor within 8 errors of one of
                                                        the two alternating patterns
            + log10(C(M, m) p(32, 3)^m)  if m >= 1      batch structure: m of the M = min(16, record / 544) positions
                                                        k x 544 bits after the anchor hold the sync within 3 errors
            + log10(2 (M + 1))                          the evidence types (with / without preamble, m = 0 .. M) chosen
                                                        after the fact
  log10 p(32, 2) = -6.9, p(32, 3) = -5.9, p(64, 8) = -9.6. A 2 s record holds N ~ 2.7e5 windows: the anchor alone
  is -0.7 (not verified on its own in any record longer than ~10 ms), with the preamble -10.0, with the preamble and
  the next batch's sync -15.6, with the next sync but no preamble -6.3.
Measured: bit rate (zero-crossing regression over the 64 preamble bits when present; else only the rate searched),
deviation (mean |discriminator| over the sync bits), carrier offset (PSD centroid + burst DC), polarity.

Sources: ITU-R M.584-2 Annex 1 (preamble >= 576 reversals, batch = sync + 8 frames x 2 codewords, sync codeword table
1, idle codeword table 2, BCH(31,21) generator, even parity, 512 / 1200 / 2400 bit/s); multimon-ng pocsag.c (commit
4b396ad: POCSAG_SYNC 0x7CD215D8, POCSAG_IDLE 0x7A89C197, BCH generator 0x769) - the catalog record paging_pocsag.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu, to_host
from ...core.bits import int_to_bits
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import FskFront, n_windows, phases_soft
from ...core.dsp.paging_fe import bit_rate_from_crossings, find_sync_bank, merge_bank_hits, paging_front_end, soft_at, whole_record
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_pattern_p

WAVEFORM_ID = "pocsag"

POCSAG_SYNC = 0x7CD215D8
POCSAG_IDLE = 0x7A89C197
POCSAG_RATES = (1200.0, 2400.0, 512.0)
BATCH_BITS = 544                    # sync + 16 codewords
SYNC_BITS = int_to_bits(POCSAG_SYNC, 32)
SYNC_BANK = np.stack([SYNC_BITS, 1 - SYNC_BITS])      # as sliced (bit 1 = higher frequency) / inverted
SYNC_MAX_ERR = 2                    # the anchor
FOLLOW_MAX_ERR = 3                  # a sync codeword exactly k x 544 bits after the anchor
MAX_FOLLOW = 16
PRE_BITS = 64
PRE_MAX_ERR = 8
ALT = np.stack([np.arange(PRE_BITS) % 2, 1 - np.arange(PRE_BITS) % 2]).astype(np.uint8)
OCCUPIED_HZ = 16e3                  # an event's band: emission designator 16K0F1D (25 kHz paging channel)
# one sync codeword's own term per window (stage 3's joint form counts it once per batch): the anchor (<= 2 errors),
# a later batch's sync at its 544-bit place (<= 3 errors)
ANCHOR_LOG10_P = log10_pattern_p(32, SYNC_MAX_ERR)
FOLLOW_LOG10_P = log10_pattern_p(32, FOLLOW_MAX_ERR)


def front_end(iq, fs: float) -> FskFront:
    """76.8 kHz discriminator of the channel (nacw.core.dsp.paging_fe.paging_front_end)."""
    return paging_front_end(iq, fs)


def rate_sps(fs: float, rate: float) -> tuple[int, int]:
    """(samples per bit, phase step) of a POCSAG rate at the front-end rate."""
    sps = int(round(fs / rate))
    return sps, max(1, sps // 8)


def _log10_comb(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(10)


def chain_log10_pfa(n_win: int, pre_err: int | None, m: int, m_rec: int) -> float:
    """The bound of the module docstring for one chain."""
    lp = math.log10(max(n_win, 1)) + log10_pattern_p(32, SYNC_MAX_ERR)
    if pre_err is not None and pre_err <= PRE_MAX_ERR:
        lp += math.log10(2.0) + log10_pattern_p(PRE_BITS, PRE_MAX_ERR)
    if m >= 1:
        lp += _log10_comb(max(m_rec, m), m) + m * log10_pattern_p(32, FOLLOW_MAX_ERR)
    lp += math.log10(2.0 * (m_rec + 1))
    return min(0.0, lp)


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Sync-codeword chains (anchor + preamble + later batches) at every rate, phase and polarity, best bound first.
    Returns (chains, windows searched); every chain carries its own log10_pfa (module docstring)."""
    rates = []
    n_win = 0
    st, en = whole_record(fe)
    for rate in POCSAG_RATES:
        sps, step = rate_sps(fe.fs, rate)
        soft = phases_soft(fe.f, sps, step)
        n_win += 2 * n_windows(st, en, sps, int(soft.shape[0]), 32)
        rates.append((rate, sps, step, soft))
    chains: list[dict] = []
    for rate, sps, step, soft in rates:
        P, n_sym = soft.shape
        if n_sym < 32:
            continue
        hits = find_sync_bank(soft > 0, SYNC_BANK, SYNC_MAX_ERR, sps, st, en, step, min_sep_sym=32)
        if not hits:
            continue
        span = PRE_BITS + 32 + BATCH_BITS * MAX_FOLLOW
        v = soft_at(soft, [h["row"] for h in hits], [h["sym"] - PRE_BITS for h in hits], span)
        _chains(chains, rate, sps, step, hits, v[:, : PRE_BITS + 32],
                np.stack([v[:, PRE_BITS + BATCH_BITS * k: PRE_BITS + BATCH_BITS * k + 32] for k in range(1, MAX_FOLLOW + 1)], axis=1),
                int(n_sym), n_win)
    chains.sort(key=lambda c: c["log10_pfa"])
    return chains, n_win


def _chains(chains: list[dict], rate: float, sps: int, step: int, hits: list[dict], head: np.ndarray, later: np.ndarray, n_sym: int,
            n_win: int) -> None:
    """The chains of one rate appended to `chains`, from its hits' soft bits on the host: head (hits, 96) the preamble and
    the sync, later (hits, 16, 32) the bits at the places of the next syncs (NaN outside the record)."""
    m_rec = int(min(MAX_FOLLOW, max(0, (n_sym - 32) // BATCH_BITS)))
    used: set[int] = set()
    samples = np.array([h["sample"] for h in hits], dtype=np.int64)
    for i, h in enumerate(hits):
        if i in used:
            continue
        inv = h["pattern"] == 1
        pre = head[i, :PRE_BITS]
        pre_err = None
        if np.all(np.isfinite(pre)):
            pb = (pre > 0).astype(np.uint8)
            pre_err = int(min(np.count_nonzero(pb != ALT[0]), np.count_nonzero(pb != ALT[1])))
        follow = []
        for k in range(1, m_rec + 1):
            w = later[i, k - 1]
            if not np.all(np.isfinite(w)):
                break
            wb = ((w > 0) ^ inv).astype(np.uint8)
            e = int(np.count_nonzero(wb != SYNC_BITS))
            if e <= FOLLOW_MAX_ERR:
                follow.append((k, e))
                near = np.flatnonzero(np.abs(samples - (h["sample"] + BATCH_BITS * k * sps)) <= sps // 2)
                used.update(int(j) for j in near)
        lp = chain_log10_pfa(n_win, pre_err, len(follow), m_rec)
        dev = float(np.mean(np.abs(head[i, PRE_BITS: PRE_BITS + 32])))
        chains.append({"rate": rate, "sps": sps, "step": step, "row": h["row"], "phase": h["phase"], "inverted": bool(inv),
                       "sym": h["sym"], "sample": h["sample"], "n_err": h["n_err"],
                       "pre_err": pre_err if (pre_err is not None and pre_err <= PRE_MAX_ERR) else None,
                       "syncs": [h["sym"]] + [h["sym"] + BATCH_BITS * k for k, _ in follow],
                       "follow_err": [e for _, e in follow], "m_rec": m_rec, "dev_hz": dev, "log10_pfa": lp})


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], int]]:
    """search of every row of a device front end: the three rates searched in one table, one gather of every hit's
    preamble, sync and the places of its next 16 syncs. Each row's result is search's."""
    softs = b.memo["soft"] = {}
    for rate in POCSAG_RATES:
        sps, step = rate_sps(b.fs, rate)
        softs[rate] = fr.soft_rows(b.f, b.n, sps, step)
    tabs = fr.match_many([fr.sync_spec(s, [s.plane("pos")], SYNC_BANK, SYNC_MAX_ERR) for s in softs.values()])
    n_win = [sum(2 * max(int(n) // s.sps - 32 + 1, 0) * s.P for s in softs.values()) for n in b.n]
    todo, reads = [], []
    for (rate, s), tab in zip(softs.items(), tabs):
        hits = [merge_bank_hits(t.phase, t.pat, t.sym, t.err, 32, s.sps, s.step, 32) for t in map(tab.of, range(b.B))]
        todo.append((rate, s, hits))
        flat = [(i, h) for i, hs in enumerate(hits) for h in hs]
        if flat:
            row, ph, sy = (np.array(x, dtype=np.int64) for x in ([i for i, _ in flat], [h["row"] for _, h in flat], [h["sym"] for _, h in flat]))
            reads.append(s.windows(row, ph, sy - PRE_BITS, PRE_BITS + 32))
            K = np.arange(1, MAX_FOLLOW + 1) * BATCH_BITS
            reads.append(s.windows(np.repeat(row, MAX_FOLLOW), np.repeat(ph, MAX_FOLLOW), (sy[:, None] + K).reshape(-1), 32))
    got = fr.fetch(*reads)
    out: list = [[] for _ in range(b.B)]
    for rate, s, hits in todo:
        if not any(hits):
            continue
        head, later = got.pop(0).astype(np.float64), got.pop(0).reshape(-1, MAX_FOLLOW, 32)
        j = 0
        for i, hs in enumerate(hits):
            if hs:
                _chains(out[i], rate, s.sps, s.step, hs, head[j: j + len(hs)], later[j: j + len(hs)], int(s.n_sym[i]), n_win[i])
                j += len(hs)
    for c in out:
        c.sort(key=lambda c: c["log10_pfa"])
    return list(zip(out, n_win))


def preamble_span(best: dict | None) -> tuple[int, int] | None:
    """The samples whose zero crossings measure the bit rate of the best chain: its preamble (None without one)."""
    if best is None or best["pre_err"] is None:
        return None
    return max(0, best["sample"] - PRE_BITS * best["sps"]), best["sample"]


def carrier_offset_hz(fe: FskFront, sample: int) -> float:
    """The carrier at `sample` relative to the cut's centre: the front end's offset + the DC of the burst holding it
    (or of the burst before it, as the front end subtracts)."""
    if not len(fe.dc):
        return float(fe.f_off)
    bi = int(np.clip(np.searchsorted(fe.start, sample, side="right") - 1, 0, len(fe.dc) - 1))
    return float(fe.f_off) + float(fe.dc[bi])


def chain_events(fe: FskFront, chains: list[dict], fc: float) -> list:
    """One Event per sync codeword of every chain (module docstring), group = the chain's index."""
    out = []
    n = int(fe.n)
    for ci, c in enumerate(chains):
        sps, s0 = int(c["sps"]), int(c["sample"])
        f = fc + carrier_offset_hz(fe, s0)
        base = {"pre_err": c["pre_err"], "m_rec": int(c["m_rec"]), "rate": c["rate"]}
        ks = [0] + [(int(x) - int(c["sym"])) // BATCH_BITS for x in c["syncs"][1:]]
        errs = [int(c["n_err"])] + [int(e) for e in c["follow_err"]]
        for k, e in zip(ks, errs):
            a = s0 + BATCH_BITS * k * sps - (PRE_BITS * sps if (k == 0 and c["pre_err"] is not None) else 0)
            b = s0 + BATCH_BITS * (k + 1) * sps
            a, b = min(max(a, 0), n), min(b, n)
            out.append(span_event(a / fe.fs, max(b, a + 1) / fe.fs, f, OCCUPIED_HZ, "sync codeword", group=ci,
                                  stats=dict(base, role="anchor" if k == 0 else "follow", k=int(k), n_err=e)))
    return out


def bound_of(events: list, n_win: int) -> float | None:
    """The best chain among these syncs: chain_log10_pfa of every chain whose anchor is in the set, with its later
    syncs in the set (m) and the whole search's windows; a chain's later syncs without its anchor bound nothing."""
    by: dict = {}
    for e in events:
        by.setdefault(e.group, []).append(e.stats)
    best = None
    for sts in by.values():
        anchor = [x for x in sts if x["role"] == "anchor"]
        if not anchor:
            continue
        a = anchor[0]
        lp = chain_log10_pfa(n_win, a["pre_err"], sum(1 for x in sts if x["role"] == "follow"), a["m_rec"])
        best = lp if best is None else min(best, lp)
    return best


class PocsagVerifier(fr.DeviceRows, Verifier):
    """POCSAG: sync codeword + batch structure + preamble at 512 / 1200 / 2400 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "POCSAG paging"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    signature = ("32-bit sync codeword 0x7CD215D8 (<= 2 errors, every phase and polarity, 512 / 1200 / 2400 bit/s); "
                 "coincidences: the next sync exactly 544 bits later (<= 3 errors) and >= 64 alternating preamble bits before it")
    false_alarm = ("anchor N p(32,2) x [preamble 2 p(64,8)] x [C(M,m) p(32,3)^m for m later batches] x 2(M+1) evidence "
                   "types, N = 32-bit windows x phases x 2 polarities x 3 rates; one sync alone stays above 0.1. "
                   "Measured: 0 verified of 200 noise records (2 s) and of 55 records of the 11 other waveforms at 20 dB")
    sources = ("ITU-R M.584-2 Annex 1", "multimon-ng pocsag.c (4b396ad)")

    evidence_form = "events"            # one event per sync codeword of a chain (its batch), grouped by chain
    extent = Extent(STANDARD, 16e3, "emission designator 16K0F1D", NOT_STATED, "the batches are placed; the preamble before them is 576 bits or more")

    def bound_events(self, events, search):
        """bound_of: the best chain bound over these syncs with the whole search's windows (search["n"])."""
        return bound_of(events, int(search.get("n", 1)))

    row_bytes_factor = 7.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.paging_front_end_rows(X, nv, fs)
        found = search_rows(b)
        pre = [preamble_span(c[0] if c else None) for c, _ in found]
        at = [i for i, p in enumerate(pre) if p is not None]
        f_pre: dict = {}
        if at:                                          # the best chains' preambles, one transfer for the call
            v = fr.fetch(fr.take_samples(b.f, at, [pre[i][0] for i in at], b.n, max(pre[i][1] - pre[i][0] for i in at)))[0]
            f_pre = {i: x[: pre[i][1] - pre[i][0]] for i, x in zip(at, v)}
        out = [self._result(b.row(i), c, n, rows[i].fc, f_pre.get(i)) for i, (c, n) in enumerate(found)]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i, _chains=found[i][0])
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        chains, n_win = search(fe)
        span = preamble_span(chains[0] if chains else None)
        return self._result(fe, chains, n_win, fc, None if span is None else to_host(fe.f[span[0]: span[1]]))

    def _result(self, fe, chains, n_win, fc, f_pre):
        good = [c for c in chains if c["log10_pfa"] <= VERIFY_MAX_LOG10_PFA]
        best = chains[0] if chains else None
        meas = {"carrier_offset_hz": round(fe.f_off), "windows": n_win, "bursts": int(len(fe.start)),
                "transmissions": len(good), "sync_hits": len(chains)}
        events = chain_events(fe, chains, fc)
        size = {"n": int(n_win)}
        if best is None:
            return self.result(None, 0.0, f"no sync codeword in {len(fe.start)} bursts", meas,
                               {"chains": [], "_front_end": fe, "windows": max(int(n_win), 1)}, events=events, search=size)
        rate_meas = None
        if f_pre is not None:
            rate_meas = bit_rate_from_crossings(f_pre, fe.fs, best["sps"])
        bi = int(np.clip(np.searchsorted(fe.start, best["sample"], side="right") - 1, 0, max(len(fe.start) - 1, 0)))
        dc = float(fe.dc[bi]) if len(fe.dc) else 0.0
        meas.update({"bit_rate_hz": best["rate"], "bit_rate_measured_hz": (round(rate_meas, 1) if rate_meas else None),
                     "deviation_hz": round(best["dev_hz"]), "carrier_offset_hz": round(fe.f_off + dc),
                     "inverted": best["inverted"],
                     "polarity": "ITU (bit 1 = lower frequency)" if best["inverted"] else "reversed (bit 1 = higher frequency)",
                     "syncs": len(best["syncs"]), "sync_errors": [best["n_err"]] + best["follow_err"],
                     "preamble_errors": best["pre_err"], "t_s": round(best["sample"] / fe.fs, 4)})
        ev = (f"POCSAG {best['rate']:g} bit/s: sync codeword ({best['n_err']} errors)"
              + (f", preamble ({best['pre_err']} errors in {PRE_BITS})" if best["pre_err"] is not None else "")
              + (f", {len(best['syncs']) - 1} more sync(s) at the 544-bit batch spacing" if len(best["syncs"]) > 1 else "")
              + f"; {len(good)} transmission(s), log10 Pfa {best['log10_pfa']:.1f}")
        pfa = self.bound_events(events, size)          # = best["log10_pfa"], the best chain's bound
        return self.result(pfa, score=float(-best["log10_pfa"]), evidence=ev, measurements=meas,
                           handoff={"chains": good, "_front_end": fe, "windows": max(int(n_win), 1)}, events=events, search=size)


VERIFIER = PocsagVerifier()
