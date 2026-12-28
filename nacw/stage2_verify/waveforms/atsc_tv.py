"""ATSC 1.0 (8-VSB) television, signature: the field sync (PN511) at the segment timing the segment syncs give.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, reference implementation bluetooth_le.py):

  front_end(iq, fs)   nacw.core.dsp.vsb.vsb_front_end on every row: pilot (frequency, phase, level), carrier
                      removal, VSB matched filter at 2 fsym, segment sync and symbol clock (832-symbol period, tracked
                      over the whole window), the segment-aligned symbol stream, per-segment PN511 correlations,
                      echo profile, unequalised levels
  search(fe)          every field sync of the window at once: the per-segment PN511 correlations folded modulo 313
                      (nacw.core.dsp.vsb_eq.field_phase), then the sign of every PN511 symbol of every field-sync
                      segment at that phase against the sequence (`pn511_agreement`), the field parity of each from
                      its middle PN63 (it must alternate), batched over rows
  VERIFIER            AtscTvVerifier: verified when the PN511 agreements are too many for chance

False alarm: under noise or any emission without the sequence, the sign of each PN511 symbol agrees with the template
with probability 1/2, independently (the real part of white noise through the VSB matched filter is uncorrelated at
the symbol instants: (g * g)(m T) = r(m T) j^m is imaginary at odd m and zero at even m != 0). k agreements out of
n = 511 x field syncs: P <= P(Bin(n, 1/2) >= k) x H, H = the hypotheses searched: 313 field phases x 1664 segment
phases at 2 samples per symbol x the symbol-clock hypotheses (one per sample of drift over the window within +-200
ppm, at least 1). The signs of different fields are independent only where the fields are: a signal that repeats with the
field period shows one chance match in every field. So the data around the syncs are compared from field to field
(vsb_eq.fields_alike) and both n and k divided by how often one field was counted: 1 for a station. The pilot, the segment-sync comb (comb_z) and the field-parity alternation are measured and
reported, not counted. Needs one whole field sync in the window (>= 24.3 ms); the window is capped at MAX_WINDOW_S.
Sources: ATSC A/53 Part 2 through GNU Radio gr-dtv (atsc_consts.h, atsc_field_sync_mux_impl.cc, atsc_pnXXX_impl.h), as
the catalog record atsc_tv; sequences in nacw.core.seq.atsc (checked against the catalog hex).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import vsb
from ...core.dsp import vsb_eq
from ...core.events import span_event
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import Verifier

WAVEFORM_ID = "atsc_tv"
MAX_WINDOW_S = 1.0                  # longest window analysed (the demodulator decodes the same window)
MIN_WINDOW_S = 0.0245               # one field (24.2 ms) and a segment
CHUNK_SEGMENTS = 32                 # segment-sync tracking block (8 lost the timing of a weak real station)
MAX_PPM = 200.0
# US TV channel centres after the repack (47 CFR 73.603): 2-4 (54-72), 5-6 (76-88), 7-13 (174-216), 14-36 (470-608 MHz)
CHANNEL_CENTRES_HZ = tuple([57e6 + 6e6 * i for i in range(3)] + [79e6, 85e6] + [177e6 + 6e6 * i for i in range(7)]
                           + [473e6 + 6e6 * i for i in range(23)])
CENTRE_RULE = "set:" + ",".join(f"{f:.0f}" for f in CHANNEL_CENTRES_HZ) + ":1.5e6"


def front_end(iq, fs: float):
    """The 8-VSB front end on (N,) or (B, N) complex baseband (the 6 MHz channel centred), at most MAX_WINDOW_S."""
    xp = xp_of(iq)
    x = iq if iq.ndim == 2 else iq[None, :]
    n = min(int(x.shape[-1]), int(MAX_WINDOW_S * fs))
    return vsb.vsb_front_end(xp.ascontiguousarray(x[:, :n]), fs, chunk_segments=CHUNK_SEGMENTS)


CHANNEL_HZ = 6.0e6                  # an event's band: the 6 MHz channel


def segment_time(fe, fs: float, segment: float, row: int = 0) -> float:
    """Seconds from the cut's start at which segment `segment` of the front end's stream begins (its first full
    segment sync at fe.seg_start, segments 832 symbols at the measured symbol clock)."""
    return segment_clock(fe, row)(segment, fs)


def segment_clock(fe, row: int = 0, seg0: float | None = None, ppm: float | None = None):
    """segment_time of one row as a host function t(segment, fs), from the row's first segment start and clock (read
    from the front end once, or given: search() returns both per row; phase 8F3: no read per field or per packet)."""
    if seg0 is None or ppm is None:
        xp = xp_of(fe.symbols)
        h = to_host(xp.stack([xp.asarray(fe.seg_start, dtype=xp.float64).reshape(-1)[row],
                              xp.asarray(fe.clock_ppm, dtype=xp.float64).reshape(-1)[row]]))
        seg0, ppm = float(h[0]), float(h[1])

    def t(segment: float, fs: float) -> float:
        return seg0 / fs + float(segment) * vsb.SEGMENT_SYMBOLS / (vsb.SYMBOL_RATE * (1 + ppm * 1e-6))
    return t


def field_events(fe, fs: float, fc: float, r: dict, row: int = 0) -> list:
    """One Event per field sync of the window (phase 5F): its 832-symbol segment (field phase + 313 k), the 6 MHz
    channel, stats = its PN511 signs agreeing / compared; AtscTvVerifier.bound_events adds them up."""
    out = []
    t_seg = vsb.SEGMENT_SYMBOLS / vsb.SYMBOL_RATE
    clock = segment_clock(fe, row, r.get("seg_start"), r.get("clock_ppm"))
    for k, a in enumerate(r["agree_per_field"]):
        t = clock(r["field_phase"] + vsb.FIELD_SEGMENTS * k, fs)
        out.append(span_event(t, t + t_seg, fc, CHANNEL_HZ, "field sync", stats={"agree": int(a), "compared": vsb_eq.PN511_LEN, "alike": r.get("fields_alike", 1.0)}))
    return out


def hypotheses(n_samples2: int) -> float:
    """H of the bound: 313 field phases x 1664 segment phases x clock hypotheses over n_samples2 samples at 2 fsym."""
    clock = max(1.0, 2 * MAX_PPM * 1e-6 * float(n_samples2))
    return 313.0 * 2 * vsb.SEGMENT_SYMBOLS * clock


def tail_of(compared: int, agree: int, alike: float = 1.0) -> float:
    """log10 P(Bin(n, 1/2) >= k) for the signs compared and agreeing, both divided by `alike` (vsb_eq.fields_alike: copies of one field count once)."""
    return vsb_eq.log10_binom_tail_half(int(compared / alike), int(agree / alike))


def search(fe) -> list[dict]:
    """Every row of a front end: field phase, PN511 sign agreements over every field sync, parities, the bound.
    Array work on the backend for the whole batch; one host transfer of a few numbers per row at the end."""
    xp = xp_of(fe.symbols)
    S = int(fe.n_segments)
    fp = vsb_eq.field_phase(fe.fieldsync.segment_corr)
    k, n, per = vsb_eq.pn511_agreement(fe.symbols, S, fp.phase)
    # field parity of every field sync at the phase: sign of the middle PN63 against the outer two
    _, t63 = vsb.field_templates(xp)
    B = fe.symbols.shape[0]
    K = -(-S // vsb.FIELD_SEGMENTS)
    segs = fp.phase[:, None] + vsb.FIELD_SEGMENTS * xp.arange(K)[None, :]
    inside = segs < S
    yr = fe.symbols.real[:, : S * vsb.SEGMENT_SYMBOLS]
    yr = yr - yr.mean(axis=1, keepdims=True)
    base = xp.clip(segs, 0, S - 1) * vsb.SEGMENT_SYMBOLS
    q = []
    for s0 in vsb.PN63_STARTS:
        pos = base[:, :, None] + s0 + xp.arange(vsb.PN63_LEN)[None, None, :]
        q.append((xp.take_along_axis(yr, pos.reshape(B, -1), axis=1).reshape(B, K, -1) * t63).sum(axis=2))
    par = xp.where(inside, (q[1] * (q[0] + q[2]) < 0).astype(xp.int64), -1)
    host = to_host(xp.stack([fp.phase.astype(xp.float64), fp.score.astype(xp.float64), fp.second.astype(xp.float64),
                             fp.n_fields.astype(xp.float64), k.astype(xp.float64), n.astype(xp.float64)], axis=1))
    per_h, par_h = to_host(per), to_host(par)
    pl = fe.pilot
    pil = to_host(xp.stack([xp.asarray(pl.offset_hz, dtype=xp.float64), xp.asarray(pl.snr_db, dtype=xp.float64),
                            xp.asarray(fe.comb_z, dtype=xp.float64), xp.asarray(fe.clock_ppm, dtype=xp.float64),
                            xp.asarray(fe.mer_db, dtype=xp.float64), xp.asarray(fe.pn511_psr_db, dtype=xp.float64),
                            xp.asarray(fe.seg_start, dtype=xp.float64)], axis=1))
    echo_d, echo_r = to_host(fe.echo_delay_us), to_host(fe.echo_rel_db)
    n2 = int(fe.symbols.shape[-1]) * 2
    H = hypotheses(n2)
    alike = vsb_eq.fields_alike(fe.symbols, S, fp.phase)
    out = []
    for b in range(B):
        ph, sc, sec, nf, kk, nn = host[b]
        pars = [int(v) for v in par_h[b] if v >= 0]
        alt = all(pars[i] != pars[i + 1] for i in range(len(pars) - 1)) if len(pars) > 1 else None
        tail = tail_of(int(nn), int(kk), alike[b]) if nn > 0 else 0.0
        lp = min(0.0, tail + math.log10(H)) if nn > 0 else 0.0
        out.append({"field_phase": int(ph), "fold_score": float(sc), "fold_second": float(sec), "n_fields": int(nf),
                    "agree": int(kk), "compared": int(nn), "agree_per_field": [int(v) for v in per_h[b] if v >= 0],
                    "parities": pars, "parity0": (pars[0] if pars else -1), "parity_alternates": alt,
                    "log10_tail": tail, "fields_alike": float(alike[b]), "log10_hyp": math.log10(H), "log10_pfa": lp,
                    "pilot_offset_hz": float(pil[b, 0]), "pilot_snr_db": float(pil[b, 1]), "comb_z": float(pil[b, 2]),
                    "clock_ppm": float(pil[b, 3]), "mer_unequalised_db": float(pil[b, 4]), "pn511_psr_db": float(pil[b, 5]),
                    "echo_delay_us": [round(float(v), 2) for v in echo_d[b] if np.isfinite(v)],
                    "echo_rel_db": [round(float(v), 1) for v in echo_r[b] if np.isfinite(v)], "n_segments": S,
                    # the row's segment clock (segment_clock: event times without a read per field or packet)
                    "seg_start": float(pil[b, 6])})
    return out


class AtscTvVerifier(Verifier):
    """8-VSB field sync (PN511) at the segment-sync timing on a 6 MHz TV channel."""

    waveform_id = WAVEFORM_ID
    name = "ATSC 1.0 television (8-VSB field sync)"
    bandwidth_hz = 6.0e6
    oversample = 1.1
    centre_rule = CENTRE_RULE                      # the 35 channel centres, box centre within 1.5 MHz
    min_snr_db = -10.0
    min_duration_s = MIN_WINDOW_S
    cost = 20.0
    signature = ("PN511 of every field sync (313-segment period) at the timing of the +5 -5 -5 +5 segment syncs (832 "
                 "symbols at 10.762 Msym/s), signs of all 511 x fields symbols against the sequence; pilot, segment comb, "
                 "PN63 field-parity alternation and echo profile measured")
    false_alarm = ("P(Bin(511 x fields, 1/2) >= agreements) x 313 field phases x 1664 segment phases x clock hypotheses "
                   "(+-200 ppm drift over the window, one per sample at 2 fsym); signs of noise through the VSB matched "
                   "filter are independent at the symbol instants, and fields that repeat (their data compared) count once; pilot / comb / parity not counted")
    sources = ("ATSC A/53 Part 2 (via GNU Radio gr-dtv atsc_consts.h, atsc_field_sync_mux_impl.cc, atsc_pnXXX_impl.h)",
               "47 CFR 73.682(d)")

    evidence_form = "events"            # one event per field sync (every 24.2 ms): its PN511 signs agreeing / compared
    extent = Extent(STANDARD, 5.51e6, "ATSC A/53 part 2: 10.762 Msym/s vestigial sideband, roll-off 0.0576, 5.38 MHz at half power; 99 % of the power",
                    STRETCH, "a station is on all the time")
    # a detector box over adjacent stations (n x 6 MHz) is searched on every TV channel it covers and each station that
    # verifies is reported on its own channel (phase 6G; base Verifier.merge_channels): the merged bound pools the field
    # syncs of the verified channels with the hypotheses of every channel searched (log10 counts add)
    all_channels = True

    def channel_summary(self, r):
        m = r.measurements or {}
        return {k: m.get(k) for k in ("agree", "compared", "pilot_snr_db", "mer_unequalised_db", "clock_ppm", "n_fields")}

    def bound_events(self, events, search):
        """P(Bin(511 x fields, 1/2) >= agreements) x H over these field syncs, H the hypotheses of the whole search
        (search["log10_hyp"]): the module bound, for the band and for any track's own fields."""
        n = sum(int(e.stats.get("compared", 0)) for e in events)
        if n <= 0:
            return None
        k = sum(int(e.stats.get("agree", 0)) for e in events)
        return min(0.0, tail_of(n, k, max(float(e.stats.get("alike", 1.0)) for e in events)) + float(search.get("log10_hyp", 0.0)))

    def centres(self, em, cand=None):
        """TV channels the box covers by at least half a channel (3 MHz), nearest the box centre first: detector boxes
        of adjacent stations merge into n x 6 MHz, and a narrow box (an ATSC pilot alone, a wireless microphone) is
        never given the whole channel's verdict."""
        lo, hi = em.fc - 0.5 * em.bw, em.fc + 0.5 * em.bw
        cov = [c for c in CHANNEL_CENTRES_HZ if min(hi, c + 3e6) - max(lo, c - 3e6) >= 3e6]
        return sorted(cov, key=lambda c: abs(c - em.fc))

    # phase 8P: the batched contract (stage2_verify.base.Verifier.verify_rows), native: one front end and one search over
    # the rows of a call (both take (B, N); the audit of phase 8A measured them row-invariant, 21x over the host at 32
    # rows). Rows of one call share a length: the caller groups them, and a group of other lengths is cut to its own.
    rows_native = True
    row_bytes_factor = 10.0           # pool peak of one verify call / its row's bytes (phase 8A: 28 MB for a 3 MB cut)

    def verify_rows(self, X, fs, rows):
        from ...core.backend import xp_of
        nmax = int(MAX_WINDOW_S * fs)
        out = [None] * len(rows)
        groups: dict[int, list[int]] = {}
        for i, row in enumerate(rows):
            groups.setdefault(min(int(row.n_valid or len(X[i])), nmax), []).append(i)
        for n, ids in groups.items():
            xp = xp_of(X[ids[0]])
            fe = front_end(xp.stack([X[i][:n] for i in ids]), fs)
            for b, (i, r) in enumerate(zip(ids, search(fe))):
                out[i] = self._result(fe, r, b, fs, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        return self._result(fe, search(fe)[0], 0, fs, fc)

    def _result(self, fe, r, row, fs, fc):
        """The VerifyResult of row `row` of a front end and its search result `r` (verify_iq: row 0 of one)."""
        ok_field = r["compared"] > 0
        events = field_events(fe, fs, fc, r, row)
        size = {"log10_hyp": r["log10_hyp"]}
        lp = self.bound_events(events, size) if ok_field else None
        meas = {k: r[k] for k in ("pilot_offset_hz", "pilot_snr_db", "comb_z", "clock_ppm", "mer_unequalised_db",
                                  "pn511_psr_db", "echo_delay_us", "echo_rel_db", "n_fields", "agree", "compared",
                                  "parities", "parity_alternates", "fold_score")}
        meas.update({"symbol_rate_hz": vsb.SYMBOL_RATE * (1 + r["clock_ppm"] * 1e-6), "window_s": round(r["n_segments"] * 832 / vsb.SYMBOL_RATE, 4),
                     "log10_tail": round(r["log10_tail"], 1), "log10_hypotheses": round(r["log10_hyp"], 2)})
        for k in ("pilot_offset_hz", "pilot_snr_db", "comb_z", "clock_ppm", "mer_unequalised_db", "pn511_psr_db", "fold_score"):
            meas[k] = round(float(meas[k]), 3) if np.isfinite(meas[k]) else None
        if ok_field:
            ev = (f"PN511 {r['agree']}/{r['compared']} signs over {r['n_fields']} field syncs (field phase {r['field_phase']}, "
                  f"parities {''.join(map(str, r['parities'][:8]))}), comb z {r['comb_z']:.1f}, pilot "
                  f"{r['pilot_offset_hz']:+.0f} Hz at {r['pilot_snr_db']:.1f} dB, log10 Pfa {lp:.1f}")
        else:
            ev = "no whole field sync in the window"
        handoff = {"field_phase": r["field_phase"], "parity0": r["parity0"], "n_fields": r["n_fields"],
                   "n_segments": r["n_segments"], "_front_end": fe, "_fe_row": row,
                   "_seg_clock": (r["seg_start"], r["clock_ppm"])}
        return self.result(lp, score=float(r["agree"] - r["compared"] / 2), evidence=ev, measurements=meas, handoff=handoff,
                           events=events, search=size)


VERIFIER = AtscTvVerifier()
