"""What the five OFDM generation demodulators (and NAN / AWDL above them) share: the confirmation of a format from
its PPDUs, as integrity bits net of everything tried, the open fields and the payload state.

    c = confirm(fe, "ht")       # dict: sig (check bits, tried, passed), fcs (32, tried, passed), fields, summary

Integrity sources per format (the counting rule, `integrity_bits` of the stage-3 base, is applied by the stage
files on these triples):
  non-HT  the FCS CRC-32 of every decoded PSDU (MPDU), one try per PPDU
  HT      the HT-SIG CRC-8 of every PPDU in the HT class (8 bits each; the tail and reserved bit are required but
          not counted), plus the FCS of the single-stream BCC PSDUs (MCS 0-7, 20 MHz, no STBC / LDPC), one try
          per MPDU checked (A-MPDU subframes included)
  VHT     the VHT-SIG-A CRC-8 of every PPDU in the class (the DATA field is not decoded)
  HE      the HE-SIG-A CRC-4 (4 bits each, the definition settled on air: 74 of 75 real HE PPDUs)
  EHT     the U-SIG CRC-4 (same definition; no EHT PPDU was on air in the captures)
A single CRC-4 or CRC-8 never confirms: the cascade needs >= 24 bits net, so three HT / VHT PPDUs or six HE / EHT
PPDUs that all pass. Stage 3 reads only management bodies and headers ("identify, do not intercept").

Events (phase 5F): one per signalling-field CRC that passed (group "sig", its PPDU, SIG_BITS) and one per MPDU whose
FCS passed (group "fcs", its PPDU's span, 32 bits), placed as ofdm_verify.ppdu_events. `check_events` turns any set
of them into (integrity bits, ok, weak): per check, the bits net of log2 C(tried in the whole search, passed), summed;
ok when the sum reaches the demodulator's CONFIRM_BITS.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..backend import to_host
from . import detect, ofdm_verify, ppdu, psdu
from .frames import FrameSummary

SIG_BITS = {"ht": 8, "vht": 8, "he": 4, "eht": 4}
MAX_PSDUS = 96                 # DATA fields decoded per emission (management first: lowest rate, shortest)
CHECKS = (("sig", "signalling CRC"), ("fcs", "FCS"))      # the two checks, in the order their bits are summed


def _pick(fe, idx: list, max_n: int) -> list:
    """The PPDUs worth decoding first: lowest rate (management frames, beacons), then shortest."""
    if not idx:
        return []
    i = np.asarray(idx, dtype=np.int64)
    rate = np.asarray(to_host(fe.lsig["rate_mbps"]))[i]
    ln = np.asarray(to_host(fe.lsig["length"]))[i]
    order = np.lexsort((ln, rate))
    return i[order[:max_n]].tolist()


def in_spans(fe, idx: list, spans) -> list[bool]:
    """For each PPDU index: does its span (L-STF start to its end per L-SIG, s from the cut's start) overlap one of
    `spans` ((t0, t1) s from the cut's start, merged)?"""
    if not idx or not spans:
        return [False] * len(idx)
    i = np.asarray(idx, dtype=np.int64)
    t0 = np.asarray(fe.host("stf_start"))[i] / ppdu.FS
    t1 = np.asarray(fe.host("end"))[i] / ppdu.FS
    sp = sorted(spans)
    starts = np.array([a for a, _ in sp])
    ends = np.maximum.accumulate(np.array([b for _, b in sp]))
    j = np.searchsorted(starts, t1, side="left") - 1                   # the last span starting before the PPDU ends
    return [bool(jj >= 0 and ends[jj] > a) for jj, a in zip(j.tolist(), t0.tolist())]


def pick_in_spans(fe, idx: list, max_n: int, spans=None, order=None) -> list:
    """File mode (phase 6B round 2): every PPDU inside the detector's boxes (`spans`, the cut's time) is decoded, and
    `max_n` more of the others, chosen by `order` (default _pick: lowest rate, then shortest). Without spans (the whole-
    band search of the live loop) this is `order(fe, idx, max_n)`: the cap as before."""
    order = order or _pick
    if not spans:
        return order(fe, idx, max_n)
    inside = in_spans(fe, idx, spans)
    a = [i for i, f in zip(idx, inside) if f]
    rest = [i for i, f in zip(idx, inside) if not f]
    return sorted(a) + order(fe, rest, max_n)


def confirm(fe, group: str, idx_pass: list | None = None, max_psdus: int = MAX_PSDUS, fc: float = 0.0, spans=None) -> dict:
    """The checks of a format group on the front end's PPDUs: SIG CRC triple, FCS triple, decoded MPDUs; `events`
    (every check that passed, placed around the cut's centre fc) and `search` (the checks tried) for check_events.
    `spans` (file mode: the detector's boxes on this channel, the cut's time): the PSDUs inside them are all decoded,
    max_psdus more elsewhere (pick_in_spans)."""
    ev = ofdm_verify.format_evidence(fe, group)
    out = {"group": group, "n_class": ev["n_class"], "k_sig": ev["k"], "sig": None, "fcs": None, "results": [],
           "summary": FrameSummary(), "events": [], "search": {}}
    if group in SIG_BITS:
        if group in ("ht", "vht"):
            # count the CRC-8 alone; tail and reserved bits are required (already in the pass mask)
            out["sig"] = (SIG_BITS[group], ev["n_class"], ev["k"])
        else:
            out["sig"] = (SIG_BITS[group], ev["n_class"], ev["k"])
        out["events"] += ofdm_verify.ppdu_events(fe, ev["idx"], fc, kind="SIG", bits=SIG_BITS[group], group="sig")
        out["search"]["sig_tried"] = int(ev["n_class"])
    decodable = []
    if group == "non_ht":
        decodable = ev["idx"] if idx_pass is None else idx_pass
    elif group == "ht":
        decodable = ev["idx"] if idx_pass is None else idx_pass
    if decodable:
        res = psdu.decode(fe, pick_in_spans(fe, decodable, max_psdus, spans))
        out["results"] = res
        tried = sum(r.n_fcs_tried for r in res)
        passed = sum(len(r.mpdus) for r in res)
        out["fcs"] = (32, tried, passed)
        for r in res:
            for m in r.mpdus:
                out["summary"].add(m, r.kind, rate_mbps=None, t_s=r.t_s)
        out["events"] += ofdm_verify.ppdu_events(fe, [r.index for r in res for _ in r.mpdus], fc, kind="MPDU",
                                                 bits=32.0, group="fcs")
        out["search"]["fcs_tried"] = int(tried)
    out["search"]["tried"] = sum(int(t[1]) for t in (out["sig"], out["fcs"]) if t is not None)
    return out


def integrity_parts(events: list, search: dict) -> list:
    """[(check, passed, tried, net bits)] of the checks (CHECKS order) that passed among `events`: the check bits of
    the passes net of log2 C(tried, passed), tried = that check's count in the whole search (confirm's `search`)."""
    from ...stage3_demod.base import integrity_from
    out = []
    for g, _ in CHECKS:
        b = [e.bits for e in events if e.group == g]
        if b:
            n = int(search.get(f"{g}_tried", len(b)))
            out.append((g, len(b), n, integrity_from(b, n)))
    return out


def check_events(events: list, search: dict, confirm_bits: float) -> tuple:
    """(integrity bits, ok, weak) of a set of passed checks: integrity_parts summed, ok when the sum reaches
    confirm_bits (one CRC-4 / CRC-8 alone never does), never weak. The whole band and a track's own subset."""
    bits = 0.0
    for _, _, _, net in integrity_parts(events, search):
        bits += net
    return bits, bool(bits >= confirm_bits), False


def sig_fields(fe, group: str, ev_idx: list) -> dict:
    """Open fields of the signalling fields of the passing PPDUs (the verifier's measurements, for stage 3)."""
    ev = ofdm_verify.format_evidence(fe, group)
    m = ofdm_verify.measurements(fe, group, ev)
    drop = ("plateaus", "lsig_decodes", "in_class", "passed", "first_ppdu_s", "ltf_lag64_median",
            "ltf_compact_median")
    return {k: v for k, v in m.items() if k not in drop}


def rate_table(results) -> dict:
    by, ok = Counter(), Counter()
    for r in results:
        by[r.rate] += 1
        ok[r.rate] += int(r.fcs_ok)
    return {k: f"{ok[k]}/{by[k]}" for k in by}


__all__ = ["confirm", "sig_fields", "rate_table", "SIG_BITS", "MAX_PSDUS"]
