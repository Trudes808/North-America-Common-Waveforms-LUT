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
PPDUs that all pass, with signalling fields of different content: PPDUs whose signalling bits are equal are one check (2026-12-27). Stage 3 reads only management bodies and headers ("identify, do not intercept").

Events (phase 5F): one per signalling-field CRC that passed (group ("sig", hash of the field's bits), its PPDU, SIG_BITS) and one per MPDU whose
FCS passed (group "fcs", its PPDU's span, 32 bits), placed as ofdm_verify.ppdu_events. `check_events` turns any set
of them into (integrity bits, ok, weak): per check, the bits net of log2 C(tried in the whole search, passed), summed, equal signalling fields once (tried as well);
ok when the sum reaches the demodulator's CONFIRM_BITS.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


from ..backend import to_host
from ..events import distinct
from . import detect, ofdm_verify, ppdu, psdu
from .frames import FrameSummary

SIG_BITS = {"ht": 8, "vht": 8, "he": 4, "eht": 4}
SIG_FIELD = {"ht": "ht_bits", "vht": "vht_bits", "he": "he_bits", "eht": "he_bits"}      # the signalling field that CRC is part of, where equal ones count once
MAX_PSDUS = 96                 # DATA fields decoded per emission (management first: lowest rate, shortest)
CHECKS = (("sig", "signalling CRC"), ("fcs", "FCS"))      # the two checks, in the order their bits are summed


def _pick(fe, idx: list, max_n: int) -> list:
    """The PPDUs worth decoding first: lowest rate (management frames, beacons), then shortest."""
    if not idx:
        return []
    i = np.asarray(idx, dtype=np.int64)
    rate = fe.hval("lsig", "rate_mbps")[i]
    ln = fe.hval("lsig", "length")[i]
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
    return confirm_many([(fe, group, idx_pass, max_psdus, fc, spans)])[0]


def _sig_words(fe, group: str, idx: list) -> dict:
    """{PPDU: hash of the bits of its signalling field}; each PPDU its own where SIG_FIELD names no field."""
    if not idx or group not in SIG_FIELD:
        return {int(i): int(i) for i in idx}
    b = np.asarray(to_host(getattr(fe, SIG_FIELD[group])[fe.xp.asarray(np.asarray(idx, dtype=np.int64))])).astype(np.uint8)
    return {int(i): hash(r.tobytes()) for i, r in zip(idx, b)}


def confirm_many(items: list) -> list:
    """confirm() of several rows at once (phase 8F4: a Wi-Fi demod_rows call): items [(fe, group, idx_pass, max_psdus,
    fc, spans)] -> [dict], each equal to confirm() of that item alone; the PSDUs of every row are decoded together
    (psdu.decode_many: one decode chain per rate group over all rows)."""
    outs, todo = [], []
    for fe, group, idx_pass, max_psdus, fc, spans in items:
        ev = ofdm_verify.format_evidence(fe, group)
        out = {"group": group, "n_class": ev["n_class"], "k_sig": ev["k"], "sig": None, "fcs": None, "results": [],
               "summary": FrameSummary(), "events": [], "search": {}}
        if group in SIG_BITS:
            # count the CRC-8 / CRC-4 alone; tail and reserved bits are required (already in the pass mask)
            out["sig"] = (SIG_BITS[group], ev["n_class"], ev["k"])
            words = _sig_words(fe, group, ev["idx_class"])
            sig = ofdm_verify.ppdu_events(fe, ev["idx"], fc, kind="SIG", bits=SIG_BITS[group])
            for e in sig:
                e.group = ("sig", words[e.stats["ppdu"]])
            out["events"] += sig
            out["search"]["sig_tried"] = len(set(words.values()))
        decodable = []
        if group in ("non_ht", "ht"):
            decodable = ev["idx"] if idx_pass is None else idx_pass
        if decodable:
            todo.append((len(outs), fe, pick_in_spans(fe, decodable, max_psdus, spans)))
        outs.append((out, fe, fc))
    for (k, _, _), res in zip(todo, psdu.decode_many([(fe, sel) for _, fe, sel in todo])):
        out, fe, fc = outs[k]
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
    for out, _, _ in outs:
        out["search"]["tried"] = sum(int(t[1]) for t in (out["sig"], out["fcs"]) if t is not None)
    return [o for o, _, _ in outs]


def row_fronts(X, fs: float, rows: list) -> list:
    """(front end, handoff or None) of every row of a demod_rows call (phase 8F4): the verifier's front end when it
    verified this very band (stage3 base usable_handoff: no second search), else the cut's own (ofdm_verify.front_ends:
    kept per cut, so the verifier's search is not repeated either)."""
    from ...stage3_demod.base import usable_handoff
    hands = [usable_handoff(r.ver, r.fc, fs) for r in rows]
    need = [i for i, h in enumerate(hands) if h is None or "_fe" not in h]
    fes: list = [h["_fe"] if (h is not None and "_fe" in h) else None for h in hands]
    if need:
        for i, fe in zip(need, ofdm_verify.front_ends([X[i] for i in need], fs, [rows[i] for i in need])):
            fes[i] = fe
    return list(zip(fes, hands))


class DecodeRows:
    """The batched contract of the seven demodulators on the shared front end (phase 8F4): rows are the verified (emission,
    20 MHz channel) cuts; demod_rows decodes the PSDUs of every row of the call together (confirm_many /
    psdu.decode_many) and builds each row's result on the host (`decode_front`, the waveform's: what decode() builds
    from one front end). The host engine keeps demod_iq row by row (the base run_rows)."""

    rows_native = True
    row_bytes_factor = 0.05          # the decode holds the PPDUs' segments, not the rows (the cuts are the emissions')

    def demod_rows(self, X, fs, rows):
        import time
        t0 = time.time()
        return self.decode_fronts(row_fronts(X, fs, rows), [r.fc for r in rows], t0)


def integrity_parts(events: list, search: dict) -> list:
    """[(check, passed, tried, net bits)] of the checks (CHECKS order) that passed among `events`: the check bits of
    the passes net of log2 C(tried, passed), tried = that check's count in the whole search (confirm's `search`); signalling fields of equal content count once."""
    from ...stage3_demod.base import integrity_from
    out = []
    for g, _ in CHECKS:
        b = [e.bits for e in distinct([e for e in events if isinstance(e.group, tuple) and e.group[0] == g])] if g == "sig" else [e.bits for e in events if e.group == g]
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


__all__ = ["confirm", "confirm_many", "row_fronts", "DecodeRows", "sig_fields", "rate_table", "SIG_BITS", "MAX_PSDUS"]
