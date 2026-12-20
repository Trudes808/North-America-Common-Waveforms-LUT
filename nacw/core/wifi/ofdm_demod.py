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
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..backend import to_host
from . import detect, ofdm_verify, psdu
from .frames import FrameSummary

SIG_BITS = {"ht": 8, "vht": 8, "he": 4, "eht": 4}
MAX_PSDUS = 96                 # DATA fields decoded per emission (management first: lowest rate, shortest)


def _pick(fe, idx: list, max_n: int) -> list:
    """The PPDUs worth decoding first: lowest rate (management frames, beacons), then shortest."""
    if not idx:
        return []
    i = np.asarray(idx, dtype=np.int64)
    rate = np.asarray(to_host(fe.lsig["rate_mbps"]))[i]
    ln = np.asarray(to_host(fe.lsig["length"]))[i]
    order = np.lexsort((ln, rate))
    return i[order[:max_n]].tolist()


def confirm(fe, group: str, idx_pass: list | None = None, max_psdus: int = MAX_PSDUS) -> dict:
    """The checks of a format group on the front end's PPDUs: SIG CRC triple, FCS triple, decoded MPDUs."""
    ev = ofdm_verify.format_evidence(fe, group)
    out = {"group": group, "n_class": ev["n_class"], "k_sig": ev["k"], "sig": None, "fcs": None, "results": [],
           "summary": FrameSummary()}
    if group in SIG_BITS:
        if group in ("ht", "vht"):
            # count the CRC-8 alone; tail and reserved bits are required (already in the pass mask)
            out["sig"] = (SIG_BITS[group], ev["n_class"], ev["k"])
        else:
            out["sig"] = (SIG_BITS[group], ev["n_class"], ev["k"])
    decodable = []
    if group == "non_ht":
        decodable = ev["idx"] if idx_pass is None else idx_pass
    elif group == "ht":
        decodable = ev["idx"] if idx_pass is None else idx_pass
    if decodable:
        res = psdu.decode(fe, _pick(fe, decodable, max_psdus))
        out["results"] = res
        tried = sum(r.n_fcs_tried for r in res)
        passed = sum(len(r.mpdus) for r in res)
        out["fcs"] = (32, tried, passed)
        for r in res:
            for m in r.mpdus:
                out["summary"].add(m, r.kind, rate_mbps=None, t_s=r.t_s)
    return out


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
