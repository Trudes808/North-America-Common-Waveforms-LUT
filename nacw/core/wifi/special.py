"""Emitters identified above the PHY: Wi-Fi Direct (P2P) / Wi-Fi Aware (NAN) and Apple AWDL. Their PPDUs are
ordinary non-HT OFDM PPDUs; what names the protocol is fixed structure at the start of the MPDU, which the
verifiers test as a known pattern on the decoded first octets (`psdu.decode_heads`, no FCS needed), and the
demodulators then check by the FCS and parse.

Patterns (octet offsets in the MPDU; every listed octet must match exactly; `bits` counts the fixed bits):
  AWDL action      FC0 = 0xD0 (management, action), A1 = ff:ff:ff:ff:ff:ff, A3 = 00:25:00:ff:94:73 (the fixed
                   AWDL BSSID), body 7f 00 17 f2 08 (vendor-specific category 127, Apple OUI, type 8 = AWDL)
                   -> 8 + 48 + 48 + 40 = 144 bits. Sources: seemoo-lab/owl src/frame.h (catalog), and on air:
                   every AWDL frame with a valid FCS in the 2026-11 captures (2437, 5180, 5745 MHz) has these
                   octets, followed by version 0x10.
  NAN SDF          FC0 = 0xD0 or 0xE0 (action / action no-ack), A1 = 51:6f:9a:01:00:00, body 04 09 50 6f 9a 13
                   (public action, vendor specific, WFA OUI, type 0x13) -> 7 + 48 + 48 = 103 bits
                   (opendroneid-core-c wifi.c, catalog wifi_direct_nan; not seen on air)
  NAN beacon       FC0 = 0x80, A1 = broadcast, A3 starts 50:6f:9a:01 (NAN cluster ID) -> 8 + 48 + 32 = 88 bits
  P2P GO beacon    FC0 = 0x80 or 0x50 (beacon / probe response), body octet 12 = 0 (SSID element) and the SSID
                   starting "DIRECT-" (Wi-Fi P2P specification: a P2P group's SSID) -> 8 + 8 + 56 = 72 bits; seen
                   on air on 2437 MHz (printers' DIRECT-xx groups, with the WFA P2P element, OUI type 9)
  P2P action       FC0 = 0xD0, body 04 09 50 6f 9a 09 (public action, vendor specific, WFA OUI, type 9 = P2P)
                   -> 8 + 48 = 56 bits
False alarm of a match: a PPDU whose first octets are not of that protocol matches pattern j with probability at
most 2^-bits_j (the decoded octets of noise are coins; a frame of another kind differs in a fixed field), so k
matches among n headers decoded: P <= (n sum_j 2^-bits_j)^k / k!.

Events (phase 5F): stage 2, one per matching PPDU (ofdm_verify.ppdu_events: L-STF start to L-SIG end, its 20 MHz
channel; log10_p = log10 sum_j 2^-bits_j), bounded by `bound_events` with the n of the whole search (`search_of`);
stage 3, one per MPDU whose FCS passed and that still matches (32 bits), counted by `check_events`.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..backend import to_host
from . import detect, mac, psdu
from .ppdu import FS

BCAST = b"\xff" * 6
AWDL_BSSID = bytes.fromhex("002500ff9473")
NAN_SDF_DA = bytes.fromhex("516f9a010000")
WFA = bytes.fromhex("506f9a")
HEAD_OCTETS = 48

# (name, protocol, bits, test(octets) -> bool)
PATTERNS = (
    ("awdl_action", "awdl", 144, lambda b: len(b) >= 29 and b[0] == 0xD0 and b[4:10] == BCAST and b[16:22] == AWDL_BSSID
     and b[24:29] == bytes.fromhex("7f0017f208")),
    ("nan_sdf", "nan", 103, lambda b: len(b) >= 30 and b[0] in (0xD0, 0xE0) and b[4:10] == NAN_SDF_DA
     and b[24:30] == bytes.fromhex("0409506f9a13")),
    ("nan_beacon", "nan", 88, lambda b: len(b) >= 20 and b[0] == 0x80 and b[4:10] == BCAST and b[16:20] == WFA + b"\x01"),
    ("p2p_go", "p2p", 72, lambda b: len(b) >= 45 and b[0] in (0x80, 0x50) and b[36] == 0 and b[38:45] == b"DIRECT-"),
    ("p2p_action", "p2p", 56, lambda b: len(b) >= 30 and b[0] == 0xD0 and b[24:30] == bytes.fromhex("0409506f9a09")),
)
PROTOCOLS = {"wifi_awdl_apple": ("awdl",), "wifi_direct_nan": ("nan", "p2p")}


def heads(fe) -> dict:
    """First HEAD_OCTETS octets of every non-HT PPDU of the front end (decoded once, kept on the front end)."""
    h = getattr(fe, "_heads", None)
    if h is None:
        idx = np.nonzero(fe.host("fmt") == detect.NON_HT)[0] if fe.n else np.zeros(0, dtype=np.int64)
        h = psdu.decode_heads(fe, idx, HEAD_OCTETS)
        fe._heads = h
    return h


def match(octets: bytes, protocols: tuple):
    for name, proto, bits, test in PATTERNS:
        if proto in protocols and test(octets):
            return name
    return None


def pattern_p(protocols: tuple) -> float:
    """Chance that one header not of these protocols matches one of their patterns: sum_j 2^-bits_j."""
    return sum(2.0 ** -bits for _, proto, bits, _ in PATTERNS if proto in protocols)


def evidence(fe, protocols: tuple) -> dict:
    """Matches of the protocols' patterns among the decoded headers: k, n, log10 of the expected chance matches."""
    h = heads(fe)
    hits = {}
    for i, b in h.items():
        m = match(b, protocols)
        if m:
            hits[i] = m
    p = pattern_p(protocols)
    n = max(len(h), 1)
    return {"k": len(hits), "n": len(h), "hits": hits, "log10_lam": math.log10(n * p),
            "kinds": dict(Counter(hits.values())), "p": p}


def search_of(ev: dict) -> dict:
    """The size of the whole search behind `evidence` (VerifyResult.search): headers decoded, the match chance p."""
    return {"n": int(ev["n"]), "p": float(ev["p"])}


def bound_events(events: list, search: dict) -> float | None:
    """log10 P(>= k chance matches) <= (n p)^k / k! for k = the matching PPDUs given (one event each), n and p of
    the whole search (search_of). None for none."""
    from ...stage2_verify.base import log10_poisson_tail
    if not events:
        return None
    return log10_poisson_tail(math.log10(max(int(search["n"]), 1) * float(search["p"])), len(events))


def hit_events(fe, hits: dict, fc: float, protocols: tuple) -> list:
    """One Event per matching PPDU (hits: {ppdu index: pattern name}, in PPDU order), log10_p = log10 pattern_p."""
    from .ofdm_verify import ppdu_events
    idx = sorted(hits)
    evs = ppdu_events(fe, idx, fc, log10_p=math.log10(pattern_p(protocols)))
    for e, i in zip(evs, idx):
        e.stats["match"] = hits[i]
    return evs


def check_events(events: list, search: dict, confirm_bits: float) -> tuple:
    """(integrity bits, ok, weak) of MPDUs whose FCS passed and that match (32 bits each): the bits net of log2
    C(PSDUs tried in the whole search, passed), ok when they reach confirm_bits, never weak."""
    from ...stage3_demod.base import integrity_from
    bits = integrity_from([e.bits for e in events], int(search.get("tried", len(events)))) if events else 0.0
    return bits, bool(bits >= confirm_bits), False


def timing(fe, idx: list) -> dict:
    """Timing of the matching PPDUs: count, span and the median interval between consecutive ones (s)."""
    if not idx:
        return {}
    t = np.sort(np.asarray(to_host(fe.stf_start))[np.asarray(idx)] / FS)
    out = {"first_s": round(float(t[0]), 6), "span_s": round(float(t[-1] - t[0]), 6)}
    if len(t) > 1:
        out["median_interval_ms"] = round(float(np.median(np.diff(t))) * 1e3, 3)
    return out


def walk_tlv(b: bytes, start: int, len_octets: int = 2) -> tuple:
    """Type-length-value walk (type 1 octet, length `len_octets` little-endian): ([(type, length)], ends exactly)."""
    out, i = [], start
    while i + 1 + len_octets <= len(b):
        t = b[i]
        ln = int.from_bytes(b[i + 1: i + 1 + len_octets], "little")
        if i + 1 + len_octets + ln > len(b):
            return out, False
        out.append((t, ln, i + 1 + len_octets))
        i += 1 + len_octets + ln
    return out, i == len(b)


def awdl_body(mpdu: bytes) -> dict:
    """AWDL action frame after the 24-octet header (FCS stripped): version, subtype, TLV types. TLV values (host
    names among them) are not returned."""
    b = mpdu[24:-4]
    if len(b) < 16:
        return {}
    tl, exact = walk_tlv(b, 16)
    return {"version": f"{b[5] >> 4}.{b[5] & 15}", "subtype": int(b[6]), "tlv_types": [t for t, _, _ in tl],
            "tlv_walk_exact": exact}


def nan_body(mpdu: bytes) -> dict:
    """NAN SDF after its 6-octet action header: attribute IDs and the service IDs of Service Descriptor
    attributes (ID 0x03: 6-octet hashed service name)."""
    b = mpdu[24:-4]
    tl, exact = walk_tlv(b, 6)
    sids = [b[o: o + 6].hex() for t, ln, o in tl if t == 0x03 and ln >= 6]
    return {"attribute_ids": [t for t, _, _ in tl], "service_ids": sids, "attr_walk_exact": exact}


__all__ = ["PATTERNS", "PROTOCOLS", "HEAD_OCTETS", "heads", "match", "evidence", "timing", "awdl_body", "nan_body",
           "walk_tlv", "pattern_p", "search_of", "bound_events", "hit_events", "check_events"]
