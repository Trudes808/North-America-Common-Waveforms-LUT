"""The joint form (nacw/stage3_demod/base.py, phase 6B round 2) for packets that carry SEVERAL checks: the 4800 sym/s
4FSK land-mobile waveforms DMR (a burst: CACH TACT, slot type, CRC / RS block) and P25 phase 1 (a frame: NID, then
TSBKs, a PDU header or an RS word). Used by nacw/stage3_demod/waveforms/dmr.py and p25_phase1.py only.

base.joint_from takes each event as one located packet (k = events). Here one packet's passed checks are several
events: they are grouped by packet (Event.stats[key], the sample of the sync hit the verifier located the packet by),
the packet's sync term is read from the ONE of its events that carries it (Event.log10_p, the verifier's per-window
term of that hit) and the window penalty counts packets, not checks:

    packet j:   C_j = sum over its passed checks of (c - log2 m)  (m = Event.stats["check_tries"]),   s_j = -log2 p_j
    J = the packets that carry a sync term and whose own checks reach C_j >= min_check_bits
    bits = [ sum_{j in J} (C_j + s_j) - log2 C(N, |J|) ]+  +  [ sum of the other packets' check bits - log2 C(tried, n) ]+

The first bracket is base.joint_from with one term per packet (sum of base.joint_term over the packet's events), N the
windows of the verifier's whole search (search["windows"]); the second is base.integrity_from over the n checks of the
packets left out of J, net of every check tried in the whole search (search["tried"]), as before the joint form. Under
the null (independent random bits) the packets are distinct windows, so the product of the two bounds bounds both
together; each bracket is floored at 0 (a bound above 1 says nothing). A packet's checks never add more than one sync
term and C(N, k) never counts a packet twice.

min_check_bits: both callers pass the floor of stage3_demod.base, JOINT_MIN_CHECK_BITS = 16 (its notes "Two nulls,
and the floor"). The joint form's null is noise or a foreign signal: random bits at the sync AND in the packet. A
transmitter that sends the genuine sync around content that is not a valid packet (the scenes' DMR bursts: a sync and
a random payload) passes the sync test at every packet; there the checks are the only evidence, and a check that random
content passes with probability 2^-c lets K such packets confirm with probability about K 2^-c. DMR's checks are short
(TACT 3 bits, a slot type with 3 corrections 1.6: a third of random words pass it) and the sync term would confirm a
record of syncs with random payloads at once (tests/test_wf_dmr.py::test_sync_only_bursts_verify_but_never_confirm);
at the floor a DMR burst needs a CRC-CCITT, or an RS(12,9) with a slot type of <= 2 corrections or a clean TACT, which
random content gives with 2^-18.1 per burst (tests/test_joint_payload_g3.py); P25's NID alone has c >= 21.7
(BCH(63,16) + parity, <= 6 corrections: 2^-22.9 per random frame with a defined DUID), above the floor. A packet below
the floor is counted as before, check bits only.
"""
from __future__ import annotations

import math

LOG2_10 = math.log2(10.0)


def packets(events: list, key: str) -> list[list]:
    """The events grouped by packet (stats[key]), in order of first appearance; an event without the key is a packet
    of its own."""
    out: dict = {}
    for e in events:
        k = e.stats.get(key)
        out.setdefault(("p", k) if k is not None else ("e", id(e)), []).append(e)
    return list(out.values())


def packet_check_bits(evs: list) -> float:
    """C_j: the packet's passed checks, each net of log2 of the hypotheses it was tried at (check_tries)."""
    return sum(float(e.bits) - math.log2(max(int(e.stats.get("check_tries", 1) or 1), 1)) for e in evs)


def packet_sync_bits(evs: list) -> float | None:
    """s_j = -log2 p_j of the packet's sync (the one event carrying log10_p; the weakest if several do), None without."""
    lp = [float(e.log10_p) for e in evs if e.log10_p is not None]
    return -max(lp) * LOG2_10 if lp else None


def packet_joint_bits(events: list, search: dict, key: str, min_check_bits: float = 0.0) -> float:
    """The figure of the module docstring over these events (a whole band or any subset): the joint form over the
    packets of J (k = packets, N = search["windows"]) plus the integrity form of the other packets' checks
    (search["tried"]). 0 for none."""
    from ..stage3_demod.base import integrity_bits, integrity_from
    if not events:
        return 0.0
    joint, rest = [], []
    for evs in packets(events, key):
        c, s = packet_check_bits(evs), packet_sync_bits(evs)
        if s is not None and c >= min_check_bits:
            joint.append(c + s)
        else:
            rest.extend(float(e.bits) for e in evs)
    out = 0.0
    if joint:
        k = len(joint)
        out += integrity_bits(sum(joint), max(int(search.get("windows", k) or k), k), k)
    if rest:
        out += integrity_from(rest, search.get("tried", len(rest)))
    return out
