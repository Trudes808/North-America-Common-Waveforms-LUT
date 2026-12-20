"""The joint form (nacw/stage3_demod/base.py, joint_from) when ONE located packet carries several checks.

A POCSAG batch (one sync codeword, 16 BCH(31,21) codewords) and a FLEX frame (one Sync 1, its FIW and block words) are
located by one sync and checked word by word: every word that passes is one Event of the demodulator. The sync term of
the packet is counted once, on one of its events (the one with log10_p set; the others keep None), and the window
penalty counts packets, not words. Events of one packet share Event.group; stats["check_tries"] = n, the words of that
packet that were checked. Under the null (random bits after a sync that matched by chance) j given words of a located
packet pass with 2^-sum(c) and the j can be any j of the n: per packet

    c_packet - log2 m_packet - log2 p = sum_j c_w - log2 C(n, j) - log2 p

and K packets among the N windows of the verifier's search: sum over packets - log2 C(N, K) (joint_from with
m_packet = C(n, j); for j = 1 it is joint_term of the lone event, check_tries = n). A packet of the set without its
sync-carrying event counts its words alone, still net of the window penalty. Used by the POCSAG and FLEX demodulators.
"""
from __future__ import annotations

import math

LOG2_10 = math.log2(10.0)


def _log2_comb(n: int, k: int) -> float:
    n = max(int(n), 0)
    k = min(max(int(k), 0), n)
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)


def packet_bits(events: list) -> float:
    """The bits of the checks of ONE located packet in a set (module docstring), before the window penalty:
    sum c_w - log2 C(n, j) - log2 p, p the sync term of the one event that carries it (none: 0)."""
    j = len(events)
    n = max([int(e.stats.get("check_tries", 1) or 1) for e in events] + [j])
    lp = next((float(e.log10_p) for e in events if e.log10_p is not None), 0.0)
    return float(sum(float(e.bits) for e in events)) - _log2_comb(n, j) - lp * LOG2_10


def joint_packets(events: list, n_windows: float) -> float:
    """The joint form over a set of passed checks grouped into located packets by Event.group (module docstring):
    the sum of packet_bits net of log2 C(N, K), K the packets in the set, N the windows of the WHOLE search (at least
    K); floored at 0, 0 for none. An event without a group is a packet of its own."""
    if not events:
        return 0.0
    by: dict = {}
    for i, e in enumerate(events):
        by.setdefault(("g", e.group) if e.group is not None else ("e", i), []).append(e)
    k = len(by)
    total = sum(packet_bits(es) for es in by.values())
    n = max(int(n_windows), k)
    return max(0.0, total - _log2_comb(n, k))
