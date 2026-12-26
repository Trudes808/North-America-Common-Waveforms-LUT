"""Bluetooth LE beyond legacy 1M advertising, signature: LE 1M and LE 2M packets with any access address (connections on
the data channels, secondary advertising), found blind and checked by the CRC initialisation value distinct packets of
one access address share.

The bluetooth_le verifier tests the advertising access address 0x8E89BED6 at 1 Msym/s on 37 / 38 / 39; a connection uses
its own random AA and CRCInit on the 37 data channels, very often at 2 Msym/s (LE 2M). Both are unknown to a passive
receiver, but each packet carries them: the AA after the preamble, the CRCInit by running the CRC-24 register backwards
from the received CRC over the received PDU (nacw/core/ble/le_phy.py). Two DIFFERENT PDUs (header or payload differ:
the sequence bits of a central / peripheral exchange are enough) that imply the same CRCInit agree on 24 bits that a
random burst matches with probability 2^-24 per pair; identical copies are counted once (a repeated burst agrees with
itself). On air (2026-11 captures) these are LE 2M connection events: empty PDUs 44 us long in pairs 194 us apart
(T_IFS 150 us), deviation 300-500 kHz.

  front_end(iq, fs, rate)   4 samples per symbol at 1 or 2 Msym/s, channel filter, bursts, each burst's offset removed
  search(fe, rate, channel) preambles (8 / 16 alternating bits, <= 1 error), AA, de-whitened header, CRCInit
  VERIFIER                  verified when some AA's distinct PDUs agree on one CRCInit (or the advertising AA's PDUs pass
                            CRC-24 with 0x555555 at 2 Msym/s; at 1 Msym/s that is bluetooth_le's signature) beyond chance

False alarm. A link of k distinct PDUs agreeing on one CRCInit: P <= sum over AA groups g of C(n_g, k) 2^(-24 (k - 1)),
n_g the distinct PDUs of group g with a complete CRC (every group and every k-subset is a chance); the AA repeat is not
counted (a structured source repeats its own bits). Phase 17V: against Bluetooth's own advertising, whose packets agree on
their CRCInit as a link's do, the rules a link's AA obeys (good_packets): two advertising packets with the same AA bit
wrong used to be a "link". The advertising AA at 2M: k CRC passes with the known CRCInit among
n candidates: C(n, k) 2^(-24 k). Both rates are tried: + log10 2.
Sources: Bluetooth Core Specification 6.0 Vol 6 Part A (LE 2M: 2 Msym/s, +-500 kHz), Part B 2.1-2.4 (preamble, AA,
data-channel PDU, CRC); Sniffle (CRCInit recovery from a packet), via nacw/core/ble/le_phy.py.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from ...core.ble import le_phy
from ...core.ble.rows import RowsThroughBatch, by_length, stack_rows
from ...core.dsp.recent import RecentResults, copy_result, cut_key
from ...core.events import burst_event, burst_index
from ...core.extent import BURST, DECODED, Extent
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "bluetooth_le_data"
RATES = (2e6, 1e6)
MAX_BOX_HZ = 4e6
DEV_RANGE_HZ = {1e6: (90e3, 350e3), 2e6: (200e3, 700e3)}


def le_channels(fc_box: float, bw_box: float) -> list[float]:
    """The 2 MHz LE channel a box can mean (the nearest within 0.7 MHz of its centre); none for a box wider than 4 MHz."""
    if bw_box > MAX_BOX_HZ:
        return []
    k = int(round((fc_box - 2402e6) / 2e6))
    f = 2402e6 + 2e6 * k
    return [f] if 0 <= k <= 39 and abs(fc_box - f) <= 0.7e6 else []


def front_end(iq, fs: float, rate: float):
    return le_phy.le_front_end(iq, fs, rate)


def search(fe, rate: float, channel: int):
    return le_phy.le_packets(fe, rate, channel)


def front_end_rows(X, fs: float, rate: float):
    """front_end on every row of X (B, N) of one length: (F, fronts) (le_phy.le_front_end_rows)."""
    return le_phy.le_front_end_rows(X, fs, rate)


def search_rows(F, fronts: list, rate: float, channels: list):
    """search on every row: [(packets, windows)] (le_phy.le_packets_rows)."""
    return le_phy.le_packets_rows(F, fronts, rate, channels)


def _log10_sum_comb(sizes: list[int], k: int) -> float:
    terms = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for n in sizes if n >= k]
    if not terms:
        return 0.0
    m = max(terms)
    return (m + math.log(sum(math.exp(t - m) for t in terms))) / math.log(10)


def _measured(packets: list, rate: float) -> list:
    """The packets whose deviation lies inside the rate's window, not the 1M advertising AA."""
    lo, hi = DEV_RANGE_HZ[rate]
    return [p for p in packets if lo <= p.dev_hz <= hi and (rate > 1.5e6 or p.aa != le_phy.ADV_AA)]


def good_packets(packets: list, rate: float) -> list:
    """The packets that count: deviation inside the rate's window (a measurement, not counted), and an access address a link
    may have (phase 17V, le_phy.link_aa_allowed: Vol 6 Part B 2.1.2); at 2 Msym/s also the advertising AA itself (secondary
    advertising; at 1 Msym/s that is bluetooth_le's signature). A PDU under another AA that implies the advertising CRCInit
    is an advertising packet whose AA was misread, not a link's: a link draws its CRCInit at random."""
    return [p for p in _measured(packets, rate) if p.aa == le_phy.ADV_AA or (p.crc_init != le_phy.ADV_CRC_INIT and le_phy.link_aa_allowed(p.aa))]


def search_size(good: list) -> dict:
    """The size of the whole search the bound is net of: the distinct-PDU count n_g of every AA group searched, and the
    advertising-AA candidates (phase 5F: a track's own subset keeps these)."""
    sizes = []
    for aa, ps in le_phy.group_by_aa(good).items():
        if aa != le_phy.ADV_AA:
            sizes.append(len({p.extra.get("pdu") for p in ps if p.crc_init is not None}))
    return {"sizes": sizes, "n_adv": sum(1 for p in good if p.aa == le_phy.ADV_AA and p.crc_init is not None)}


def links(packets: list, rate: float, size: dict | None = None, filtered: bool = False) -> tuple[dict, float | None, str]:
    """(confirmed links {AA: detail}, the bound of the best one, which kind). Packets outside the deviation window
    of the rate are left out (a measurement, not counted). `size` (search_size of the whole search) defaults to the
    packets' own; `filtered`: the packets are good_packets already."""
    good = packets if filtered else good_packets(packets, rate)
    conf = le_phy.confirmed_links(good)
    size = size if size is not None else search_size(good)
    sizes, n_adv = size["sizes"], size["n_adv"]
    best, kind = None, ""
    for aa, v in conf.items():
        k = v["agree"]
        if aa == le_phy.ADV_AA:
            b = (math.lgamma(n_adv + 1) - math.lgamma(k + 1) - math.lgamma(n_adv - k + 1)) / math.log(10) - 24 * k * LOG10_2
            kd = f"advertising AA, {k} PDUs pass CRC-24 (0x555555)"
        else:
            b = _log10_sum_comb(sizes, k) - 24 * (k - 1) * LOG10_2
            kd = f"one AA, {k} distinct PDUs on one CRCInit"
        if best is None or b < best:
            best, kind = b, kd
    return conf, best, kind


def linked_pdus(events: list, known: dict) -> list:
    """The distinct PDUs (identical copies once) among these packet events whose AA is a known link's (not the
    advertising AA) and whose implied CRCInit is that link's (phase 6B: its CRC-24 passes under the known CRCInit)."""
    seen, out = set(), []
    for e in events:
        p = e.stats.get("packet")
        if p is None or p.aa == le_phy.ADV_AA or p.aa not in known or p.crc_init is None or p.crc_init != known[p.aa]:
            continue
        key = (p.aa, p.extra.get("pdu"))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def packet_events(fe, packets: list, fc: float, rate: float) -> list:
    """One Event per counted packet with a CRCInit (phase 5F): its burst, on the burst's own carrier (the channel + its
    median offset), 1 or 2 MHz wide at LE 1M / 2M; the packet itself in stats (in-process: links() reads it)."""
    out = []
    if not packets:
        return out
    start, end = np.asarray(fe.start), np.asarray(fe.end)
    smp = np.fromiter((p.sample for p in packets), dtype=np.int64, count=len(packets))
    idx = (np.searchsorted(start, smp, side="right") - 1) if len(start) else np.full(len(smp), -1)
    idx = np.where((idx >= 0) & (smp < (end[np.maximum(idx, 0)] if len(end) else smp)), idx, -1).tolist()   # burst_index, all at once
    dc = list(fe.dc)
    width, kind, min_s = 1e6 * round(rate / 1e6), f"LE {rate / 1e6:.0f}M packet", (8 * (le_phy.MAX_PDU + 10)) / rate
    for p, i in zip(packets, idx):
        f = fc + (float(dc[i]) if 0 <= i < len(dc) else 0.0)
        e = burst_event(start, end, fe.fs, i, p.sample, f, width, kind, min_s=min_s, group=p.aa, stats={"packet": p})
        if p.crc_init is not None and p.extra.get("pdu"):      # placed by its length: its energy burst may hold the answer as well
            e.emission = (p.sample / fe.fs, p.sample / fe.fs + (8 * width / 1e6 + 32 + 8 * len(p.extra["pdu"]) + 24) / rate, e.f_lo, e.f_hi)
        out.append(e)
    return out


# neighbouring tracks on one channel share the band's search (core/dsp/recent.py); phase 8F1: kept per cut, so the base
# carrier loop, the batched rows and the live loop's direct calls share them (the cached front end without its baseband)
_RECENT = RecentResults(size=4)


class BluetoothLeDataVerifier(RowsThroughBatch, Verifier):
    """LE 1M / LE 2M packets with any AA on one 2 MHz LE channel: CRCInit agreement of distinct PDUs."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE connections and LE 2M (any access address)"
    bandwidth_hz = 3e6
    oversample = 2.0
    centre_rule = "box"                # snapped to the 2 MHz LE raster by centres() (no fixed-channel rule: see bluetooth_classic)
    min_snr_db = 6.0
    signature = ("LE 1M / 2M preamble (8 / 16 alternating bits, <= 1 error) + access address; distinct PDUs of one AA imply "
                 "one CRCInit (CRC-24 run backwards); deviation 90-350 kHz (1M) / 200-700 kHz (2M)")
    false_alarm = ("sum over AA groups of C(n_g, k) 2^-24(k-1) for k distinct PDUs on one CRCInit (the AA repeat not counted); "
                   "advertising AA: C(n, k) 2^-24k; + log10 2 for the two rates; only AAs a link may have (Vol 6 Part B 2.1.2) and "
                   "a CRCInit other than the advertising one")
    sources = ("Bluetooth Core Specification 6.0 Vol 6 Part A 3, Part B 2.1-2.4, 3.1", "Sniffle (CRCInit recovery)")

    evidence_form = "events"           # one event per counted packet with a CRCInit; the bound regroups them by AA
    extent = Extent(DECODED, 0.0, "the PHY the packet was demodulated at: LE 1M or LE 2M", BURST, "preamble to CRC by the length its header states")

    def centres(self, em, cand=None):
        return le_channels(em.fc, em.bw)

    def bound_events(self, events, search):
        """links() over these packets, the AA groups' sizes of the whole search (search: sizes, n_adv), + log10 2 for
        the two rates; None when no AA has two distinct PDUs on one CRCInit among them."""
        if not events:
            return None
        conf, b, _ = links([e.stats["packet"] for e in events], search.get("rate", 2e6), size=search, filtered=True)
        return min(0.0, b + LOG10_2) if (conf and b is not None) else None

    def bound_linked(self, events, search, known, n_known):
        """Identity-linked (phase 6B): the PDUs among these whose access address is one of the n_known links confirmed
        elsewhere in the recording and whose CRC-24 passes under that link's CRCInit (the CRCInit they imply is the
        link's). By chance a window matches one of n_known 32-bit AAs and then a CRC-24: n_known 2^-56 per window; k
        distinct PDUs among the windows of the whole search (search["n_win"]): the Poisson form. None without one."""
        ps = [math.log10(max(int(n_known), 1)) - 56 * LOG10_2 for _ in linked_pdus(events, known)]
        return poisson_bound(ps, float(search.get("n_win", 1))) if ps else None

    # phase 8F1: the batched contract, native. Rows of one length go through one front end and one packet search per
    # rate (le_phy: on the device from the preamble search to the CRCInit, one transfer per rate); a row whose cut was
    # searched before (_RECENT, per cut) is served from it, rows with one cut are searched once
    rows_native = True
    row_bytes_factor = 10.0            # pool peak / row bytes (measured 8.2 at B = 1, 9.9 at B = 8 on 0.5 s real cuts)

    def verify_rows(self, X, fs, rows):
        out: list = [None] * len(rows)
        todo: dict = {}
        keys = []
        for i, row in enumerate(rows):
            ck = cut_key(row, self.bandwidth_hz, self.oversample)
            keys.append(ck)
            hit = _RECENT.get(*ck) if ck is not None else None
            if hit is not None:
                out[i] = copy_result(hit)
            else:
                todo.setdefault(("cut", id(ck[0])) + ck[1] if ck is not None else ("row", i), []).append(i)
        lead = [ids[0] for ids in todo.values()]
        for n, js in by_length([rows[i] for i in lead], [X[i] for i in lead]).items():
            ids = [lead[j] for j in js]
            for i, r in zip(ids, self._verify_group(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                if keys[i] is not None:
                    _RECENT.put(keys[i][0], keys[i][1], _without_baseband(r))
                out[i] = copy_result(r)
        for ids in todo.values():
            for i in ids[1:]:
                out[i] = copy_result(out[ids[0]])
        return out

    def verify_iq(self, iq, fs, fc):
        return self._verify_group(iq[None, :], fs, [fc])[0]

    def _verify_group(self, X, fs, fcs):
        """The rows of X (B, n): both rates' front end and packet search over the batch, then each row's result as
        verify_iq on that row alone (the better rate: verified first, else the lower bound)."""
        chs = [le_phy.channel_index(fc) for fc in fcs]
        cands: list = [[] for _ in fcs]
        for rate in RATES:
            F, fronts = front_end_rows(X, fs, rate)
            for b, (fe, (pk, n_win)) in enumerate(zip(fronts, search_rows(F, fronts, rate, chs))):
                good = good_packets(pk, rate)
                size = dict(search_size(good), rate=rate, n_win=n_win)
                events = packet_events(fe, [p for p in good if p.crc_init is not None], fcs[b], rate)
                # packets that count for nothing still say where something was sent (phase 18I: the receiver's image is looked for there)
                kept = {id(p) for p in good}
                places = [dataclasses.replace(e, stats={}, group=None) for e in packet_events(
                    fe, [p for p in _measured(pk, rate) if p.crc_init is not None and id(p) not in kept], fcs[b], rate)]
                conf, _, kind = links(good, rate, size=size, filtered=True)
                pfa = self.bound_events(events, size)
                # which rate speaks for the cut is chosen on the search as it was made (every AA group, allowed or not)
                rank = self.bound_events(events, dict(search_size(_measured(pk, rate)), rate=rate)) if pfa is not None else None
                cands[b].append((pfa, rate, fe, pk, n_win, conf, kind, events, size, rank, places))
        return [self._result(c, ch) for c, ch in zip(cands, chs)]

    def _result(self, cands: list, ch):
        best = None
        for cand in cands:
            if best is None or (cand[9] is not None and (best[9] is None or cand[9] < best[9])):
                best = cand
        pfa, rate, fe, pk, n_win, conf, kind, events, size, _, _ = best
        n_link_pk = sum(v["agree"] for v in conf.values())
        devs = [p.dev_hz for p in pk if p.aa in conf]
        n_cand = le_phy.candidates(pk)
        meas = {"rate_hz": rate, "channel_index": ch, "candidates": n_cand, "links": len(conf), "link_packets": n_link_pk,
                "windows": n_win, "bursts": int(len(fe.start)), "deviation_hz": round(float(np.median(devs))) if devs else None,
                "bound": kind}
        if conf:
            ev = (f"LE {rate / 1e6:.0f}M: {len(conf)} access addresses with distinct PDUs on one CRCInit ({n_link_pk} PDUs), "
                  f"deviation {meas['deviation_hz']} Hz, bound: {kind}, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no LE access address with two distinct PDUs on one CRCInit ({n_cand} preambles, 1M and 2M tried)"
        r = self.result(pfa if conf else None, score=float(n_link_pk), evidence=ev, measurements=meas,
                        handoff={"rate_hz": rate, "channel_index": ch, "windows": n_win, "_front_end": fe, "_packets": pk},
                        events=events, search=size)
        r.places = [e for c in cands for e in c[10]]               # of both rates
        return r


def _without_baseband(r):
    """The result as the cut cache keeps it: its front end without the complex baseband (stage 3 reads the bursts and
    the packets only), so a kept cut holds the discriminator alone."""
    fe = r.handoff.get("_front_end")
    if fe is None or getattr(fe, "y", None) is None:
        return r
    return dataclasses.replace(r, handoff=dict(r.handoff, _front_end=dataclasses.replace(fe, y=None)))


VERIFIER = BluetoothLeDataVerifier()
