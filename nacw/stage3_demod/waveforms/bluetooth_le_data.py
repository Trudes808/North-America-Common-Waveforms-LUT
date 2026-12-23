"""Bluetooth LE connections and LE 2M packets (any access address): the links, their CRCInit, PDU kinds and event timing.

From the verifier's packets (stage2_verify/waveforms/bluetooth_le_data.py: preamble, AA, de-whitened header, the CRCInit
each CRC implies) or a fresh search at both rates. A link is an AA whose distinct PDUs agree on one CRCInit; with the
CRCInit known, every other PDU of that AA is checked by its CRC-24 directly (24 bits each). Reported per link: the AA,
the CRCInit, the PDU kinds from LLID (empty PDU, L2CAP start / continuation, LL control), the PHY, and the spacing of
the packets (T_IFS pairs within an event, event intervals in 1.25 ms units).

Integrity: the best link's agreement, 24 (k - 1) bits net of log2 sum_g C(n_g, k) over every AA group searched (the
verifier's bound, in bits); the advertising AA at 2M: 24 k - log2 C(n, k). Encryption: LE sets no flag in the PDU
header (after LL_START_ENC the payloads carry a MIC and the Length grows by 4, which the header alone does not show):
`not read`; payloads are not kept.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...core.ble import le_phy
from ...core.ble.rows import stack_rows
from ...core.types import DemodResult, Event, Payload
from ...stage2_verify.waveforms import bluetooth_le_data as s2
from ..base import CONFIRM_BITS, Demodulator, joint_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
LLID = {1: "empty / L2CAP continuation", 2: "L2CAP start", 3: "LL control"}


def link_check(events: list, search: dict) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of packets (Events of the stage-2 packet_events): the best link's agreement
    net of every AA group of the whole search (s2.links with search's sizes), the verifier's bound in bits."""
    if not events:
        return 0.0, False, False
    conf, b, _ = s2.links([e.stats["packet"] for e in events], search.get("rate", 2e6), size=search, filtered=True)
    if not conf or b is None:
        return 0.0, False, False
    return max(0.0, -b / math.log10(2)), True, False


def decode_le_data(y, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    """The links of one channel. Events (phase 5F): every counted packet with a CRCInit (as the verifier's), placed;
    link_check gives the figure for the band and for any subset. One row of decode_le_data_rows."""
    return decode_le_data_rows([y], fs, [fc], [handoff])[0]


def decode_le_data_rows(Y, fs: float, fcs: list, handoffs: list) -> list[DemodResult]:
    """decode_le_data on every row of a stage call (phase 8F1): rows with the verifier's packets (a usable handoff) are
    read from them; the others are searched at both rates in one batched front end and packet search per length (one
    row alone: the stage file's front_end / search, the names a test counts); each row's result on the host."""
    t0 = time.time()
    src: list = [None] * len(Y)
    need: dict = {}
    for i, (fc, h) in enumerate(zip(fcs, handoffs)):
        if h is not None and "_packets" in h:
            rate, pk, n_win, fe = h["rate_hz"], h["_packets"], h["windows"], h.get("_front_end")
            conf, b, kind = s2.links(pk, rate)
            src[i] = (rate, pk, n_win, b, conf, kind, fe)
        else:
            need.setdefault(int(Y[i].shape[-1]), []).append(i)
    for n, ids in need.items():
        best: dict = {}
        chs = [le_phy.channel_index(fcs[i]) for i in ids]
        for r in s2.RATES:
            if len(ids) == 1:
                fe_ = s2.front_end(Y[ids[0]], fs, r)
                found = [(fe_, s2.search(fe_, r, chs[0]))]
            else:
                F, fronts = s2.front_end_rows(stack_rows(Y, ids, n), fs, r)
                found = list(zip(fronts, s2.search_rows(F, fronts, r, chs)))
            for i, (fe_, (p_, nw)) in zip(ids, found):
                c_, b_, k_ = s2.links(p_, r)
                if i not in best or (b_ is not None and (best[i][3] is None or b_ < best[i][3])):
                    best[i] = (r, p_, nw, b_, c_, k_, fe_)
        for i in ids:
            src[i] = best[i]
    out = [_decoded(fc, *x) for fc, x in zip(fcs, src)]
    dt = (time.time() - t0) / max(len(out), 1)
    for d in out:
        d.seconds = dt
    return out


def _decoded(fc, rate, pk, n_win, b, conf, kind, fe) -> DemodResult:
    d = DemodResult(WAVEFORM_ID)
    ch = le_phy.channel_index(fc)
    n_cand = le_phy.candidates(pk)
    good = s2.good_packets(pk, rate)
    d.search = dict(s2.search_size(good), rate=rate, n_win=int(n_win))
    d.events = s2.packet_events(fe, [p for p in good if p.crc_init is not None], fc, rate) if fe is not None else []
    d.n_tried = n_cand
    fields = {"channel_index": ch, "phy": f"LE {rate / 1e6:.0f}M", "links": {}, "candidates": n_cand}
    for aa, v in sorted(conf.items(), key=lambda kv: -kv[1]["agree"]):
        ps = [p for p in pk if p.aa == aa]
        ok_pk = [p for p in ps if p.crc_init == v["crc_init"]]
        kinds = {}
        for p in ok_pk:
            key = ("empty PDU" if (p.llid == 1 and p.length == 0) else LLID.get(p.llid, f"LLID {p.llid}")) if aa != le_phy.ADV_AA else f"adv type {p.pdu_type}"
            kinds[key] = kinds.get(key, 0) + 1
        t = np.array(sorted(p.sample for p in ok_pk), dtype=np.float64) / (le_phy.SPS * rate)
        dt = np.diff(t) * 1e6
        tifs = [round(x, 1) for x in dt if x < 1000][:4]
        ev = [round(x / 1250.0, 2) for x in dt if x >= 1000][:6]
        fields["links"][f"{aa:08X}"] = {"crc_init": f"{v['crc_init']:06X}", "packets": len(ps), "crc_ok": len(ok_pk),
                                        "distinct_agreeing": v["agree"], "pdu_kinds": kinds, "gap_us_within_events": tifs,
                                        "event_spacing_1250us": ev}
    d.fields.update(fields)
    if conf and b is not None:
        d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
        d.n_ok = max(v["agree"] for v in conf.values())
        d.variant = f"{rate / 1e6:.0f}M"
        d.payload = Payload.UNKNOWN
        d.encryption = "not read: an LE data PDU header carries no encryption flag (a MIC only lengthens the payload)"
        d.depth = "D3"
        d.evidence = (f"LE {rate / 1e6:.0f}M on channel {ch}: {len(conf)} links ({kind}), {d.integrity_bits:.0f} integrity bits; "
                      + ", ".join(f"{a} {x['crc_ok']} PDUs" for a, x in list(fields["links"].items())[:3]))
    else:
        d.depth = "D1" if n_cand else ""
        d.evidence = f"{n_cand} LE preambles, no access address with two distinct PDUs on one CRCInit"
    return d



class BluetoothLeData(Demodulator):
    """LE connections (and LE 2M advertising) on one 2 MHz channel."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE connections and LE 2M"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-24 agreement of distinct PDUs of one access address on one recovered CRCInit, net of every AA group searched"
    open_fields = ("phy", "channel_index", "links", "candidates")
    encryption = "not read: no flag in the LE data PDU header"
    sources = s2.VERIFIER.sources

    evidence_form = "events"           # the verifier's packet events; check_events = link_check

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return s2.le_channels(em.fc, em.bw)

    def check_events(self, events, search):
        return link_check(events, search)

    # phase 6B: a link confirms only across PDUs (distinct PDUs of one AA on one CRCInit); once its AA and CRCInit are
    # confirmed somewhere in the recording, one PDU passing its CRC under them is evidence of its own (pipeline/boxes.py)
    identity_linked = True

    def confirmed_identities(self, events, search, owed=0.0):
        """{AA: CRCInit} of the links these packets confirm on their own: k distinct PDUs on one CRCInit, 24 (k - 1)
        bits net of log2 sum_g C(n_g, k) over every AA group of the whole search (link_check's figure per link), at
        least CONFIRM_BITS. The advertising AA (its CRCInit is the standard's) names no link: never."""
        if not events:
            return {}
        conf = le_phy.confirmed_links([e.stats["packet"] for e in events])
        out = {}
        for aa, v in conf.items():
            if aa == le_phy.ADV_AA:
                continue
            k = v["agree"]
            bits = (24 * (k - 1) * s2.LOG10_2 - s2._log10_sum_comb(search.get("sizes", []), k)) / s2.LOG10_2
            if k >= 2 and bits - owed >= CONFIRM_BITS:
                out[aa] = v["crc_init"]
        return out

    def check_linked(self, events, search, known, n_known):
        """k distinct PDUs of known links passing their CRC-24 under the known CRCInit (s2.linked_pdus), in the joint
        form of the stage-3 base (joint_from): each is located by a 32-bit AA that must be one of n_known (sync term
        p = n_known 2^-32 per window) and checked by its CRC-24 (one hypothesis), 56 - log2 n_known bits, net of
        log2 C(N, k) over the windows N of the whole search; ok with one."""
        pk = s2.linked_pdus(events, known)
        if not pk:
            return 0.0, False, False
        lp = math.log10(max(int(n_known), 1)) - 32 * s2.LOG10_2
        return joint_from([Event(0.0, 0.0, 0.0, 0.0, log10_p=lp, bits=24.0) for _ in pk], int(search.get("n_win", len(pk))),
                          int(search.get("n_win", len(pk)))), True, False

    # phase 8F1: native rows (rows without the verifier's packets searched in one batch per length)
    rows_native = True
    row_bytes_factor = 2.0             # the rows' own cut and handoff arrays are held anyway (measured <= 1.8)

    def demod_rows(self, X, fs, rows):
        Y = [X[r] if not row.n_valid or len(X[r]) == row.n_valid else X[r][: row.n_valid] for r, row in enumerate(rows)]
        return decode_le_data_rows(Y, fs, [row.fc for row in rows], [usable_handoff(row.ver, row.fc, fs) for row in rows])

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_le_data(iq, fs, fc, usable_handoff(ver, fc, fs))


DEMODULATOR = BluetoothLeData()
