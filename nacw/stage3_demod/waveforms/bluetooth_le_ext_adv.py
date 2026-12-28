"""Bluetooth LE extended advertising: the CRC-24 of each packet the verifier found, then what kind of PDU it is.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py; receive chain nacw/core/ble/ext_adv.py). Uncoded packets are read at the hit's phase and its two neighbours; LE Coded through a Viterbi decoder (S = 8
or S = 2, as the packet's coding indicator says). Integrity: the joint form of bluetooth_le (24 bits less the places tried, with the packet's sync term, net of the windows searched): one packet confirms. A PDU sent again is one check (2026-12-28).

Returned: PHYs, coding, PDU kinds, which fields of the extended header are present, octets of advertising data, the kinds of AD structure. Not returned: addresses, set identifiers, names, data.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.ble import adv_data, adv_phy
from ...core.ble import ext_adv as xa
from ...core.dsp import fsk_rows as fr
from ...core.events import copies, distinct
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import bluetooth_le_ext_adv as s2
from ..base import Demodulator, joint_term

WAVEFORM_ID = s2.WAVEFORM_ID


def decode(h: dict, fc: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    hits, st, r = h["hits"], h["_state"], h["_row_of"]
    tried = xa.pdus(st, [hits if k == r else [] for k in range(len(st.n))], [h["channel"]] * len(st.n))
    good = [x for x in hits if x["pdu"]]
    d.n_tried, d.n_ok, d.ok = tried, len(good), bool(good)
    d.events = [s2.packet_event(st, r, x, fc, kind="PDU", bits=24.0, stats={"check_tries": 1 if x["phy"] == "Coded" else len(xa.OFFSETS)}, group=hash(bytes(x["pdu"]))) for x in good]
    d.search = {"tried": max(tried - copies(d.events), 1), "windows": max(int(h["windows"]), 1)}
    d.integrity_bits = DEMODULATOR.check_events(d.events, d.search)[0]
    kinds, modes, fields, octets, ads = Counter(), Counter(), Counter(), Counter(), Counter()
    for x in good:
        t = x["pdu"][0] & 0xF
        kinds[adv_phy.PDU_TYPES.get(t, str(t)) if t != 7 else "extended"] += 1
        if t == 7:
            mode, here, data = xa.split(x["pdu"])
            modes[xa.MODES[mode]] += 1
            fields.update(here)
            octets[len(data)] += 1
            ads.update(f"0x{a:02X}" for a, _ in adv_data.parse_ad(data)[0])
    phys = Counter(x["phy"] if x["phy"] != "Coded" else f"Coded S={x['s']}" for x in good)
    d.fields.update({"channel": h["channel"], "packets_tried": len(hits), "phys": dict(phys), "pdu_types": dict(kinds), "modes": dict(modes), "header_fields": dict(fields),
                     "data_octets": dict(sorted(octets.items())), "ad_types": dict(sorted(ads.items()))})
    if good:
        lead = phys.most_common(1)[0][0]
        d.variant = "ext adv " + lead
        d.payload, d.encryption, d.depth = Payload.CLEAR, "none: advertising is not encrypted at the link layer (periodic advertising may be, Core 6.0 Vol 6 Part B 4.4.3)", "D3"
        d.evidence = f"{len(good)} of {len(hits)} advertising PDUs pass the CRC-24 on channel {h['channel']} (" + ", ".join(f"{k} x{v}" for k, v in phys.items()) + ")"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} access addresses, no PDU passes the CRC-24"
    d.seconds = time.time() - t0
    return d


class BluetoothLeExtAdv(fr.DeviceDemodRows, Demodulator):
    """Extended advertising PDUs to their CRC-24."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE extended advertising (1M, 2M, Coded)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-24 (0x65B from 0x555555) over the de-whitened PDU, in LE Coded behind the K = 4 code"
    open_fields = ("channel", "packets_tried", "phys", "pdu_types", "modes", "header_fields", "data_octets", "ad_types")
    encryption = "none for advertising"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True
    stage2 = s2.VERIFIER
    row_bytes_factor = 2.0

    def check_events(self, events, search):
        return super().check_events(distinct(sorted(events, key=joint_term)), search)

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_state" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = BluetoothLeExtAdv()
