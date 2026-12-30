"""Drone Remote ID in Bluetooth LE advertising: the CRC-24 of the packets that carry it, and the kinds of message.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py) on the advertising reader bluetooth_le uses. Integrity: bluetooth_le's joint form over the PDUs whose CRC-24 holds and that carry a Remote ID message; a PDU sent again is one check (2026-12-28).
**Returned: counts of message kinds, of packets and of senders told apart in memory. Not returned: the identifier of the aircraft, any position, the operator, any text or address.**
"""
from __future__ import annotations

import time

from ...core.ble import adv_data, adv_phy
from ...core.events import copies, distinct
from ...core.types import DemodResult, Payload
from ...core.uas import remote_id as rid
from ...stage2_verify.waveforms import remote_id_astm_f3411 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}


class RemoteIdBle(Demodulator):
    """Remote ID messages in LE 1M advertising PDUs."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = "CRC-24 of each advertising PDU with a Remote ID message, net of the PDU alignments tried"
    open_fields = ("pdus", "message_types", "senders", "channel")
    encryption = "none: Remote ID is broadcast in the clear by rule"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    joint_form = True
    rows_native = True
    row_bytes_factor = 2.0

    def check_events(self, events, search):
        return super().check_events(distinct(events), search)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        Y = [X[r] if not row.n_valid or len(X[r]) == row.n_valid else X[r][: row.n_valid] for r, row in enumerate(rows)]
        chans = [ADV_CHANNELS.get(row.fc, 37) for row in rows]
        src = adv_phy.sources_rows(Y, fs, [usable_handoff(row.ver, row.fc, fs) for row in rows], adv_phy.front_end_rows, adv_phy.search_rows, s2.front_end, s2.search)
        read = adv_phy.pdu_rows([(fe, hits, ch) for (fe, hits, _), ch in zip(src, chans)])
        out = []
        for (fe, hits, n_win), ch, row, (pdus, tried) in zip(src, chans, rows, read):
            got = [(i, k, adv_data.parse_pdu(raw).adv_addr, hash(bytes(raw))) for i, raw in pdus if (k := s2.kinds(raw))]
            d = DemodResult(WAVEFORM_ID)
            d.n_ok, d.n_tried, d.ok = len(got), tried, bool(got)
            d.events = adv_phy.pdu_events(fe, [hits[i] for i, *_ in got], row.fc, kind="Remote ID PDU")
            for e, g in zip(d.events, got):
                e.group = g[3]                                      # tells copies apart, in memory only
            d.search = {"tried": max(tried - copies(d.events), 1), "windows": max(int(n_win), 1)}
            d.integrity_bits = self.check_events(d.events, d.search)[0] if got else 0.0
            d.fields = {"channel": ch, "pdus": len(got)}
            if got:
                d.fields.update(message_types=rid.counts([g[1] for g in got]), senders=len({g[2] for g in got}))
                d.variant, d.payload, d.encryption, d.depth = "RemoteID", Payload.CLEAR, self.encryption, "D2"
                d.evidence = f"{len(got)} Remote ID PDUs with valid CRC-24 on ch {ch}"
            else:
                d.payload, d.evidence = Payload.NOT_ATTEMPTED, f"{len(pdus)} advertising PDUs with valid CRC-24, none with Remote ID"
            d.seconds = (time.time() - t0) / len(rows)
            out.append(d)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = RemoteIdBle()
