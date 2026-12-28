"""Drone Remote ID (ASTM F3411) in Bluetooth LE legacy advertising, signature: the advertising packet of `bluetooth_le` and Remote ID's service data in it.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py), built as ble_beacons_trackers is: the shared advertising receiver (nacw/core/ble/adv_phy.py) finds preamble and access address on 2402 / 2426 / 2480
MHz; the PDUs at the hits are de-whitened and one must hold service data of UUID 0xFFFA with application code 0x0D and a message of a known type and version (nacw/core/uas/remote_id.py). That is a condition and is
not counted in the bound; stage 3 counts the CRC-24. Bluetooth 5 long range (coded PHY) is not received.
"""
from __future__ import annotations

from ...core.ble import adv_data, adv_phy
from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, Extent, STANDARD
from ...core.uas import remote_id as rid
from ..base import Verifier

WAVEFORM_ID = "remote_id_astm_f3411"


def front_end(iq, fs):
    return adv_phy.front_end(iq, fs)


def search(fe):
    return adv_phy.search(fe)


def kinds(raw: bytes) -> list[str] | None:
    """The kinds of Remote ID message in one advertising PDU."""
    return rid.in_service_data(adv_data.service_data16(adv_data.parse_pdu(raw).ad))


class RemoteIdBle(RowsThroughBatch, Verifier):
    """LE advertising packets with Remote ID service data."""

    waveform_id = WAVEFORM_ID
    rides_on = "bluetooth_le"
    name = "Drone Remote ID over Bluetooth LE advertising (ASTM F3411)"
    bandwidth_hz = adv_phy.CUT_BANDWIDTH_HZ
    oversample = adv_phy.CUT_OVERSAMPLE
    centre_rule = "set:2402e6,2426e6,2480e6:1.3e6"
    min_snr_db = 6.0
    signature = "the bluetooth_le advertising signature and service data 0xFFFA, application code 0x0D, a message of a known type"
    false_alarm = "bluetooth_le's: P(>= k packets) <= (2 N 821 / 2^40)^k / k!; the service data is required but not counted"
    sources = ("ASTM F3411-22a through opendroneid-core-c (Apache-2.0) and the opendroneid dissector", "Bluetooth Core Specification 5.4 Vol 6 Part B 2.1")
    evidence_form = "events"
    extent = Extent(STANDARD, 1.05e6, "GFSK at 1 Msym/s, BT 0.5, index 0.5 (Bluetooth Core, vol 6 part A, 3.1): 99 % of the power", BURST, "preamble to CRC, by the header's length")
    rows_native = True
    row_bytes_factor = 10.0

    def bound_events(self, events, search):
        if not events or not any(e.stats.get("marker") for e in events):
            return None
        return super().bound_events(events, search)

    def verify_rows(self, X, fs, rows):
        return self._marked([self._signature(s) for s in adv_phy.signatures(X, fs, rows, super().bound_events)])

    def verify_iq(self, iq, fs, fc):
        return self._marked([self._signature(adv_phy.signature(iq, fs, fc, super().bound_events, search_fn=search, front_end_fn=front_end))])[0]

    def _signature(self, sig):
        pfa, score, ev, meas, handoff, events, size = sig
        return self.result(pfa, score=score, evidence=f"bluetooth_le signature: {ev}", measurements=dict(meas), handoff=dict(handoff), events=events, search=size)

    def _marked(self, res: list) -> list:
        ver = [r for r in res if r.verified]
        items = [(r.handoff["_front_end"], r.handoff["hits"], r.handoff["channel"]) for r in ver]
        for r, (pdus, _) in zip(ver, adv_phy.pdu_rows(items, offsets=(0,), check_crc=False)):
            on = {i for i, raw in pdus if kinds(raw)}
            for i, e in enumerate(r.events):
                e.stats["marker"] = i in on
            r.measurements["remote_id_pdus"] = len(on)
            if not on:
                r.verified = False
                r.evidence += f"; no Remote ID in the {len(r.handoff['hits'])} advertising PDUs"
        return res


VERIFIER = RemoteIdBle()
