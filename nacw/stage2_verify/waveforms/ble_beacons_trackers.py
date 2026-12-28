"""BLE beacon and item-tracker advertising formats, signature: the LE 1M advertising signature of `bluetooth_le` and a
beacon / tracker format marker inside the advertising data.

The formats (iBeacon, Eddystone, Find My, Find My Device, SmartTag, Tile, Fast Pair, Exposure Notification, Microsoft
CDP) are application data inside legacy advertising PDUs. On air they are BLE advertising packets, so the first test is
the bluetooth_le one (preamble + access address 0x8E89BED6 on 2402 / 2426 / 2480 MHz, deviation 120-420 kHz, the same
false-alarm bound), computed by the receive chain both waveforms share (nacw/core/ble/adv_phy.py). The second is the
format's own marker: the PDUs at the hits are de-whitened (without the CRC, which is stage 3's check) and their AD
structures parsed (nacw/core/ble); at least one must carry a company id / service UUID / frame type that names a
beacon or tracker family (nacw/core/ble/families.py). Plain advertising therefore does not verify as this waveform: a
co-resident attempt on a channel without trackers is "absent", not a second entry. The marker is not counted in the
bound (it only makes the test stricter); stage 3 names the families from CRC-checked PDUs.

front_end / search are adv_phy's (a demodulator that runs alone searches once, through these names).
"""
from __future__ import annotations

from ...core.ble import adv_data, adv_phy, families
from ...core.ble.rows import RowsThroughBatch
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier

WAVEFORM_ID = "ble_beacons_trackers"
BASE_ID = "bluetooth_le"


def front_end(iq, fs):
    return adv_phy.front_end(iq, fs)


def search(fe):
    return adv_phy.search(fe)


def front_end_rows(X, fs):
    return adv_phy.front_end_rows(X, fs)


def search_rows(F, fronts):
    return adv_phy.search_rows(F, fronts)


def format_markers(fe, hits: list[dict], channel: int, per_hit: list | None = None) -> dict[str, int]:
    """Tracker / beacon families named by the AD structures of the PDUs at the hits (the hit's own bit phase,
    de-whitened, CRC not checked): {family: PDUs}. `per_hit` (a list) receives, for every hit in order, whether its
    PDU names one (phase 5F: the marker condition is checked on a track's own packets). One row of format_markers_rows."""
    marks, flags = format_markers_rows([(fe, hits, channel)])[0]
    if per_hit is not None:
        per_hit[:] = flags
    return marks


def format_markers_rows(items: list) -> list[tuple[dict, list]]:
    """format_markers on every row of a stage call (phase 8F1): items [(front end, hits, channel)]; [(marks, per-hit
    flags)]. Every row's PDUs at the hits' own phase come back in one transfer (adv_phy.pdu_rows without the CRC: a PDU
    whose header and last bit lie inside the record); the AD structures are parsed on the host."""
    out = []
    for (pdus, _), (_, hits, _) in zip(adv_phy.pdu_rows(items, offsets=(0,), check_crc=False), items):
        marks: dict[str, int] = {}
        flags = [False] * len(hits)
        for i, raw in pdus:
            for f in families.classify(adv_data.parse_pdu(raw).ad):
                if f.tracker:
                    marks[f.name] = marks.get(f.name, 0) + 1
                    flags[i] = True
        out.append((marks, flags))
    return out


class BleBeaconsTrackersVerifier(RowsThroughBatch, Verifier):
    """The bluetooth_le advertising signature, and a beacon / tracker format marker in the advertising data."""

    waveform_id = WAVEFORM_ID
    rides_on = BASE_ID                  # a format inside bluetooth_le's packets: the same first test, by design
    name = "BLE beacon / tracker advertising (on LE 1M advertising)"
    bandwidth_hz = 2e6                  # = bluetooth_le's (tests/test_wf_ble_beacons_trackers.py checks they agree)
    oversample = 2.0
    centre_rule = "set:2402e6,2426e6,2480e6:1.3e6"
    min_snr_db = 6.0
    signature = ("the bluetooth_le advertising signature (preamble + access address 0x8E89BED6, <= 2 errors, 1 Mbit/s GFSK) and a "
                 "beacon / tracker format marker (company id, service UUID, frame type) in a de-whitened PDU")
    false_alarm = "bluetooth_le's: P(>= k packets) <= (2 N 821 / 2^40)^k / k!; the format marker is required but not counted"
    sources = ("Bluetooth Core Specification 5.4 Vol 6 Part B 2.1", "nacw/core/ble/adv_phy.py", "nacw/core/ble/families.py")

    evidence_form = "events"            # bluetooth_le's packet events; stats["marker"]: its PDU names a beacon / tracker
    extent = Extent(STANDARD, 1.05e6, "GFSK at 1 Msym/s, BT 0.5, index 0.5 (Bluetooth Core, vol 6 part A, 3.1): 99 % of the power",
                    BURST, "preamble to CRC by the length its header states")

    def bound_events(self, events, search):
        """bluetooth_le's Poisson bound over the packets, provided one of them carries a format marker (a condition,
        not counted); None otherwise."""
        if not events or not any(e.stats.get("marker") for e in events):
            return None
        return super().bound_events(events, search)

    # phase 8F1: native rows. The bluetooth_le signature of every row comes from adv_phy.signatures (the cut's own when
    # bluetooth_le searched it already, and the reverse), the format markers of every verified row from one transfer
    rows_native = True
    row_bytes_factor = 10.0            # as bluetooth_le (measured 8.2 on 0.5 s real cuts, B = 3)

    def verify_rows(self, X, fs, rows):
        return self._marked([self._signature(sig) for sig in adv_phy.signatures(X, fs, rows, super().bound_events)])

    def verify_iq(self, iq, fs, fc):
        sig = adv_phy.signature(iq, fs, fc, super().bound_events, search_fn=search, front_end_fn=front_end)
        return self._marked([self._signature(sig)])[0]

    def _signature(self, sig):
        pfa, score, ev, meas, handoff, events, size = sig
        return self.result(pfa, score=score, evidence=f"bluetooth_le signature: {ev}", measurements=meas, handoff=handoff,
                           events=events, search=size)

    def _marked(self, res: list) -> list:
        """The format-marker condition on the verified results (their PDUs read in one adv_phy.pdu_rows)."""
        ver = [r for r in res if r.verified]
        for r, (marks, flags) in zip(ver, format_markers_rows([(r.handoff["_front_end"], r.handoff["hits"], r.handoff["channel"])
                                                               for r in ver])):
            for e, f in zip(r.events, flags):
                e.stats["marker"] = bool(f)
            r.measurements["format_markers"] = marks
            if not marks:
                r.verified = False
                r.evidence += f"; no beacon / tracker format in the {len(r.handoff['hits'])} advertising PDUs"
        return res


VERIFIER = BleBeaconsTrackersVerifier()
