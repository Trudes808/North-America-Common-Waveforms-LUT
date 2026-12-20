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

import numpy as np

from ...core.ble import adv_data, adv_phy, families
from ...core.bits import bits_lsb_to_bytes
from ..base import Verifier

WAVEFORM_ID = "ble_beacons_trackers"
BASE_ID = "bluetooth_le"


def front_end(iq, fs):
    return adv_phy.front_end(iq, fs)


def search(fe):
    return adv_phy.search(fe)


def format_markers(fe, hits: list[dict], channel: int, per_hit: list | None = None) -> dict[str, int]:
    """Tracker / beacon families named by the AD structures of the PDUs at the hits (the hit's own bit phase,
    de-whitened, CRC not checked): {family: PDUs}. `per_hit` (a list) receives, for every hit in order, whether its
    PDU names one (phase 5F: the marker condition is checked on a track's own packets)."""
    soft = adv_phy.phases_soft(fe.f, adv_phy.SPS)
    bits, rows = adv_phy.gather(soft, hits, (0,))
    w = adv_phy.whitening_seq(channel, adv_phy.MAX_BODY_BITS)
    out: dict[str, int] = {}
    flags = [False] * len(hits)
    for r in range(len(rows)):
        body = bits[r]
        if body[15] == 2:
            continue
        dw = (body ^ w).astype(np.uint8)
        n_pdu = 16 + 8 * bits_lsb_to_bytes(dw[:16])[1]
        if n_pdu > adv_phy.MAX_BODY_BITS or body[n_pdu - 1] == 2:
            continue
        for f in families.classify(adv_data.parse_pdu(bytes(bits_lsb_to_bytes(dw[:n_pdu]))).ad):
            if f.tracker:
                out[f.name] = out.get(f.name, 0) + 1
                flags[rows[r][0]] = True
    if per_hit is not None:
        per_hit[:] = flags
    return out


class BleBeaconsTrackersVerifier(Verifier):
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

    def bound_events(self, events, search):
        """bluetooth_le's Poisson bound over the packets, provided one of them carries a format marker (a condition,
        not counted); None otherwise."""
        if not events or not any(e.stats.get("marker") for e in events):
            return None
        return super().bound_events(events, search)

    def verify_iq(self, iq, fs, fc):
        pfa, score, ev, meas, handoff, events, size = adv_phy.signature(iq, fs, fc, super().bound_events, search_fn=search,
                                                                        front_end_fn=front_end)
        r = self.result(pfa, score=score, evidence=f"bluetooth_le signature: {ev}", measurements=meas, handoff=handoff,
                        events=events, search=size)
        if r.verified:
            flags: list = []
            marks = format_markers(handoff["_front_end"], handoff["hits"], handoff["channel"], per_hit=flags)
            for e, f in zip(r.events, flags):
                e.stats["marker"] = bool(f)
            r.measurements["format_markers"] = marks
            if not marks:
                r.verified = False
                r.evidence += f"; no beacon / tracker format in the {len(handoff['hits'])} advertising PDUs"
        return r


VERIFIER = BleBeaconsTrackersVerifier()
