"""BLE beacon and item-tracker formats: the bluetooth_le advertising decode, then the AD structures and the family.

From the verifier's hits (the bluetooth_le signature, stage2_verify/waveforms/ble_beacons_trackers.py) the PDUs are
read by the advertising receiver both waveforms share (nacw/core/ble/adv_phy.py: bit gather at the hit's phase and the
two neighbouring phases, channel whitening, CRC-24), and every PDU whose CRC-24 passes is parsed by nacw.core.ble: PDU type, advertiser address type (public / random static / resolvable private /
non-resolvable private), AD structures, and the beacon or tracker family named by the company id, service UUID and
frame type (nacw/core/ble/families.py, with the source of each format).

ok = at least one CRC-checked PDU carries a beacon / tracker format of the catalog record (Apple Continuity presence
frames are reported but do not count). integrity_bits: bluetooth_le's joint form (phase 6B round 2): per such PDU
24 - log2 3 plus its hit's sync term (29.3 bits), net of log2 C(N, k) over the windows of the search. Payload: the advertising data is clear (legacy advertising is never link-layer encrypted);
whether a format's identifier is static, rotating or encrypted is stated from its format definition.
"""
from __future__ import annotations

import time

from ...core.ble import adv_data, adv_phy, families
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ble_beacons_trackers as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}


def decode_beacons(y, fs: float, channel: int, handoff: dict | None = None, fc: float | None = None) -> DemodResult:
    """Beacon / tracker PDUs on one advertising channel. Every CRC-checked PDU that carries a tracker format is one
    event (24 bits, its packet's burst and carrier); search = every alignment tried."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits, n_win = handoff["_front_end"], handoff.get("hits", []), int(handoff.get("windows", 1))
    else:
        fe = s2.front_end(y, fs)
        hits, n_win = s2.search(fe)
    pdus, tried = adv_phy.adv_pdus(fe, hits, channel)
    fam_n, fam_id, addr_types, examples = {}, {}, {}, {}
    advertisers, tracker_adv = set(), set()
    n_fam = 0
    fam_hits = []
    for i_hit, raw in pdus:
        p = adv_data.parse_pdu(raw)
        if not p.adv_addr:
            continue
        advertisers.add(p.adv_addr)
        fams = families.classify(p.ad)
        if any(f.tracker for f in fams):
            n_fam += 1
            fam_hits.append(hits[i_hit])
            tracker_adv.add(p.adv_addr)
            addr_types[p.addr_type] = addr_types.get(p.addr_type, 0) + 1
        for f in fams:
            fam_n[f.name] = fam_n.get(f.name, 0) + 1
            fam_id[f.name] = f.identifier
            if f.name not in examples and f.name in ("iBeacon", "Eddystone-UID", "Eddystone-URL", "Google Fast Pair"):
                examples[f.name] = f.detail
    d.n_tried, d.n_ok = tried, n_fam
    d.fields.update({"channel": channel, "carrier_offset_hz": round(fe.f_off), "pdus_crc_ok": len(pdus), "advertisers": len(advertisers),
                     "tracker_advertisers": len(tracker_adv), "families": dict(sorted(fam_n.items(), key=lambda kv: -kv[1])),
                     "identifier": fam_id, "tracker_address_types": addr_types, "static_ids": examples})
    d.ok = n_fam >= 1
    f0 = fc if fc is not None else {v: k for k, v in ADV_CHANNELS.items()}.get(channel, 2402e6)
    d.events = adv_phy.pdu_events(fe, fam_hits, f0, kind="tracker PDU")
    d.search = {"tried": max(tried, 1), "windows": max(int(n_win), 1)}
    d.integrity_bits = DEMODULATOR.check_events(d.events, d.search)[0] if n_fam else 0.0
    if d.ok:
        trk = {k: v for k, v in fam_n.items() if k in families.TRACKER_FAMILIES}
        d.variant = "1M"
        d.payload = Payload.CLEAR
        rot = sorted(k for k in trk if "rotating" in fam_id.get(k, ""))
        d.encryption = ("none at the link layer (legacy advertising)" + (f"; rotating identifiers by format: {', '.join(rot)}" if rot else ""))
        d.depth = "D4"
        d.evidence = (f"{n_fam} beacon / tracker PDUs with valid CRC-24 on ch {channel}: "
                      + ", ".join(f"{k} x{v}" for k, v in sorted(trk.items(), key=lambda kv: -kv[1]))
                      + f"; {len(tracker_adv)} of {len(advertisers)} advertisers")
    else:
        d.depth = "D2" if pdus else ("D1" if hits else "")
        d.evidence = f"{len(pdus)} advertising PDUs with valid CRC-24, none in a beacon / tracker format"
    d.seconds = time.time() - t0
    return d


class BleBeaconsTrackers(Demodulator):
    """Beacon / tracker formats in LE 1M advertising PDUs on 37 / 38 / 39."""

    waveform_id = WAVEFORM_ID
    name = "BLE beacon / tracker advertising"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = "CRC-24 of each advertising PDU carrying a beacon / tracker format, net of the PDU alignments tried"
    open_fields = ("families", "identifier", "tracker_address_types", "static_ids", "advertisers", "tracker_advertisers",
                   "pdus_crc_ok", "channel", "carrier_offset_hz")
    encryption = "none at the link layer; rotating / encrypted identifiers named from each format's definition"
    sources = ("Bluetooth Core Specification 6.0 Vol 6 Part B 1.3, 2.3", "nacw/core/ble/families.py (per-format sources)")

    evidence_form = "events"            # one event per CRC-checked PDU carrying a tracker format (24 bits)
    joint_form = True                   # with its hit's sync term (adv_phy.pdu_events), as bluetooth_le

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_beacons(iq, fs, ADV_CHANNELS.get(fc, 37), usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = BleBeaconsTrackers()
