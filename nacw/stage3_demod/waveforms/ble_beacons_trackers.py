"""BLE beacon and item-tracker formats: the bluetooth_le advertising decode, then the AD structures and the family.

From the verifier's hits (the bluetooth_le signature, stage2_verify/waveforms/ble_beacons_trackers.py) the PDUs are
read with bluetooth_le's receiver pieces (its bit gather at the hit's phase and the two neighbouring phases, its
channel whitening and its CRC-24, reached through the registry, not copied), and every PDU whose CRC-24 passes is
parsed by nacw.core.ble: PDU type, advertiser address type (public / random static / resolvable private /
non-resolvable private), AD structures, and the beacon or tracker family named by the company id, service UUID and
frame type (nacw/core/ble/families.py, with the source of each format).

ok = at least one CRC-checked PDU carries a beacon / tracker format of the catalog record (Apple Continuity presence
frames are reported but do not count). integrity_bits = 24 per such PDU, net of log2 C(n_tried, n_ok) over every
PDU alignment tried. Payload: the advertising data is clear (legacy advertising is never link-layer encrypted);
whether a format's identifier is static, rotating or encrypted is stated from its format definition.
"""
from __future__ import annotations

import importlib
import time

import numpy as np

from ...core import registry
from ...core.ble import adv_data, families
from ...core.bits import bits_lsb_to_bytes
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ble_beacons_trackers as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ADV_CHANNELS = {2402e6: 37, 2426e6: 38, 2480e6: 39}


def base3():
    """The bluetooth_le stage-3 module (bit gather, whitening, CRC-24)."""
    return importlib.import_module(type(registry.demodulator(s2.BASE_ID)).__module__)


def adv_pdus(fe, hits: list[dict], channel: int) -> tuple[list[bytes], int]:
    """(PDU bytes of every packet whose CRC-24 passes, PDUs tried): bluetooth_le's decode, keeping the bytes."""
    b3 = base3()
    soft = b3.s2.phases_soft(fe.f, b3.s2.BLE_SPS)
    bits, rows = b3._gather(soft, hits, (0, -1, 1))
    w = b3.ble_whitening_seq(channel, b3.MAX_BODY_BITS)
    out, tried, done = [], 0, set()
    for r, (i, _) in enumerate(rows):
        if i in done:
            continue
        tried += 1
        body = bits[r]
        if body[15] == 2:
            continue
        dw = (body ^ w).astype(np.uint8)
        hdr = bits_lsb_to_bytes(dw[:16])
        n_pdu = 16 + 8 * hdr[1]
        if n_pdu + 24 > b3.MAX_BODY_BITS or body[n_pdu + 23] == 2 or not b3._crc_ok(dw[:n_pdu], dw[n_pdu: n_pdu + 24]):
            continue
        done.add(i)
        out.append(bytes(bits_lsb_to_bytes(dw[:n_pdu])))
    return out, tried


def decode_beacons(y, fs: float, channel: int, handoff: dict | None = None) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits = handoff["_front_end"], handoff.get("hits", [])
    else:
        fe = s2.front_end(y, fs)
        hits, _ = s2.search(fe)
    pdus, tried = adv_pdus(fe, hits, channel)
    fam_n, fam_id, addr_types, examples = {}, {}, {}, {}
    advertisers, tracker_adv = set(), set()
    n_fam = 0
    for raw in pdus:
        p = adv_data.parse_pdu(raw)
        if not p.adv_addr:
            continue
        advertisers.add(p.adv_addr)
        fams = families.classify(p.ad)
        if any(f.tracker for f in fams):
            n_fam += 1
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
    d.integrity_bits = integrity_bits(24 * n_fam, max(tried, 1), n_fam) if n_fam else 0.0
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

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_beacons(iq, fs, ADV_CHANNELS.get(fc, 37), usable_handoff(ver, fc, fs))


DEMODULATOR = BleBeaconsTrackers()
