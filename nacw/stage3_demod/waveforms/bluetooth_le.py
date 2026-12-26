"""Bluetooth LE advertising channels 37/38/39: de-whitening, CRC-24, AdvA / PDU type / name.

Reference implementation of a stage-3 demodulator (see nacw/stage3_demod/base.py for the conventions). It takes the
packets the verifier found (stage2_verify/waveforms/bluetooth_le.py: front end, preamble + access address hits)
and, without searching again, slices each PDU at the hit's bit phase (and the two neighbouring phases),
de-whitens it with the channel's sequence and checks the 24-bit CRC (nacw/core/ble/adv_phy.py, shared with
ble_beacons_trackers); the advertiser address, PDU types and local names are read from passing PDUs. Without a
verifier result it runs the stage-2 front end and search itself.

Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py): each PDU whose CRC-24 (polynomial 0x65B,
init 0x555555) passes was located by the verifier's preamble + access address (<= 2 errors, 2 patterns:
p = 2 x 821 / 2^40 per window) and checked at 3 bit phases; k such PDUs among the N windows of the search are worth
sum (24 - log2 3 + 29.3) - log2 C(N, k) bits: one PDU 51.7 - log2 N (about 34 at N = 2^18). Before: 24 n_ok - log2
C(n_tried, n_ok), which a single PDU never lifts to 24. Payload: legacy advertising PDUs are never link-layer
encrypted (Core 5.4 Vol 6 Part B 4.4); application data inside them is reported as clear AD structures.
"""
from __future__ import annotations

import time

from ...core.ble import adv_phy
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import bluetooth_le as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
BLE_ADV_AA = s2.BLE_ADV_AA
BLE_ADV_CHANNELS = s2.BLE_ADV_CHANNELS
BLE_PDU_TYPES = adv_phy.PDU_TYPES
MAX_BODY_BITS = adv_phy.MAX_BODY_BITS
# the receiver pieces, under their phase-2A names (the synth and the tests use them)
ble_whitening_seq = adv_phy.whitening_seq
ble_crc24 = adv_phy.crc24
_crc_ok = adv_phy.crc_ok
_gather = adv_phy.gather


def decode_ble_adv(y, fs: float, channel: int, handoff: dict | None = None, fc: float | None = None) -> DemodResult:
    """LE 1M advertising PDUs on one channel: from the verifier's hits (handoff) or a fresh stage-2 search. Every PDU
    whose CRC-24 passes is one event (24 bits, the packet's burst and carrier); search = the alignments tried.
    One row of decode_ble_adv_rows."""
    return decode_ble_adv_rows([y], fs, [channel], [handoff], [fc])[0]


def decode_ble_adv_rows(Y, fs: float, channels: list, handoffs: list, fcs: list) -> list[DemodResult]:
    """decode_ble_adv on every row of a stage call (phase 8F1): the rows' PDUs read by one adv_phy.pdu_rows (every
    row's alignments gathered on the device, one ragged CRC, one transfer), then each row's result on the host."""
    t0 = time.time()
    src = adv_phy.sources_rows(Y, fs, handoffs, s2.front_end_rows, s2.search_rows, s2.front_end, s2.search)
    read = adv_phy.pdu_rows([(fe, hits, ch) for (fe, hits, _), ch in zip(src, channels)])
    out = [_decoded(fe, hits, n_win, ch, fc, pdus, tried) for (fe, hits, n_win), ch, fc, (pdus, tried) in zip(src, channels, fcs, read)]
    dt = (time.time() - t0) / max(len(out), 1)
    for d in out:
        d.seconds = dt
    return out


def _decoded(fe, hits, n_win, channel, fc, pdus, tried) -> DemodResult:
    d = DemodResult(WAVEFORM_ID)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    d.n_tried = tried
    addrs, types, names = {}, {}, set()
    for _, pdu in pdus:
        pdu_type, payload = pdu[0] & 0xF, pdu[2:]
        tname = BLE_PDU_TYPES.get(pdu_type, str(pdu_type))
        types[tname] = types.get(tname, 0) + 1
        if pdu_type in (0, 1, 2, 4, 6) and len(payload) >= 6:
            adv = ":".join(f"{x:02X}" for x in payload[5::-1])
            addrs[adv] = addrs.get(adv, 0) + 1
            j = 6
            while j + 1 < len(payload):
                ln, typ = payload[j], payload[j + 1]
                if ln == 0 or j + 1 + ln > len(payload):
                    break
                if typ in (0x08, 0x09):
                    names.add(payload[j + 2: j + 1 + ln].decode("utf-8", "replace"))
                j += 1 + ln
    n_ok = len(pdus)
    d.n_ok = n_ok
    d.ok = n_ok >= 1
    f0 = fc if fc is not None else {v: k for k, v in BLE_ADV_CHANNELS.items()}.get(channel, 2402e6)
    d.events = adv_phy.pdu_events(fe, [{**hits[i], "octets": len(p)} for i, p in pdus], f0, kind="PDU")
    d.search = {"tried": d.n_tried, "windows": max(int(n_win), 1)}
    d.fields.update({"channel": channel, "adv_addresses": [k for k, _ in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]], "pdu_types": types,
                     "names": sorted(names)[:8], "bursts": int(len(fe.start)), "packets_tried": len(hits)})
    d.integrity_bits = DEMODULATOR.check_events(d.events, d.search)[0]
    if d.ok:
        d.evidence = (f"{n_ok} LE advertising PDUs with valid CRC-24 on ch {channel} (" + ", ".join(f"{k} x{v}" for k, v in sorted(types.items()))
                      + f"), {len(addrs)} advertisers" + (f", names {', '.join(sorted(names)[:3])}" if names else ""))
        d.variant = "1M"
        d.payload = Payload.CLEAR
        d.encryption = "none: legacy advertising PDUs are not link-layer encrypted"
        d.depth = "D4"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} access addresses, no PDU passes the CRC-24"
    return d


class BluetoothLe(Demodulator):
    """LE 1M advertising PDUs on the three primary advertising channels."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE advertising (1M)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = "CRC-24 (polynomial 0x65B, init 0x555555) over the de-whitened PDU, net of the alignments tried"
    open_fields = ("carrier_offset_hz", "channel", "adv_addresses", "pdu_types", "names", "bursts", "packets_tried")
    encryption = "none for legacy advertising PDUs (link-layer encryption applies to connections, which are not followed)"
    sources = ("Bluetooth Core Specification 5.4 Vol 6 Part B",)
    evidence_form = "events"            # one event per PDU whose CRC-24 passes (24 bits); ok with one
    joint_form = True                   # each PDU event carries its hit's sync term (adv_phy.pdu_events)

    # phase 8F1: native rows (every row's PDUs read in one gather-CRC-transfer, adv_phy.pdu_rows)
    rows_native = True
    row_bytes_factor = 2.0             # the rows' own cut and handoff arrays are held anyway (measured <= 1.8)

    def demod_rows(self, X, fs, rows):
        Y = [X[r] if not row.n_valid or len(X[r]) == row.n_valid else X[r][: row.n_valid] for r, row in enumerate(rows)]
        return decode_ble_adv_rows(Y, fs, [BLE_ADV_CHANNELS.get(row.fc, 37) for row in rows],
                                   [usable_handoff(row.ver, row.fc, fs) for row in rows], [row.fc for row in rows])

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_ble_adv(iq, fs, BLE_ADV_CHANNELS.get(fc, 37), usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = BluetoothLe()
