"""Bluetooth LE advertising channels 37/38/39: de-whitening, CRC-24, AdvA / PDU type / name.

Reference implementation of a stage-3 demodulator (see nacw/stage3_demod/base.py for the conventions). It takes the
packets the verifier found (stage2_verify/waveforms/bluetooth_le.py: front end, preamble + access address hits)
and, without searching again, slices each PDU at the hit's bit phase (and the two neighbouring phases),
de-whitens it with the channel's sequence and checks the 24-bit CRC; the advertiser address, PDU types and local
names are read from passing PDUs. Without a verifier result it runs the stage-2 front end and search itself.

Integrity: CRC-24 per PDU (polynomial 0x65B, init 0x555555), net of the alignments tried (3 phases per packet):
integrity_bits = 24 n_ok - log2 C(n_tried, n_ok). Payload: legacy advertising PDUs are never link-layer
encrypted (Core 5.4 Vol 6 Part B 4.4); application data inside them is reported as clear AD structures.
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.bits import bits_lsb_to_bytes, int_to_bits
from ...core.fec.gf2 import crc_value
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import bluetooth_le as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
BLE_ADV_AA = s2.BLE_ADV_AA
BLE_ADV_CHANNELS = s2.BLE_ADV_CHANNELS
BLE_PDU_TYPES = {0: "ADV_IND", 1: "ADV_DIRECT_IND", 2: "ADV_NONCONN_IND", 3: "SCAN_REQ", 4: "SCAN_RSP", 5: "CONNECT_IND", 6: "ADV_SCAN_IND", 7: "ADV_EXT_IND"}
MAX_BODY_BITS = 16 + 8 * 255 + 24


def ble_whitening_seq(channel: int, n: int) -> np.ndarray:
    """Core spec Vol 6 Part B 3.2: x^7 + x^4 + 1, position 0 = 1, positions 1..6 = channel index MSB..LSB,
    output taken from position 6."""
    return _whitening(int(channel))[:n].copy() if n <= MAX_BODY_BITS else _whitening_n(int(channel), n)


@lru_cache(maxsize=64)
def _whitening(channel: int) -> np.ndarray:
    return _whitening_n(channel, MAX_BODY_BITS)


def _whitening_n(channel: int, n: int) -> np.ndarray:
    p = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = np.zeros(n, dtype=np.uint8)
    for k in range(n):
        o = p[6]
        out[k] = o
        p = [o, p[0], p[1], p[2], p[3] ^ o, p[4], p[5]]
    return out


def ble_crc24(bits: np.ndarray, init: int = 0x555555) -> np.ndarray:
    """Core spec Vol 6 Part B 3.1.1 LFSR; returns the 24 transmitted CRC bits (position 23 first)."""
    state = init
    for b in bits:
        fb = ((state >> 23) & 1) ^ int(b)
        state = ((state << 1) & 0xFFFFFF)
        if fb:
            state ^= 0x00065B
    return int_to_bits(state, 24)


def _crc_ok(pdu_bits: np.ndarray, crc_rx: np.ndarray) -> bool:
    """The same CRC as ble_crc24, as one GF(2) product (nacw.core.fec.gf2)."""
    v = int(crc_value(pdu_bits[None, :].astype(np.uint8), 0x65B, 24, init=0x555555)[0])
    return v == int("".join(str(int(b)) for b in crc_rx), 2)


def _gather(soft, hits: list[dict], offsets: tuple[int, ...]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Hard bits after the access address for every hit and phase offset: (rows, MAX_BODY_BITS) uint8 on the host,
    one transfer. Rows are (hit index, phase offset)."""
    xp = xp_of(soft)
    P, n_sym = soft.shape
    rows, ph, sy = [], [], []
    for i, h in enumerate(hits):
        for o in offsets:
            p, s = h["phase"] + o, h["sym"] + len(s2.SYNC_BITS)
            if p < 0:
                p, s = p + P, s - 1
            elif p >= P:
                p, s = p - P, s + 1
            rows.append((i, o))
            ph.append(p)
            sy.append(s)
    if not rows:
        return np.zeros((0, MAX_BODY_BITS), dtype=np.uint8), rows
    pi = xp.asarray(np.array(ph))
    si = xp.asarray(np.array(sy))
    idx = si[:, None] + xp.arange(MAX_BODY_BITS)[None, :]
    valid = idx < n_sym
    vals = soft[pi[:, None], xp.minimum(idx, n_sym - 1)]
    bits = to_host(((vals > 0) & valid).astype(xp.uint8))
    lens = to_host(xp.maximum(n_sym - si, 0))
    for r in range(len(rows)):
        bits[r, int(lens[r]):] = 2                     # past the record: marks "missing"
    return bits, rows


def decode_ble_adv(y, fs: float, channel: int, handoff: dict | None = None) -> DemodResult:
    """LE 1M advertising PDUs on one channel: from the verifier's hits (handoff) or a fresh stage-2 search."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits = handoff["_front_end"], handoff.get("hits", [])
    else:
        fe = s2.front_end(y, fs)
        hits, _ = s2.search(fe)
    soft = s2.phases_soft(fe.f, s2.BLE_SPS)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    bits, rows = _gather(soft, hits, (0, -1, 1))
    w = ble_whitening_seq(channel, MAX_BODY_BITS)
    addrs, types, names, n_ok = {}, {}, set(), 0
    decoded = set()
    for r, (i, o) in enumerate(rows):
        if i in decoded:
            continue
        d.n_tried += 1
        body = bits[r]
        dw = (body ^ w).astype(np.uint8)
        if body[15] == 2:
            continue
        hdr = bits_lsb_to_bytes(dw[:16])
        pdu_type, length = hdr[0] & 0xF, hdr[1]
        n_pdu = 16 + 8 * length
        if n_pdu + 24 > MAX_BODY_BITS or body[n_pdu + 23] == 2:
            continue
        if not _crc_ok(dw[:n_pdu], dw[n_pdu: n_pdu + 24]):
            continue
        decoded.add(i)
        n_ok += 1
        payload = bits_lsb_to_bytes(dw[16:n_pdu])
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
    d.n_ok = n_ok
    d.ok = n_ok >= 1
    d.fields.update({"channel": channel, "adv_addresses": [k for k, _ in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]], "pdu_types": types,
                     "names": sorted(names)[:8], "bursts": int(len(fe.start)), "packets_tried": len(hits)})
    d.integrity_bits = integrity_bits(24 * n_ok, d.n_tried, n_ok)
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
    d.seconds = time.time() - t0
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

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_ble_adv(iq, fs, BLE_ADV_CHANNELS.get(fc, 37), usable_handoff(ver, fc, fs))


DEMODULATOR = BluetoothLe()
