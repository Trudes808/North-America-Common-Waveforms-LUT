"""Z-Wave frames: checksum (R1, R2: 8-bit XOR; R3: CRC-16) -> frame types, rates, how many networks, security class of the payload.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/zwave_908.py) hands over every frame's bits: the frame
whose start it found and whose length byte fits the packet. Each frame's check is tried once, at that length:
  R1, R2  the last byte = XOR of the others and 0xFF (G.9959 8.1.3.8): 8 bits. Weak: a frame is counted by its check alone, net of log2 C(tried, passed), and it takes three
          frames of different content to confirm. That they carry the same home id is not counted (another protocol's constant bytes would do the same).
  R3      CRC-16, x^16 + x^12 + x^5 + 1 from 0x1D0F (8.1.3.9): 16 bits, enough for the joint form with the sync term of the packet (stage3_demod.base.joint_from):
          one frame confirms.
A frame repeated with the same content is one check. Beams have none.

Read: header types, the routed / acknowledge / low-power flags, how many different home ids (the number, never the ids; nodes neither), and the command class at the head of a
singlecast payload where it is a security encapsulation: 0x98 (S0) or 0x9F (S2) -> encrypted, any other -> clear. The payload itself is not returned.
Depth: D2 a check passes, D3 header types, D4 payload state.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.fec.crc import crc16_poly
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import zwave_908 as s2
from ..base import Demodulator, joint_from

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 8.0
HEADER_TYPES = {1: "singlecast", 2: "multicast", 3: "acknowledgement"}
SECURITY = {0x98: "Security 0 (S0)", 0x9F: "Security 2 (S2)"}


def check(mode: str, octets: bytes) -> tuple[bool, float]:
    """(the frame's check holds, its bits)."""
    if mode == "R3":
        return crc16_poly(octets[:-2], 0x1021, 0x1D0F) == (octets[-2] << 8 | octets[-1]), 16.0
    x = 0xFF
    for b in octets[:-1]:
        x ^= b
    return x == octets[-1], 8.0


def command_class(mode: str, o: bytes) -> int | None:
    """The first payload byte of a singlecast frame that is not routed and has a payload."""
    if o[5] & 0x8F != 0x01:
        return None
    end = len(o) - (2 if mode == "R3" else 1)
    return o[9] if end > 9 else None


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    st, r, hits = handoff["_state"], handoff["_row_of"], handoff["_packets"]
    d = DemodResult(WAVEFORM_ID)
    events, seen, kinds, rates, homes, classes, flags = [], set(), Counter(), Counter(), set(), Counter(), Counter()
    for h in hits:
        if h["kind"] != "frame":
            continue
        o = np.packbits(h["bits"]).tobytes()
        if o not in seen:
            d.n_tried += 1
        ok, bits = check(h["mode"], o)
        if ok:
            events.append(s2.frame_event(st, r, h, fc, kind="frame check", bits=bits))
            kinds[HEADER_TYPES[o[5] & 15]] += 1
            rates[f"{s2.RATES[h['mode']] / 1e3:g} kbit/s"] += 1
            homes.add(o[:4])
            for name, bit in (("routed", 0x80), ("acknowledge requested", 0x40), ("low power", 0x20)):
                flags[name] += bool(o[5] & bit)
            c = command_class(h["mode"], o)
            if c is not None:
                classes[SECURITY.get(c, "not encapsulated")] += 1
            d.n_ok += o not in seen
        seen.add(o)
    d.events, d.search = events, {"tried": max(d.n_tried, 1), "windows": max(int(handoff["windows"]), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    beams = sum(1 for h in hits if h["kind"] == "beam")
    d.fields.update({"frames": sum(1 for h in hits if h["kind"] == "frame"), "frames_ok": sum(kinds.values()), "beams": beams, "rates": dict(rates), "header_types": dict(kinds),
                     "flags": {k: v for k, v in flags.items() if v}, "networks": len(homes), "payloads": dict(classes)})
    if d.ok:
        enc = [k for k in classes if k in SECURITY.values()]
        d.variant = "+".join(sorted(rates))
        d.payload = Payload.ENCRYPTED if enc else Payload.CLEAR if classes else Payload.UNKNOWN
        d.encryption = ("command class of the payload: " + ", ".join(enc) if enc else "none: the payload's command class is not a security encapsulation" if classes else
                        "not read (no singlecast payload)")
        d.depth = "D4" if classes else "D3"
        d.evidence = (f"Z-Wave: {d.fields['frames_ok']}/{d.fields['frames']} frames pass their check (" + ", ".join(f"{k} x{v}" for k, v in rates.items()) + "); "
                      + ", ".join(f"{k} x{v}" for k, v in kinds.items()) + f"; {len(homes)} network{'s' if len(homes) != 1 else ''} ({d.integrity_bits:.0f} integrity bits)")
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no check passed)", "D1" if hits else ""
        d.evidence = f"{d.fields['frames']} Z-Wave frames and {beams} beams, none passes its check" if hits else "no Z-Wave frame"
    d.seconds = time.time() - t0
    return d


class Zwave(fr.DeviceDemodRows, Demodulator):
    """Z-Wave R1 / R2 / R3 MPDUs."""

    waveform_id = WAVEFORM_ID
    name = "Z-Wave"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = ("9.6 and 40 kbit/s: 8-bit XOR checksum, frames of different content, net of log2 C(tried, passed); 100 kbit/s: CRC-16 from 0x1D0F in the joint form with the packet's "
                 "sync term")
    open_fields = ("frames", "frames_ok", "beams", "rates", "header_types", "flags", "networks", "payloads")
    encryption = "command class 0x98 (Security 0) or 0x9F (Security 2) at the head of a singlecast payload; the payload's content is not returned"
    sources = ("ITU-T G.9959 (01/2015) 8.1.3", "baol/waving-z wavingz.h", "zwave-js CommandClasses.ts (command classes 0x98, 0x9F)")
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        es = list({e.group if e.group is not None else id(e): e for e in events}.values())
        if not es:
            return 0.0, False, False
        bits = joint_from(es, search.get("windows", len(es)), search.get("tried", len(es)))
        return bits, bits >= OK_MIN_BITS - 1e-9, False

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the frames came with the search

    def demod_rows(self, X, fs, rows):
        hs = self._handoffs(X, fs, rows)
        out = []
        for r, h in enumerate(hs):
            if h is None or "_packets" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = Zwave()
