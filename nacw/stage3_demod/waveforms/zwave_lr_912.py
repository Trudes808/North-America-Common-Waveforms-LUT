"""Z-Wave Long Range frames: length and CRC-16 -> how many frames, their types and lengths, how many networks, whether the payload is a security encapsulation.

From each preamble + delimiter the verifier found (stage2_verify/waveforms/zwave_lr_912.py), at its chip phase and polarity: octets by nearest chip sequence (the first chip of a symbol
depends on the one before and is not compared), low nibble first. The MAC frame is

    octets 0-3 home id | 4-6 source and destination, 12 bits each | 7 length of the whole frame | 8 frame control: 0x80 acknowledge requested, 0x40 extended header, low 3 bits type |
    9 sequence number | 10 noise floor | 11 transmit power | payload | CRC-16, high octet first

with CRC-16 0x1021 from 0x1D0F over everything before it, octets top bit first (as G.9959 8.1.3.9 for 100 kbit/s; the radio configuration sets the same polynomial, start value and input
order for both).

Integrity: 16 bits per frame in the joint form with its sync term (2 polarities x 2 channels x p(319, 80) = 10^-18.5, 61.5 bits), net of log2 C(N, k) over the verifier's windows: one frame
gives 77.5 - log2 N, about 59 bits in 0.1 s: one frame confirms; a frame sent again is one check (2026-12-28). Alone, without the place it was found at, one CRC would be 16 bits, below the 24 asked for, and two frames would be needed.
What the check gives on a word that is no frame: all zeros state the length 0 and are refused before the CRC; of the constant frames (one octet v repeated, so the length is v too) none
from 14 to 192 passes this CRC. A frame that is constant but for its length octet is refused though its CRC is right (2026-12-28); so is a frame whose octets are the preamble's.

Counts, lengths and kinds only. Home and node ids are compared in memory for the number of networks and go no further; the first payload octet is compared with the security command
classes (0x9F S2, 0x98 S0) and nothing else of the payload is looked at. Beams carry no check: they verify and never confirm.

Sources: the radio configuration named in stage 2 (length octet, its range, CRC); zwave-js packages/core/src/protocol/MPDU.ts (the header's fields, read as a description);
ITU-T G.9959 (01/2015) 8.1.3.9 (the CRC).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.dsp import oqpsk_dsss as dsss
from ...core.events import copies, distinct
from ...core.fec.crc import crc16_poly
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import zwave_lr_912 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID
TYPES = {1: "singlecast", 3: "acknowledgement"}
SECURITY = {0x9F: "S2", 0x98: "S0"}
HEADER = 12


def octets_of(row: np.ndarray) -> bytes:
    """The octets after a delimiter from their differential chips (2 = past the record), up to the last whole one."""
    end = np.flatnonzero(row == 2)
    n = (int(end[0]) if len(end) else len(row)) // 64 * 2
    c = row[: 32 * n].reshape(n, 32)[:, 1:]
    s = np.argmin((c[:, None] != s2.TABLE[None, :, 1:]).sum(axis=2), axis=1) if n else np.zeros(0, dtype=np.int64)
    return (s[0::2] | s[1::2] << 4).astype(np.uint8).tobytes()


def frame_of(o: bytes) -> bytes | None:
    """The MAC frame at the head of these octets when it is whole and its CRC holds, else None."""
    n = o[s2.LENGTH_AT] if len(o) > s2.LENGTH_AT else 0
    if not s2.LENGTHS[0] <= n <= s2.LENGTHS[1] or len(o) < n:
        return None
    f = o[:n]
    if len(set(f[: s2.LENGTH_AT] + f[s2.LENGTH_AT + 1: -2])) == 1 or crc16_poly(f[:-2], 0x1021, 0x1D0F) != f[-2] << 8 | f[-1]:
        return None
    return f


class ZwaveLr(fr.DeviceDemodRows, Demodulator):
    """Z-Wave Long Range MAC frames."""

    waveform_id = WAVEFORM_ID
    name = "Z-Wave Long Range (912 / 920 MHz)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 2.0
    integrity = "CRC-16 0x1021 from 0x1D0F over the MAC frame, in the joint form with its preamble + delimiter term, net of log2 C(N, k) over the verifier's windows"
    open_fields = ("frames", "beams", "frames_ok", "lengths", "header_types", "flags", "networks", "payloads")
    encryption = "command class of the payload: S2 (0x9F) or S0 (0x98) security encapsulation"
    sources = s2.VERIFIER.sources + ("zwave-js MPDU.ts (header fields)", "ITU-T G.9959 (01/2015) 8.1.3.9 (CRC-16)")
    evidence_form = "events"
    joint_form = True

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        return [None] * len(hs)                 # each row reads its own chips (decode), on whichever engine holds them

    def check_events(self, events, search):
        return super().check_events(distinct(events), search)

    def decode(self, iq, fs, handoff, fc, data):
        t0, d = time.time(), DemodResult(WAVEFORM_ID)
        if handoff is None or "_front_end" not in handoff:
            fe = s2.front_end(iq, fs)
            hits, n_win = s2.search(fe)
        else:
            fe, hits, n_win = handoff["_front_end"], handoff["hits"], handoff["windows"]
        rows = dsss.gather_chips(dsss.diff_chips(fe.y), hits, len(s2.TEMPLATE), 64 * s2.LENGTHS[1]) if hits else []
        got = [(h, f) for h, f in ((h, frame_of(octets_of(r))) for h, r in zip(hits, rows)) if f is not None]
        frames = [f for _, f in got]
        d.n_tried, d.n_ok = len(hits), len(got)
        d.events = s2.hit_events(fe, [h for h, _ in got], fc, bits=16.0, lengths=[len(f) for f in frames])
        for e, f in zip(d.events, frames):
            e.stats["check_tries"], e.group = 1, hash(f)
        d.search = {"tried": max(len(hits) - copies(d.events), 1), "windows": max(int(n_win), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        types = Counter(TYPES.get(f[8] & 7, "other") for f in frames)
        classes = Counter(SECURITY.get(f[HEADER], "not encapsulated") for f in frames if f[8] & 7 == 1 and not f[8] & 0x40 and len(f) > HEADER + 2)
        flags = {k: v for k, v in (("acknowledge requested", sum(f[8] >> 7 for f in frames)), ("extended header", sum(f[8] >> 6 & 1 for f in frames))) if v}
        homes = len({f[:4] for f in frames})
        d.fields = {"frames": sum(not h["beam"] for h in hits), "beams": sum(h["beam"] for h in hits), "frames_ok": len(got), "lengths": sorted(len(f) for f in frames), "header_types": dict(types), "flags": flags, "networks": homes, "payloads": dict(classes)}
        if d.ok:
            d.variant = "Z-Wave_LR"
            enc = [k for k in classes if k in SECURITY.values()]
            d.payload = Payload.ENCRYPTED if enc else Payload.CLEAR if classes else Payload.UNKNOWN
            d.encryption = ("command class of the payload: " + ", ".join(enc) if enc else "none: the payload's command class is not a security encapsulation" if classes else
                            "not read (no singlecast payload)")
            d.depth = "D4" if classes else "D3"
            d.evidence = (f"Z-Wave Long Range: {len(got)}/{d.fields['frames']} frames pass their CRC-16; " + ", ".join(f"{k} x{v}" for k, v in types.items())
                          + f"; {homes} network{'s' if homes != 1 else ''} ({d.integrity_bits:.0f} integrity bits)")
        else:
            d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no check passed)", "D1" if hits else ""
            d.evidence = f"{len(hits)} Z-Wave Long Range preamble + delimiter, none with a frame that passes its check" if hits else "no preamble + delimiter"
        d.seconds = time.time() - t0
        return d

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = ZwaveLr()
