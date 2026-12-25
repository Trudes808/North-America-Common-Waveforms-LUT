"""Gridstream frames: the CRC-16 whose start value is the network's own -> frame kinds, lengths, whether the check holds, how many networks.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier hands over every frame's octets. Any frame fits some start value, so one frame checks nothing by itself:
  start value among the 16 published    16 bits a frame, less 4 for the choice, once for the network
  any other                             the first frame gives the value, every further one of different content checks it: 16 bits each, the choice among the frames charged
24 bits confirm: two frames of different content with a published start value (28), three with another (32). A single frame, its check good or not, stays verified. A constant counted part is
refused by the verifier (run over zeros the check fits a start value like any other word).

Addresses, uptimes, clocks, payloads and the start value (it names the utility) are not returned. Payload state: subtype 0xD2 with control octet 0x52 is the published mark of an encrypted
payload (it ends in an authentication tag, no CRC); broadcasts (0x55) are clear; of the others the sources say nothing.
"""
from __future__ import annotations

import math
import time
from collections import Counter

from ...core.dsp import fsk_rows as fr
from ...core.fec import gridstream as gs
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import landis_gyr_gridstream_900 as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 24.0                         # the ladder's floor for confirmed


def check_bits(starts: list[int]) -> tuple[float, int]:
    """(check bits, frames checked) of frames of different content with these start values: the best network's."""
    best = (0.0, 0)
    for v, k in Counter(starts).items():
        # a published value: one of 16; another: read from one of the k frames, C(all, k) choices of who agrees
        b = 16.0 * k - math.log2(len(gs.PUBLISHED)) if v in gs.PUBLISHED else 16.0 * (k - 1)
        best = max(best, (b - math.log2(math.comb(len(starts), k)), k))
    return best


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    r, hits = handoff["_row_of"], handoff["_packets"]
    d = DemodResult(WAVEFORM_ID)
    kinds, rates, lengths, events, locked = Counter(), Counter(), Counter(), [], 0
    for h in hits:
        part = h["octets"][h["before"]:]
        kinds[gs.SUBTYPES[h["octets"][1]] if h["octets"][1] in gs.SUBTYPES else "?"] += 1
        rates[h["mode"]] += 1
        lengths[h["n"]] += 1
        if h["octets"][1] == 0xD2 and part[0] == 0x52:
            locked += 1
            continue
        events.append(s2.frame_event(r, h, fc, kind="CRC-16", bits=16.0, stats={"_start": gs.start_value(part)}))
    starts = [e.stats["_start"] for e in s2.distinct(events)]
    d.events, d.search = events, {"tried": max(len(starts), 1), "windows": max(int(handoff["windows"]), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    good = [v for v, k in Counter(starts).items() if k > 1 or v in gs.PUBLISHED]
    d.n_tried, d.n_ok = len(starts), sum(v in good for v in starts)
    d.fields.update({"frames": len(hits), "frames_ok": d.n_ok, "rates": dict(rates), "frame_kinds": dict(kinds), "frame_octets": dict(lengths), "networks": len(set(good)), "encrypted_frames": locked})
    tail = f"; {d.n_ok} of {len(starts)} frames pass the CRC-16 with a published or shared start value ({d.integrity_bits:.0f} bits)"
    d.evidence = (f"{len(hits)} Gridstream frames (" + ", ".join(f"{k} x{v}" for k, v in kinds.items()) + ")" + tail) if hits else "no Gridstream frame"
    d.variant = "Gridstream" if hits else ""
    if d.ok:
        d.depth = "D3"
        if locked:
            d.payload, d.encryption, d.depth = Payload.ENCRYPTED, f"subtype 0xD2 with control octet 0x52 in {locked} of {len(hits)} frames", "D4"
        elif set(kinds) == {"broadcast"}:
            d.payload, d.encryption, d.depth = Payload.CLEAR, "none: broadcasts", "D4"
        else:
            d.payload, d.encryption = Payload.UNKNOWN, "not signalled in these frame kinds"
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (too few frames checked)", "D1" if hits else ""
    d.seconds = time.time() - t0
    return d


class Gridstream(fr.DeviceDemodRows, Demodulator):
    """Gridstream frames to their CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "Landis+Gyr Gridstream"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "CRC-16 (0x1021) whose start value is one of 16 published ones (12 bits for one frame) or shared by frames of different content (16 bits for each after the first); two frames of a published value or three of another confirm"
    open_fields = ("frames", "frames_ok", "rates", "frame_kinds", "frame_octets", "networks", "encrypted_frames")
    encryption = "subtype 0xD2 with control octet 0x52 (rtl_433)"
    sources = ("rtl_433 src/devices/gridstream.c",)
    evidence_form = "events"
    names_variant = True                      # the verified signature names the format; the check only confirms it
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        bits, _ = check_bits([e.stats["_start"] for e in s2.distinct(events) if "_start" in e.stats])
        return bits, bits >= OK_MIN_BITS, False

    def frames_together(self, channels: list[list]) -> tuple[float, list[bool]]:
        """(check bits of the frames of all channels, which channels hold a frame of the network they belong to)."""
        es = s2.distinct([e for c in channels for e in c if "_start" in e.stats])
        if not es:
            return 0.0, [False] * len(channels)
        n = Counter(e.stats["_start"] for e in es)
        best = max(n, key=lambda v: (n[v] + (v in gs.PUBLISHED), n[v]))
        return check_bits([e.stats["_start"] for e in es])[0], [any(e.stats.get("_start") == best for e in c) for c in channels]

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the frames came with the search

    def demod_rows(self, X, fs, rows):
        out = []
        for r, h in enumerate(self._handoffs(X, fs, rows)):
            if h is None or "_packets" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = Gridstream()
