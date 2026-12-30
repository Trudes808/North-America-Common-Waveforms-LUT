"""433 MHz sensor telemetry to the check of a published format.

Formats (kinds of the one id: they share the band, the keying and the receive chain, and stage 1 cannot tell them apart). The first three are PWM, a long pulse is a 1:

  acurite_txr   220 / 408 us pulses, 612 us per bit; 6 to 10 octets by the message type in the low six bits of octet 2. Last octet: the sum of the octets before
                it, modulo 256 (8 bits). Octets 2 to n-2 carry even parity in their top bit (one bit each). A channel field 01 is not used.
                Sources: rtl_433's description (docs/catalog/06, acurite_433); message lengths, types, parity and checksum also in the independent notes of a
                second author (gist.github.com/rct/b144c4c873aaa469545b06052c8f4136); sum and parity also hold on the packets printed in
                hackaday.io/project/4490 (log 14725). The pulse widths have one source.
  lacrosse_tx141th  208 / 417 us pulses, 625 us per bit; 40 bits (41 in a later revision, the last without meaning). Octet 4 = M(x) 0xF4 mod x^8 + x^5 + x^4 + 1, M the first
                four octets. ONE LINEAGE: rtl_433 and ports of it. No published packet was found to check it against.
  lacrosse_tx141w   the same pulses, 64 or 65 bits; first five bits 00001; CRC-8 0x31, start value 0, over 7 octets. ONE LINEAGE, as above.
  ambient_f007th    Manchester, 1 ms a bit, 65-bit packets three times without a gap: ones, 01, octet 0x45, four octets, a digest of the five: the sum (exclusive or) of
                one key per set bit, the keys the states of a shift register (0x98) from 0x3E, begun at 0x64. Packet: github.com/floone/weathermon. Digest: described by a second
                author (eclecticmusingsofachaoticmind.wordpress.com, 2015-01-21, not from rtl_433) and it holds on the two packets printed there.
  inkbird_ith20r    2-FSK, 10 kbit/s, one frame a report (about 80 s): D3 91 0F, 13 octets, CRC-16. The CRC (0x8005 reflected, start 0xFFFF over what follows the length octet 0F, low
                octet first) was found by a second author (rtl_433 issue 3003) and is the same map as the first one's (start 0x2F61 from D3 on); it holds on the two packets printed there.

Bits. A frame is worth its check: 16 for the CRC-16, 8 for the digests and the CRC-8. **A plain sum of octets and parity bits are worth nothing** (2026-12-28): a sum in the last octet is the commonest check among such
sensors, and another maker's passes it for free (of 400,000 simulated ones, 5 to 8 in 10,000 had been confirmed as acurite_txr by two frames). A frame that passes them makes the format LIKELY: it is named in `likely_format` and in the
evidence, the label carries no format, and acurite_txr stops at verified. Everything tried is taken off: log2 C(tried, passed) over the distinct frames a check that counts was
tried on (a format's fixed fields come first and are not counted for it). So: three different frames of a La Crosse or Ambient sensor (8 bits each) confirm, none of them failing; two of an Inkbird one (its sync is not
counted: one frame alone stays verified). Copies of one frame are one frame. One transmission of
one frame never confirms. A constant frame (all zero passes a sum, a digest and a CRC that start at 0) is refused, as is one with fewer than six of either bit.

It returns the format, rates, lengths and counts. The sensor's number, its channel switch, battery flag and measurements are not read.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.fec.crc import poly_remainder
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import sensor_telemetry_433 as s2
from ..base import CONFIRM_BITS, Demodulator, integrity_bits

WAVEFORM_ID = s2.WAVEFORM_ID
ACURITE_OCTETS = {0x01: 7, 0x04: 7, 0x05: 8, 0x06: 8, 0x07: 8, 0x08: 6, 0x09: 6, 0x20: 8, 0x25: 10, 0x26: 10, 0x27: 10, 0x2F: 9, 0x30: 8, 0x31: 8, 0x38: 8}
PERIOD_S = (540e-6, 700e-6)            # 612 and 625 us per bit, resonator clocks a tenth off
RATIO = (1.5, 2.4)                     # 408 / 220, 417 / 208
TX141_KEY, TX141_POLY = 0xF4, 0x131
F007TH_MODEL = 0x45
FORMATS = {("PWM", 40): ("lacrosse_tx141th",), ("PWM", 41): ("lacrosse_tx141th",), ("PWM", 48): ("acurite_txr",), ("PWM", 56): ("acurite_txr",),
           ("PWM", 64): ("acurite_txr", "lacrosse_tx141w"), ("PWM", 65): ("lacrosse_tx141w",), ("PWM", 72): ("acurite_txr",), ("PWM", 80): ("acurite_txr",),
           ("MC", 65): ("ambient_f007th",)}


def _octets(b) -> np.ndarray:
    return np.packbits(np.asarray(b, dtype=np.uint8)[: len(b) // 8 * 8]).astype(np.int64)


def digest(octets) -> int:
    """M(x) key(x) mod P(x), M the octets as one polynomial (the shift-register digest of the published description, in closed form)."""
    m = int.from_bytes(bytes(int(o) for o in octets), "big")
    prod = 0
    for i in range(8):
        if TX141_KEY >> i & 1:
            prod ^= m << i
    return poly_remainder([int(c) for c in bin(prod)[2:].zfill(8 * len(octets) + 8)], TX141_POLY, 8)


def _keys(n: int) -> np.ndarray:
    k, out = 0x3E, []
    for _ in range(n):
        out.append(k)
        k = k >> 1 ^ (0x98 if k & 1 else 0)
    return np.array(out, dtype=np.int64)


F007TH_KEYS = _keys(40)
FREE = ("acurite_txr",)                # formats whose only check is a plain sum and parity: any sender with a sum passes it, so it counts no bits


def candidates(fmt: str, x) -> list[np.ndarray]:
    """Where the format's checked bits lie in a sliced frame: the frame itself; the 48 bits after "01" where an Ambient packet names its model (every such place is a try)."""
    if fmt != "ambient_f007th":
        return [x]
    head = np.array([0, 1] + [F007TH_MODEL >> (7 - i) & 1 for i in range(8)], dtype=np.uint8)
    return [x[i + 2: i + 50] for i in range(len(x) - 49) if np.array_equal(x[i: i + 10], head)]


def crc16_reflected(octets) -> int:
    c = 0xFFFF
    for v in octets:
        c ^= int(v)
        for _ in range(8):
            c = c >> 1 ^ (0xA001 if c & 1 else 0)
    return c


def applies(fmt: str, bits) -> bool:
    """The frame has what the format fixes besides its check (length by type, header, no constant): only then is the check tried, and counted as tried."""
    b = np.asarray(bits, dtype=np.uint8)
    if min(int(b.sum()), int(len(b) - b.sum())) < 6:
        return False
    if fmt == "acurite_txr":
        o = _octets(b)
        return ACURITE_OCTETS.get(int(o[2]) & 0x3F) == len(o) and int(o[0]) >> 6 != 1
    if fmt == "inkbird_ith20r":
        return len(b) == s2.FSK_FRAME and _octets(b)[:3].tolist() == [0xD3, 0x91, 0x0F] and 6 <= int(b[24:].sum()) <= 114
    if fmt == "ambient_f007th":
        return int(_octets(b)[0]) == F007TH_MODEL
    if fmt == "lacrosse_tx141w":
        return b[:5].tolist() == [0, 0, 0, 0, 1]
    return bool(b[:32].any())


def check(fmt: str, bits) -> tuple[int, int] | None:
    """(bits of the check, parity bits) of a frame that passes the format's check; None where it fails or the format does not apply."""
    b = np.asarray(bits, dtype=np.uint8)
    if not applies(fmt, b):
        return None
    o = _octets(b)
    if fmt == "acurite_txr":
        if int(o[:-1].sum()) & 0xFF != int(o[-1]) or any(bin(int(v)).count("1") & 1 for v in o[2:-1]):
            return None
        return 8, len(o) - 3
    if fmt == "lacrosse_tx141th":
        return (8, 0) if digest(o[:4]) == int(o[4]) else None
    if fmt == "inkbird_ith20r":
        return (16, 0) if crc16_reflected(o[3:16]) == int(o[16]) | int(o[17]) << 8 else None
    if fmt == "ambient_f007th":
        return (8, 0) if int(np.bitwise_xor.reduce(np.where(b[:40] > 0, F007TH_KEYS, 0))) ^ 0x64 == int(o[5]) else None
    return (8, 0) if poly_remainder(b[:64].tolist(), TX141_POLY, 8) == 0 else None


def worth(passed, tried: int) -> float:
    """Net bits of a set of passed frames {(format, frame bytes, check bits, parity bits)}: distinct frames, of formats whose check is more than a sum (FREE)."""
    fr = {(f, k): c for f, k, c, _ in passed if f not in FREE}
    return integrity_bits(sum(fr.values()), max(tried, len(fr)), len(fr)) if fr else 0.0


def decode(h: dict, fc: float) -> DemodResult:
    t = time.time()
    d = DemodResult(WAVEFORM_ID, attempted=True)
    bursts = h.get("_bursts") or []
    f = fc + float(h.get("carrier_offset_hz", 0.0))
    tried: set = set()
    d.events = []
    kinds: dict[str, int] = {}
    rates, sent = [], []
    for b in bursts:
        if b["coding"] == "PPM" or b["coding"] == "PWM" and not (PERIOD_S[0] <= b["period"] <= PERIOD_S[1] and RATIO[0] <= b["long"] / b["short"] <= RATIO[1]):
            continue
        got, length = set(), 0
        copies = 0
        n = Counter(x.tobytes() for x, _, _ in b["frames"] if (b["coding"], len(x)) in FORMATS)
        twice = {k for k, v in n.items() if v > 1}                   # copies that agree are the frame; only where none do is each its own candidate (decided before any check)
        for x, _, _ in b["frames"]:
            if twice and x.tobytes() not in twice:
                continue
            for fmt in FORMATS.get((b["coding"], len(x)), ()):
                for y in candidates(fmt, x):
                    if not applies(fmt, y):
                        continue
                    if fmt not in FREE:
                        tried.add((fmt, y.tobytes()))
                    c = check(fmt, y)
                    if c:
                        got.add((fmt, y.tobytes(), *c))
                        copies, length = copies + 1, len(x)
        if got:
            fmt = sorted(g[0] for g in got)[0]
            kinds[fmt] = kinds.get(fmt, 0) + 1
            rates.append(1 / b["period"])
            sent.append({"frame_bits": length, "copies": copies})
            d.events += s2.pulse_events(b, f, bits=worth(got, 1), group=tuple(sorted(got)), stats={"format": fmt, "frame_bits": length, "copies": copies})
    for q in h.get("_packets") or []:
        x, fmt = q["bits"], "inkbird_ith20r"
        if applies(fmt, x):
            tried.add((fmt, x.tobytes()))
            c = check(fmt, x)
            if c:
                kinds[fmt] = kinds.get(fmt, 0) + 1
                rates.append(s2.FSK_RATE)
                sent.append({"frame_bits": len(x), "copies": 1})
                d.events += s2.pulse_events(q, f, bits=16.0, group=((fmt, x.tobytes(), *c),), stats={"format": fmt, "frame_bits": len(x), "copies": 1})
    d.n_tried = len(tried)
    d.search = {"tried": max(len(tried), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    n = len({g[:2] for e in d.events for g in e.group})
    d.n_ok = n
    d.fields = {"transmissions": len(sent), "distinct_frames": n, "formats": kinds, "frame_bits": sorted({x["frame_bits"] for x in sent}),
                "copies": [x["copies"] for x in sent][:12], "bit_rate_bps": round(float(np.median(rates))) if rates else None}
    d.payload = Payload.CLEAR if d.ok else Payload.NOT_ATTEMPTED
    d.encryption = "none in the published formats; the content is not read" if d.ok else "not read"
    d.fields["likely_format"] = max(kinds, key=kinds.get) if kinds and not d.integrity_bits else None
    if n and not d.integrity_bits:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read", "D1"
        d.evidence = f"{n} different frame(s) have the length, the parity and the sum of octets of {d.fields['likely_format']}: likely that format, not proven, other makers' sensors end in a sum too"
    elif n:
        d.variant = max((k for k in kinds if k not in FREE), key=kinds.get)
        d.depth = "D2"
        d.evidence = f"{n} different frame(s) of {', '.join(sorted(kinds))} pass their check in {len(sent)} transmission(s), {d.integrity_bits:.1f} bits net" + (
            "" if d.ok and not d.weak else ": too few different frames to confirm")
    else:
        d.evidence = f"no frame passes the check of a published format ({len(tried)} tried)"
    d.seconds = time.time() - t
    return d


class SensorTelemetry(Demodulator):
    """Published sensor formats to their check."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "AcuRite: 8-bit sum and parity, worth no bits (likely format only); La Crosse TX141: 8-bit digest or CRC-8; Ambient F007TH: 8-bit digest; Inkbird ITH-20R: CRC-16. Different frames only, net of log2 C(tried, passed); 24 bits need two Inkbird or three La Crosse or Ambient frames of different content"
    open_fields = ("transmissions", "distinct_frames", "formats", "frame_bits", "copies", "bit_rate_bps", "likely_format")
    encryption = "none in the published formats"
    sources = ("rtl_433 device descriptions (cross-check, no code)", "gist.github.com/rct/b144c4c873aaa469545b06052c8f4136", "hackaday.io/project/4490 log 14725",
               "github.com/floone/weathermon", "github.com/merbanan/rtl_433/issues/3003", "eclecticmusingsofachaoticmind.wordpress.com 2015-01-21")
    evidence_form = "events"
    occupied_hz = s2.OCCUPIED_HZ

    def check_events(self, events, search):
        passed = {g for e in events or [] for g in (e.group or ())}
        bits = worth(passed, int(search.get("tried", 1)))
        n = len({g[:2] for g in passed if g[0] not in FREE})
        return bits, bool(passed), n < 2 or bits < CONFIRM_BITS

    def demod_iq(self, iq, fs, fc, ver=None):
        h = ver.handoff if ver is not None else {}
        if "_bursts" not in h:
            h = s2.VERIFIER.verify_iq(iq, fs, fc).handoff
        return decode(h, fc)


DEMODULATOR = SensorTelemetry()
