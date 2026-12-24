"""NXDN frames: LICH, then the coded channels it names (SACCH, FACCH1, UDCH / FACCH2, CAC) to their CRCs -> RAN, channel type,
direction, layer-3 message types, a voice call's cipher type.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). It takes the frames the verifier kept (stage2_verify/waveforms/
nxdn.py: one 192-symbol grid, the 192 soft symbols of every frame already on the host, copies of a frame dropped), scales each by
the +1 level its own sync word measured, and decodes all frames of a call together (nacw/core/fec/nxdn.py; one Viterbi per kind
of channel, on the device when the rows are).

Checks. The LICH's parity bit and its table of settings choose which channels a frame holds; they count nothing. Each channel
named is tried once, at the frame's own place: SACCH CRC-6 (6 bits), FACCH1 CRC-12 (12 each), UDCH / FACCH2 CRC-15, CAC CRC-16
(outbound, and the two inbound forms). The Viterbi decoder always returns a code word, so a CRC of c bits is passed by random
content with 2^-c whatever it corrected. The registers start from ones: an erased or constant block does not pass.
Integrity: the joint form per frame (nacw/core/lmr_joint.py, as DMR and P25): a frame whose passed checks reach 16 bits (two
FACCH1 and a SACCH, a CAC) carries its sync term, the verifier's window probability; k of them among its N windows; the checks of
the other frames (a voice frame has only its SACCH) are counted alone, net of log2 C(tried, passed) over every check tried. `ok`
from OK_MIN_BITS. Six frames of a voice call: 36 bits. 0.5 s of a control channel: over 200.

Read: RAN (6 bits, the radio access number, NXDN's colour code), channel type and direction (LICH), message types; a voice
call's kind, cipher type (table 6.5-24) and key id; the location id of SITE_INFO (system and site code of the network). Unit,
group and other subscriber numbers are decoded with the rest of a message but not returned, and the voice is not touched.
Payload state from the cipher type of a VCALL that passed its CRC (FACCH1, or the four SACCH parts of a superframe): clear or
encrypted with the algorithm named; without one, not read. Depth: D2 checks pass, D3 messages read, D4 cipher type read.
Not decoded: Type-D (IDAS) SCCH, DCR, the collision control field, alias and data payloads.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core import lmr_joint
from ...core.backend import xp_of
from ...core.dsp import fsk_rows as fr
from ...core.fec import nxdn as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import nxdn as s2
from ..base import JOINT_MIN_CHECK_BITS, Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 16.0
SUPERFRAME = (3, 2, 1, 0)                     # structure field of the four SACCH parts, in order


def decode_frames(frames: list[dict], xp=np) -> list[dict]:
    """Every frame's LICH and coded channels: [{lich, parity, setting (LICH_TABLE's or None), checks: [(channel, ok, bits)]}]."""
    if not frames:
        return []
    llr = fec.frame_llr(np.stack([h["_soft"][s2.FSW_LEN:] for h in frames]), np.array([h["unit_hz"] for h in frames]))
    lich, par = fec.lich_decode(llr)
    out = [{"lich": int(v), "parity": bool(p), "setting": fec.LICH_TABLE.get(int(v)) if p else None, "checks": []} for v, p in zip(lich, par)]
    want: dict[str, list[int]] = {}
    for i, o in enumerate(out):
        for c in (o["setting"][2] if o["setting"] else ()):
            ch = fec.CHANNELS[c]
            if not np.isnan(frames[i]["_soft"][s2.FSW_LEN + ch.start // 2: s2.FSW_LEN + (ch.start + ch.n) // 2]).any():
                want.setdefault(c, []).append(i)
    for c in fec.CHANNELS:                    # in the order of the frame
        ids = want.get(c, [])
        if ids:
            bits, ok = fec.decode(fec.CHANNELS[c], llr[ids], xp)
            for i, b, k in zip(ids, bits, ok):
                out[i]["checks"].append((c, bool(k), b))
    return out


def superframes(frames: list[dict], dec: list[dict]) -> list[np.ndarray]:
    """The 72 bits of every SACCH superframe whose four parts passed in four consecutive frames of the grid."""
    part = {}
    for h, d in zip(frames, dec):
        for c, ok, b in d["checks"]:
            if c == "sacch" and ok and d["setting"][1] not in ("FACCH1 (single)", "idle"):
                part[(round(h["tenth"] / (s2.FRAME * s2.PHASES)), int(2 * b[0] + b[1]))] = b[8:26]
    return [np.concatenate([part[(n + i, v)] for i, v in enumerate(SUPERFRAME)]) for n, v0 in part if v0 == 3
            and all((n + i, v) in part for i, v in enumerate(SUPERFRAME))]


def messages(frames: list[dict], dec: list[dict]) -> list[np.ndarray]:
    """The layer-3 messages (bits from octet 0) of every check that passed and of the whole superframes. In-process: they hold
    subscriber numbers, of which nothing leaves this module but what fec.parse_message returns."""
    out = superframes(frames, dec)
    for d in dec:
        for c, ok, b in d["checks"]:
            if not ok:
                continue
            if c.startswith("facch1"):
                out.append(b)
            elif c.startswith("cac"):
                out.append(b[8:])
            elif c == "udch" and d["setting"][1] == "FACCH2":
                out.append(b[8:])
            elif c == "sacch" and d["setting"][1] == "FACCH1 (single)":
                out.append(b[8:])
    return out


def result_of(handoff: dict, dec: list[dict], fc: float) -> DemodResult:
    """The result of one record from its decoded frames."""
    frames, fes = handoff["_frames"], handoff["_fronts"]
    d = DemodResult(WAVEFORM_ID)
    events, rans, rf, carry, checks, dirs = [], Counter(), Counter(), Counter(), {}, Counter()
    for h, o in zip(frames, dec):
        first = True
        if o["setting"] and any(ok for _, ok, _ in o["checks"]):
            rf[o["setting"][0]] += 1
            carry[o["setting"][1]] += 1
            dirs["outbound" if o["lich"] & 1 else "inbound"] += 1
        for c, ok, b in o["checks"]:
            ch = fec.CHANNELS[c]
            t = checks.setdefault(ch.name, [0, 0])
            t[1] += 1
            d.n_tried += 1
            if not ok:
                continue
            t[0] += 1
            d.n_ok += 1
            ident = {}
            if not c.startswith("facch1"):
                ran = int("".join(str(int(x)) for x in b[2:8]), 2)
                rans[ran] += 1
                ident = {"ran": ran}
            events.append(s2.frame_event(fes[h["mode"]], h, fc, kind=ch.name, bits=float(ch.crc_bits), identity=ident,
                                         log10_p=float(handoff["hit_log10_p"]) if first else None,
                                         stats={"frame": int(h["tenth"]), "check_tries": 1}))
            first = False
    msgs = [fec.parse_message(m) for m in messages(frames, dec)]
    calls = [m for m in msgs if "cipher" in m]
    sites = Counter(m["location_id"] for m in msgs if "location_id" in m)
    d.events, d.search = events, {"tried": d.n_tried, "windows": max(int(handoff["windows"]), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    mode = handoff.get("mode")
    d.fields.update({"mode": f"{mode} bit/s" if mode else None, "frames": len(frames), "ran": rans.most_common(1)[0][0] if rans else None, "rans": dict(rans),
                     "rf_channels": dict(rf), "direction": dict(dirs), "carries": dict(carry), "checks": {k: f"{a}/{b}" for k, (a, b) in checks.items()},
                     "messages": dict(Counter(m["type"] for m in msgs)), "voice_calls": [{k: m[k] for k in ("call", "cipher", "key_id")} for m in calls[:6]],
                     "location_id": sites.most_common(1)[0][0] if sites else None})
    if not d.ok:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no check passed)", "D1" if frames else ""
        d.evidence = (f"{len(frames)} NXDN frames, checks {d.n_ok}/{d.n_tried} ({d.integrity_bits:.1f} bits, below {OK_MIN_BITS:.0f})" if frames else "no NXDN frame")
        return d
    d.variant = f"NXDN {mode}"
    if calls:
        n, c = Counter(m["cipher"] for m in calls).most_common(1)[0][0], calls[-1]
        d.payload, d.depth = Payload.ENCRYPTED if n else Payload.CLEAR, "D4"
        d.encryption = (f"cipher type of the voice call message: {fec.CIPHERS[n]}, key id {c['key_id']}" if n else
                        "none: cipher type 00 in the voice call message (voice AMBE+2 not decoded)")
    else:
        d.payload, d.encryption = Payload.UNKNOWN, "not read (no voice call message decoded)"
        d.depth = "D3" if msgs else "D2"
    d.evidence = (f"NXDN {mode} bit/s: " + ", ".join(f"{a}/{b} {k}" for k, (a, b) in checks.items()) + f" CRCs pass in {len(frames)} frames; RAN {d.fields['ran']}; "
                  + ", ".join(f"{k} x{v}" for k, v in carry.most_common(3)) + f" ({d.integrity_bits:.0f} integrity bits)")
    return d


class Nxdn(fr.DeviceDemodRows, Demodulator):
    """NXDN RCCH, RTCH and RDCH frames at 4800 and 9600 bit/s."""

    waveform_id = WAVEFORM_ID
    name = "NXDN"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = ("SACCH CRC-6, FACCH1 CRC-12, UDCH / FACCH2 CRC-15, CAC CRC-16 after the K = 5 rate 1/2 Viterbi, each tried once at the frame's place; a frame "
                 "whose checks reach 16 bits counts with its sync term net of the windows of the sync search, the others net of every check tried")
    open_fields = ("mode", "ran", "rans", "rf_channels", "direction", "carries", "messages", "voice_calls", "location_id", "frames", "checks")
    encryption = "cipher type of the VCALL message (none, 15-bit scramble, DES, AES) with its key id; otherwise not read"
    sources = ("NXDN TS 1-A v1.3 4.5, 4.6, 5.2, 6.4, 6.5", "MMDVMHost (G4KLX) NXDN*.cpp", "dsd-fme nxdn_frame.c, nxdn_deperm.c, nxdn_element.c")
    evidence_form = "events"
    joint_form = True
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        if not events:
            return 0.0, False, False
        bits = lmr_joint.packet_joint_bits(events, search, "frame", JOINT_MIN_CHECK_BITS)
        return bits, bits >= OK_MIN_BITS, False

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the frames' symbols came with the search

    def demod_rows(self, X, fs, rows):
        """Every row's frames (from its verify result, or a search of its own), decoded together."""
        t0 = time.time()
        hs = self._handoffs(X, fs, rows)
        for r, h in enumerate(hs):
            if h is None or "_frames" not in h:
                hs[r] = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
        n = [len(h["_frames"]) for h in hs]
        dec = decode_frames([f for h in hs for f in h["_frames"]], xp_of(X[0]))
        out, c = [], np.concatenate([[0], np.cumsum(n)]).astype(int)
        for r, h in enumerate(hs):
            out.append(result_of(h, dec[c[r]: c[r + 1]], rows[r].fc))
            out[-1].seconds = (time.time() - t0) / len(rows)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = Nxdn()
