"""SUN FSK frames: de-whitening, the frame check sequence (CRC-16 or CRC-32), and the open part of the MAC header -> frame types, security, whether the frames are Wi-SUN's.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/wisun_sun_fsk_900.py) hands over every frame's PHY header and bits. The FCS is tried
once, as the PHY header says: 32 or 16 check bits, in the joint form with the sync term of the packet (stage3_demod.base.joint_from): one frame confirms. A repeated frame of the same
content is one check.
Some meter networks send frames whose last octets are no FCS of what is on the air (reported by the author of us915-survey-kit): they verify and do not confirm.

Read: MAC frame type and version, the security bit and level, the frame type in Wi-SUN's header element. PAN ids, addresses, network names and payloads are not returned.
Payload state: "Security Enabled" with a level of 4 or more -> encrypted (AES-CCM); frames of data without it -> clear. Depth: D2 FCS, D3 frame types, D4 payload state.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.dsp import fsk_rows as fr
from ...core.fec import sunfsk as fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import wisun_sun_fsk_900 as s2
from ..base import Demodulator, joint_from

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 16.0


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    st, r, hits = handoff["_state"], handoff["_row_of"], handoff["_packets"]
    d = DemodResult(WAVEFORM_ID)
    events, seen, macs, rates, fcs = [], set(), [], Counter(), Counter()
    for h in hits:
        new = h["bits"].tobytes() not in seen
        seen.add(h["bits"].tobytes())
        d.n_tried += new
        p = fec.psdu(h["bits"], h["phr"]["whitened"])
        n = h["phr"]["fcs_bits"]
        if len(set(p)) <= 1 or not fec.fcs_ok(p, n):           # the CRC-16 starts from zero and holds on octets of zero
            continue
        d.n_ok += new
        events.append(s2.frame_event(st, r, h, fc, kind="FCS", bits=float(n)))
        rates[f"{s2.RATES[h['mode']] / 1e3:g} kbit/s"] += 1
        fcs[f"CRC-{n}"] += 1
        macs.append(fec.mac_summary(p[: -n // 8]))
    d.events, d.search = events, {"tried": max(d.n_tried, 1), "windows": max(int(handoff["windows"]), 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    wisun = Counter(m["wisun"] for m in macs if m["wisun"])
    levels = Counter(m["level"] for m in macs if m["security"])
    d.fields.update({"frames": len(hits), "frames_ok": len(macs), "rates": dict(rates), "fcs": dict(fcs), "whitened": sum(1 for h in hits if h["phr"]["whitened"]),
                     "frame_types": dict(Counter(m["type"] for m in macs)), "wisun_frames": dict(wisun), "secured": sum(levels.values()), "security_levels": dict(levels)})
    if d.ok:
        d.variant = "SUN-FSK"
        if any(v >= 4 for v in levels):
            d.payload, d.depth = Payload.ENCRYPTED, "D4"
            d.encryption = f"Security Enabled bit of the frame control field, level {max(levels)} (AES-CCM with encryption), in {sum(levels.values())} of {len(macs)} frames"
        elif any(m["type"] in ("data", "multipurpose", "command", "beacon") for m in macs):
            d.payload, d.depth = Payload.CLEAR, "D4"
            d.encryption = "none: frames without the Security Enabled bit" if not levels else f"none: security level {max(levels)} (integrity only)"
        else:
            d.payload, d.encryption, d.depth = Payload.UNKNOWN, "not read (acknowledgements only)", "D3"
        d.evidence = (f"SUN FSK: {len(macs)}/{len(hits)} frames pass their FCS (" + ", ".join(f"{k} x{v}" for k, v in (rates + fcs).items()) + "); "
                      + ", ".join(f"{k} x{v}" for k, v in d.fields["frame_types"].items()) + (f"; Wi-SUN {', '.join(f'{k} x{v}' for k, v in wisun.items())}" if wisun else "")
                      + f" ({d.integrity_bits:.0f} integrity bits)")
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no check passed)", "D1" if hits else ""
        d.evidence = f"{len(hits)} SUN FSK frames, none passes its FCS" if hits else "no SUN FSK frame"
    d.seconds = time.time() - t0
    return d


class SunFsk(fr.DeviceDemodRows, Demodulator):
    """802.15.4 SUN FSK frames to their FCS."""

    waveform_id = WAVEFORM_ID
    name = "IEEE 802.15.4 SUN FSK (Wi-SUN)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = "FCS CRC-32 (IEEE 802.3) or CRC-16 (KERMIT) as the PHY header states, in the joint form with the packet's sync term net of the windows searched"
    open_fields = ("frames", "frames_ok", "rates", "fcs", "whitened", "frame_types", "wisun_frames", "secured", "security_levels")
    encryption = "Security Enabled bit and security level of the MAC header (4 to 7: AES-CCM with encryption)"
    sources = ("IEEE 802.15.4-2020 7.2, 9.4, 19.2", "IEEE P802.15-10-0113-00-004g (PN9)", "parheliatech/us915-survey-kit wisun_decode.py (checked on received frames)")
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
        return bits, bits >= OK_MIN_BITS, False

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


DEMODULATOR = SunFsk()
