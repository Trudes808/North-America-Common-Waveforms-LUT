"""Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames: stage 3 on the PPDUs the verifier matched (no second search).

What it proves: the FCS CRC-32 of the matched PPDUs' PSDUs (non-HT DATA decode, nacw.core.wifi.psdu), 32 bits per
MPDU that passes AND still carries the protocol's fixed structure, net of log2 C(PSDUs tried, passed). Then
the SSIDs of P2P groups, the P2P / NAN frame kinds and the NAN attribute IDs and hashed service IDs are read; timing between frames is reported. Without a verifier result it runs the stage-2 search and the header match itself.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict

from ...core.types import DemodResult, Payload
from ...core.wifi import ofdm_verify, psdu, special
from ...core.wifi.frames import FrameSummary
from ...stage2_verify.waveforms import wifi_direct_nan as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CONFIRM_BITS = 24.0
MAX_PSDUS = 64


def decode(iq, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    t0 = time.time()
    if handoff is not None and "_fe" in handoff:
        fe, idx = handoff["_fe"], list(handoff.get("ppdus", []))
    else:
        fe = s2.search(iq, fs)
        idx = sorted(special.evidence(fe, s2.PROTOCOLS)["hits"])
    d = DemodResult(WAVEFORM_ID)
    res = psdu.decode(fe, idx[:MAX_PSDUS])
    s = FrameSummary()
    kinds = Counter()
    bodies = defaultdict(Counter)
    n_ok = 0
    for r in res:
        for m in r.mpdus:
            kind = special.match(m, s2.PROTOCOLS)
            if kind is None:
                continue
            n_ok += 1
            kinds[kind] += 1
            s.add(m, r.kind, t_s=r.t_s)
            if kind == "nan_sdf":
                b = special.nan_body(m)
                for t in b["attribute_ids"]:
                    bodies["nan_attribute_ids"][t] += 1
                for sid in b["service_ids"]:
                    bodies["nan_service_ids"][sid] += 1
    n_tried = sum(r.n_fcs_tried for r in res)
    d.n_ok, d.n_tried = n_ok, n_tried
    d.integrity_bits = integrity_bits(32 * n_ok, n_tried, n_ok) if n_ok else 0.0
    d.ok = d.integrity_bits >= CONFIRM_BITS
    d.fields.update(s.fields())
    d.fields.update({"protocol_frames": dict(kinds), "channel_mhz": round(fc / 1e6, 3),
                     "social_channel": round(fc / 1e6) in s2.SOCIAL_MHZ})
    d.fields.update({"nan_attribute_ids": dict(bodies.get("nan_attribute_ids", {})), "nan_service_ids": dict(bodies.get("nan_service_ids", {}))})
    d.fields.update(special.timing(fe, [r.index for r in res if r.fcs_ok]))
    if d.ok:
        d.variant = "P2P_NAN"
        d.payload = Payload.CLEAR if s.protected == 0 else s.payload()
        d.encryption = ("discovery frames are clear (no Protected bit); P2P group data uses WPA2 / WPA3 (the RSN of the group owner's beacon is reported)" + f" (Protected bit set on {s.protected} of {s.n} MPDUs)")
        d.depth = "D4"
        d.evidence = (f"{n_ok} Wi-Fi Direct / NAN MPDUs with a valid FCS ({', '.join(f'{a} x{b}' for a, b in kinds.items())}) of "
                      f"{n_tried} tried, {d.integrity_bits:.0f} bits")
    else:
        d.depth = "D1" if idx else ""
        d.payload = Payload.NOT_ATTEMPTED
        d.evidence = f"{len(idx)} Wi-Fi Direct / NAN headers matched, {n_ok} FCS passes of {n_tried} tried"
    d.seconds = time.time() - t0
    return d


class WifiDirectNan(Demodulator):
    """Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = "FCS CRC-32 per matched MPDU, net of the PSDUs tried"
    open_fields = ("protocol_frames", "ssids", "n_transmitters", "nan_service_ids", "nan_clusters", "median_interval_ms", "social_channel")
    encryption = "discovery frames are clear (no Protected bit); P2P group data uses WPA2 / WPA3 (the RSN of the group owner's beacon is reported)"
    sources = s2.VERIFIER.sources

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode(iq, fs, fc, usable_handoff(ver, fc, fs))


DEMODULATOR = WifiDirectNan()
