"""Wi-Fi Direct (P2P) and Wi-Fi Aware (NAN) discovery frames: stage 3 on the PPDUs the verifier matched (no second search).

What it proves: the FCS CRC-32 of the matched PPDUs' PSDUs (non-HT DATA decode, nacw.core.wifi.psdu), 32 bits per
MPDU that passes AND still carries the protocol's fixed structure, net of log2 C(PSDUs tried, passed). Then
the SSIDs of P2P groups, the P2P / NAN frame kinds and the NAN attribute IDs and hashed service IDs are read; timing between frames is reported. Without a verifier result it runs the stage-2 search and the header match itself.

Events (phase 5F): one per MPDU whose FCS passed and that still matches (32 bits), on its PPDU's span and 20 MHz
channel; check_events (nacw.core.wifi.special) nets them of the PSDUs tried in the whole search, ok at CONFIRM_BITS.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict

from ...core.types import DemodResult, Payload
from ...core.wifi import ofdm_demod, ofdm_verify, psdu, special
from ...core.wifi.frames import FrameSummary
from ...stage2_verify.waveforms import wifi_direct_nan as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CONFIRM_BITS = 24.0
MAX_PSDUS = 64


def check_events(events, search):
    """(integrity bits, ok, weak) of matching MPDUs with a valid FCS: special.check_events, ok at CONFIRM_BITS."""
    return special.check_events(events, search, CONFIRM_BITS)


def decode(iq, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    t0 = time.time()
    if handoff is not None and "_fe" in handoff:
        fe, idx = handoff["_fe"], list(handoff.get("ppdus", []))
    else:
        fe = s2.search(iq, fs)
        idx = sorted(special.evidence(fe, s2.PROTOCOLS)["hits"])
    spans = handoff.get("box_spans") if handoff is not None else None      # file mode: every PSDU inside a detector box
    res = psdu.decode(fe, _selection(fe, idx, spans))
    return _finish(fe, idx, res, fc, t0)


def _selection(fe, idx: list, spans) -> list:
    """The matched PPDUs decoded: every one inside the detector's boxes, MAX_PSDUS of the others in order."""
    return ofdm_demod.pick_in_spans(fe, idx, MAX_PSDUS, spans, order=lambda fe_, ix, n: ix[:n])


def _matched(fe, handoff):
    """The matched PPDUs: the verifier's (handoff), else the header match on the front end."""
    if handoff is not None and "_fe" in handoff:
        return list(handoff.get("ppdus", []))
    return sorted(special.evidence(fe, s2.PROTOCOLS)["hits"])


def _finish(fe, idx: list, res: list, fc: float, t0: float) -> DemodResult:
    """The result of one row from its matched PPDUs and their decoded PSDUs: host work only."""
    d = DemodResult(WAVEFORM_ID)
    s = FrameSummary()
    kinds = Counter()
    bodies = defaultdict(Counter)
    n_ok = 0
    ok_ppdus = []
    for r in res:
        for m in r.mpdus:
            kind = special.match(m, s2.PROTOCOLS)
            if kind is None:
                continue
            n_ok += 1
            ok_ppdus.append(r.index)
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
    d.events = ofdm_verify.ppdu_events(fe, ok_ppdus, fc, kind="MPDU", bits=32.0)
    d.search = {"tried": int(n_tried)}
    d.integrity_bits, d.ok, d.weak = check_events(d.events, d.search)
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


class WifiDirectNan(ofdm_demod.DecodeRows, Demodulator):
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
    evidence_form = "events"            # one event per matching MPDU whose FCS passed (32 bits)

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def check_events(self, events, search):
        return check_events(events, search)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode(iq, fs, fc, usable_handoff(ver, fc, fs))

    # phase 8F4: native rows (ofdm_demod.DecodeRows: the PSDUs of every row of a call decoded together)
    def decode_fronts(self, pairs, fcs, t0):
        idxs = [_matched(fe, h) for fe, h in pairs]
        sels = [_selection(fe, ix, h.get("box_spans") if h is not None else None) for (fe, h), ix in zip(pairs, idxs)]
        res = psdu.decode_many([(fe, sel) for (fe, _), sel in zip(pairs, sels)])
        return [_finish(fe, ix, r, fc, t0) for (fe, _), ix, r, fc in zip(pairs, idxs, res, fcs)]


DEMODULATOR = WifiDirectNan()
