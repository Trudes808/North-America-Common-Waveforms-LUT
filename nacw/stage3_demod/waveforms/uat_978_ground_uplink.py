"""UAT ground uplink, stage 3: six interleaved Reed-Solomon blocks RS(92,72) behind the sync, then the station's header and the kinds of its information frames.

Integrity (the joint form): the check bits of the six blocks net of corrections (960 without errors), tried at the sync's bit phase and its two neighbours, with the sync's term. All six
must decode, and a frame of one repeated octet is refused (the all-zero word is a codeword).
Reported: how many frames, and of the station its slot, its TIS-B site id and whether it keeps UTC time; the number of information frames by type (FIS-B, TIS-B / ADS-R service status).
Not its position, nor what the information frames say.
Encryption: none (weather and traffic broadcast).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import uat
from ...core.fec import uat_fec
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import uat_978_ground_uplink as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MAX_HITS = 64
FRAME_TYPES = {0: "FIS-B", 15: "service status"}


def header(data: bytes) -> dict:
    """What the 8-octet header says besides the station's position (dump978 uat_decode_uplink_mdb)."""
    return {"slot_id": data[6] & 0x1F, "tisb_site_id": data[7] >> 4, "utc_coupled": bool(data[6] & 0x80)}


def info_frames(data: bytes) -> Counter:
    """Information frames by type: 9 bits of length, 3 reserved, 4 of type, one after the other from octet 8 on; none when the header says there is no data."""
    out: Counter = Counter()
    if not data[6] & 0x20:
        return out
    i = 8
    while i + 2 <= len(data):
        n = data[i] << 1 | data[i + 1] >> 7
        if not n or i + 2 + n > len(data):
            break
        out[FRAME_TYPES.get(data[i + 1] & 15, "other")] += 1
        i += 2 + n
    return out


class UatUplink(Demodulator):
    """Reed-Solomon blocks and header of UAT ground uplinks."""

    waveform_id = WAVEFORM_ID
    name = "UAT ground uplink"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    integrity = "six RS(92,72) blocks over GF(256) net of corrections, three bit phases tried, joint with the 36-bit sync"
    open_fields = ("frames_ok", "stations", "information_frames")
    encryption = "none: broadcast weather and traffic information"
    sources = ("mutability/dump978 fec.c, uat_decode.c",)
    evidence_form = "events"
    joint_form = True

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = usable_handoff(ver, fc, fs)
        v = ver if h is not None and "_hits" in h else s2.VERIFIER.verify_iq(iq, fs, fc)
        fe, hits = v.handoff["_front_end"], v.handoff["_hits"][:MAX_HITS]
        d = DemodResult(WAVEFORM_ID, attempted=True)
        good, bits, tried, stations, kinds = [], [], 0, {}, Counter()
        for q, vals in zip(hits, self._soft(fe, hits)):
            for x in vals:
                tried += 1
                r = uat_fec.decode_uplink(uat_fec.bits_to_bytes((x > 0).astype(np.uint8)))
                if r.kind and len(set(r.data)) > 1:
                    good.append(q)
                    bits.append(float(r.check_bits))
                    s = header(r.data)
                    stations[(s["tisb_site_id"], s["slot_id"])] = s
                    kinds.update(info_frames(r.data))
                    break
        d.events = uat.hit_events(fe, good, fc, kind="frame", bits=bits, n_bits=[uat.FRAME_BITS["uplink"]] * len(good))
        for e in d.events:
            e.log10_p = s2.HIT_LOG10_P
            e.stats["check_tries"] = 3
        d.search = {"tried": max(tried, 1), "windows": v.handoff.get("windows", 1)}
        d.n_tried, d.n_ok = tried, len(good)
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"frames_ok": len(good), "stations": list(stations.values()), "information_frames": dict(kinds)}
        if d.ok:
            d.payload, d.encryption, d.depth, d.variant = Payload.CLEAR, self.encryption, "D3", "ground_uplink"
        d.evidence = f"{len(good)} of {len(hits)} uplink frames decode (six Reed-Solomon blocks each), {len(stations)} stations' slots"
        d.seconds = time.time() - t0
        return d

    @staticmethod
    def _soft(fe, hits) -> list:
        """(3, 4416) soft bits behind every sync, at its bit phase and one sample to either side; hits whose frame runs past its burst or the record give none."""
        if not hits:
            return []
        xp = xp_of(fe.f)
        n = uat_fec.UPLINK_BITS
        a = np.array([[h["sample"] + uat.SYNC_LEN * uat.UAT_SPS + o for o in (0, -1, 1)] for h in hits], dtype=np.int64)
        end = np.array([next((int(e) for s, e in zip(fe.start, fe.end) if s <= h["sample"] < e), 0) for h in hits])
        ok = a.max(axis=1) + n * uat.UAT_SPS <= np.minimum(end + uat.UAT_SPS, fe.n - 1)
        c = xp.concatenate([xp.zeros(1, dtype=xp.float64), xp.cumsum(fe.f.astype(xp.float64))])
        pos = xp.asarray(np.minimum(a, max(fe.n - n * uat.UAT_SPS - 1, 0)))[:, :, None] + uat.UAT_SPS * xp.arange(n)[None, None, :]
        v = to_host(c[pos + uat.UAT_SPS] - c[pos]) / uat.UAT_SPS - np.array([h["dc_hz"] for h in hits])[:, None, None]
        return [x if k else [] for x, k in zip(v, ok)]


DEMODULATOR = UatUplink()
