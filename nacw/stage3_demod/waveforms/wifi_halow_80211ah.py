"""Wi-Fi HaLow (IEEE 802.11ah): stage 3 on the PPDUs the verifier found (no second search).

What it proves: the frame check sequence (CRC-32) of an MPDU of a PPDU whose SIG field held: one event a PPDU, 32 bits net of the MPDUs and lengths tried in it, and the SIG's own chance (at least 2^-10) net of
the SIG fields decoded (stage3 base, joint_from: the penalty is the places searched, not the frames read, so a frame on a busy channel is worth what it is worth on a quiet one); a PPDU whose frames came before is no further check, one of frames of a repeated octet none (2026-12-28). Decoded: one stream, BCC, no STBC, one user, every MCS the width has (0 to 9; 10 at
1 MHz), long and short guard, fixed and travelling pilots, single MPDUs and A-MPDUs, 1 and 2 MHz from the verifier's cut and 4 MHz from a cut of the 4 MHz channel. Not decoded: LDPC, 8 and 16 MHz,
more streams, multi-user. Where LENGTH is a multiple of 4 the three shorter ends are tried too and counted: radios on the market round it up.

It returns formats, widths, MCS, lengths and counts, the types of the frames and their Protected bit. No address, network name, identifier or payload is read or kept.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.wifi import ppdu, s1g
from ...core.events import constant, copies, distinct
from ...core.types import DemodResult, OutOfSpan, Payload
from ...stage2_verify.waveforms import wifi_halow_80211ah as s2
from ..base import CONFIRM_BITS, Demodulator, joint_from, joint_term, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MAX_PSDUS = 400                        # of one channel, the first in time


def _four(found, ps: list, fc: float, h: dict) -> list:
    """The 4 MHz PPDUs, from their own channel."""
    c, em = s2.wide_centre(fc, 4), h.get("_em")
    if not ps or c is None or em is None:
        return []
    try:
        iq, fs, ts = em.extract_cached(c, 4e6, 1.25)
    except OutOfSpan:
        return []
    x = ppdu.to_20msps(iq[None].astype("complex64"), fs * ppdu.FS / 4e6)[0]
    return s1g.decode(x, ps, 4, start_s=h.get("_t_start", 0.0) - float(ts or 0.0))


def decode(h: dict, fc: float, channels=()) -> DemodResult:
    t0 = time.time()
    f, d = h["_found"], DemodResult(WAVEFORM_ID)
    ps = [p for p in f.ppdus if s1g.decodable(p, (1, 2, 4))][:MAX_PSDUS]
    c4 = s2.wide_centre(fc, 4)
    lower = c4 is None or fc < c4 or not any(abs(c - (fc - s2.STEP_HZ)) < 1 for c in channels)      # both halves of a 4 MHz PPDU were found: the lower one decodes it
    res = s1g.decode(f.x, [p for p in ps if p.mhz <= 2], 2) + _four(f, [p for p in ps if p.mhz == 4 and lower], fc, h)
    tried, good = sum(r.n_tried for r in res), [r for r in res if any(not constant(b) for b in r.mpdus)]
    d.events = [s2.ppdu_event(r.ppdu, fc, kind="MPDU", bits=32.0, group=hash(tuple(r.mpdus)), stats={"check_tries": r.n_tried}) for r in good]
    for e in d.events:
        e.log10_p = e.stats["other"]                                   # the weaker of the verifier's two
    d.search = {"tried": max(tried - copies(d.events), 1), "windows": max(f.n_sigs, 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.n_tried, d.n_ok = tried, sum(len(r.mpdus) for r in good)
    m = s2.measurements(f)
    kinds = [s1g.frame_kind(b) for r in good for b in r.mpdus]
    d.fields.update({k: v for k, v in m.items() if k not in ("plateaus", "sig_decodes")})
    d.fields.update(channel_mhz=round(fc / 1e6, 3), psdus_decoded=len(res), psdus_ok=len(good), mpdus_ok=d.n_ok, frame_kinds=dict(Counter(k for k, _ in kinds)),
                    psdu_ok_per_mcs={k: f"{sum(bool(r.mpdus) for r in res if r.ppdu.sig['mcs'] == k)}/{sum(r.ppdu.sig['mcs'] == k for r in res)}" for k in sorted({r.ppdu.sig["mcs"] for r in res})},
                    mpdu_octets=dict(sorted(Counter(len(b) for r in good for b in r.mpdus).items())))
    data = [prot for k, prot in kinds if k == "data"]
    d.fields.update(data_frames=len(data), protected_data_frames=sum(map(bool, data)))
    d.variant = "HaLow" if f.ppdus else ""
    if d.ok:
        d.depth = "D3"
        if any(data):
            d.payload, d.encryption = Payload.ENCRYPTED, f"Protected Frame bit in {sum(map(bool, data))} of {len(data)} data frames"
        elif data:
            d.payload, d.encryption = Payload.CLEAR, f"Protected Frame bit 0 in all {len(data)} data frames"
        else:
            d.payload, d.encryption = Payload.UNKNOWN, "no data frame read"
        d.evidence = f"{d.n_ok} MPDUs pass their FCS (CRC-32) of {tried} tried, in {len(good)} of {len(res)} PSDUs ({d.integrity_bits:.0f} bits net): " + ", ".join(f"{k} x{v}" for k, v in d.fields["frame_kinds"].items())
    else:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read: no MPDU passed its FCS", "D1" if f.ppdus else ""
        d.evidence = f"{len(f.ppdus)} S1G PPDUs, {len(res)} of a kind decoded here, no MPDU passes its FCS ({tried} tried)"
    d.seconds = time.time() - t0
    return d


class Halow(Demodulator):
    """S1G PPDUs to the frame check sequence."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = "FCS CRC-32 per MPDU (one stream, BCC, 1, 2 and 4 MHz), one a PPDU, net of the MPDUs tried in it and, with the SIG's chance, of the SIG fields decoded"
    open_fields = ("formats", "bw_mhz", "mcs", "ndp", "aggregated", "snr_db_median", "cfo_hz_median", "psdus_ok", "mpdus_ok", "frame_kinds", "mpdu_octets", "protected_data_frames")
    encryption = "Protected Frame bit of the data frames read"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    all_channels = True
    joint_form = True

    def centres(self, em, ver=None):
        return self.verified_channels(ver) or s2.VERIFIER.centres(em)

    def check_events(self, events, search):
        events = distinct(sorted(events, key=joint_term))
        bits = joint_from(events, search.get("windows", len(events)), search.get("tried", len(events)))
        return bits, bits >= CONFIRM_BITS, False

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        if h is None or "_found" not in h:
            h = {"_found": s2.search(iq, fs)[0]}
        return decode(h, fc, ver.handoff.get("channels") or () if ver is not None else ())

    def demod(self, em, ver=None):
        return super().demod(em, ver if ver is not None else s2.VERIFIER.verify(em))      # a 4 MHz PPDU needs the emission: the verifier hands it over


DEMODULATOR = Halow()
