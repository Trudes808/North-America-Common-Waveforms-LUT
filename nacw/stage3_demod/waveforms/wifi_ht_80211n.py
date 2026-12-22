"""Wi-Fi 4 / 802.11n HT (mixed format): stage 3 on the PPDUs the verifier found (no second search).

What it proves: the HT-SIG CRC-8 of every PPDU of the HT class (8 bits each; three passing PPDUs are needed to confirm),
plus the FCS CRC-32 of the single-stream BCC PSDUs (MCS 0-7, 20 MHz, no STBC / LDPC; channel from the HT-LTF,
pilots p_n+3, HT interleaver; A-MPDU subframes walked by their delimiters and each MPDU checked by its FCS), each
net of log2 C(tried, passed). Open fields: MCS, aggregation, GI, bandwidth; from the MPDUs read the MAC fields.

Events (phase 5F): one per check that passed, the HT-SIG CRC-8 of a PPDU (8 bits) and the FCS CRC-32 of a decoded MPDU
(32 bits), on its PPDU's span and 20 MHz channel; check_events (nacw.core.wifi.ofdm_demod) nets each check of the
tries of the whole search; ok at CONFIRM_BITS.

Shared code: nacw.core.wifi.ofdm_demod (checks per format), psdu (DATA field decode), frames (MPDU summary).
Without a verifier result it runs the stage-2 search (the shared front end) itself.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Payload
from ...core.wifi import ofdm_demod, ofdm_verify
from ...stage2_verify.waveforms import wifi_ht_80211n as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
GROUP = s2.GROUP
CONFIRM_BITS = 24.0


def check_events(events, search):
    """(integrity bits, ok, weak) of passed checks: ofdm_demod.check_events, ok at CONFIRM_BITS."""
    return ofdm_demod.check_events(events, search, CONFIRM_BITS)


def decode(iq, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    t0 = time.time()
    fe = handoff["_fe"] if handoff is not None and "_fe" in handoff else s2.search(iq, fs)
    c = ofdm_demod.confirm(fe, GROUP, fc=fc, spans=handoff.get("box_spans") if handoff is not None else None)
    return _finish(fe, c, fc, t0)


def _finish(fe, c: dict, fc: float, t0: float) -> DemodResult:
    """The result of one row from its front end and its checks (ofdm_demod.confirm / confirm_many): host work only."""
    d = DemodResult(WAVEFORM_ID)
    triples = [t for t in (c["sig"], c["fcs"]) if t is not None]
    d.n_ok, d.n_tried = sum(t[2] for t in triples), sum(t[1] for t in triples)
    d.events, d.search = c["events"], c["search"]
    bits, d.ok, d.weak = check_events(d.events, d.search)
    d.integrity_bits = bits
    names = dict(ofdm_demod.CHECKS)
    parts = [f"{k}/{n} {names[g]} ({net:.0f} bits)" for g, k, n, net in ofdm_demod.integrity_parts(d.events, d.search)]
    d.fields.update(ofdm_demod.sig_fields(fe, GROUP, []))
    s = c["summary"]
    if c["results"]:
        d.fields["psdu_fcs_per_rate"] = ofdm_demod.rate_table(c["results"])
    if s.n:
        d.fields.update(s.fields())
        d.payload = s.payload()
        d.encryption = s.encryption_text()
    else:
        d.payload = Payload.UNKNOWN if d.ok else Payload.NOT_ATTEMPTED
        d.encryption = "not read" if c["fcs"] is None else "not read: no MPDU passed its FCS"
    d.fields["channel_mhz"] = round(fc / 1e6, 3)
    if d.ok:
        d.variant = "HT_n"
        d.depth = "D4" if s.n else "D3"
        d.evidence = ("HT_n confirmed: " + "; ".join(parts) + f", {c['n_class']} PPDUs in class"
                      + (f"; {s.n} MPDUs read, SSIDs {', '.join(s.fields()['ssids'][:4])}" if s.n and s.ssids else ""))
    else:
        d.depth = "D1" if c["n_class"] else ""
        d.evidence = (f"{c['n_class']} PPDUs in class; checks passed: " + ("; ".join(parts) or "none")
                      + f" ({bits:.1f} bits net, {CONFIRM_BITS:.0f} needed)")
    d.seconds = time.time() - t0
    return d


class WifiHt(ofdm_demod.DecodeRows, Demodulator):
    """Wi-Fi 4 / 802.11n HT (mixed format)."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = "HT-SIG CRC-8 per PPDU (net of the PPDUs of the class) + FCS CRC-32 per single-stream BCC MPDU decoded (net of the MPDUs tried)"
    open_fields = ("formats", "snr_db_median", "cfo_hz_median", "ssids", "n_bssids", "frame_kinds", "rsn", "countries")
    encryption = "Protected Frame bit of the MPDUs decoded (single-stream BCC PPDUs only); 'not read' when none was decodable"
    sources = s2.VERIFIER.sources
    evidence_form = "events"            # one event per signalling-field CRC / MPDU FCS that passed

    all_channels = True                 # every channel a merged verification found is decoded (phase 6G)

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else ofdm_verify.channel_centres(em.fc, em.bw)

    def check_events(self, events, search):
        return check_events(events, search)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode(iq, fs, fc, usable_handoff(ver, fc, fs))

    # phase 8F4: native rows (ofdm_demod.DecodeRows: the PSDUs of every row of a call decoded together)
    def decode_fronts(self, pairs, fcs, t0):
        cs = ofdm_demod.confirm_many([(fe, GROUP, None, ofdm_demod.MAX_PSDUS, fc, h.get("box_spans") if h is not None else None)
                                      for (fe, h), fc in zip(pairs, fcs)])
        return [_finish(fe, c, fc, t0) for (fe, _), c, fc in zip(pairs, cs, fcs)]


DEMODULATOR = WifiHt()
