"""Wi-Fi 5 / 802.11ac VHT: stage 3 on the PPDUs the verifier found (no second search).

What it proves: the VHT-SIG-A CRC-8 of every PPDU of the VHT class (8 bits each, net of log2 C(class, passed); three passing
PPDUs confirm). The DATA field is not decoded (VHT-SIG-B and VHT-LTF / multi-stream / LDPC receive are not
implemented), so the encryption indicator is 'not read'. Open fields: bandwidth, SU / MU, MCS, NSTS, Group ID,
number of distinct partial AIDs.

Shared code: nacw.core.wifi.ofdm_demod (checks per format), psdu (DATA field decode), frames (MPDU summary).
Without a verifier result it runs the stage-2 search (the shared front end) itself.
"""
from __future__ import annotations

import time

from ...core.types import DemodResult, Payload
from ...core.wifi import ofdm_demod, ofdm_verify
from ...stage2_verify.waveforms import wifi_vht_80211ac as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
GROUP = s2.GROUP
CONFIRM_BITS = 24.0


def decode(iq, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    t0 = time.time()
    fe = handoff["_fe"] if handoff is not None and "_fe" in handoff else s2.search(iq, fs)
    c = ofdm_demod.confirm(fe, GROUP)
    d = DemodResult(WAVEFORM_ID)
    bits, n_ok, n_tried, parts = 0.0, 0, 0, []
    for name, t in (("signalling CRC", c["sig"]), ("FCS", c["fcs"])):
        if t is None:
            continue
        b, n, k = t
        n_tried += n
        n_ok += k
        if k:
            net = integrity_bits(b * k, n, k)
            bits += net
            parts.append(f"{k}/{n} {name} ({net:.0f} bits)")
    d.n_ok, d.n_tried = n_ok, n_tried
    d.integrity_bits = bits
    d.ok = bits >= CONFIRM_BITS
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
        d.variant = "VHT_ac"
        d.depth = "D4" if s.n else "D3"
        d.evidence = ("VHT_ac confirmed: " + "; ".join(parts) + f", {c['n_class']} PPDUs in class"
                      + (f"; {s.n} MPDUs read, SSIDs {', '.join(s.fields()['ssids'][:4])}" if s.n and s.ssids else ""))
    else:
        d.depth = "D1" if c["n_class"] else ""
        d.evidence = (f"{c['n_class']} PPDUs in class; checks passed: " + ("; ".join(parts) or "none")
                      + f" ({bits:.1f} bits net, {CONFIRM_BITS:.0f} needed)")
    d.seconds = time.time() - t0
    return d


class WifiVht(Demodulator):
    """Wi-Fi 5 / 802.11ac VHT."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = "VHT-SIG-A CRC-8 per PPDU, net of the PPDUs of the class"
    open_fields = ("formats", "snr_db_median", "cfo_hz_median", "ssids", "n_bssids", "frame_kinds", "rsn", "countries")
    encryption = "not read: the DATA field (where the MAC header and its Protected bit are) is not decoded"
    sources = s2.VERIFIER.sources

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode(iq, fs, fc, usable_handoff(ver, fc, fs))


DEMODULATOR = WifiVht()
