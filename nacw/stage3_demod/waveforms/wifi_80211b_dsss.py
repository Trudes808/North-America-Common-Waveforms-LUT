"""IEEE 802.11b DSSS / HR-DSSS: PSDUs at 1 / 2 Mbit/s (Barker, DBPSK / DQPSK) and 5.5 / 11 Mbit/s (CCK) to the
MAC FCS, and the MAC frames read from them.

It takes the PPDUs the verifier found (stage2_verify/waveforms/wifi_80211b_dsss.py: `handoff["_receive"]`, the
nacw.core.wifi.dsss_burst result with each PPDU's PLCP header, timing, carrier offset and, at 1 / 2 Mbit/s, its
descrambled payload bits) and, without searching again: demodulates the CCK payloads from the band cut at the
header's timing (nacw.core.wifi.dsss_cck: chip equaliser trained on the SFD + header, CCK codeword correlation,
DQPSK phi1, descrambling), packs every payload into octets and checks its FCS (CRC-32). Without a verifier result it
runs the stage-2 search itself.

Integrity: FCS CRC-32 per MPDU, net of the candidates checked: integrity_bits = 32 n_ok - log2 C(n_tried, n_ok),
n_tried = PPDUs with a passing PLCP header and a complete payload, one alignment each (the PSDU length follows from
LENGTH, SIGNAL and SERVICE b7). The header's CRC-16 is the verifier's and is not counted again. A payload counts only
when it lies inside its burst (all LENGTH us inside the row / capture; its received power at least
MIN_POWER_RATIO of the preamble's) and is not a constant octet string.

Fields (nacw.core.wifi.frames.FrameSummary, as every Wi-Fi id reports them): frame kinds, SSIDs, BSSIDs (count and
values), DS channel, country, RSN suites, capability elements, PHY rates; plus the PLCP mix (preambles, rates).
Data-frame bodies are neither kept nor returned ("identify, do not intercept"). Encryption: the Protected Frame bit
of the MPDUs and the RSN / Privacy fields of beacons and probe responses, never entropy.

Events (phase 5F): one per MPDU whose FCS passed (32 bits), on its PPDU's span (SYNC start to payload end) and the
cut's channel centre +- 11 MHz (stage2 ppdu_events); the base check_events nets them of the payloads tried in the
whole search (search["tried"]), ok with one.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ...core.types import DemodResult
from ...core.wifi import dsss_cck, mac, ofdm_verify
from ...core.wifi.frames import FrameSummary
from ...stage2_verify.waveforms import wifi_80211b_dsss as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MIN_OCTETS = 14                       # the shortest MPDU with an FCS (ACK / CTS)
MIN_POWER_RATIO = 0.5                 # payload power / preamble power: below, the payload is not inside the burst


def octets_lsb(bits: np.ndarray) -> bytes:
    """Bits in transmission order (LSB of each octet first) -> bytes (whole octets)."""
    n = len(bits) // 8
    if n == 0:
        return b""
    return np.packbits(np.asarray(bits[: 8 * n], dtype=np.uint8).reshape(-1, 8)[:, ::-1], axis=1).ravel().tobytes()


def decode(y, fs: float, channel: int | None, handoff: dict | None = None, fc: float | None = None) -> DemodResult:
    """Every 802.11b MPDU in one band cut, from the verifier's PPDUs (handoff) or a fresh stage-2 search. Events at the
    cut's centre fc (default: the channel's nominal centre)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_receive" in handoff:
        rec = handoff["_receive"]
    else:
        rec = s2.search(y, fs)
    hd = rec.headers
    cck = dsss_cck.demod_ppdus(y, fs, hd) if any(p.rate_mbps > 2 for p in hd) else [None] * len(hd)
    fsum = FrameSummary()
    mix, ok_mix, ok_rates = Counter(), Counter(), set()
    n_tried = n_ok = 0
    ok_ppdus = []
    for p, c in zip(hd, cck):
        tag = f"{p.preamble} {p.rate_mbps:g} Mbit/s"
        mix[tag] += 1
        if p.rate_mbps <= 2.0:
            bits, power = p.payload_bits, p.payload_power
        else:
            bits, power = (c.bits, c.power_ratio) if c is not None else (None, 0.0)
        if bits is None or not p.payload_complete or len(bits) < 8 * MIN_OCTETS:
            continue
        n_tried += 1
        if power < MIN_POWER_RATIO:
            continue
        by = octets_lsb(bits)
        if len(set(by)) <= 1 or not mac.fcs_ok(by):                   # a constant octet string never counts
            continue
        n_ok += 1
        ok_ppdus.append(p)
        ok_mix[tag] += 1
        ok_rates.add(p.rate_mbps)
        fsum.add(by, phy=f"dsss {p.preamble}", rate_mbps=p.rate_mbps, t_s=p.t_sfd / fs)
    d.n_tried, d.n_ok = n_tried, n_ok
    f0 = fc if fc is not None else (2407e6 + 5e6 * channel if channel else 0.0)
    d.events = s2.ppdu_events(rec, ok_ppdus, fs, f0, kind="MPDU", bits=32.0)
    d.search = {"tried": int(n_tried)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    f = fsum.fields()
    f.update({"channel": channel, "ppdus": len(hd), "sfd_hits": len(rec.ppdus), "plcp": dict(mix),
              "fcs_ok_by_plcp": dict(ok_mix), "carrier_offset_hz": (round(float(np.median([p.cfo_hz for p in hd])))
                                                                     if hd else None)})
    d.fields.update(f)
    if d.ok:
        d.payload = fsum.payload()
        d.encryption = fsum.encryption_text()
        d.variant = "HR-DSSS" if any(r > 2.0 for r in ok_rates) else "DSSS"
        d.depth = "D4"
        ss = f.get("ssids", [])
        d.evidence = (f"{n_ok} of {n_tried} MPDUs with a valid FCS ({', '.join(f'{k} x{v}' for k, v in ok_mix.most_common())}); "
                      f"kinds {f.get('frame_kinds')}, {f['n_bssids']} BSSIDs" + (f", SSIDs {', '.join(ss[:4])}" if ss else ""))
    else:
        d.depth = "D1" if hd else ""
        d.evidence = f"{len(hd)} PLCP headers, {n_tried} complete payloads, no FCS passes"
    d.seconds = time.time() - t0
    return d


class Wifi80211bDsss(Demodulator):
    """802.11b DSSS / HR-DSSS MPDUs on the 2.4 GHz channels 1-11."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi 802.11b DSSS / HR-DSSS"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -10.0
    cost = 3.0
    integrity = ("MAC FCS CRC-32 per MPDU (1 / 2 Mbit/s Barker DBPSK / DQPSK, 5.5 / 11 Mbit/s CCK), net of the "
                 "PPDUs checked: 32 n_ok - log2 C(n_tried, n_ok)")
    open_fields = ("frame_kinds", "ssids", "n_bssids", "bssids", "n_transmitters", "ds_channels", "countries",
                   "rsn", "capability_elements", "phy_rates", "plcp", "channel", "carrier_offset_hz")
    encryption = "Protected Frame bit of each MPDU; Privacy capability and RSN cipher / AKM suites of beacons and probe responses"
    sources = s2.VERIFIER.sources + ("IEEE 802.11-2020 9.2.4 (MAC header, FCS), 9.4.2 (elements)",)
    evidence_form = "events"            # one event per MPDU whose FCS passed (32 bits); base check_events, ok with one

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return ofdm_verify.channel_centres(em.fc, em.bw, tuple(sorted(s2.CHANNELS)))

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode(iq, fs, s2.CHANNELS.get(round(fc / 1e6) * 1e6), usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = Wifi80211bDsss()
