"""IEEE 802.11b DSSS / HR-DSSS, signature: Barker-11 at 11 Mchip/s, the PLCP SYNC and SFD, the PLCP header CRC-16.

The emission is a whole 2.4 GHz channel over the whole capture (up to ~1 s: many PPDUs among Bluetooth and OFDM
Wi-Fi bursts). Stage 2 finds every DSSS PPDU in it:

  search(iq, fs)      nacw.core.wifi.dsss_burst: runs of Barker-11 periodicity over the band cut (|matched filter|^2
                      folded modulo the 1 us symbol in 32 us windows), probe rows over each run through
                      nacw.core.dsp.dsss.rx_80211b (despreading with chip-clock tracking, DBPSK, descrambling,
                      SFD search with the SYNC check, PLCP header), then a row around each PPDU found and probe
                      rows over what no PPDU covers yet (a second PPDU in a run). NumPy or CuPy.
  VERIFIER            Wifi80211bVerifier: verified when the PPDUs whose header passes are too many for chance.

What a counted PPDU has passed (each rx_80211b row: the earliest SFD position that passes wins):
  * SFD 0xF3A0 (long) or 0x05CF (short), 16 bits, at most 1 error, after descrambling;
  * the 16 descrambled bits before it all ones (long SYNC) or all zeros (short SYNC), at most 3 errors;
  * the 48-bit PLCP header: CRC-16 (x^16 + x^12 + x^5 + 1, preset ones, complemented) and SIGNAL one of
    0x0A / 0x14 / 0x37 / 0x6E (4 of 256 values).
False alarm (noise or another waveform gives iid descrambled bits; a self-synchronising descrambler maps iid bits
to iid bits): per position and preamble p = 17 / 2^16 x 697 / 2^16 x 2^-16 x 2^-6; N = SFD positions examined = the
symbols held by every row through rx_80211b (all passes; overlapping rows counted each time; SFDs in a row's zero
padding are ignored); P(>= k PPDUs at least 32 us apart) <= (2 N p)^k / k!
(log10_poisson_tail). A second count uses the SFD + SYNC alone (PPDUs whose header failed included):
P(>= k_sfd) <= (2 N 17 / 2^16 x 697 / 2^16)^k_sfd / k_sfd!. log10_pfa = the smaller of the two + log10 2 (two tests).
Measured, not counted: the chip-rate error (median over the PPDUs), the carrier offset, their difference in ppm on
PPDUs of >= 500 us with SERVICE b2 (locked clocks: one oscillator for chips and carrier), the despread SNR.
Measured on the negative sets: see the class attribute `false_alarm`.
The carrier offset is known only modulo 1 MHz: Barker-11 has a nearly flat spectrum, so a carrier k MHz away still
despreads (the symbol phase advances k full turns per symbol and differential detection sees none). A cut on a
2.4 GHz channel therefore also decodes the DSSS PPDUs of the channels 5 and 10 MHz away (seen on air: the same
emitters decoded on every 5 MHz cut of the wide looks); the channel comes from the detector box (box rule) and,
for beacons, from their DS Parameter Set element (`ds_channels` in stage 3).

Events (phase 5F, `ppdu_events`): one per SFD counted, kind "PPDU" when its PLCP header passed (from the start of its
SYNC to the end of its payload per LENGTH) and "SFD" when it did not (SYNC start to the end of its header); in
frequency the cut's channel centre +- 11 MHz (the carrier is known only modulo 1 MHz). bound_events recounts k_hdr and
k_sfd (32 us apart) on any set of them, with the N of the whole search.

Sources: IEEE 802.11-2020 Clause 15 / 16 via the catalog record wifi_80211b_dsss (docs/catalog/05_wifi_bt_154_drones.yaml)
and its reference receiver sinhavikashk/Wifi-SSID-Detection-using-SDR wifi_dsss_rx.m (long SFD, CRC-16, SIGNAL);
checked on air (tests/test_wf_wifi_80211b_dsss.py): the short SFD 0x05CF and the DQPSK table (2026-11-03 OTA
captures at 2462 MHz: short-preamble PPDUs whose DQPSK header passes the CRC-16, and 11 Mbit/s CCK frames of both
preambles whose FCS passes); the long SFD, the scrambler and DBPSK (beacons, probes, ACKs whose FCS passes).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ...core.wifi import dsss_burst, ofdm_verify
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_poisson_tail

WAVEFORM_ID = "wifi_80211b_dsss"
CHANNELS = {2407e6 + 5e6 * k: k for k in range(1, 12)}          # US channels 1..11
SFD_BITS, SFD_MAX_ERR = 16, 1                                    # rx_80211b defaults
SYNC_BITS, SYNC_MAX_ERR = 16, 3
HEADER_CHECK_BITS = 16 + 6                                       # CRC-16 and SIGNAL in 4 of 256
SEPARATION_US = 32.0                                             # counted SFDs are at least this far apart
LOG10_P_SFD = log10_pattern_p(SFD_BITS, SFD_MAX_ERR) + log10_pattern_p(SYNC_BITS, SYNC_MAX_ERR) + LOG10_2  # 2 preambles
LOG10_P_HDR = LOG10_P_SFD - HEADER_CHECK_BITS * LOG10_2


def search(iq, fs: float, bursts=None) -> dsss_burst.DsssReceive:
    """Every DSSS PPDU in the band cut: bursts of Barker periodicity, then rx_80211b on them (see the module
    docstring of nacw.core.wifi.dsss_burst)."""
    return dsss_burst.receive(iq, fs, bursts)


def _distinct(times: list, min_sep: float) -> int:
    """How many of the sorted times are at least min_sep apart (greedy)."""
    n, last = 0, -math.inf
    for t in sorted(times):
        if t - last >= min_sep:
            n += 1
            last = t
    return n


def bound_times(t_hdr: list, t_sfd: list, sep: float, n_positions: int) -> tuple[float | None, int, int]:
    """(log10_pfa or None, k_hdr, k_sfd) from the SFD times (samples) of the PPDUs whose header passed and of every SFD
    counted (headers included), sep samples apart at least, n_positions SFD positions searched."""
    k_hdr = _distinct(t_hdr, sep)
    k_sfd = _distinct(t_sfd, sep)
    if k_sfd == 0:
        return None, 0, 0
    log_n = math.log10(max(n_positions, 1))
    b_sfd = log10_poisson_tail(log_n + LOG10_P_SFD, k_sfd)
    b_hdr = log10_poisson_tail(log_n + LOG10_P_HDR, k_hdr) if k_hdr else 0.0
    return min(b_sfd, b_hdr) + LOG10_2, k_hdr, k_sfd


def bound(rec: dsss_burst.DsssReceive) -> tuple[float | None, int, int]:
    """(log10_pfa or None when nothing was found, PPDUs counted with a passing header, SFDs counted)."""
    return bound_times([p.t_sfd for p in rec.headers], [p.t_sfd for p in rec.ppdus], SEPARATION_US * rec.period,
                       rec.n_positions)


# ------------------------------------------------------------------------------------------ events (phase 5F)
OCCUPIED_HZ = 22e6                     # a DSSS PPDU's energy: the Barker main lobe, +-11 MHz around the channel centre


def header_ok(p: dsss_burst.Ppdu) -> bool:
    """The PPDU's PLCP header passed (CRC-16 and a valid SIGNAL): DsssReceive.headers."""
    return bool(p.crc_ok and p.rate_mbps > 0)


def ppdu_span(p: dsss_burst.Ppdu, n_samples: int) -> tuple[float, float]:
    """(first, last + 1) sample of a PPDU in the cut: from its SYNC start to the end of its payload (LENGTH) when the
    header passed, else to the end of its header; clipped to the cut."""
    pre = 1 if p.preamble == "long" else 2
    a = p.t_sfd - dsss_burst.SYNC_SYMBOLS[pre] * p.period
    b = p.t_end if (header_ok(p) and math.isfinite(p.t_end)) else p.t_sfd + (16 + dsss_burst.HEADER_SYMBOLS[pre]) * p.period
    a, b = min(max(a, 0.0), n_samples), min(max(b, 0.0), n_samples)
    return a, max(a, b)


def ppdu_events(rec: dsss_burst.DsssReceive, ppdus: list, fs: float, fc: float, kind: str | None = None,
                bits: float = 0.0) -> list:
    """One Event per PPDU (ppdu_span, the channel centre fc +- 11 MHz); stats: its SFD time in samples of the cut and
    whether its header passed (what bound_events recounts). Kind "PPDU" / "SFD" (header passed / not) unless given."""
    out = []
    for p in ppdus:
        a, b = ppdu_span(p, rec.n_samples)
        h = header_ok(p)
        out.append(span_event(a / fs, b / fs, fc, OCCUPIED_HZ, kind or ("PPDU" if h else "SFD"), bits=float(bits),
                              log10_p=None if bits else (LOG10_P_HDR if h else LOG10_P_SFD),
                              stats={"t_sfd": float(p.t_sfd), "header": h}))
    return out


class Wifi80211bVerifier(Verifier):
    """802.11b DSSS PPDUs on the 2.4 GHz channels 1-11: Barker-11, SYNC + SFD, PLCP header CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi 802.11b DSSS / HR-DSSS"
    bandwidth_hz = 20e6
    oversample = 1.0                  # a 20 MSps capture as it is; wider ones decimated by a power of two
    centre_rule = ofdm_verify.CENTRE_RULE  # the channels come from centres(): a box narrower than a channel holds none
    min_snr_db = -10.0
    min_duration_s = 200e-6
    cost = 3.0
    signature = ("Barker-11 at 11 Mchip/s (1 us symbols), DBPSK SYNC (128 scrambled ones / 56 scrambled zeros) + SFD "
                 "0xF3A0 / 0x05CF (<= 1 error, 16 SYNC bits <= 3 errors), PLCP header CRC-16 with a valid SIGNAL")
    false_alarm = ("union / Poisson bound: P(>= k PPDUs with SYNC + SFD + header CRC-16 + SIGNAL) <= (2 N 17/2^16 "
                   "697/2^16 2^-22)^k / k!, N = SFD positions examined (symbols of every row through rx_80211b); "
                   "or the same for k_sfd SYNC + SFD hits without the header; the smaller + log10 2. Measured on "
                   "noise rows straight into rx_80211b: 29 SYNC + SFD hits in 4.9e6 positions (2 N p_sfd = 27.1: "
                   "consistent), 0 header CRCs; "
                   "0 verifications on 28 noise seeds and on every other registered waveform's frames at 20 dB")
    sources = ("IEEE 802.11-2020 Clause 15 (DSSS PHY), Clause 16 (HR/DSSS PHY)",
               "catalog wifi_80211b_dsss; sinhavikashk/Wifi-SSID-Detection-using-SDR wifi_dsss_rx.m",
               "on-air check: OTA 2026-11-03 2462 MHz capture (short SFD, DQPSK header, long SFD, scrambler, FCS)")

    evidence_form = "events"            # one event per SFD counted: "PPDU" (header passed) or "SFD" (ppdu_events)
    extent = Extent(STANDARD, 16.2e6, "11 Mchip/s (IEEE 802.11-2020, 15 and 16) inside the +-11 MHz mask: 99 % of the power",
                    BURST, "SYNC to the LENGTH of its PLCP header")

    def centres(self, em, cand=None):
        return ofdm_verify.channel_centres(em.fc, em.bw, tuple(sorted(CHANNELS)))

    def bound_events(self, events, search):
        """`bound` over these PPDUs / SFDs: k_hdr and k_sfd recounted from their SFD times (stats), N = the SFD
        positions of the whole search, the separation of its rate."""
        if not events:
            return None
        return bound_times([e.stats["t_sfd"] for e in events if e.stats["header"]], [e.stats["t_sfd"] for e in events],
                           float(search["sep"]), int(search["n"]))[0]

    def verify(self, em, cand=None):
        return ofdm_verify.verify_emission(self, em, cand)

    def verify_many(self, ems, cands=None):
        """Phase 8F4: the Wi-Fi carrier loop over many emissions (ofdm_verify.verify_many)."""
        return ofdm_verify.verify_many(self, ems, cands)

    def verify_iq(self, iq, fs, fc):
        rec = search(iq, fs)
        _, k_hdr, k_sfd = bound(rec)
        events = ppdu_events(rec, rec.ppdus, fs, fc)
        srch = {"n": int(rec.n_positions), "sep": SEPARATION_US * rec.period}
        pfa = self.bound_events(events, srch)
        hd = rec.headers
        ppm = float(np.median([p.chip_rate_ppm for p in hd])) if hd else None
        cfo = float(np.median([p.cfo_hz for p in hd])) if hd else None
        # SERVICE b2 "locked clocks": chip clock and carrier from one oscillator, so on PPDUs long enough for a
        # precise chip-rate slope the two errors agree (in ppm; the receiver's own errors largely cancel too)
        lock = [p.chip_rate_ppm - p.cfo_hz / fc * 1e6 for p in hd if p.length_us >= 500 and (p.service >> 2) & 1]
        pre = {"long": sum(p.preamble == "long" for p in hd), "short": sum(p.preamble == "short" for p in hd)}
        rates = {}
        for p in hd:
            rates[f"{p.rate_mbps:g}"] = rates.get(f"{p.rate_mbps:g}", 0) + 1
        meas = {"ppdus": k_hdr, "sfd_hits": len(rec.ppdus), "headers_ok": len(hd), "positions": rec.n_positions,
                "rows": rec.n_rows, "bursts": len(rec.bursts), "chip_rate_hz": dsss_burst.CHIP_RATE,
                "chip_rate_ppm": None if ppm is None else round(ppm, 1),
                "chip_minus_carrier_ppm": round(float(np.median(lock)), 1) if lock else None,
                "carrier_offset_hz": None if cfo is None else round(cfo), "preambles": pre, "rates_mbps": rates,
                "snr_db": None if not hd else round(float(np.median([p.snr_db for p in hd])), 1)}
        if k_sfd:
            ev = (f"{k_hdr} PPDUs with SYNC + SFD + PLCP header CRC-16 ({pre['long']} long, {pre['short']} short "
                  f"preamble; rates {rates}), {len(rec.ppdus)} SFDs in {rec.n_positions} positions, chip rate "
                  f"{ppm if ppm is None else round(ppm, 1)} ppm, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no SFD in {len(rec.bursts)} Barker bursts ({rec.n_positions} positions)"
        hand = {"channel": CHANNELS.get(round(fc / 1e6) * 1e6),
                "ppdus": [{"t_s": round(p.t_sfd / fs, 7), "preamble": p.preamble, "rate_mbps": p.rate_mbps,
                           "length_us": p.length_us, "service": p.service, "cfo_hz": round(p.cfo_hz)} for p in hd[:64]],
                "_receive": rec}
        return self.result(pfa, score=float(k_hdr), evidence=ev, measurements=meas, handoff=hand, events=events,
                           search=srch)


VERIFIER = Wifi80211bVerifier()
