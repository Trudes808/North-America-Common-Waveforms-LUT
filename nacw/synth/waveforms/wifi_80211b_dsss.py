"""Reference transmitter of IEEE 802.11b DSSS / HR-DSSS: PPDUs at 1, 2, 5.5 and 11 Mbit/s, long and short PLCP
preamble, with real MAC frames (beacon, probe response, protected data, ACK).

Written from IEEE 802.11-2020 Clauses 15 (DSSS) and 16 (HR/DSSS) and kept independent of the receiver's code
(nacw.core.dsp.dsss, nacw.core.wifi.dsss_*): its own Barker-11, SFD bits, CRC-16, scrambler, DBPSK / DQPSK
tables, CCK codewords, CRC-32 (zlib) and MAC frame builder. Shared with the receiver only through the standard.

  * PLCP (15.2.3 / 16.2.2 / 16.2.3): long preamble = SYNC 128 scrambled ones + SFD 0xF3A0, header SIGNAL 8,
    SERVICE 8, LENGTH 16 (us), CRC-16 at 1 Mbit/s DBPSK; short preamble = SYNC 56 scrambled zeros + SFD 0x05CF at
    1 Mbit/s DBPSK, header at 2 Mbit/s DQPSK. Every field LSB first except the CRC (x^15 first). CRC-16 CCITT
    x^16 + x^12 + x^5 + 1, preset ones, ones complement. SERVICE: b2 locked clocks (set, as seen on air), b3
    modulation select 0 (CCK), b7 length extension (11 Mbit/s).
  * LENGTH = ceil(8 octets / rate in Mbit/s); at 11 Mbit/s the extension bit is set when LENGTH - 8 octets / 11
    >= 8 / 11 (16.2.3.5).
  * Scrambler z^-7 + z^-4 + 1 over the whole PPDU, self-synchronising; initial state 1101100 (long) / 0011011
    (short) as recalled from 15.2.4 (catalog: unverified; a self-synchronising descrambler does not depend on it).
  * DBPSK 0 -> 0, 1 -> pi; DQPSK (d0 d1) 00 -> 0, 01 -> pi/2, 11 -> pi, 10 -> 3 pi/2 (counter-clockwise).
  * CCK (16.3.6.6): c = (e^{j(p1+p2+p3+p4)}, e^{j(p1+p3+p4)}, e^{j(p1+p2+p4)}, -e^{j(p1+p4)}, e^{j(p1+p2+p3)},
    e^{j(p1+p3)}, -e^{j(p1+p2)}, e^{j p1}); p1 by the DQPSK table relative to the previous symbol (the first: the
    header's last), plus pi on odd symbols (numbered from 0); 11 Mbit/s: (d2 d3), (d4 d5), (d6 d7) -> p2, p3, p4
    by 00 -> 0, 01 -> pi/2, 10 -> pi, 11 -> 3 pi/2; 5.5 Mbit/s: p2 = d2 pi + pi/2, p3 = 0, p4 = d3 pi.
  * Chips: 11 Mchip/s rectangular chips with Gaussian-smoothed edges evaluated at 80 MSps at the exact chip
    instants of the transmitter's clock (a ppm error), low-pass filtered (9.5 MHz, the 22 MHz spectral mask's main
    lobe) and decimated by 4 to 20 MSps, the rate of the real captures.

SYNTH (Wifi80211bSynth) is the test transmitter of the stage tests.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
from scipy import signal as sps
from scipy.special import erf

from ._base import Synth

FS_TX = 80e6
FS = 20e6
CHIP_RATE = 11e6
BARKER = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1], dtype=np.float64)
SFD_LONG, SFD_SHORT = 0xF3A0, 0x05CF
SIGNAL = {1.0: 0x0A, 2.0: 0x14, 5.5: 0x37, 11.0: 0x6E}
DQPSK = {(0, 0): 0.0, (0, 1): math.pi / 2, (1, 1): math.pi, (1, 0): 3 * math.pi / 2}
QPSK = {(0, 0): 0.0, (0, 1): math.pi / 2, (1, 0): math.pi, (1, 1): 3 * math.pi / 2}
SEED = {"long": 0b1101100, "short": 0b0011011}


# ------------------------------------------------------------------------------------------ bits
def lsb_bits(value: int, n: int) -> list:
    return [(int(value) >> i) & 1 for i in range(n)]


def octet_bits(data: bytes) -> np.ndarray:
    return np.array([(b >> i) & 1 for b in data for i in range(8)], dtype=np.uint8)


def crc16_plcp(bits) -> list:
    """CRC-16 CCITT over the header bits in transmission order, preset ones, ones complement, x^15 first."""
    reg = 0xFFFF
    for b in bits:
        fb = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 0xFFFF
        if fb:
            reg ^= 0x1021
    reg ^= 0xFFFF
    return [(reg >> (15 - i)) & 1 for i in range(16)]


def scramble(bits, seed: int) -> np.ndarray:
    """s[n] = d[n] ^ s[n-4] ^ s[n-7]; `seed` = the register (z^-1 .. z^-7 as bits 6 .. 0 of the 7-bit value)."""
    reg = [(seed >> (6 - i)) & 1 for i in range(7)]          # reg[0] = z^-1 (newest) .. reg[6] = z^-7
    out = np.zeros(len(bits), dtype=np.uint8)
    for n, d in enumerate(bits):
        s = int(d) ^ reg[3] ^ reg[6]
        out[n] = s
        reg = [s] + reg[:6]
    return out


def plcp_header(rate: float, n_octets: int) -> tuple[list, int, int]:
    """(48 header bits in transmission order, LENGTH us, SERVICE)."""
    service = 0x04                                             # b2 locked clocks
    if rate == 11.0:
        length = math.ceil(8 * n_octets / 11)
        if 11 * length - 8 * n_octets >= 8:
            service |= 0x80                                    # b7 length extension
    elif rate == 5.5:
        length = math.ceil(16 * n_octets / 11)
    else:
        length = int(8 * n_octets / rate)
    bits = lsb_bits(SIGNAL[rate], 8) + lsb_bits(service, 8) + lsb_bits(length, 16)
    return bits + crc16_plcp(bits), length, service


# ------------------------------------------------------------------------------------------ PPDU -> chips
def ppdu_chips(psdu: bytes, rate: float, preamble: str) -> np.ndarray:
    """The complex chips (11 Mchip/s) of one PPDU."""
    if preamble == "long":
        pre = [1] * 128 + lsb_bits(SFD_LONG, 16)
    else:
        pre = [0] * 56 + lsb_bits(SFD_SHORT, 16)
    hdr, _, _ = plcp_header(rate, len(psdu))
    data = octet_bits(psdu)
    s = scramble(np.array(pre + hdr + list(data), dtype=np.uint8), SEED[preamble])
    n_pre, n_hdr = len(pre), len(hdr)
    sp, sh, sd = s[:n_pre], s[n_pre: n_pre + n_hdr], s[n_pre + n_hdr:]
    phases = []                                               # one per Barker symbol
    ph = 0.0
    for b in sp:                                              # preamble: DBPSK
        ph += math.pi * int(b)
        phases.append(ph)
    if preamble == "long":
        for b in sh:
            ph += math.pi * int(b)
            phases.append(ph)
    else:
        for i in range(0, n_hdr, 2):
            ph += DQPSK[(int(sh[i]), int(sh[i + 1]))]
            phases.append(ph)
    chips = [np.exp(1j * p) * BARKER for p in phases]
    if rate in (1.0, 2.0):
        if rate == 1.0:
            for b in sd:
                ph += math.pi * int(b)
                chips.append(np.exp(1j * ph) * BARKER)
        else:
            for i in range(0, len(sd), 2):
                ph += DQPSK[(int(sd[i]), int(sd[i + 1]))]
                chips.append(np.exp(1j * ph) * BARKER)
        return np.concatenate(chips)
    k = 8 if rate == 11.0 else 4
    p1 = ph
    for m in range(len(sd) // k):
        d = [int(v) for v in sd[k * m: k * m + k]]
        p1 = p1 + DQPSK[(d[0], d[1])] + (math.pi if m % 2 == 1 else 0.0)
        if rate == 11.0:
            p2, p3, p4 = QPSK[(d[2], d[3])], QPSK[(d[4], d[5])], QPSK[(d[6], d[7])]
        else:
            p2, p3, p4 = d[2] * math.pi + math.pi / 2, 0.0, d[3] * math.pi
        e = lambda a: np.exp(1j * a)  # noqa: E731
        chips.append(np.array([e(p1 + p2 + p3 + p4), e(p1 + p3 + p4), e(p1 + p2 + p4), -e(p1 + p4),
                               e(p1 + p2 + p3), e(p1 + p3), -e(p1 + p2), e(p1)]))
    return np.concatenate(chips)


_LPF = None


def chips_to_iq(chips: np.ndarray, ppm: float, t0_chips: float = 0.0, sigma: float = 0.15) -> np.ndarray:
    """Chips -> 20 MSps baseband: Gaussian-edged rectangles at the transmitter's chip clock (chip_rate (1 + ppm)),
    the first chip starting t0_chips chips after sample 0 of the 80 MSps grid; low-pass 9.5 MHz; decimate by 4."""
    global _LPF
    if _LPF is None:
        _LPF = sps.firwin(129, 9.5e6, fs=FS_TX, window=("kaiser", 8.0))
    spc = FS_TX / (CHIP_RATE * (1 + ppm * 1e-6))
    n = int(math.ceil((chips.size + t0_chips + 2) * spc)) + 160
    u = np.arange(n) / spc - t0_chips
    k0 = np.floor(u).astype(np.int64)
    x = np.zeros(n, dtype=np.complex128)
    s2 = sigma * math.sqrt(2.0)
    for j in range(-2, 3):
        k = k0 + j
        ok = (k >= 0) & (k < chips.size)
        t = u - k
        x += np.where(ok, chips[np.clip(k, 0, chips.size - 1)] * 0.5 * (erf(t / s2) - erf((t - 1.0) / s2)), 0.0)
    y = sps.lfilter(_LPF, 1.0, x)[64:]                        # compensate the filter delay (64 samples)
    return y[::4].astype(np.complex64)


# ------------------------------------------------------------------------------------------ MAC frames
def mac_addr(rng, local: bool = True) -> bytes:
    a = bytearray(int(v) for v in rng.integers(0, 256, 6))
    a[0] = (a[0] & 0xFC) | (0x02 if local else 0x00)
    return bytes(a)


def with_fcs(frame: bytes) -> bytes:
    return frame + (zlib.crc32(frame) & 0xFFFFFFFF).to_bytes(4, "little")


def ie(eid: int, body: bytes) -> bytes:
    return bytes([eid, len(body)]) + body


def beacon_body(ssid: str, channel: int, rng, tsf_us: int) -> bytes:
    rsn = (b"\x01\x00" + b"\x00\x0f\xac\x04" + b"\x01\x00" + b"\x00\x0f\xac\x04" + b"\x01\x00" + b"\x00\x0f\xac\x02"
           + b"\x00\x00")
    return (tsf_us.to_bytes(8, "little") + (100).to_bytes(2, "little") + (0x0001 | 0x0010 | 0x0020).to_bytes(2, "little")
            + ie(0, ssid.encode()) + ie(1, bytes([0x82, 0x84, 0x8B, 0x96])) + ie(3, bytes([channel]))
            + ie(5, bytes([0, 1, 0, 0])) + ie(7, b"US " + bytes([1, 11, 30])) + ie(48, rsn))


def mgmt_frame(subtype: int, da: bytes, sa: bytes, bssid: bytes, seq: int, body: bytes) -> bytes:
    fc = bytes([(subtype << 4) | 0x00, 0x00])
    return with_fcs(fc + b"\x00\x00" + da + sa + bssid + ((seq & 0xFFF) << 4).to_bytes(2, "little") + body)


def protected_data(sta: bytes, bssid: bytes, seq: int, n_body: int, rng) -> bytes:
    """A To-DS data frame with the Protected bit and a CCMP header (Ext IV); body random (it stands for ciphertext)."""
    fc = bytes([0x08, 0x41])
    pn = int(rng.integers(1, 1 << 40))
    ccmp = bytes([pn & 0xFF, (pn >> 8) & 0xFF, 0, 0x20, (pn >> 16) & 0xFF, (pn >> 24) & 0xFF, (pn >> 32) & 0xFF, 0])
    body = ccmp + bytes(int(v) for v in rng.integers(0, 256, n_body)) + bytes(int(v) for v in rng.integers(0, 256, 8))
    return with_fcs(fc + (44).to_bytes(2, "little") + bssid + sta + bssid + ((seq & 0xFFF) << 4).to_bytes(2, "little") + body)


def ack(ra: bytes) -> bytes:
    return with_fcs(bytes([0xD4, 0x00]) + b"\x00\x00" + ra)


# ------------------------------------------------------------------------------------------ test transmitter
class Wifi80211bSynth(Synth):
    """One BSS on channel 6 over ~15 ms: a long-preamble 1 Mbit/s beacon (SSID, DS channel, country, RSN), a
    short-preamble 2 Mbit/s probe response, a protected 11 Mbit/s CCK data frame (short preamble) with its 2 Mbit/s
    ACK after SIFS, a protected 5.5 Mbit/s data frame (long preamble) with its 1 Mbit/s ACK, and a second beacon.
    The station's frames carry their own carrier offset (+-15 kHz from the AP's) and level (-6 .. 0 dB) and every
    transmitter its own chip-clock error (+-20 ppm) and chip phase."""

    waveform_id = "wifi_80211b_dsss"
    fs = FS
    fc_hz = 2437e6
    bw_hz = 20e6
    max_f_off_hz = 50e3
    max_t_off_s = 1e-3
    duration_s = 0.1               # noise-only negative cases
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        bssid = mac_addr(rng)
        sta = mac_addr(rng)
        ssid = "ARGUS-" + "".join(chr(int(c)) for c in rng.integers(65, 91, 5))
        ap_ppm = float(rng.uniform(-20, 20))
        sta_ppm = float(rng.uniform(-20, 20))
        sta_df = float(rng.uniform(-15e3, 15e3))
        sta_amp = float(10 ** (rng.uniform(-6, 0) / 20))
        seq = int(rng.integers(0, 4096))
        tsf = int(rng.integers(1 << 20, 1 << 40))
        bcn = mgmt_frame(8, b"\xff" * 6, bssid, bssid, seq, beacon_body(ssid, 6, rng, tsf))
        prs = mgmt_frame(5, sta, bssid, bssid, seq + 1, beacon_body(ssid, 6, rng, tsf + 3000))
        # (psdu, rate, preamble, sender, gap before in us)
        plan = [(bcn, 1.0, "long", "ap", 0.0),
                (prs, 2.0, "short", "ap", float(rng.uniform(150, 600))),
                (protected_data(sta, bssid, 7, int(rng.integers(60, 200)), rng), 11.0, "short", "sta",
                 float(rng.uniform(150, 600))),
                (ack(sta), 2.0, "short", "ap", 10.0),
                (protected_data(sta, bssid, 8, int(rng.integers(30, 90)), rng), 5.5, "long", "sta",
                 float(rng.uniform(150, 600))),
                (ack(sta), 1.0, "long", "ap", 10.0),
                (mgmt_frame(8, b"\xff" * 6, bssid, bssid, seq + 2, beacon_body(ssid, 6, rng, tsf + 9000)), 1.0,
                 "long", "ap", float(rng.uniform(150, 600)))]
        t_us = 50.0
        parts = []
        for psdu, rate, pre, who, gap in plan:
            t_us += gap
            ch = ppdu_chips(psdu, rate, pre)
            x = chips_to_iq(ch, ap_ppm if who == "ap" else sta_ppm, t0_chips=float(rng.uniform(0, 1)))
            if who == "sta":
                x = (x * sta_amp * np.exp(2j * np.pi * sta_df * np.arange(x.size) / FS
                                          + 1j * rng.uniform(0, 2 * np.pi))).astype(np.complex64)
            else:
                x = (x * np.exp(1j * rng.uniform(0, 2 * np.pi))).astype(np.complex64)
            n0 = int(round(t_us * 1e-6 * FS))
            parts.append((n0, x))
            t_us += ch.size / CHIP_RATE * 1e6
        n = max(n0 + x.size for n0, x in parts) + int(200e-6 * FS)
        buf = np.zeros(n, dtype=np.complex64)
        for n0, x in parts:
            buf[n0: n0 + x.size] += x
        truth = {"ssid": ssid, "bssid": ":".join(f"{b:02x}" for b in bssid), "station": ":".join(f"{b:02x}" for b in sta),
                 "n_ppdus": len(plan), "rates": [p[1] for p in plan], "preambles": [p[2] for p in plan],
                 "n_protected": 2}
        return buf, truth

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and truth["ssid"] in f.get("ssids", []) and truth["bssid"] in f.get("bssids", []))


SYNTH = Wifi80211bSynth()
