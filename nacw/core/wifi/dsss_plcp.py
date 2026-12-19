"""IEEE 802.11b DSSS / HR-DSSS PLCP: start-frame delimiters and the 48-bit PLCP header (pack, parse, CRC-16).

Batched over (..., 48) 0/1 arrays (bits after Barker / DBPSK demodulation and descrambling), NumPy or CuPy.

Bit order (array order = transmission order):
  * SFD: the 16-bit value is transmitted LSB first. Long preamble SFD 0xF3A0 -> 0000 0101 1100 1111;
    short preamble SFD 0x05CF -> 1111 0011 1010 0000 (the time reverse of the long SFD as transmitted).
  * Header: SIGNAL (8 bits, LSB first), SERVICE (8, LSB first), LENGTH (16, LSB first, microseconds), CRC-16 (16,
    MSB first). The CRC is x^16 + x^12 + x^5 + 1, register preset to ones, ones-complemented, computed over the 32
    bits SIGNAL + SERVICE + LENGTH in transmission order.

Constants and sources:
  * SFD 0xF3A0 LSB first, SIGNAL 0x0A / 0x14 / 0x37 / 0x6E = 1 / 2 / 5.5 / 11 Mbps (rate in 100 kbit/s), LENGTH
    in microseconds, CRC-16 0x1021 preset 0xFFFF complemented and sent MSB first: catalog wifi_80211b_dsss and its
    cited reference sinhavikashk/Wifi-SSID-Detection-using-SDR src/wifi_dsss_rx.m (downloaded and read: lines
    102-111 crc16_plcp, 140 sfd, 207-213 header fields; the tests transcribe it).
  * Short SFD 0x05CF: unverified in the catalog (secondary sources only). Verified here only by consistency with
    the standard's stated rule: its LSB-first transmission is exactly the time reverse of the long SFD's (test).
  * SERVICE is returned raw (its bit assignments are unverified), except in `psdu_octets`, which applies the
    11 Mbps length-extension bit b7 exactly as the cited reference implementation does (wifi_dsss_rx.m line 261).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec import gf2
from nacw.core.fec.gf2 import _on_xp

from . import _fields

SFD_LONG = 0xF3A0
SFD_SHORT = 0x05CF
SIGNAL_RATE_MBPS = {0x0A: 1.0, 0x14: 2.0, 0x37: 5.5, 0x6E: 11.0}
CRC16_POLY = 0x1021
CRC16_INIT = 0xFFFF
CRC16_XOROUT = 0xFFFF
HEADER_FIELDS = (("signal", 0, 8), ("service", 8, 8), ("length_us", 16, 16))
PREAMBLE_US = {"long": 144, "short": 72}            # catalog (ns-3 dsss-phy.cc)
HEADER_US = {"long": 48, "short": 24}


def sfd_bits(short: bool = False, xp=np):
    """The 16 SFD bits in transmission order (LSB of the SFD value first), uint8 (16,)."""
    v = SFD_SHORT if short else SFD_LONG
    return xp.asarray(np.array([(v >> i) & 1 for i in range(16)], dtype=np.uint8))


def plcp_crc16(bits32):
    """PLCP header CRC of (..., 32) SIGNAL + SERVICE + LENGTH bits: (..., 16) uint8, MSB first (= sent order)."""
    return gf2.crc_batch(bits32, CRC16_POLY, 16, init=CRC16_INIT, xorout=CRC16_XOROUT)


def plcp_header_pack(signal, length_us, service=0, *, xp=None):
    """PLCP header bits (..., 48) uint8 from SIGNAL (0..255; the four rates are 0x0A, 0x14, 0x37, 0x6E), LENGTH in
    us (0..65535) and SERVICE (raw byte), scalars or arrays; CRC-16 appended MSB first."""
    vals = {"signal": signal, "service": service, "length_us": length_us}
    xp = _fields.ns(vals.values(), xp)
    _fields.check_range("SIGNAL", signal, 0, 255, xp)
    _fields.check_range("SERVICE", service, 0, 255, xp)
    _fields.check_range("LENGTH", length_us, 0, 65535, xp)
    shape = _fields.batch_shape(vals.values(), xp)
    out = _fields.pack(HEADER_FIELDS, 48, vals, xp, shape)
    out[..., 32:48] = plcp_crc16(out[..., :32])
    return out


@lru_cache(maxsize=1)
def _rate_table_host() -> np.ndarray:
    t = np.zeros(256, dtype=np.float32)
    for code, mbps in SIGNAL_RATE_MBPS.items():
        t[code] = mbps
    t.setflags(write=False)
    return t


def plcp_header_parse(bits):
    """Parse (..., 48) PLCP header bits: dict of (...) arrays signal, service, length_us (int32), crc (int32, the
    received CRC as sent MSB first), rate_mbps (float32, 0 when SIGNAL is not one of the four rates),
    signal_valid, crc_ok (bool)."""
    if bits.shape[-1] != 48:
        raise ValueError("the PLCP header has 48 bits")
    xp = xp_of(bits)
    out = _fields.extract(bits, HEADER_FIELDS + (("crc", 32, 16, "msb"),))
    out["crc_ok"] = gf2.crc_ok(bits, 32, CRC16_POLY, 16, init=CRC16_INIT, xorout=CRC16_XOROUT)
    rate = xp.take(_on_xp(_rate_table_host(), xp, ("plcp_rate",)), out["signal"])
    out["rate_mbps"] = rate
    out["signal_valid"] = rate > 0
    return out


def psdu_octets(length_us, signal, service=0):
    """PSDU length in octets from LENGTH (us) and SIGNAL, as the cited reference receiver computes it:
    1 / 2 Mbps floor(LENGTH x rate / 8); 5.5 Mbps floor(LENGTH x 11 / 16); 11 Mbps floor(LENGTH x 11 / 8) minus 1
    when SERVICE b7 (length extension) is set. (...) int32, -1 for an unknown SIGNAL."""
    xp = _fields.ns((length_us, signal, service), None)
    L = xp.asarray(length_us).astype(xp.int64)
    sig = xp.asarray(signal).astype(xp.int32)
    ext = (xp.asarray(service).astype(xp.int32) >> 7) & 1
    out = xp.full(xp.broadcast(L, sig, ext).shape, -1, dtype=xp.int64)
    out = xp.where(sig == 0x0A, L // 8, out)
    out = xp.where(sig == 0x14, (2 * L) // 8, out)
    out = xp.where(sig == 0x37, (11 * L) // 16, out)
    out = xp.where(sig == 0x6E, (11 * L) // 8 - ext, out)
    return out.astype(xp.int32)


def ppdu_duration_us(length_us, preamble: str = "long"):
    """PPDU duration: preamble + PLCP header + LENGTH (us): 192 + LENGTH (long) or 96 + LENGTH (short)."""
    xp = _fields.ns((length_us,), None)
    return (PREAMBLE_US[preamble] + HEADER_US[preamble] + xp.asarray(length_us).astype(xp.int32)).astype(xp.int32)


__all__ = ["SFD_LONG", "SFD_SHORT", "SIGNAL_RATE_MBPS", "CRC16_POLY", "HEADER_FIELDS", "PREAMBLE_US", "HEADER_US",
           "sfd_bits", "plcp_crc16", "plcp_header_pack", "plcp_header_parse", "psdu_octets", "ppdu_duration_us"]
